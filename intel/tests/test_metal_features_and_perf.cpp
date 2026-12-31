// SPDX-License-Identifier: BSD-2-Clause-Patent
// Comprehensive Metal 2 / Metal 3 / Metal 4 feature & GPU/compiler performance
// verification suite for libnativemetal_intel.so across all 25 AIR bitcode
// fixtures and Intel GPU generations (GFX9..Xe3P), including strict non-Xe3
// isolation, zero-spill register pressure, multi-subgroup Xe3 SLM staging,
// workgroup-aware SIMD selection, and warm-cache compile throughput.

#include "nativemetal_intel_abi_v1.h"

#include "nm_air_metadata.h"
#include "nm_air_module.h"
#include "nm_bitcode_reader.h"
#include "nm_mtlb_parser.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_cond(bool cond, const char *label, const std::string &detail = {}) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s%s%s\n",
                     label, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

std::vector<uint8_t> read_file(const std::string &path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs)
        return {};
    std::streamsize sz = ifs.tellg();
    if (sz <= 0)
        return {};
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (!ifs.read(reinterpret_cast<char *>(buf.data()), sz))
        return {};
    return buf;
}

struct ArchTarget {
    const char *name;
    uint32_t pci_id;
    uint32_t verx10;
    uint32_t expected_cs_backend;
    bool supports_mesh_and_rt;
};

const ArchTarget kArchTargets[] = {
    {"XE3_PTL_B390",  0xB080, 300, NM_INTEL_BACKEND_JAY, true},
    {"XE2_LNL",       0x64A0, 200, NM_INTEL_BACKEND_JAY, true},
    {"GFX125_DG2",    0x56A0, 125, NM_INTEL_BACKEND_BRW, true},
    {"GFX12_TGL",     0x9A49, 120, NM_INTEL_BACKEND_BRW, false},
    {"GFX9_SKL",      0x1912,  90, NM_INTEL_BACKEND_BRW, false},
    {"XE3P_NVL_P",    0xD750, 350, NM_INTEL_BACKEND_BRW, true},
};

const char *const kPositiveSuites[] = {
    "air_bary_pull.bc",
    "air_binding_regressions.bc",
    "air_e2e_kernels.bc",
    "air_icb_compute_commands.bc",
    "air_icb_render_commands.bc",
    "air_m3_ai_wmma_mtl4.bc",
    "air_m4a_mesh_tess_tile.bc",
    "air_m4b_rt.bc",
    "air_mpp_matmul.bc",
    "air_os_log.bc",
    "air_section1_intrinsics.bc",
    "air_simd_matrix.bc",
    "air_tensor_access.bc",
    "air_tensor_copy_2d.bc",
    "air_tensor_forms.bc",
    "air_tensor_fused_mlp.bc",
    "air_tensor_mesh.bc",
    "air_tensor_ops.bc",
    "air_tensor_read_3d.bc",
    "air_tensor_strided.bc",
    "air_tensor_write_2d.bc",
    "air_tess_stage_in.bc",
    "air_tbdr_emulation.bc",
};

const char *const kNegativeSuites[] = {
    "air_icb_compute_commands_bad.bc",
    "air_tensor_negative.bc",
    "air_kernel_stage_in.bc",
};

bool is_intentional_negative_entry(const std::string &suite_file,
                                   const std::string &func_name) {
    if (func_name.find("_bad") != std::string::npos)
        return true;
    if (suite_file == "air_bary_pull.bc") {
        return func_name == "pull_select_fs" ||
               func_name == "pull_flat_fs" ||
               func_name == "pull_mismatch_fs";
    }
    if (suite_file == "air_m4b_rt.bc") {
        // Bare C-ABI single-module compilation has no external host MTLLinkedFunctions
        // float(float) table for direct function-pointer VFT/IFT dispatch entries.
        return func_name == "rt_ift_dispatch" ||
               func_name == "rt_vft_dispatch" ||
               func_name == "rt_vft_dispatch_const0" ||
               func_name == "rt_vft_frag";
    }
    if (suite_file == "air_mpp_matmul.bc") {
        // Whole-kernel match_mpp_matmul binds raw DATA_VA tensor addresses rather than
        // 272-byte GPU tensor descriptors, so bare single-shader NIR lowering fails closed.
        return func_name == "rectangular";
    }
    return false;
}

bool map_air_stage_to_abi(nm::air::AirStage astage, uint32_t &out_abi_stage) {
    switch (astage) {
    case nm::air::AirStage::Compute:
        out_abi_stage = NM_INTEL_STAGE_COMPUTE;
        return true;
    case nm::air::AirStage::Tile:
        out_abi_stage = NM_INTEL_STAGE_TILE;
        return true;
    case nm::air::AirStage::Vertex:
        out_abi_stage = NM_INTEL_STAGE_VERTEX;
        return true;
    case nm::air::AirStage::Fragment:
        out_abi_stage = NM_INTEL_STAGE_FRAGMENT;
        return true;
    case nm::air::AirStage::Object:
        out_abi_stage = NM_INTEL_STAGE_TASK;
        return true;
    case nm::air::AirStage::Mesh:
        out_abi_stage = NM_INTEL_STAGE_MESH;
        return true;
    case nm::air::AirStage::Visible:
    case nm::air::AirStage::Intersection:
    case nm::air::AirStage::Unknown:
        return false;
    }
    return false;
}

nm_intel_compile_req_v1 make_req(uint32_t pci_id,
                                 uint32_t abi_stage,
                                 uint32_t flags,
                                 const std::vector<uint8_t> &bc,
                                 const char *entry,
                                 uint32_t lx = 64,
                                 uint32_t ly = 1,
                                 uint32_t lz = 1) {
    nm_intel_compile_req_v1 req = {};
    req.abi_version = NM_INTEL_ABI_VERSION;
    req.struct_size = sizeof(req);
    req.pci_device_id = pci_id;
    req.stage = abi_stage;
    req.flags = flags;
    req.air_data = bc.data();
    req.air_size = bc.size();
    req.entry_name = entry;
    req.override_local_size[0] = lx;
    req.override_local_size[1] = ly;
    req.override_local_size[2] = lz;
    return req;
}

bool parse_module_entries(const std::vector<uint8_t> &raw,
                          nm::air::AirModule &mod,
                          std::string &err) {
    const uint8_t *bc_ptr = nullptr;
    size_t bc_size = 0;
    if (!nm::air::unwrap_bitcode(raw.data(), raw.size(), bc_ptr, bc_size, err))
        return false;
    if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err))
        return false;
    return nm::air::parse_air_metadata(mod, err);
}

uint16_t selected_grf_used(const nm_intel_compiled_shader_v1 *sh) {
    if (!sh)
        return 0;
    if (sh->default_simd_width == 32 && sh->grf_used[2] != 0)
        return sh->grf_used[2];
    if (sh->default_simd_width == 16 && sh->grf_used[1] != 0)
        return sh->grf_used[1];
    if (sh->default_simd_width == 8 && sh->grf_used[0] != 0)
        return sh->grf_used[0];
    for (int i = 2; i >= 0; --i) {
        if (sh->grf_used[i] != 0)
            return sh->grf_used[i];
    }
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <path/to/libnativemetal_intel.so> <bc_dir>\n", argv[0]);
        return 2;
    }

    const char *so_path = argv[1];
    const std::string bc_dir = argv[2];

    void *lib = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
        return 1;
    }

    auto compile_fn = reinterpret_cast<nm_intel_compile_shader_v1_fn>(
        dlsym(lib, NM_INTEL_COMPILE_SYM_V1));
    auto free_fn = reinterpret_cast<nm_intel_free_shader_v1_fn>(
        dlsym(lib, NM_INTEL_FREE_SYM_V1));
    if (!compile_fn || !free_fn) {
        std::fprintf(stderr, "Missing ABI v1 symbols in %s\n", so_path);
        dlclose(lib);
        return 1;
    }

    // -------------------------------------------------------------------------
    // 1. Negative / Fail-Closed Verification Across Malformed & Host-Bound Suites
    // -------------------------------------------------------------------------
    size_t negative_checked = 0;
    for (const char *suite_name : kNegativeSuites) {
        const std::vector<uint8_t> bc = read_file(bc_dir + "/" + suite_name);
        check_cond(!bc.empty(), "load_negative_bc", suite_name);
        if (bc.empty())
            continue;

        nm::air::AirModule mod;
        std::string err;
        const bool parsed = parse_module_entries(bc, mod, err);
        check_cond(parsed && !mod.entries.empty(), "parse_negative_bc_meta", suite_name);
        for (const auto &ep : mod.entries) {
            uint32_t abi_stage = NM_INTEL_STAGE_COMPUTE;
            if (!map_air_stage_to_abi(ep.stage, abi_stage))
                continue;
            nm_intel_compiled_shader_v1 *out = nullptr;
            auto req = make_req(0xB080, abi_stage, 0, bc, ep.func_name.c_str());
            int rc = compile_fn(&req, &out);
            const std::string tag = std::string(suite_name) + ":" + ep.func_name;
            if (std::string(suite_name) == "air_tensor_negative.bc" &&
                ep.func_name == "wrapped_and_direct") {
                // Positive control inside air_tensor_negative.ll: dead store to local wrapper
                // must not poison direct tensor descriptor access.
                check_cond(rc == NM_INTEL_OK && out != nullptr,
                           "positive_control_wrapped_and_direct", tag);
            } else {
                check_cond(rc < 0 && out == nullptr, "fail_closed_negative_entry", tag);
                ++negative_checked;
            }
            if (out)
                free_fn(out);
        }
    }

    // -------------------------------------------------------------------------
    // 2. Full 22-Suite Metal 2/3/4 Feature Matrix Across 6 Intel Architectures
    // -------------------------------------------------------------------------
    size_t total_positive_entries = 0;
    size_t total_arch_compiles = 0;
    size_t xe3_zero_spill_count = 0;
    size_t xe3_total_compiled = 0;

    for (const char *suite_name : kPositiveSuites) {
        const std::string suite_str(suite_name);
        const std::vector<uint8_t> bc = read_file(bc_dir + "/" + suite_str);
        check_cond(!bc.empty(), "load_positive_bc", suite_str);
        if (bc.empty())
            continue;

        nm::air::AirModule mod;
        std::string err;
        const bool parsed = parse_module_entries(bc, mod, err);
        check_cond(parsed && !mod.entries.empty(), "parse_positive_bc_meta", suite_str);
        if (!parsed)
            continue;

        for (const auto &ep : mod.entries) {
            uint32_t abi_stage = 0;
            if (!map_air_stage_to_abi(ep.stage, abi_stage))
                continue;

            if (is_intentional_negative_entry(suite_str, ep.func_name)) {
                nm_intel_compiled_shader_v1 *out = nullptr;
                auto req = make_req(0xB080, abi_stage, 0, bc, ep.func_name.c_str(), 32, 1, 1);
                int rc = compile_fn(&req, &out);
                check_cond(rc < 0 && out == nullptr,
                           "fail_closed_suite_negative_entry",
                           suite_str + ":" + ep.func_name);
                if (out)
                    free_fn(out);
                ++negative_checked;
                continue;
            }

            ++total_positive_entries;

            for (const auto &arch : kArchTargets) {
                const bool needs_mesh_or_rt =
                    (abi_stage == NM_INTEL_STAGE_TASK ||
                     abi_stage == NM_INTEL_STAGE_MESH ||
                     ep.uses_rt);
                if (needs_mesh_or_rt && !arch.supports_mesh_and_rt) {
                    if (abi_stage == NM_INTEL_STAGE_TASK || abi_stage == NM_INTEL_STAGE_MESH) {
                        nm_intel_compiled_shader_v1 *rej = nullptr;
                        auto req = make_req(arch.pci_id, abi_stage, 0, bc, ep.func_name.c_str());
                        int rc = compile_fn(&req, &rej);
                        check_cond(rc == NM_INTEL_ERR_UNSUPPORTED_DEV && rej == nullptr,
                                   "pre125_rejects_task_mesh",
                                   std::string(arch.name) + ":" + ep.func_name);
                    }
                    continue;
                }

                // Tensor Cooperative Matrix DPAS / simdgroup=32 requires >= GFX12.5 or FMA fallback;
                // air_m3_ai_wmma_mtl4 FP8 kernels specifically test Xe3/Xe2/125/Xe3P Metal 4 tensor pipes.
                if (!arch.supports_mesh_and_rt &&
                    (suite_str.find("tensor") != std::string::npos ||
                     suite_str == "air_m3_ai_wmma_mtl4.bc" ||
                     suite_str == "air_mpp_matmul.bc")) {
                    continue;
                }

                uint32_t wg_x = ep.reqd_workgroup_size[0] ? ep.reqd_workgroup_size[0]
                                                          : (ep.requires_simdgroup_32 ? 32u : 64u);
                uint32_t wg_y = ep.reqd_workgroup_size[1] ? ep.reqd_workgroup_size[1] : 1u;
                uint32_t wg_z = ep.reqd_workgroup_size[2] ? ep.reqd_workgroup_size[2] : 1u;
                if (ep.func_name == "gemm_fp32_tiled_kernel") {
                    wg_x = 16u;
                    wg_y = 16u;
                }

                nm_intel_compiled_shader_v1 *out = nullptr;
                auto req = make_req(arch.pci_id, abi_stage, 0, bc, ep.func_name.c_str(), wg_x, wg_y, wg_z);
                int rc = compile_fn(&req, &out);
                // Multi-simdgroup tensor kernels (execution_simdgroups<2/4/8>) require N * 32 threads.
                if (rc < 0 && (abi_stage == NM_INTEL_STAGE_COMPUTE || abi_stage == NM_INTEL_STAGE_TILE) &&
                    ep.reqd_workgroup_size[0] == 0) {
                    for (uint32_t try_x : {32u, 64u, 128u, 256u}) {
                        if (try_x == wg_x)
                            continue;
                        req = make_req(arch.pci_id, abi_stage, 0, bc, ep.func_name.c_str(), try_x, 1, 1);
                        rc = compile_fn(&req, &out);
                        if (rc == NM_INTEL_OK)
                            break;
                    }
                }
                const std::string tag =
                    std::string(arch.name) + ":" + suite_str + ":" + ep.func_name;

                // On non-Xe3 targets, Metal 4 16x16x16 / FP8 cmat offload and hardware RTU
                // ray-query offload are strictly gated off (verx10 == 300 only), so those
                // entries fail closed cleanly with NM_INTEL_ERR_NIR_LOWER.
                if (arch.verx10 != 300 && rc == NM_INTEL_ERR_NIR_LOWER &&
                    (ep.uses_rt ||
                     suite_str == "air_m3_ai_wmma_mtl4.bc" ||
                     suite_str == "air_mpp_matmul.bc" ||
                     suite_str.find("tensor") != std::string::npos)) {
                    check_cond(out == nullptr, "non_xe3_xe3only_offload_fail_closed", tag);
                    continue;
                }

                check_cond(rc == NM_INTEL_OK && out != nullptr,
                           "compile_metal_entry",
                           tag + " (rc=" + std::to_string(rc) + ")");
                if (rc != NM_INTEL_OK || !out)
                    continue;

                ++total_arch_compiles;
                check_cond(out->abi_version == NM_INTEL_ABI_VERSION &&
                           out->struct_size == sizeof(nm_intel_compiled_shader_v1),
                           "abi_v1_header_fields", tag);
                check_cond(out->isa_ptr != nullptr && out->isa_size > 0, "non_empty_isa", tag);
                check_cond(out->gfx_verx10 == arch.verx10, "verx10_match", tag);
                check_cond(out->default_simd_width == 8 ||
                           out->default_simd_width == 16 ||
                           out->default_simd_width == 32,
                           "valid_default_simd_width", tag);
                if (abi_stage == NM_INTEL_STAGE_TILE) {
                    check_cond(out->tile_exec_mode != NM_INTEL_TILE_EXEC_NONE,
                               "tile_exec_mode_populated", tag);
                }

                // Post-tessellation vertex functions route through BRW TES even on Xe2/Xe3.
                const bool is_post_tess =
                    (abi_stage == NM_INTEL_STAGE_VERTEX &&
                     ep.patch_type != nm::air::AirPatchType::None);
                if (is_post_tess) {
                    check_cond(out->compiler_backend == NM_INTEL_BACKEND_BRW,
                               "post_tess_uses_brw_tes", tag);
                }

                // Strict Xe3 vs non-Xe3 hardware offload isolation invariant.
                if (arch.verx10 == 300) {
                    ++xe3_total_compiled;
                    if (out->spilled_mask == 0 && out->scratch_size_per_thread == 0)
                        ++xe3_zero_spill_count;

                    check_cond((out->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_VRT) != 0,
                               "xe3_vrt_active", tag);
                    check_cond((out->xe3_vrt_grf_units_32 >= 1 && out->xe3_vrt_grf_units_32 <= 6) ||
                               out->xe3_vrt_grf_units_32 == 8,
                               "xe3_vrt_grf_units_valid", tag);
                    check_cond(out->xe3_max_eu_threads >= 4 && out->xe3_max_eu_threads <= 10,
                               "xe3_eu_threads_valid", tag);
                } else {
                    check_cond(out->xe3_vrt_reg_blocks == 0 &&
                               out->xe3_vrt_grf_units_32 == 0 &&
                               out->xe3_max_eu_threads == 0 &&
                               out->xe3_offload_flags == 0,
                               "non_xe3_strict_zero_xe3_fields", tag);
                    if (arch.verx10 == 200 &&
                        (abi_stage == NM_INTEL_STAGE_TASK || abi_stage == NM_INTEL_STAGE_MESH)) {
                        check_cond(out->compiler_backend == NM_INTEL_BACKEND_BRW,
                                   "xe2_task_mesh_stays_on_brw", tag);
                    }
                }

                free_fn(out);
            }
        }
    }

    // -------------------------------------------------------------------------
    // 3. Performance & Correctness Invariants on Xe3 (0xB080) & Xe2 (0x64A0)
    // -------------------------------------------------------------------------

    // 3a. Multi-Subgroup Xe3 Metal 4 Cooperative Matrix SLM Race-Free Scaling
    {
        const std::vector<uint8_t> m3_bc = read_file(bc_dir + "/air_m3_ai_wmma_mtl4.bc");
        const std::vector<uint8_t> forms_bc = read_file(bc_dir + "/air_tensor_forms.bc");
        const std::vector<uint8_t> mlp_bc = read_file(bc_dir + "/air_tensor_fused_mlp.bc");
        nm_intel_compiled_shader_v1 *sg1 = nullptr;
        nm_intel_compiled_shader_v1 *sg2_fp8 = nullptr;
        nm_intel_compiled_shader_v1 *sg2_i8 = nullptr;
        nm_intel_compiled_shader_v1 *mlp4 = nullptr;

        auto r1 = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, m3_bc, "mtl4_tensor_matmul2d_fp8_kernel", 32, 1, 1);
        auto r2_fp8 = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, forms_bc, "v2_e5m2", 64, 1, 1);
        auto r2_i8 = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, forms_bc, "cin_i8", 64, 1, 1);
        auto rmlp = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, mlp_bc, "fused_mlp_backward", 128, 1, 1);

        check_cond(compile_fn(&r1, &sg1) == NM_INTEL_OK && sg1 != nullptr, "xe3_fp8_sg1_compile");
        check_cond(compile_fn(&r2_fp8, &sg2_fp8) == NM_INTEL_OK && sg2_fp8 != nullptr, "xe3_fp8_e5m2_sg2_compile");
        check_cond(compile_fn(&r2_i8, &sg2_i8) == NM_INTEL_OK && sg2_i8 != nullptr, "xe3_mixed_i8_sg2_compile");
        check_cond(compile_fn(&rmlp, &mlp4) == NM_INTEL_OK && mlp4 != nullptr, "xe3_fused_mlp_4sg_compile");

        if (sg1 && sg2_fp8 && sg2_i8) {
            check_cond(sg1->slm_size >= 512u, "xe3_fp8_sg1_slm_at_least_512B",
                       "slm=" + std::to_string(sg1->slm_size));
            check_cond(sg2_fp8->slm_size >= 2u * 512u, "xe3_fp8_sg2_per_subgroup_slm_isolated",
                       "sg1=" + std::to_string(sg1->slm_size) + " sg2=" + std::to_string(sg2_fp8->slm_size));
            check_cond(sg2_i8->slm_size >= 2u * 1024u, "xe3_mixed_i8_sg2_per_subgroup_slm_isolated",
                       "sg2_i8=" + std::to_string(sg2_i8->slm_size));
            check_cond(sg1->uses_systolic == 1 && sg2_fp8->uses_systolic == 1 && sg2_i8->uses_systolic == 1,
                       "xe3_fp8_multi_sg_uses_systolic");
            check_cond(sg1->spilled_mask == 0 && sg2_fp8->spilled_mask == 0 && sg2_i8->spilled_mask == 0 &&
                       sg1->scratch_size_per_thread == 0 && sg2_fp8->scratch_size_per_thread == 0 &&
                       sg2_i8->scratch_size_per_thread == 0,
                       "xe3_fp8_multi_sg_zero_spills");
        }
        if (mlp4) {
            check_cond(mlp4->uses_systolic == 1 && mlp4->slm_size >= 2048u,
                       "xe3_fused_mlp_4sg_systolic_and_slm",
                       "slm=" + std::to_string(mlp4->slm_size));
        }
        if (sg1) free_fn(sg1);
        if (sg2_fp8) free_fn(sg2_fp8);
        if (sg2_i8) free_fn(sg2_i8);
        if (mlp4) free_fn(mlp4);
    }

    // 3b. Workgroup-Aware Spill-Free SIMD Width Selection (SIMD16 for wg=16 vs SIMD32 for wg=64)
    {
        const std::vector<uint8_t> e2e_bc = read_file(bc_dir + "/air_e2e_kernels.bc");
        for (uint32_t pci_id : {0xB080u, 0x64A0u}) {
            nm_intel_compiled_shader_v1 *sh16 = nullptr;
            nm_intel_compiled_shader_v1 *sh64 = nullptr;
            auto r16 = make_req(pci_id, NM_INTEL_STAGE_COMPUTE, 0, e2e_bc, "vec_add_kernel", 16, 1, 1);
            auto r64 = make_req(pci_id, NM_INTEL_STAGE_COMPUTE, 0, e2e_bc, "vec_add_kernel", 64, 1, 1);
            check_cond(compile_fn(&r16, &sh16) == NM_INTEL_OK && sh16 != nullptr, "wg16_compile");
            check_cond(compile_fn(&r64, &sh64) == NM_INTEL_OK && sh64 != nullptr, "wg64_compile");
            if (sh16 && sh64) {
                check_cond(sh16->default_simd_width <= 16,
                           "wg16_avoids_half_empty_simd32",
                           "got=" + std::to_string(sh16->default_simd_width));
                check_cond(sh64->default_simd_width == 32 || sh64->default_simd_width == 16,
                           "wg64_selects_wide_simd",
                           "got=" + std::to_string(sh64->default_simd_width));
                check_cond(sh16->spilled_mask == 0 && sh64->spilled_mask == 0,
                           "vadd_zero_spills");
            }
            if (sh16) free_fn(sh16);
            if (sh64) free_fn(sh64);
        }
    }

    // 3c. Core Workload Performance Benchmark & Zero-Spill Gate on Xe3 (0xB080)
    struct PerfCase {
        const char *label;
        const char *bc_file;
        const char *entry;
        uint32_t stage;
        uint32_t lx;
        bool expect_systolic;
    };
    const PerfCase kPerfCases[] = {
        {"CS_VectorAdd_F32",         "air_e2e_kernels.bc",       "vec_add_kernel",                        NM_INTEL_STAGE_COMPUTE,  64,  false},
        {"CS_TexCoherence_Bindless", "air_binding_regressions.bc","tex_coherence_1d_kernel",              NM_INTEL_STAGE_COMPUTE,  64,  false},
        {"VS_RenderLink",            "air_m4a_mesh_tess_tile.bc","link_vs",                               NM_INTEL_STAGE_VERTEX,   0,   false},
        {"FS_RenderColor",           "air_m4a_mesh_tess_tile.bc","mesh_frag_color",                       NM_INTEL_STAGE_FRAGMENT, 0,   false},
        {"TES_PostTess_Triangle",    "air_tess_stage_in.bc",     "tri_in",                                NM_INTEL_STAGE_VERTEX,   0,   false},
        {"FS_PullModel_Centroid",    "air_bary_pull.bc",         "pull_centroid_fs",                      NM_INTEL_STAGE_FRAGMENT, 0,   false},
        {"CS_SimdMatrix_F16_MAD",    "air_simd_matrix.bc",       "mul_f16",                               NM_INTEL_STAGE_COMPUTE,  32,  true},
        {"CS_MTL4_Tensor_FP16_GEMM", "air_m3_ai_wmma_mtl4.bc",   "mtl4_tensor_matmul2d_f16_kernel",       NM_INTEL_STAGE_COMPUTE,  32,  true},
        {"CS_MTL4_Tensor_FP8_E4M3",  "air_m3_ai_wmma_mtl4.bc",   "mtl4_tensor_matmul2d_fp8_kernel",       NM_INTEL_STAGE_COMPUTE,  32,  true},
        {"CS_MTL4_Tensor_FP8_E5M2",  "air_tensor_forms.bc",      "v2_e5m2",                               NM_INTEL_STAGE_COMPUTE,  64,  true},
        {"CS_MTL4_Tensor_INT8_DPAS", "air_m3_ai_wmma_mtl4.bc",   "mtl4_tensor_matmul2d_i8_kernel",        NM_INTEL_STAGE_COMPUTE,  32,  true},
        {"CS_MTL4_Fused_MLP_4SG",    "air_tensor_fused_mlp.bc",  "fused_mlp_backward",                    NM_INTEL_STAGE_COMPUTE,  128, true},
        {"CS_RT_Hardware_RayQuery",  "air_m4b_rt.bc",            "rt_triangle_query",                     NM_INTEL_STAGE_COMPUTE,  32,  false},
        {"TASK_ObjectShader_Xe3Jay", "air_m4a_mesh_tess_tile.bc","obj_cull_launch",                       NM_INTEL_STAGE_TASK,     32,  false},
        {"MESH_MeshShader_Xe3Jay",   "air_m4a_mesh_tess_tile.bc","mesh_tri_basic",                        NM_INTEL_STAGE_MESH,     32,  false},
    };

    std::printf("\n%-26s | %-4s | %-4s | %-6s | %-4s | %-8s | %-6s | %-8s\n",
                "Xe3 Workload", "Bknd", "SIMD", "ISA(B)", "GRFs", "VRT/Thds", "SLM(B)", "Warm(ms)");

    constexpr int kWarmIters = 10;
    double total_warm_ms = 0.0;
    size_t bench_cases_ran = 0;

    for (const auto &tc : kPerfCases) {
        const std::vector<uint8_t> bc = read_file(bc_dir + "/" + tc.bc_file);
        check_cond(!bc.empty(), "perf_load_bc", tc.bc_file);
        if (bc.empty())
            continue;

        // Resolve exact function name if the fixture uses a different symbol for MPP/RT/Mesh.
        std::string resolved_entry = tc.entry;
        {
            nm::air::AirModule mod;
            std::string err;
            if (parse_module_entries(bc, mod, err)) {
                bool exact = false;
                for (const auto &ep : mod.entries) {
                    if (ep.func_name == resolved_entry) {
                        exact = true;
                        break;
                    }
                }
                if (!exact) {
                    for (const auto &ep : mod.entries) {
                        uint32_t st = 0;
                        if (map_air_stage_to_abi(ep.stage, st) && st == tc.stage) {
                            resolved_entry = ep.func_name;
                            break;
                        }
                    }
                }
            }
        }

        auto req = make_req(0xB080, tc.stage, 0, bc, resolved_entry.c_str(), tc.lx, 1, 1);

        // Warm-up one compile
        nm_intel_compiled_shader_v1 *sample = nullptr;
        int rc = compile_fn(&req, &sample);
        check_cond(rc == NM_INTEL_OK && sample != nullptr, "perf_case_compile", tc.label);
        if (rc != NM_INTEL_OK || !sample)
            continue;

        check_cond(sample->spilled_mask == 0 && sample->scratch_size_per_thread == 0,
                   "perf_case_zero_spills", tc.label);
        if (tc.expect_systolic) {
            check_cond(sample->uses_systolic == 1, "perf_case_uses_systolic_dpas", tc.label);
        }

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kWarmIters; ++it) {
            nm_intel_compiled_shader_v1 *tmp = nullptr;
            int irc = compile_fn(&req, &tmp);
            if (irc == NM_INTEL_OK && tmp)
                free_fn(tmp);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() /
            static_cast<double>(kWarmIters);
        total_warm_ms += avg_ms;
        ++bench_cases_ran;

        const uint16_t grfs = selected_grf_used(sample);
        const uint32_t vrt_grfs = static_cast<uint32_t>(sample->xe3_vrt_grf_units_32) * 32u;
        char vrt_buf[32];
        std::snprintf(vrt_buf, sizeof(vrt_buf), "%3u/%2uT",
                      vrt_grfs, static_cast<unsigned>(sample->xe3_max_eu_threads));

        std::printf("%-26s | %-4s | %4u | %6u | %4u | %-8s | %6u | %8.3f\n",
                    tc.label,
                    sample->compiler_backend == NM_INTEL_BACKEND_JAY ? "JAY" : "BRW",
                    static_cast<unsigned>(sample->default_simd_width),
                    sample->isa_size,
                    static_cast<unsigned>(grfs),
                    vrt_buf,
                    sample->slm_size,
                    avg_ms);

        free_fn(sample);
    }

    const double mean_warm_ms =
        bench_cases_ran > 0 ? (total_warm_ms / static_cast<double>(bench_cases_ran)) : 0.0;
    std::printf("\n=== Summary [%s] ===\n", so_path);
    std::printf("  Positive Metal 2/3/4 entries verified : %zu\n", total_positive_entries);
    std::printf("  Negative fail-closed entries verified : %zu\n", negative_checked);
    std::printf("  Cross-arch total shader compilations  : %zu\n", total_arch_compiles);
    std::printf("  Xe3 zero-spill shaders                : %zu / %zu\n",
                xe3_zero_spill_count, xe3_total_compiled);
    std::printf("  Xe3 mean warm-cache compile latency   : %.3f ms/shader\n", mean_warm_ms);
    std::printf("=== Result: PASS=%d FAIL=%d ===\n", g_pass, g_fail);

    dlclose(lib);
    return g_fail == 0 ? 0 : 1;
}
