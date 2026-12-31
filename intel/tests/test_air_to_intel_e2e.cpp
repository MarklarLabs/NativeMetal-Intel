// SPDX-License-Identifier: BSD-2-Clause-Patent
// Dual-Mesa E2E verification harness for libnativemetal_intel.so across all
// 7 Mesa ANV hardware targets (GFX9..XE3P) via pure POD C ABI dlopen/dlsym,
// including Xe3-dedicated (verx10 == 300) VRT, 2048-bit XMX/FP8, RTU hardware
// ray queries, 256 KB L1/SLM LSC constant-cache promotion, Jay Task/Mesh URB
// offloads, and strict non-Xe3 isolation checks.

#include "nativemetal_intel_abi_v1.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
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

struct TargetSpec {
    const char *name;
    uint32_t pci_id;
    uint32_t expected_verx10;
    uint32_t expected_walker;
    uint32_t expected_backend;
    bool expect_astc_emu;
    bool expect_systolic_capable;
};

// Per Mesa 27 isl_format.c (BSpec HSD 1408144932), hardware ASTC LDR sampling
// exists on GFX9..GFX12 and was removed from silicon starting on GFX12.5.
// Nova Lake NVL-S (0xD740) is Xe3 (300); Nova Lake NVL-P (0xD750) is Xe3P (350).
const TargetSpec kTargets[] = {
    {"GFX9_SKL_GT2",  0x1912,  90, NM_INTEL_WALKER_GPGPU,     NM_INTEL_BACKEND_BRW, false, false},
    {"GFX11_ICL_GT2", 0x8A52, 110, NM_INTEL_WALKER_GPGPU,     NM_INTEL_BACKEND_BRW, false, false},
    {"GFX12_TGL_GT2", 0x9A49, 120, NM_INTEL_WALKER_GPGPU,     NM_INTEL_BACKEND_BRW, false, false},
    {"GFX125_MTL_H",  0x7D55, 125, NM_INTEL_WALKER_COMPUTE,   NM_INTEL_BACKEND_BRW, true,  false},
    {"GFX125_ARL_H",  0x7D51, 125, NM_INTEL_WALKER_COMPUTE,   NM_INTEL_BACKEND_BRW, true,  true},
    {"GFX125_DG2",    0x56A0, 125, NM_INTEL_WALKER_COMPUTE,   NM_INTEL_BACKEND_BRW, true,  true},
    {"XE2_LNL",       0x64A0, 200, NM_INTEL_WALKER_COMPUTE,   NM_INTEL_BACKEND_JAY, true,  true},
    {"XE3_PTL_B390",  0xB080, 300, NM_INTEL_WALKER_COMPUTE,   NM_INTEL_BACKEND_JAY, true,  true},
    {"XE3P_NVL_P",    0xD750, 350, NM_INTEL_WALKER_COMPUTE_2, NM_INTEL_BACKEND_BRW, true,  true},
};

nm_intel_compile_req_v1 make_req(uint32_t pci_id,
                                 uint32_t stage,
                                 uint32_t flags,
                                 const std::vector<uint8_t> *bc,
                                 const char *entry,
                                 uint32_t lx = 64) {
    nm_intel_compile_req_v1 req = {};
    req.abi_version = NM_INTEL_ABI_VERSION;
    req.struct_size = sizeof(req);
    req.pci_device_id = pci_id;
    req.stage = stage;
    req.flags = flags;
    req.air_data = bc ? bc->data() : nullptr;
    req.air_size = bc ? bc->size() : 0;
    req.entry_name = entry;
    req.override_local_size[0] = lx;
    req.override_local_size[1] = 1;
    req.override_local_size[2] = 1;
    return req;
}

bool is_valid_xe3_vrt_block(uint8_t blk) {
    // Xe3 VRT hardware supports {0..5, 7} -> {32, 64, 96, 128, 160, 192, 256} GRFs (block 6 / 224 GRFs invalid).
    return blk <= 7u && blk != 6u;
}

void verify_shader_basics(const nm_intel_compiled_shader_v1 *s,
                          const TargetSpec &t,
                          uint32_t expected_backend,
                          const char *ctx) {
    std::string label = std::string(t.name) + "/" + ctx;
    check_cond(s != nullptr, (label + ": non-null shader").c_str());
    if (!s) return;
    check_cond(s->abi_version == NM_INTEL_ABI_VERSION, (label + ": abi_version").c_str());
    check_cond(s->struct_size == sizeof(*s), (label + ": struct_size").c_str());
    check_cond(s->gfx_verx10 == t.expected_verx10,
               (label + ": gfx_verx10").c_str(),
               "got=" + std::to_string(s->gfx_verx10) + " exp=" + std::to_string(t.expected_verx10));
    if (s->stage == NM_INTEL_STAGE_COMPUTE) {
        check_cond(s->walker_kind == t.expected_walker,
                   (label + ": walker_kind").c_str(),
                   "got=" + std::to_string(s->walker_kind) + " exp=" + std::to_string(t.expected_walker));
    }
    check_cond(s->compiler_backend == expected_backend,
               (label + ": compiler_backend").c_str(),
               "got=" + std::to_string(s->compiler_backend) + " exp=" + std::to_string(expected_backend));
    check_cond(s->isa_ptr != nullptr && s->isa_size > 0, (label + ": non-empty ISA").c_str());
    check_cond(s->requires_astc_ldr_emu == (t.expect_astc_emu ? 1u : 0u),
               (label + ": requires_astc_ldr_emu").c_str(),
               "got=" + std::to_string(s->requires_astc_ldr_emu));
    if (t.expected_verx10 >= 350) {
        check_cond(s->uses_efficient_64bit == 1u, (label + ": xe3p uses_efficient_64bit").c_str());
    }

    // Enforce strict non-Xe3 isolation: every non-Xe3 target (verx10 != 300) MUST have zero Xe3 fields!
    if (t.expected_verx10 != 300) {
        check_cond(s->xe3_vrt_reg_blocks == 0u &&
                   s->xe3_vrt_grf_units_32 == 0u &&
                   s->xe3_max_eu_threads == 0u &&
                   s->xe3_offload_flags == 0u,
                   (label + ": strict non-Xe3 zero offload/VRT isolation").c_str());
    } else {
        check_cond(is_valid_xe3_vrt_block(s->xe3_vrt_reg_blocks) &&
                   s->xe3_vrt_grf_units_32 == static_cast<uint8_t>(s->xe3_vrt_reg_blocks + 1u) &&
                   static_cast<uint32_t>(s->xe3_vrt_grf_units_32) * 32u >= s->grf_used[0] &&
                   s->xe3_max_eu_threads >= 4u && s->xe3_max_eu_threads <= 10u,
                   (label + ": valid Xe3 VRT hardware block & EU occupancy").c_str(),
                   "blk=" + std::to_string(s->xe3_vrt_reg_blocks) +
                   " grf=" + std::to_string(s->grf_used[0]) +
                   " thr=" + std::to_string(s->xe3_max_eu_threads));
    }
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <libnativemetal_intel.so> <fixtures_bc_dir>\n", argv[0]);
        return 2;
    }

    const char *so_path = argv[1];
    std::string bc_dir = argv[2];

    void *dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", so_path, dlerror());
        return 1;
    }

    auto compile_fn = reinterpret_cast<nm_intel_compile_shader_v1_fn>(
        dlsym(dl, NM_INTEL_COMPILE_SYM_V1));
    auto free_fn = reinterpret_cast<nm_intel_free_shader_v1_fn>(
        dlsym(dl, NM_INTEL_FREE_SYM_V1));
    check_cond(compile_fn != nullptr, "dlsym nm_intel_compile_shader_v1");
    check_cond(free_fn != nullptr, "dlsym nm_intel_free_shader_v1");
    if (!compile_fn || !free_fn) {
        dlclose(dl);
        return 1;
    }

    auto e2e_bc = read_file(bc_dir + "/air_e2e_kernels.bc");
    auto simd_mat_bc = read_file(bc_dir + "/air_simd_matrix.bc");
    auto mtl4_bc = read_file(bc_dir + "/air_wmma_tensor_mtl4.bc");
    auto mesh_bc = read_file(bc_dir + "/air_mesh_tess_tile.bc");
    auto rt_bc = read_file(bc_dir + "/air_raytracing.bc");
    auto bind_bc = read_file(bc_dir + "/air_binding_regressions.bc");
    auto tbdr_bc = read_file(bc_dir + "/air_tbdr_emulation.bc");
    check_cond(!e2e_bc.empty() && !simd_mat_bc.empty() &&
               !mtl4_bc.empty() && !mesh_bc.empty() && !rt_bc.empty() && !tbdr_bc.empty(),
               "loaded all 6 AIR bitcode test fixtures");
    if (e2e_bc.empty() || simd_mat_bc.empty() || mtl4_bc.empty() ||
        mesh_bc.empty() || rt_bc.empty() || tbdr_bc.empty()) {
        dlclose(dl);
        return 1;
    }

    // 1. Fail-closed validation & Clean-Slate v1 ABI layout checks.
    {
        check_cond(sizeof(nm_intel_rt_blend_state_v1) == 8u && sizeof(nm_intel_pso_spec_v1) == 112u &&
                   sizeof(nm_intel_compile_req_v1) == 200u && sizeof(nm_intel_compiled_shader_v1) == 272u,
                   "Clean-Slate v1 ABI POD struct sizes (8/112/200/272B)");

        nm_intel_compiled_shader_v1 *s = nullptr;
        check_cond(compile_fn(nullptr, &s) == NM_INTEL_ERR_INVALID_ARG, "null req rejected");

        auto bad_ver = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        bad_ver.abi_version = 99;
        check_cond(compile_fn(&bad_ver, &s) == NM_INTEL_ERR_INVALID_ARG, "bad abi_version rejected");

        auto bad_sz_small = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        bad_sz_small.struct_size = 80u;
        check_cond(compile_fn(&bad_sz_small, &s) == NM_INTEL_ERR_INVALID_ARG,
                   "legacy/undersized struct_size rejected");

        auto bad_sz_large = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        bad_sz_large.struct_size = sizeof(bad_sz_large) + 8u;
        check_cond(compile_fn(&bad_sz_large, &s) == NM_INTEL_ERR_INVALID_ARG,
                   "oversized struct_size rejected");

        auto bad_fc = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        bad_fc.func_const_count = 1u;
        bad_fc.func_consts = nullptr;
        check_cond(compile_fn(&bad_fc, &s) == NM_INTEL_ERR_INVALID_ARG,
                   "non-zero func_const_count with null func_consts rejected");

        auto bad_pci = make_req(0xDEAD, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        check_cond(compile_fn(&bad_pci, &s) == NM_INTEL_ERR_UNSUPPORTED_DEV, "invalid PCI ID rejected");

        std::vector<uint8_t> junk = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04};
        auto bad_air = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &junk, "vec_add_kernel");
        check_cond(compile_fn(&bad_air, &s) == NM_INTEL_ERR_AIR_PARSE, "invalid AIR rejected");

        // Legacy <125 hardware honestly rejects Task/Mesh stages.
        auto skl_mesh = make_req(0x1912, NM_INTEL_STAGE_MESH, 0, &mesh_bc, "mesh_tri_basic");
        check_cond(compile_fn(&skl_mesh, &s) == NM_INTEL_ERR_UNSUPPORTED_DEV,
                   "GFX9 honestly rejects NM_INTEL_STAGE_MESH");
    }

    // 2. Internal Compute ASTC LDR 4x4 2D -> RGBA8 decode kernel across BRW (0x1912) and Jay (0xB080).
    for (int tidx : {0, 7}) {
        nm_intel_compile_req_v1 req = make_req(
            kTargets[tidx].pci_id, NM_INTEL_STAGE_COMPUTE,
            NM_INTEL_REQ_FLAG_INTERNAL_ASTC_DECODE | NM_INTEL_REQ_FLAG_CAPTURE_DISASM,
            nullptr, nullptr);
        nm_intel_compiled_shader_v1 *s = nullptr;
        int rc = compile_fn(&req, &s);
        check_cond(rc == NM_INTEL_OK, "ASTC decode CS rc==OK", "rc=" + std::to_string(rc));
        if (rc == NM_INTEL_OK && s) {
            verify_shader_basics(s, kTargets[tidx], kTargets[tidx].expected_backend, "astc_ldr_4x4");
            check_cond(s->local_size[0] == 8 && s->local_size[1] == 8 && s->local_size[2] == 1,
                       "ASTC decode local_size 8x8x1");
            check_cond(s->disasm_ptr != nullptr && s->disasm_ptr[0] != '\0',
                       "ASTC decode CAPTURE_DISASM populated");
            free_fn(s);
        }
    }

    // 3. Full matrix across all 9 PCI IDs covering all 7 ANV hardware generations.
    for (const auto &t : kTargets) {
        // 3a. vec_add_kernel (default backend).
        {
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/vec_add rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "vec_add");
                if (t.expected_verx10 == 300) {
                    check_cond((s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_VRT) != 0 &&
                               (s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C) != 0 &&
                               s->xe3_max_eu_threads == 10u,
                               "Xe3 vec_add activates VRT (10 EU threads/XVE) + 256 KB L1/L2 LSC constant load");
                }
                free_fn(s);
            }
        }

        // 3b. loop_accum_kernel (reducible loop).
        {
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "loop_accum_kernel");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/loop_accum rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "loop_accum");
                free_fn(s);
            }
        }

        // 3c. simd_ballot_kernel (mandatory Metal simdgroup=32).
        {
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE,
                                NM_INTEL_REQ_FLAG_FORCE_SIMD32, &e2e_bc, "simd_ballot_kernel");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/simd_ballot rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "simd_ballot");
                check_cond(s->force_simd32 == 1u,
                           (std::string(t.name) + "/simd_ballot force_simd32==1").c_str());
                check_cond(s->default_simd_width == 32u,
                           (std::string(t.name) + "/simd_ballot default_simd_width==32").c_str(),
                           "got=" + std::to_string(s->default_simd_width));
                free_fn(s);
            }
        }

        // 3d. Jay -> BRW fallback via NATIVEMETAL_INTEL_NO_JAY=1 on Xe2 (200) and Xe3 (300).
        if (t.expected_backend == NM_INTEL_BACKEND_JAY) {
            setenv("NATIVEMETAL_INTEL_NO_JAY", "1", 1);
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            unsetenv("NATIVEMETAL_INTEL_NO_JAY");
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/no_jay_brw rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, NM_INTEL_BACKEND_BRW, "no_jay_brw");
                free_fn(s);
            }
        }

        // 3e. simdgroup_matrix mul_f16 (FMA fallback when !has_systolic or forced).
        {
            uint32_t fma_flag = t.expect_systolic_capable ? NM_INTEL_REQ_FLAG_FORCE_FMA_MATRIX : 0u;
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE,
                                fma_flag, &simd_mat_bc, "mul_f16");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/mul_f16_fma rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "mul_f16_fma");
                check_cond(s->uses_systolic == 0u,
                           (std::string(t.name) + "/mul_f16_fma uses_systolic==0").c_str());
                free_fn(s);
            }
        }

        // 3f. Hardware DPAS systolic matrix path on mul_f16 (FP16 accumulator supported on SIMD16
        //     DPAS verx10 >= 200: Xe2, Xe3, Xe3P; GFX125 SIMD8 DPAS requires FP32 accum -> FMA).
        if (t.expect_systolic_capable) {
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &simd_mat_bc, "mul_f16");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/mul_f16_dpas rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "mul_f16_dpas");
                const uint32_t expected_sys = (t.expected_verx10 >= 200) ? 1u : 0u;
                check_cond(s->uses_systolic == expected_sys,
                           (std::string(t.name) + "/mul_f16_dpas uses_systolic").c_str(),
                           "got=" + std::to_string(s->uses_systolic));
                if (t.expected_verx10 == 300) {
                    check_cond((s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_XMX_DPAS) != 0,
                               "Xe3 mul_f16_dpas reports NM_INTEL_XE3_OFFLOAD_XMX_DPAS");
                }
                free_fn(s);
            }
        }
    }

    // 4. Xe3-only (0xB080, verx10 == 300) dedicated optimizations & hardware offloads,
    //    paired with non-Xe3 Xe2 (0x64A0, verx10 == 200) non-interference proofs.
    const TargetSpec &xe2_spec = kTargets[6];
    const TargetSpec &xe3_spec = kTargets[7];

    // 4a. Xe3 VRT dynamic offload + LSC UGM L1C constant-cache promotion vs NO_VRT flag/env pins.
    {
        auto dyn_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &e2e_bc, "vec_add_kernel");
        nm_intel_compiled_shader_v1 *dyn_s = nullptr;
        int dyn_rc = compile_fn(&dyn_req, &dyn_s);
        check_cond(dyn_rc == NM_INTEL_OK && dyn_s != nullptr, "Xe3 dynamic VRT + LSC compile rc==OK");
        if (dyn_rc == NM_INTEL_OK && dyn_s) {
            check_cond((dyn_s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_VRT) != 0 &&
                       (dyn_s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C) != 0 &&
                       dyn_s->xe3_max_eu_threads == 10u,
                       "Xe3 vec_add_kernel activates VRT (10 EU threads) and LSC UGM L1C constant cache");
            free_fn(dyn_s);
        }

        auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE,
                            NM_INTEL_REQ_FLAG_XE3_NO_VRT, &e2e_bc, "vec_add_kernel");
        nm_intel_compiled_shader_v1 *s = nullptr;
        int rc = compile_fn(&req, &s);
        check_cond(rc == NM_INTEL_OK && s != nullptr, "Xe3 NO_VRT flag compile rc==OK");
        if (rc == NM_INTEL_OK && s) {
            check_cond(s->xe3_vrt_reg_blocks == 3u &&
                       s->xe3_vrt_grf_units_32 == 4u &&
                       s->xe3_max_eu_threads == 8u &&
                       (s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_VRT) == 0,
                       "Xe3 NO_VRT pins fixed 128 GRFs (block=3, threads=8) and clears VRT offload bit");
            free_fn(s);
        }
    }

    // 4b. Xe3 Metal 4 16x16x16 Tensor Matmul -> 2048-bit XMX DPAS + XVE FP8 (E4M3FN & E5M2) offload.
    struct Xe3TensorCase {
        const char *entry;
        bool expect_fp8;
    };
    const Xe3TensorCase kXe3Tensors[] = {
        {"mtl4_tensor_matmul2d_f16_kernel",        false},
        {"mtl4_tensor_matmul2d_bf16_kernel",       false},
        {"mtl4_tensor_matmul2d_i8_kernel",         false},
        {"mtl4_tensor_matmul2d_u8_i8_i32_kernel",  false},
        {"mtl4_tensor_matmul2d_fp8_kernel",        true},
        {"mtl4_tensor_matmul2d_fp8_e5m2_kernel",   true},
    };
    for (const auto &tc : kXe3Tensors) {
        auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &mtl4_bc, tc.entry, 32u);
        nm_intel_compiled_shader_v1 *s = nullptr;
        int rc = compile_fn(&req, &s);
        check_cond(rc == NM_INTEL_OK && s != nullptr,
                   (std::string("Xe3/") + tc.entry + " rc==OK").c_str(),
                   "rc=" + std::to_string(rc));
        if (rc == NM_INTEL_OK && s) {
            verify_shader_basics(s, xe3_spec, NM_INTEL_BACKEND_JAY, tc.entry);
            check_cond(s->uses_systolic == 1u &&
                       (s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_XMX_DPAS) != 0,
                       (std::string("Xe3/") + tc.entry + " offloads to 2048-bit XMX DPAS").c_str());
            if (tc.expect_fp8) {
                check_cond((s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_XVE_FP8) != 0,
                           (std::string("Xe3/") + tc.entry + " activates XVE FP8 dequantization").c_str());
            }
            free_fn(s);
        }
    }

    // 4c. Xe3 Enhanced Ray Tracing Unit (RTU + hardware BVH trace_ray_intel) offload across CS and FS.
    {
        const char *kCsRt[] = {"rt_triangle_query", "rt_bbox_custom_query"};
        for (const char *entry : kCsRt) {
            auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &rt_bc, entry, 32u);
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       (std::string("Xe3/") + entry + " rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, xe3_spec, NM_INTEL_BACKEND_JAY, entry);
                check_cond(s->ray_query_count >= 1u &&
                           s->push_sizes[0] == 64u &&
                           (s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_HW_RAYQUERY) != 0,
                           (std::string("Xe3/") + entry + " offloads to hardware RTU trace_ray_intel").c_str());
                free_fn(s);
            }
        }

        auto fs_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT, 0u, &rt_bc, "shadow_fs", 32u);
        nm_intel_compiled_shader_v1 *fs_s = nullptr;
        int fs_rc = compile_fn(&fs_req, &fs_s);
        check_cond(fs_rc == NM_INTEL_OK && fs_s != nullptr,
                   "Xe3/shadow_fs fragment ray query rc==OK", "rc=" + std::to_string(fs_rc));
        if (fs_rc == NM_INTEL_OK && fs_s) {
            verify_shader_basics(fs_s, xe3_spec, NM_INTEL_BACKEND_JAY, "shadow_fs");
            check_cond(fs_s->ray_query_count >= 1u &&
                       (fs_s->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_HW_RAYQUERY) != 0,
                       "Xe3/shadow_fs fragment shader offloads ray query to hardware RTU");
            free_fn(fs_s);
        }
    }

    // 4d. Xe3 Jay LSC URB Task/Mesh offload vs non-Xe3 Xe2 BRW Task/Mesh non-interference proof.
    {
        auto xe3_task_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_TASK, 0u, &mesh_bc, "obj_cull_launch", 32u);
        nm_intel_compiled_shader_v1 *xe3_task = nullptr;
        int rc_t3 = compile_fn(&xe3_task_req, &xe3_task);
        check_cond(rc_t3 == NM_INTEL_OK && xe3_task != nullptr,
                   "Xe3/obj_cull_launch Task rc==OK", "rc=" + std::to_string(rc_t3));
        if (rc_t3 == NM_INTEL_OK && xe3_task) {
            verify_shader_basics(xe3_task, xe3_spec, NM_INTEL_BACKEND_JAY, "obj_cull_launch");
            check_cond(xe3_task->tue_size_dw > 0u &&
                       (xe3_task->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_TASK_MESH_URB) != 0,
                       "Xe3 Task shader compiles via Jay with TUE URB offload");
            free_fn(xe3_task);
        }

        auto xe3_mesh_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_MESH, 0u, &mesh_bc, "mesh_tri_basic", 32u);
        nm_intel_compiled_shader_v1 *xe3_mesh = nullptr;
        int rc_m3 = compile_fn(&xe3_mesh_req, &xe3_mesh);
        check_cond(rc_m3 == NM_INTEL_OK && xe3_mesh != nullptr,
                   "Xe3/mesh_tri_basic Mesh rc==OK", "rc=" + std::to_string(rc_m3));
        if (rc_m3 == NM_INTEL_OK && xe3_mesh) {
            verify_shader_basics(xe3_mesh, xe3_spec, NM_INTEL_BACKEND_JAY, "mesh_tri_basic");
            check_cond(xe3_mesh->mue_size_bytes > 0u &&
                       xe3_mesh->mue_max_vertices > 0u &&
                       xe3_mesh->mue_max_primitives > 0u &&
                       (xe3_mesh->xe3_offload_flags & NM_INTEL_XE3_OFFLOAD_TASK_MESH_URB) != 0,
                       "Xe3 Mesh shader compiles via Jay with MUE URB offload");
            free_fn(xe3_mesh);
        }

        // Verify Xe2 (verx10 == 200) Task/Mesh remains on BRW with 0 Xe3 flags (strictly unaffected!).
        auto xe2_mesh_req = make_req(xe2_spec.pci_id, NM_INTEL_STAGE_MESH, 0u, &mesh_bc, "mesh_tri_basic", 32u);
        nm_intel_compiled_shader_v1 *xe2_mesh = nullptr;
        int rc_m2 = compile_fn(&xe2_mesh_req, &xe2_mesh);
        check_cond(rc_m2 == NM_INTEL_OK && xe2_mesh != nullptr,
                   "Xe2/mesh_tri_basic Mesh rc==OK (BRW baseline preserved)", "rc=" + std::to_string(rc_m2));
        if (rc_m2 == NM_INTEL_OK && xe2_mesh) {
            verify_shader_basics(xe2_mesh, xe2_spec, NM_INTEL_BACKEND_BRW, "xe2_mesh_brw_unchanged");
            free_fn(xe2_mesh);
        }
    }

    // 4e. Atomic RMW / cmpxchg write-access reflection promotion on read-only AIR metadata.
    {
        auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &bind_bc,
                            "atomic_ro_meta_write_promote_kernel", 32u);
        nm_intel_compiled_shader_v1 *s = nullptr;
        int rc = compile_fn(&req, &s);
        check_cond(rc == NM_INTEL_OK && s != nullptr,
                   "Xe3/atomic_ro_meta_write_promote_kernel rc==OK", "rc=" + std::to_string(rc));
        if (rc == NM_INTEL_OK && s) {
            verify_shader_basics(s, xe3_spec, NM_INTEL_BACKEND_JAY, "atomic_ro_meta_write_promote_kernel");
            check_cond((s->written_buffer_mask & 0x3u) == 0x3u,
                       "Xe3/atomic_ro_meta_write_promote_kernel marks RMW+CAS slots writable",
                       "written_buffer_mask=" + std::to_string(s->written_buffer_mask));
            free_fn(s);
        }
    }

    // 4f. Clean-Slate v1 ABI TBDR / Tile stage / Non-Uniform TG / Shader-Side Blend metadata checks.
    {
        auto tile_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_TILE, 0u, &mesh_bc,
                                 "tile_imageblock_rw", 32u);
        nm_intel_compiled_shader_v1 *tile_s = nullptr;
        int tile_rc = compile_fn(&tile_req, &tile_s);
        check_cond(tile_rc == NM_INTEL_OK && tile_s != nullptr,
                   "Xe3/tile_imageblock_rw NM_INTEL_STAGE_TILE rc==OK",
                   "rc=" + std::to_string(tile_rc));
        if (tile_rc == NM_INTEL_OK && tile_s) {
            verify_shader_basics(tile_s, xe3_spec, NM_INTEL_BACKEND_JAY, "tile_imageblock_rw");
            check_cond(tile_s->stage == NM_INTEL_STAGE_TILE,
                       "tile shader preserves NM_INTEL_STAGE_TILE");
            check_cond(tile_s->imageblock_stride > 0u,
                       "tile shader populates imageblock_stride",
                       "stride=" + std::to_string(tile_s->imageblock_stride));
            check_cond(tile_s->tile_exec_mode == NM_INTEL_TILE_EXEC_GPGPU_SLM,
                       "tile shader defaults tile_exec_mode to GPGPU_SLM",
                       "mode=" + std::to_string(tile_s->tile_exec_mode));
            free_fn(tile_s);
        }

        tile_req.pso.tile_exec_mode_hint = NM_INTEL_TILE_EXEC_3D_FAST;
        nm_intel_compiled_shader_v1 *tile_fast_s = nullptr;
        int tile_fast_rc = compile_fn(&tile_req, &tile_fast_s);
        check_cond(tile_fast_rc == NM_INTEL_OK && tile_fast_s != nullptr,
                   "Xe3/tile_imageblock_rw 3D_FAST hint rc==OK");
        if (tile_fast_rc == NM_INTEL_OK && tile_fast_s) {
            check_cond(tile_fast_s->tile_exec_mode == NM_INTEL_TILE_EXEC_3D_FAST,
                       "tile shader honors NM_INTEL_TILE_EXEC_3D_FAST hint");
            free_fn(tile_fast_s);
        }

        auto nutg_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_COMPUTE,
                                 NM_INTEL_REQ_FLAG_NON_UNIFORM_TG, &e2e_bc, "vec_add_kernel", 64u);
        nm_intel_compiled_shader_v1 *nutg_s = nullptr;
        int nutg_rc = compile_fn(&nutg_req, &nutg_s);
        check_cond(nutg_rc == NM_INTEL_OK && nutg_s != nullptr,
                   "Xe3/vec_add NON_UNIFORM_TG rc==OK");
        if (nutg_rc == NM_INTEL_OK && nutg_s) {
            check_cond(nutg_s->uses_non_uniform_tg_guard == 1u,
                       "NON_UNIFORM_TG sets uses_non_uniform_tg_guard==1");
            check_cond(nutg_s->tile_exec_mode == NM_INTEL_TILE_EXEC_NONE,
                       "compute shader reports tile_exec_mode==NONE");
            free_fn(nutg_s);
        }

        auto ssb_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT,
                                NM_INTEL_REQ_FLAG_SHADER_SIDE_BLEND, &mesh_bc, "mesh_frag_color", 0u);
        ssb_req.num_color_attachments = 1u;
        ssb_req.pso.sample_count = 1u;
        nm_intel_compiled_shader_v1 *ssb_s = nullptr;
        int ssb_rc = compile_fn(&ssb_req, &ssb_s);
        check_cond(ssb_rc == NM_INTEL_OK && ssb_s != nullptr,
                   "Xe3/mesh_frag_color SHADER_SIDE_BLEND rc==OK");
        if (ssb_rc == NM_INTEL_OK && ssb_s) {
            check_cond(ssb_s->uses_shader_side_blend == 1u,
                       "SHADER_SIDE_BLEND sets uses_shader_side_blend==1");
            check_cond(ssb_s->fb_fetch_mask == 0u && ssb_s->fb_fetch_slot_base == 0u &&
                       ssb_s->uses_pixel_interlock == 0u && ssb_s->tile_exec_mode == NM_INTEL_TILE_EXEC_NONE,
                       "standard FS reports zero fb_fetch/interlock/tile metadata");
            free_fn(ssb_s);
        }
    }

    // 4f-2. Xe3 TBDR emulation: Cross-draw FB fetch, Same-draw FB fetch + ROG interlock,
    //       NIR FS Shader-Side Blend / Dual-Source Blend / sRGB / WriteMask / format packing,
    //       Fragment-stage Imageblock, and two-tier Tile Shader (3D fast path + GPGPU SLM).
    {
        const TargetSpec &dg2_spec = kTargets[5];

        // (a) Cross-draw Framebuffer Fetch metadata ([[color(0)]] + [[color(2)]]).
        for (const auto &cfg : std::vector<std::pair<const TargetSpec *, uint32_t>>{
                 {&xe3_spec, 0u},
                 {&xe3_spec, NM_INTEL_REQ_FLAG_FORCE_BRW},
                 {&xe2_spec, 0u},
                 {&dg2_spec, 0u}}) {
            auto req = make_req(cfg.first->pci_id, NM_INTEL_STAGE_FRAGMENT, cfg.second,
                                &tbdr_bc, "fs_cross_draw_fb_fetch", 0u);
            req.num_color_attachments = 3u;
            req.pso.fb_fetch_mode = NM_INTEL_FB_FETCH_CROSS_DRAW;
            req.pso.sample_count = 1u;
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            const uint32_t exp_be = (cfg.second & NM_INTEL_REQ_FLAG_FORCE_BRW)
                                        ? NM_INTEL_BACKEND_BRW
                                        : cfg.first->expected_backend;
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       (std::string(cfg.first->name) + "/fs_cross_draw_fb_fetch rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, *cfg.first, exp_be, "fs_cross_draw_fb_fetch");
                check_cond(s->fb_fetch_mask == 0x5u,
                           "cross-draw FB fetch reports fb_fetch_mask==0x5 (RT0+RT2)",
                           "mask=" + std::to_string(s->fb_fetch_mask));
                check_cond(s->fb_fetch_slot_base == 192u,
                           "cross-draw FB fetch reports fb_fetch_slot_base==192",
                           "base=" + std::to_string(s->fb_fetch_slot_base));
                check_cond(s->uses_pixel_interlock == 0u && s->uses_shader_side_blend == 0u,
                           "cross-draw FB fetch keeps interlock==0 and shader_side_blend==0");
                check_cond((s->color_outputs_written & 0x1u) != 0u,
                           "cross-draw FB fetch writes color attachment 0");
                free_fn(s);
            }
        }

        // (b) Same-draw FB fetch with Shader-Side Blend + sRGB + WriteMask -> interlock + LSC UAV.
        for (uint32_t flag_extra : {0u, NM_INTEL_REQ_FLAG_FORCE_BRW}) {
            auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT, flag_extra,
                                &tbdr_bc, "fs_cross_draw_fb_fetch", 0u);
            req.num_color_attachments = 3u;
            req.pso.fb_fetch_mode = NM_INTEL_FB_FETCH_SAME_DRAW_PSO;
            req.pso.sample_count = 1u;
            req.pso.rt_pixel_format[0] = 81u; // MTLPixelFormatBGRA8Unorm_sRGB
            req.pso.rt_srgb_mask = 0x1u;
            req.pso.rt_blend[0].blend_enabled = 1u;
            req.pso.rt_blend[0].color_write_mask = 0xEu; // RGB only (R=8,G=4,B=2)
            req.pso.rt_blend[0].src_rgb_blend = 4u;      // SourceAlpha
            req.pso.rt_blend[0].dst_rgb_blend = 5u;      // OneMinusSourceAlpha
            req.pso.rt_blend[0].rgb_blend_op = 0u;       // Add
            req.pso.rt_blend[0].src_alpha_blend = 1u;    // One
            req.pso.rt_blend[0].dst_alpha_blend = 5u;    // OneMinusSourceAlpha
            req.pso.rt_blend[0].alpha_blend_op = 0u;     // Add
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            const uint32_t exp_be = flag_extra ? NM_INTEL_BACKEND_BRW : NM_INTEL_BACKEND_JAY;
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       flag_extra ? "Xe3-BRW/same_draw_fb_fetch rc==OK"
                                  : "Xe3-Jay/same_draw_fb_fetch rc==OK",
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, xe3_spec, exp_be, "fs_same_draw_fb_fetch");
                check_cond(s->uses_pixel_interlock == 1u,
                           "same-draw FB fetch sets uses_pixel_interlock==1");
                check_cond(s->uses_shader_side_blend == 1u,
                           "same-draw FB fetch sets uses_shader_side_blend==1");
                check_cond(s->fb_fetch_mask == 0x5u && s->fb_fetch_slot_base == 192u,
                           "same-draw FB fetch preserves fb_fetch_mask==0x5 and slot_base==192");
                check_cond(s->has_side_effects == 1u,
                           "same-draw FB fetch UAV write marks has_side_effects==1");
                check_cond((s->color_outputs_written & 0x1u) != 0u,
                           "same-draw FB fetch preserves color_outputs_written bit 0");
                free_fn(s);
            }
        }

        // (c) Raster Order Group ([[raster_order_group(0)]]) interlock + ordered buffer RMW.
        for (uint32_t flag_extra : {0u, NM_INTEL_REQ_FLAG_FORCE_BRW}) {
            auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT, flag_extra,
                                &tbdr_bc, "fs_rog_interlock", 0u);
            req.num_color_attachments = 1u;
            req.pso.sample_count = 1u;
            req.pso.rt_pixel_format[0] = 70u; // MTLPixelFormatRGBA8Unorm
            req.pso.rt_blend[0].color_write_mask = 0xFu;
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            const uint32_t exp_be = flag_extra ? NM_INTEL_BACKEND_BRW : NM_INTEL_BACKEND_JAY;
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       flag_extra ? "Xe3-BRW/fs_rog_interlock rc==OK"
                                  : "Xe3-Jay/fs_rog_interlock rc==OK",
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, xe3_spec, exp_be, "fs_rog_interlock");
                check_cond(s->uses_pixel_interlock == 1u,
                           "ROG fragment shader sets uses_pixel_interlock==1");
                check_cond(s->fb_fetch_mask == 0x1u && s->fb_fetch_slot_base == 192u,
                           "ROG fragment shader reports fb_fetch_mask==0x1 and slot_base==192");
                check_cond(s->has_side_effects == 1u,
                           "ROG fragment shader marks has_side_effects==1");
                free_fn(s);
            }
        }

        // (d) NIR FS Shader-Side Blend epilogue: Dual-Source Blend, BlendColor, sRGB, RGB10A2, WriteMask=0.
        {
            auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT,
                                NM_INTEL_REQ_FLAG_SHADER_SIDE_BLEND,
                                &tbdr_bc, "fs_dual_src_blend", 0u);
            req.num_color_attachments = 1u;
            req.pso.sample_count = 1u;
            req.pso.rt_pixel_format[0] = 90u; // MTLPixelFormatRGB10A2Unorm
            req.pso.rt_blend[0].blend_enabled = 1u;
            req.pso.rt_blend[0].color_write_mask = 0xFu;
            req.pso.rt_blend[0].src_rgb_blend = 15u;   // Source1Color
            req.pso.rt_blend[0].dst_rgb_blend = 16u;   // OneMinusSource1Color
            req.pso.rt_blend[0].rgb_blend_op = 0u;     // Add
            req.pso.rt_blend[0].src_alpha_blend = 17u; // Source1Alpha
            req.pso.rt_blend[0].dst_alpha_blend = 18u; // OneMinusSource1Alpha
            req.pso.rt_blend[0].alpha_blend_op = 1u;   // Subtract
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       "Xe3/fs_dual_src_blend shader-side blend rc==OK",
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, xe3_spec, NM_INTEL_BACKEND_JAY, "fs_dual_src_blend");
                check_cond(s->uses_shader_side_blend == 1u,
                           "dual-source shader-side blend sets uses_shader_side_blend==1");
                check_cond(s->has_side_effects == 1u,
                           "dual-source shader-side blend writes via LSC UAV");
                free_fn(s);
            }

            // BlendColor factors + ReverseSubtract/Min/Max + BGRA8Unorm + WriteMask=0 (no-op).
            req.pso.rt_pixel_format[0] = 80u; // MTLPixelFormatBGRA8Unorm
            req.pso.rt_blend[0].src_rgb_blend = 11u;   // BlendColor
            req.pso.rt_blend[0].dst_rgb_blend = 12u;   // OneMinusBlendColor
            req.pso.rt_blend[0].rgb_blend_op = 2u;     // ReverseSubtract
            req.pso.rt_blend[0].src_alpha_blend = 13u; // BlendAlpha
            req.pso.rt_blend[0].dst_alpha_blend = 14u; // OneMinusBlendAlpha
            req.pso.rt_blend[0].alpha_blend_op = 4u;   // Max
            nm_intel_compiled_shader_v1 *s_bc = nullptr;
            int rc_bc = compile_fn(&req, &s_bc);
            check_cond(rc_bc == NM_INTEL_OK && s_bc != nullptr,
                       "Xe3/fs_dual_src_blend BlendColor+BGRA8 rc==OK");
            if (rc_bc == NM_INTEL_OK && s_bc) {
                verify_shader_basics(s_bc, xe3_spec, NM_INTEL_BACKEND_JAY, "fs_blend_color");
                free_fn(s_bc);
            }

            req.pso.rt_blend[0].color_write_mask = 0x0u; // WriteMaskNone
            nm_intel_compiled_shader_v1 *s_wm0 = nullptr;
            int rc_wm0 = compile_fn(&req, &s_wm0);
            check_cond(rc_wm0 == NM_INTEL_OK && s_wm0 != nullptr,
                       "Xe3/fs_dual_src_blend WriteMaskNone rc==OK");
            if (rc_wm0 == NM_INTEL_OK && s_wm0) {
                verify_shader_basics(s_wm0, xe3_spec, NM_INTEL_BACKEND_JAY, "fs_wm_none");
                free_fn(s_wm0);
            }
        }

        // (e) Fragment-stage Imageblock (by-value [[imageblock_data]] and pointer imageblock<T>).
        for (const char *ib_entry : {"fs_imageblock_byval", "fs_imageblock_ptr"}) {
            for (uint32_t flag_extra : {0u, NM_INTEL_REQ_FLAG_FORCE_BRW}) {
                auto req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_FRAGMENT, flag_extra,
                                    &tbdr_bc, ib_entry, 0u);
                req.num_color_attachments = 1u;
                req.pso.sample_count = 1u;
                req.pso.imageblock_size_bytes = 16u;
                nm_intel_compiled_shader_v1 *s = nullptr;
                int rc = compile_fn(&req, &s);
                const uint32_t exp_be = flag_extra ? NM_INTEL_BACKEND_BRW : NM_INTEL_BACKEND_JAY;
                check_cond(rc == NM_INTEL_OK && s != nullptr,
                           (std::string(flag_extra ? "Xe3-BRW/" : "Xe3-Jay/") + ib_entry + " rc==OK").c_str(),
                           "rc=" + std::to_string(rc));
                if (rc == NM_INTEL_OK && s) {
                    verify_shader_basics(s, xe3_spec, exp_be, ib_entry);
                    check_cond(s->imageblock_stride == 16u,
                               "fragment imageblock reports imageblock_stride==16",
                               "stride=" + std::to_string(s->imageblock_stride));
                    check_cond(s->slm_size == 0u,
                               "fragment imageblock lowers shared to L3 backing (slm_size==0)",
                               "slm=" + std::to_string(s->slm_size));
                    free_fn(s);
                }
            }
        }

        // (f) Two-tier Tile Shader compilation: auto 3D fast path vs GPGPU SLM path.
        {
            auto fast_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_TILE, 0u,
                                     &tbdr_bc, "tile_pure_per_pixel", 0u);
            nm_intel_compiled_shader_v1 *fast_s = nullptr;
            int fast_rc = compile_fn(&fast_req, &fast_s);
            check_cond(fast_rc == NM_INTEL_OK && fast_s != nullptr,
                       "Xe3/tile_pure_per_pixel auto 3D_FAST rc==OK",
                       "rc=" + std::to_string(fast_rc));
            if (fast_rc == NM_INTEL_OK && fast_s) {
                verify_shader_basics(fast_s, xe3_spec, NM_INTEL_BACKEND_JAY, "tile_pure_per_pixel");
                check_cond(fast_s->tile_exec_mode == NM_INTEL_TILE_EXEC_3D_FAST,
                           "pure per-pixel tile shader selects tile_exec_mode==3D_FAST",
                           "mode=" + std::to_string(fast_s->tile_exec_mode));
                check_cond(fast_s->walker_kind == NM_INTEL_WALKER_NONE,
                           "3D_FAST tile shader compiles as Fragment (walker_kind==NONE)",
                           "walker=" + std::to_string(fast_s->walker_kind));
                free_fn(fast_s);
            }

            auto slm_req = make_req(xe3_spec.pci_id, NM_INTEL_STAGE_TILE, 0u,
                                    &tbdr_bc, "tile_slm_imageblock_barrier", 0u);
            nm_intel_compiled_shader_v1 *slm_s = nullptr;
            int slm_rc = compile_fn(&slm_req, &slm_s);
            check_cond(slm_rc == NM_INTEL_OK && slm_s != nullptr,
                       "Xe3/tile_slm_imageblock_barrier auto GPGPU_SLM rc==OK",
                       "rc=" + std::to_string(slm_rc));
            if (slm_rc == NM_INTEL_OK && slm_s) {
                verify_shader_basics(slm_s, xe3_spec, NM_INTEL_BACKEND_JAY, "tile_slm_imageblock_barrier");
                check_cond(slm_s->tile_exec_mode == NM_INTEL_TILE_EXEC_GPGPU_SLM,
                           "barrier+imageblock tile shader selects tile_exec_mode==GPGPU_SLM",
                           "mode=" + std::to_string(slm_s->tile_exec_mode));
                check_cond(slm_s->imageblock_stride == 16u,
                           "SLM tile shader reports imageblock_stride==16",
                           "stride=" + std::to_string(slm_s->imageblock_stride));
                check_cond(slm_s->has_barrier == 1u,
                           "SLM tile shader reports has_barrier==1");
                check_cond(slm_s->walker_kind == NM_INTEL_WALKER_COMPUTE,
                           "GPGPU_SLM tile shader compiles as Compute (walker_kind==COMPUTE)");
                free_fn(slm_s);
            }

            // Even if caller hints 3D_FAST, a workgroup barrier must safely stay on GPGPU_SLM.
            slm_req.pso.tile_exec_mode_hint = NM_INTEL_TILE_EXEC_3D_FAST;
            nm_intel_compiled_shader_v1 *guard_s = nullptr;
            int guard_rc = compile_fn(&slm_req, &guard_s);
            check_cond(guard_rc == NM_INTEL_OK && guard_s != nullptr,
                       "Xe3/tile_slm_imageblock_barrier 3D_FAST hint fallback rc==OK");
            if (guard_rc == NM_INTEL_OK && guard_s) {
                check_cond(guard_s->tile_exec_mode == NM_INTEL_TILE_EXEC_GPGPU_SLM,
                           "tile shader with barrier safely falls back to GPGPU_SLM");
                free_fn(guard_s);
            }
        }
    }

    // 4g. Internal RCS compute shaders: ASTC 14-size, ETC2/EAC, and RCS clear/blit/resolve/copy kernels.
    {
        auto compile_internal = [&](const TargetSpec &spec, uint32_t req_flag, const char *entry,
                                    uint32_t expected_backend, const char *label) {
            auto req = make_req(spec.pci_id, NM_INTEL_STAGE_COMPUTE, req_flag, nullptr, entry, 0u);
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK && s != nullptr,
                       (std::string(label) + " rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, spec, expected_backend, entry);
                free_fn(s);
            }
        };

        compile_internal(xe3_spec, NM_INTEL_REQ_FLAG_INTERNAL_ASTC_DECODE,
                         "astc_ldr_2d_decode", NM_INTEL_BACKEND_JAY, "Xe3/internal_astc_2d_decode");
        compile_internal(xe2_spec, NM_INTEL_REQ_FLAG_INTERNAL_ASTC_DECODE,
                         "astc_ldr_2d_decode", NM_INTEL_BACKEND_JAY, "Xe2/internal_astc_2d_decode");
        compile_internal(xe3_spec, NM_INTEL_REQ_FLAG_INTERNAL_ETC2_DECODE,
                         "etc2_eac_decode", NM_INTEL_BACKEND_JAY, "Xe3/internal_etc2_eac_decode");
        compile_internal(xe2_spec, NM_INTEL_REQ_FLAG_INTERNAL_ETC2_DECODE,
                         "etc2_eac_decode", NM_INTEL_BACKEND_JAY, "Xe2/internal_etc2_eac_decode");

        const char *kRcsBlitEntries[] = {
            "gx_rcs_clear_2d",
            "gx_rcs_blit_2d",
            "gx_rcs_resolve_msaa",
            "gx_rcs_copy_buf_to_tex",
            "gx_rcs_copy_tex_to_buf",
            "gx_rcs_fill_buf",
        };
        for (const char *entry : kRcsBlitEntries) {
            compile_internal(xe3_spec, NM_INTEL_REQ_FLAG_INTERNAL_RCS_BLIT,
                             entry, NM_INTEL_BACKEND_JAY, (std::string("Xe3/") + entry).c_str());
            compile_internal(xe2_spec, NM_INTEL_REQ_FLAG_INTERNAL_RCS_BLIT,
                             entry, NM_INTEL_BACKEND_JAY, (std::string("Xe2/") + entry).c_str());
        }
    }

    dlclose(dl);
    std::printf("=== NativeMetal-Intel E2E [%s]: PASS=%d FAIL=%d ===\n", so_path, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
