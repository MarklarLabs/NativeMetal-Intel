// SPDX-License-Identifier: BSD-2-Clause-Patent
// Dual-Mesa E2E verification harness for libnativemetal_intel.so across all
// 7 Mesa ANV hardware targets (GFX9..XE3P) via pure POD C ABI dlopen/dlsym.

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
                                 const char *entry) {
    nm_intel_compile_req_v1 req = {};
    req.abi_version = NM_INTEL_ABI_VERSION;
    req.struct_size = sizeof(req);
    req.pci_device_id = pci_id;
    req.stage = stage;
    req.flags = flags;
    req.air_data = bc ? bc->data() : nullptr;
    req.air_size = bc ? bc->size() : 0;
    req.entry_name = entry;
    req.override_local_size[0] = 64;
    req.override_local_size[1] = 1;
    req.override_local_size[2] = 1;
    return req;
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
    check_cond(s->walker_kind == t.expected_walker,
               (label + ": walker_kind").c_str(),
               "got=" + std::to_string(s->walker_kind) + " exp=" + std::to_string(t.expected_walker));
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
    check_cond(!e2e_bc.empty(), "loaded air_e2e_kernels.bc");
    check_cond(!simd_mat_bc.empty(), "loaded air_simd_matrix.bc");
    if (e2e_bc.empty() || simd_mat_bc.empty()) {
        dlclose(dl);
        return 1;
    }

    // 1. Fail-closed validation checks.
    {
        nm_intel_compiled_shader_v1 *s = nullptr;
        check_cond(compile_fn(nullptr, &s) == NM_INTEL_ERR_INVALID_ARG, "null req rejected");

        auto bad_ver = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        bad_ver.abi_version = 99;
        check_cond(compile_fn(&bad_ver, &s) == NM_INTEL_ERR_INVALID_ARG, "bad abi_version rejected");

        auto bad_pci = make_req(0xDEAD, NM_INTEL_STAGE_COMPUTE, 0, &e2e_bc, "vec_add_kernel");
        check_cond(compile_fn(&bad_pci, &s) == NM_INTEL_ERR_UNSUPPORTED_DEV, "invalid PCI ID rejected");

        std::vector<uint8_t> junk = {0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03, 0x04};
        auto bad_air = make_req(0xB080, NM_INTEL_STAGE_COMPUTE, 0, &junk, "vec_add_kernel");
        check_cond(compile_fn(&bad_air, &s) == NM_INTEL_ERR_AIR_PARSE, "invalid AIR rejected");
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
                if (!t.expect_systolic_capable) {
                    check_cond(s->uses_systolic == 0u,
                               (std::string(t.name) + "/mul_f16_fma uses_systolic==0").c_str());
                }
                free_fn(s);
            }
        }

        // 3f. Hardware DPAS systolic matrix path on systolic-capable SKUs (ARL-H, DG2, Xe2, Xe3, Xe3P).
        if (t.expect_systolic_capable) {
            auto req = make_req(t.pci_id, NM_INTEL_STAGE_COMPUTE, 0u, &simd_mat_bc, "mul_f16");
            nm_intel_compiled_shader_v1 *s = nullptr;
            int rc = compile_fn(&req, &s);
            check_cond(rc == NM_INTEL_OK,
                       (std::string(t.name) + "/mul_f16_dpas rc==OK").c_str(),
                       "rc=" + std::to_string(rc));
            if (rc == NM_INTEL_OK && s) {
                verify_shader_basics(s, t, t.expected_backend, "mul_f16_dpas");
                free_fn(s);
            }
        }
    }

    dlclose(dl);
    std::printf("=== NativeMetal-Intel E2E [%s]: PASS=%d FAIL=%d ===\n", so_path, g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
