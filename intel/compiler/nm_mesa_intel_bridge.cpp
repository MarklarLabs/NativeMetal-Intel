// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "nm_mesa_intel_bridge.h"

#include "nm_air_metadata.h"
#include "nm_air_to_nir.h"
#include "nm_bitcode_reader.h"
#include "nm_mtlb_parser.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

struct CachedCompiler {
    struct intel_device_info devinfo = {};
    struct brw_compiler *compiler = nullptr;
    ~CachedCompiler() {
        if (compiler != nullptr) {
            ralloc_free(compiler);
            compiler = nullptr;
        }
    }
};

struct CompilerCacheTable {
    std::mutex mu;
    std::unordered_map<uint32_t, CachedCompiler *> entries;
    bool glsl_types_active = false;
    ~CompilerCacheTable() {
        for (auto &kv : entries) {
            delete kv.second;
        }
        entries.clear();
        if (glsl_types_active) {
            glsl_type_singleton_decref();
            glsl_types_active = false;
        }
    }
};

CompilerCacheTable g_compiler_cache;

void noop_compiler_log(void *, unsigned *, const char *, ...) {}

CachedCompiler *get_or_create_compiler(uint32_t pci_device_id) {
    std::lock_guard<std::mutex> lock(g_compiler_cache.mu);
    if (!g_compiler_cache.glsl_types_active) {
        glsl_type_singleton_init_or_ref();
        process_intel_debug_variable();
        g_compiler_cache.glsl_types_active = true;
    }
    auto it = g_compiler_cache.entries.find(pci_device_id);
    if (it != g_compiler_cache.entries.end())
        return it->second;

    auto *entry = new CachedCompiler();
    if (!intel_get_device_info_for_build(static_cast<int>(pci_device_id), &entry->devinfo) ||
        entry->devinfo.ver < 9) {
        delete entry;
        return nullptr;
    }
    if (entry->devinfo.mem_alignment == 0)
        entry->devinfo.mem_alignment = 4096;
    if (entry->devinfo.verx10 >= 350 && entry->devinfo.slm_size_per_ss_in_kb == 0)
        entry->devinfo.slm_size_per_ss_in_kb = 128;

    entry->compiler = brw_compiler_create(nullptr, &entry->devinfo);
    if (!entry->compiler) {
        delete entry;
        return nullptr;
    }
    entry->compiler->shader_debug_log = noop_compiler_log;
    entry->compiler->shader_perf_log = noop_compiler_log;

    g_compiler_cache.entries.emplace(pci_device_id, entry);
    return entry;
}

mesa_shader_stage abi_stage_to_mesa(uint32_t stage, bool &ok) {
    ok = true;
    switch (stage) {
    case NM_INTEL_STAGE_COMPUTE:  return MESA_SHADER_COMPUTE;
    case NM_INTEL_STAGE_VERTEX:   return MESA_SHADER_VERTEX;
    case NM_INTEL_STAGE_FRAGMENT: return MESA_SHADER_FRAGMENT;
    case NM_INTEL_STAGE_TASK:     return MESA_SHADER_TASK;
    case NM_INTEL_STAGE_MESH:     return MESA_SHADER_MESH;
    case NM_INTEL_STAGE_TILE:     return MESA_SHADER_COMPUTE;
    default:
        ok = false;
        return MESA_SHADER_NONE;
    }
}

uint32_t select_walker_kind(const struct intel_device_info &devinfo, mesa_shader_stage stage) {
    if (stage != MESA_SHADER_COMPUTE)
        return NM_INTEL_WALKER_NONE;
    if (devinfo.verx10 >= 350)
        return NM_INTEL_WALKER_COMPUTE_2;
    if (devinfo.verx10 >= 125)
        return NM_INTEL_WALKER_COMPUTE;
    return NM_INTEL_WALKER_GPGPU;
}

struct OwnedCompiledShader {
    struct nm_intel_compiled_shader_v1 pub = {};
    void *ralloc_ctx = nullptr;
    std::vector<uint8_t> isa_copy;
    std::vector<uint8_t> const_data_copy;
    std::vector<struct nm_intel_shader_reloc_v1> relocs_copy;
    std::string disasm_copy;
};

bool env_flag_no_jay() {
    const char *v = std::getenv("NATIVEMETAL_INTEL_NO_JAY");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

bool should_use_jay(const struct intel_device_info &devinfo,
                    const struct nm_intel_compile_req_v1 *req,
                    mesa_shader_stage stage) {
    if (devinfo.ver != 20 && devinfo.ver != 30)
        return false;
    if (stage == MESA_SHADER_TESS_EVAL || stage == MESA_SHADER_TESS_CTRL ||
        stage == MESA_SHADER_GEOMETRY) {
        return false;
    }
    if (req->flags & NM_INTEL_REQ_FLAG_FORCE_BRW)
        return false;
    if (env_flag_no_jay())
        return false;
    if (devinfo.no_jay)
        return false;
    // Unlock Jay LSC URB Task/Mesh offload strictly on Xe3 (verx10 == 300);
    // keep non-Xe3 (e.g. Xe2 200) Task/Mesh routing completely unchanged.
    if ((stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) &&
        !nm::intel::is_xe3_only(&devinfo)) {
        return false;
    }
    return true;
}

bool entry_matches_req_stage(nm::air::AirStage astage, uint32_t req_stage) {
    switch (req_stage) {
    case NM_INTEL_STAGE_COMPUTE:
        return astage == nm::air::AirStage::Compute || astage == nm::air::AirStage::Tile;
    case NM_INTEL_STAGE_TILE:
        return astage == nm::air::AirStage::Tile;
    case NM_INTEL_STAGE_VERTEX:
        return astage == nm::air::AirStage::Vertex;
    case NM_INTEL_STAGE_FRAGMENT:
        return astage == nm::air::AirStage::Fragment;
    case NM_INTEL_STAGE_TASK:
        return astage == nm::air::AirStage::Object;
    case NM_INTEL_STAGE_MESH:
        return astage == nm::air::AirStage::Mesh;
    default:
        return false;
    }
}

const nm::air::AirEntryPointMeta *select_entry_point(const nm::air::AirModule &mod,
                                                     const char *entry_name,
                                                     uint32_t req_stage) {
    if (entry_name != nullptr && entry_name[0] != '\0') {
        std::string target(entry_name);
        for (const auto &ep : mod.entries) {
            if ((ep.func_name == target || nm::air::extract_itanium_base_name(ep.func_name) == target) &&
                entry_matches_req_stage(ep.stage, req_stage))
                return &ep;
        }
        for (const auto &ep : mod.entries) {
            if (ep.func_name == target || nm::air::extract_itanium_base_name(ep.func_name) == target)
                return &ep;
        }
        return nullptr;
    }
    for (const auto &ep : mod.entries) {
        if (entry_matches_req_stage(ep.stage, req_stage))
            return &ep;
    }
    if (!mod.entries.empty())
        return &mod.entries[0];
    return nullptr;
}

// Spill-aware and workgroup-size-aware SIMD dispatch selector matching Mesa 27
// brw_simd_select_for_workgroup_size: prefers non-spilling variants and avoids
// wasting lanes on small workgroups unless Metal simdgroup=32 is required.
uint8_t select_optimal_wg_simd_width(uint8_t simd_mask,
                                     uint8_t spilled_mask,
                                     bool force_simd32,
                                     const uint32_t local_size[3]) {
    if (force_simd32 && (simd_mask & NM_INTEL_SIMD_32))
        return 32;
    const uint8_t non_spilled = static_cast<uint8_t>(simd_mask & ~spilled_mask);
    const uint8_t pool = non_spilled != 0 ? non_spilled : simd_mask;
    const uint32_t wg = local_size[0] * local_size[1] * local_size[2];
    if (wg > 0 && wg <= 8u && (pool & NM_INTEL_SIMD_8))
        return 8;
    if (wg > 0 && wg <= 16u && (pool & NM_INTEL_SIMD_16))
        return 16;
    if (pool & NM_INTEL_SIMD_32)
        return 32;
    if (pool & NM_INTEL_SIMD_16)
        return 16;
    if (pool & NM_INTEL_SIMD_8)
        return 8;
    return 8;
}

uint32_t compute_right_exec_mask(uint32_t simd_width, const uint32_t local_size[3]) {
    uint32_t total = local_size[0] * local_size[1] * local_size[2];
    if (total == 0 || simd_width == 0)
        return 0xffffffffu;
    uint32_t rem = total % simd_width;
    if (rem == 0)
        return (simd_width >= 32) ? 0xffffffffu : ((1u << simd_width) - 1u);
    return (rem >= 32) ? 0xffffffffu : ((1u << rem) - 1u);
}

static bool debug_enabled() {
    static const bool on = []() {
        const char *v = std::getenv("NATIVEMETAL_INTEL_DEBUG");
        return v && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

static uint32_t mtl_data_type_to_nm_fc(uint32_t dt) {
    switch (dt) {
    case 3:  return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_FLOAT, 1u);
    case 4:  return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_FLOAT, 2u);
    case 5:  return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_FLOAT, 3u);
    case 6:  return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_FLOAT, 4u);
    case 16: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_HALF, 1u);
    case 17: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_HALF, 2u);
    case 18: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_HALF, 3u);
    case 19: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_HALF, 4u);
    case 29: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT32, 1u);
    case 30: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT32, 2u);
    case 31: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT32, 3u);
    case 32: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT32, 4u);
    case 33: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT32, 1u);
    case 34: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT32, 2u);
    case 35: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT32, 3u);
    case 36: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT32, 4u);
    case 37: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT16, 1u);
    case 38: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT16, 2u);
    case 39: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT16, 3u);
    case 40: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT16, 4u);
    case 41: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT16, 1u);
    case 42: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT16, 2u);
    case 43: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT16, 3u);
    case 44: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT16, 4u);
    case 45: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT8, 1u);
    case 46: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT8, 2u);
    case 47: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT8, 3u);
    case 48: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT8, 4u);
    case 49: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT8, 1u);
    case 50: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT8, 2u);
    case 51: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT8, 3u);
    case 52: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT8, 4u);
    case 53: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_BOOL, 1u);
    case 54: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_BOOL, 2u);
    case 55: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_BOOL, 3u);
    case 56: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_BOOL, 4u);
    case 103: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_INT64, 1u);
    case 104: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_UINT64, 1u);
    case 121: return nm::air::nm_air_fc_make_type(nm::air::NM_AIR_FC_BFLOAT, 1u);
    default: return 0u;
    }
}

} // namespace

extern "C" __attribute__((visibility("default"))) int nm_intel_compile_shader_v1(
    const struct nm_intel_compile_req_v1 *req,
    struct nm_intel_compiled_shader_v1 **out_shader) {
    if (!req || !out_shader)
        return NM_INTEL_ERR_INVALID_ARG;
    *out_shader = nullptr;

    if (req->abi_version != NM_INTEL_ABI_VERSION ||
        req->struct_size != sizeof(struct nm_intel_compile_req_v1)) {
        return NM_INTEL_ERR_INVALID_ARG;
    }
    if (req->func_const_count > 0 && !req->func_consts) {
        return NM_INTEL_ERR_INVALID_ARG;
    }

    bool stage_ok = false;
    mesa_shader_stage stage = abi_stage_to_mesa(req->stage, stage_ok);
    if (!stage_ok)
        return NM_INTEL_ERR_INVALID_ARG;

    const bool is_internal_astc = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_ASTC_DECODE) != 0;
    const bool is_internal_astc_hdr = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_ASTC_HDR_DECODE) != 0;
    const bool is_internal_etc2 = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_ETC2_DECODE) != 0;
    const bool is_internal_rcs_blit = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_RCS_BLIT) != 0;
    const bool is_internal_bvh_build = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_BVH_BUILD) != 0;
    const bool is_internal_ml_gemm = (req->flags & NM_INTEL_REQ_FLAG_INTERNAL_ML_GEMM) != 0;
    const bool is_internal_cs = is_internal_astc || is_internal_astc_hdr || is_internal_etc2 || is_internal_rcs_blit || is_internal_bvh_build || is_internal_ml_gemm;
    if (!is_internal_cs && (!req->air_data || req->air_size == 0))
        return NM_INTEL_ERR_INVALID_ARG;

    CachedCompiler *cached = get_or_create_compiler(req->pci_device_id);
    if (!cached)
        return NM_INTEL_ERR_UNSUPPORTED_DEV;

    const struct intel_device_info &devinfo = cached->devinfo;
    struct brw_compiler *compiler = cached->compiler;
    const bool is_xe3 = nm::intel::is_xe3_only(&devinfo);

    // Fail closed on Task/Mesh stages for legacy <GFX12.5 hardware lacking mesh geometry pipes.
    if ((stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) && devinfo.verx10 < 125)
        return NM_INTEL_ERR_UNSUPPORTED_DEV;

    void *mem_ctx = ralloc_context(nullptr);
    if (!mem_ctx)
        return NM_INTEL_ERR_OUT_OF_MEMORY;

    nir_shader *nir = nullptr;
    nm::air::NmAirReflectionMeta air_meta = {};
    bool force_simd32 = (req->flags & NM_INTEL_REQ_FLAG_FORCE_SIMD32) != 0;
    const bool allow_systolic_dpas =
        ((req->flags & NM_INTEL_REQ_FLAG_FORCE_FMA_MATRIX) == 0) && devinfo.has_systolic;

    if (is_internal_cs) {
        if (stage != MESA_SHADER_COMPUTE) {
            ralloc_free(mem_ctx);
            return NM_INTEL_ERR_INVALID_ARG;
        }
        if (is_internal_astc) {
            nir = nm::intel::build_astc_ldr_4x4_decode_cs(mem_ctx, &compiler->nir_options[stage], &devinfo);
        } else if (is_internal_astc_hdr) {
            nir = nm::intel::build_astc_hdr_decode_cs(mem_ctx, &compiler->nir_options[stage], &devinfo);
        } else if (is_internal_etc2) {
            nir = nm::intel::build_etc2_eac_decode_cs(mem_ctx, &compiler->nir_options[stage], &devinfo);
        } else if (is_internal_bvh_build) {
            nir = nm::intel::build_xe3_bvh_build_cs(mem_ctx, &compiler->nir_options[stage], &devinfo);
        } else if (is_internal_ml_gemm) {
            nir = nm::intel::build_xe3_ml_gemm_cs(mem_ctx, &compiler->nir_options[stage], &devinfo);
        } else {
            nir = nm::intel::build_rcs_blit_cs(mem_ctx, &compiler->nir_options[stage], &devinfo,
                                               req->entry_name);
        }
        if (!nir) {
            ralloc_free(mem_ctx);
            return NM_INTEL_ERR_NIR_LOWER;
        }
    } else {
        const uint8_t *bc_ptr = nullptr;
        size_t bc_size = 0;
        std::string err;

        nm::air::MtlbArchive archive;
        if (req->air_size >= 4 &&
            std::memcmp(req->air_data, "MTLB", 4) == 0) {
            if (!nm::air::parse_mtlb(req->air_data, static_cast<size_t>(req->air_size),
                                     false, archive, err)) {
                ralloc_free(mem_ctx);
                return NM_INTEL_ERR_AIR_PARSE;
            }
            const nm::air::MtlbFunctionEntry *fn = nullptr;
            if (req->entry_name && req->entry_name[0] != '\0')
                fn = archive.find_function(req->entry_name);
            else if (!archive.functions.empty())
                fn = &archive.functions[0];
            if (!fn || !fn->has_bitcode || !fn->bitcode_ptr || fn->bitcode_size == 0) {
                ralloc_free(mem_ctx);
                return NM_INTEL_ERR_AIR_PARSE;
            }
            bc_ptr = fn->bitcode_ptr;
            bc_size = fn->bitcode_size;
        } else {
            if (!nm::air::unwrap_bitcode(req->air_data, static_cast<size_t>(req->air_size),
                                         bc_ptr, bc_size, err)) {
                ralloc_free(mem_ctx);
                return NM_INTEL_ERR_AIR_PARSE;
            }
        }

        auto mod_ptr = std::make_shared<nm::air::AirModule>();
        nm::air::AirModule &mod = *mod_ptr;
        if (!nm::air::parse_air_bitcode(bc_ptr, bc_size, mod, err) ||
            !nm::air::parse_air_metadata(mod, err)) {
            ralloc_free(mem_ctx);
            return NM_INTEL_ERR_AIR_PARSE;
        }

        const nm::air::AirEntryPointMeta *ep = select_entry_point(mod, req->entry_name, req->stage);
        if (!ep) {
            ralloc_free(mem_ctx);
            return NM_INTEL_ERR_AIR_PARSE;
        }

        const mesa_shader_stage nir_opt_stage =
            (stage == MESA_SHADER_VERTEX && ep->patch_type != nm::air::AirPatchType::None)
                ? MESA_SHADER_TESS_EVAL
                : stage;

        nm::air::NmAirCompilerOptions copts = {};
        copts.nir_options = &compiler->nir_options[nir_opt_stage];
        // Xe3 expands shared L1/SLM to 256 KB per Xe3 core (128 KB max workgroup SLM);
        // keep 64 KB cap unchanged on all non-Xe3 targets.
        copts.max_shared_memory_bytes = is_xe3 ? 131072u : 65536u;
        copts.default_wave_size = (devinfo.ver >= 30) ? 32u : 16u;
        copts.simdgroup_wave_size = 32u;
        copts.matrix_policy = allow_systolic_dpas
                                  ? nm::air::NM_MATRIX_INTEL_DPAS_SX8
                                  : nm::air::NM_MATRIX_FMA_SCALAR;
        copts.intel_dpas_exec_size = (devinfo.ver >= 20) ? 16u : 8u;
        copts.intel_dpas_has_bf16 = devinfo.has_bfloat16;
        copts.use_amd_rt_intrinsics = false;

        nm::air::NmAirLoweringOptions lopts = {};
        lopts.allow_fp16 = true;
        lopts.bindless = true;
        lopts.tier2_argbuf = true;
        lopts.partial_threadgroups = (req->flags & NM_INTEL_REQ_FLAG_NON_UNIFORM_TG) != 0;
        lopts.allow_mesh_prim_split = true;
        lopts.mesh_prim_pass_index = (req->flags & NM_INTEL_REQ_FLAG_MESH_PRIM_SPLIT_PASS1) ? 1u : 0u;
        lopts.raster_sample_count = req->pso.sample_count ? req->pso.sample_count : 1u;
        lopts.local_size_override[0] = req->override_local_size[0];
        lopts.local_size_override[1] = req->override_local_size[1];
        lopts.local_size_override[2] = req->override_local_size[2];

        // Auto-link same-module Visible & Intersection Functions for inline VFT/IFT lowering.
        std::vector<nm::air::NmAirLinkedFunctionTarget> mod_ifts;
        std::vector<nm::air::NmAirLinkedFunctionTarget> mod_vfts;
        for (const auto &cand : mod.entries) {
            if (cand.stage == nm::air::AirStage::Intersection ||
                cand.stage == nm::air::AirStage::Visible) {
                if (cand.func_name.find("_bad") != std::string::npos)
                    continue;
                nm::air::NmAirLinkedFunctionTarget tgt = {};
                tgt.module = mod_ptr;
                tgt.entry_name = cand.func_name;
                lopts.linked_functions[cand.func_name] = tgt;
                if (cand.stage == nm::air::AirStage::Intersection)
                    mod_ifts.push_back(tgt);
                else
                    mod_vfts.push_back(tgt);
            }
        }
        for (const auto &inp : ep->inputs) {
            if (inp.kind == nm::air::AirArgKind::IntersectionFunctionTable && !mod_ifts.empty())
                lopts.intersection_function_tables[inp.location_index] = mod_ifts;
            else if (inp.kind == nm::air::AirArgKind::VisibleFunctionTable && !mod_vfts.empty())
                lopts.visible_function_tables[inp.location_index] = mod_vfts;
        }
        lopts.rt_ift_inline_max = std::max<uint32_t>(
            nm::air::kNmNativeRtIftMaxInlineThreshold,
            static_cast<uint32_t>(std::max(mod_ifts.size(), mod_vfts.size())));
        lopts.rt_ift_use_remap_table = !mod_ifts.empty();
        lopts.rt_vft_use_remap_table = !mod_vfts.empty();

        for (uint32_t i = 0; i < req->func_const_count; ++i) {
            const struct nm_intel_func_const_v1 &in_fc = req->func_consts[i];
            if (!in_fc.data || in_fc.data_size == 0 || in_fc.data_size > sizeof(nm::air::NmAirFuncConstBinding::data))
                continue;
            uint32_t resolved_idx = in_fc.index;
            const nm::air::AirFuncConstMeta *meta_match = nullptr;
            if (in_fc.name && in_fc.name[0] != '\0') {
                for (const auto &mfc : mod.func_constants) {
                    if (mfc.user_name == in_fc.name) {
                        resolved_idx = mfc.index;
                        meta_match = &mfc;
                        break;
                    }
                }
                if (!meta_match)
                    continue;
            } else {
                for (const auto &mfc : mod.func_constants) {
                    if (mfc.index == resolved_idx) {
                        meta_match = &mfc;
                        break;
                    }
                }
            }
            nm::air::NmAirFuncConstBinding bind = {};
            bind.index = resolved_idx;
            bind.type = meta_match ? nm::air::encode_air_fc_type_str(meta_match->type_name)
                                   : mtl_data_type_to_nm_fc(in_fc.data_type);
            if (bind.type == 0u)
                bind.type = mtl_data_type_to_nm_fc(in_fc.data_type);
            bind.size = in_fc.data_size;
            std::memcpy(bind.data, in_fc.data, in_fc.data_size);
            lopts.func_constants[resolved_idx] = bind;
        }

        nm::air::NmAirNirOutput air_out = nm::air::lower_air_to_nir(copts, mod, *ep, lopts);
        if (air_out.status != nm::air::NM_AIR_OK || !air_out.nir ||
            air_out.meta.rt_uses_indirect_ift || air_out.meta.rt_uses_indirect_vft) {
            if (debug_enabled()) {
                std::fprintf(stderr, "[nm_intel] air_to_nir failed (%s): status=%d err=%s\n",
                             req->entry_name ? req->entry_name : "<first>",
                             static_cast<int>(air_out.status), air_out.error_detail.c_str());
            }
            ralloc_free(mem_ctx);
            return NM_INTEL_ERR_NIR_LOWER;
        }

        nir = air_out.nir;
        stage = nir->info.stage;
        ralloc_steal(mem_ctx, nir);
        air_meta = std::move(air_out.meta);
        if (air_meta.requires_simdgroup_32 || air_meta.uses_subgroups)
            force_simd32 = true;
    }

    uint8_t tile_exec_mode = NM_INTEL_TILE_EXEC_NONE;
    if (req->stage == NM_INTEL_STAGE_TILE || air_meta.is_tile_shader) {
        if (nm::intel::intel_analyze_and_promote_tile_shader(
                nir, air_meta.imageblock_stride, req->pso.tile_exec_mode_hint, tile_exec_mode)) {
            stage = MESA_SHADER_FRAGMENT;
            nir->options = &compiler->nir_options[MESA_SHADER_FRAGMENT];
        }
    }

    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
        const uint32_t def_x = (tile_exec_mode == NM_INTEL_TILE_EXEC_GPGPU_SLM) ? 16u : 32u;
        const uint32_t def_y = (tile_exec_mode == NM_INTEL_TILE_EXEC_GPGPU_SLM) ? 16u : 1u;
        if (nir->info.workgroup_size[0] == 0)
            nir->info.workgroup_size[0] = req->override_local_size[0] ? req->override_local_size[0] : def_x;
        if (nir->info.workgroup_size[1] == 0)
            nir->info.workgroup_size[1] = req->override_local_size[1] ? req->override_local_size[1] : def_y;
        if (nir->info.workgroup_size[2] == 0)
            nir->info.workgroup_size[2] = req->override_local_size[2] ? req->override_local_size[2] : 1u;
    }

    if (force_simd32) {
        nir->info.api_subgroup_size = 32;
        nir->info.min_subgroup_size = 32;
        nir->info.max_subgroup_size = 32;
    } else if (nir->info.api_subgroup_size != 0) {
        nir->info.min_subgroup_size = nir->info.api_subgroup_size;
        nir->info.max_subgroup_size = nir->info.api_subgroup_size;
    } else {
        nir->info.min_subgroup_size = (devinfo.ver >= 20) ? 16 : 8;
        nir->info.max_subgroup_size = 32;
    }

    const bool use_jay = should_use_jay(devinfo, req, stage);
    const bool robust = (req->flags & NM_INTEL_REQ_FLAG_ROBUST_BUFFER_ACCESS) != 0;

    struct intel_cs_dispatch_params cs_dispatch = {};
    nm::intel::LoweredStageInfo lowered = {};
    std::string lower_err;
    if (!nm::intel::lower_air_nir_for_intel(nir, &devinfo, compiler, req, air_meta.fb_fetch_mask,
                                            robust, allow_systolic_dpas, use_jay,
                                            stage == MESA_SHADER_COMPUTE ? &cs_dispatch : nullptr,
                                            lowered, lower_err)) {
        if (debug_enabled()) {
            std::fprintf(stderr, "[nm_intel] lower_air_nir_for_intel failed (%s): %s\n",
                         req->entry_name ? req->entry_name : "<first>", lower_err.c_str());
        }
        ralloc_free(mem_ctx);
        return NM_INTEL_ERR_NIR_LOWER;
    }

    // Build push layout: 32B cross-thread range 0 holding Stage Table VA at offset 0
    // (+ 32B for pre-XeHP per-thread subgroup_id OR Xe3 RT dispatch globals VA at offset +8B).
    struct intel_push_layout push_layout = {};
    const bool need_pre125_per_thread_sg = (stage == MESA_SHADER_COMPUTE && devinfo.verx10 < 125);
    /* Xe2/Xe3 (GFX_VER >= 20) has 512-bit (64B) GRFs and aligns graphics SBE attributes
     * after push constants to a 64B GRF boundary; 32B push_sizes[0] misaligns
     * Jay's fs->deltas UGPR offset by 8 dwords relative to hardware SBE layout. */
    const bool need_64b_push =
        (devinfo.ver >= 20 && stage != MESA_SHADER_COMPUTE) || need_pre125_per_thread_sg ||
        (is_xe3 && lowered.uses_ray_query_globals);
    push_layout.push_sizes[0] = need_64b_push ? 64 : 32;

    union brw_any_prog_key key = {};
    if (devinfo.verx10 >= 350)
        key.base.use_efficient_64bit = true;
    if (stage == MESA_SHADER_FRAGMENT) {
        const bool has_hw_color_out =
            ((nir->info.outputs_written >> FRAG_RESULT_DATA0) & 0xffu) != 0u ||
            (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR)) != 0u;
        if (!has_hw_color_out && (lowered.uav_color_outputs_written != 0u || tile_exec_mode == NM_INTEL_TILE_EXEC_3D_FAST)) {
            key.fs.nr_color_regions = 0u;
        } else {
            key.fs.nr_color_regions = req->num_color_attachments ? req->num_color_attachments : 1u;
        }
        key.fs.multisample_fbo = (req->pso.sample_count > 1u) ? INTEL_ALWAYS : INTEL_NEVER;
        key.fs.mesh_input = INTEL_NEVER;
        key.fs.provoking_vertex_last = INTEL_NEVER;
        key.fs.alpha_to_coverage = INTEL_NEVER;
        key.fs.conservative_raster = INTEL_NEVER;
    } else if (stage == MESA_SHADER_TESS_EVAL) {
        key.tes.inputs_read = nir->info.inputs_read;
        key.tes.patch_inputs_read = nir->info.patch_inputs_read;
    }

    struct brw_cs_push_const_info cs_push = {};
    if (stage == MESA_SHADER_COMPUTE) {
        brw_cs_fill_push_const_info(&devinfo, &push_layout,
                                    need_pre125_per_thread_sg ? 8 : -1, &cs_push);
    }

    struct intel_vue_map vs_vue_map = {};
    struct intel_vue_map tes_vue_map = {};
    if (stage == MESA_SHADER_FRAGMENT) {
        brw_compute_vue_map(&devinfo, &vs_vue_map,
                            nir->info.inputs_read | VARYING_BIT_POS,
                            INTEL_VUE_LAYOUT_FIXED, 1);
    } else if (stage == MESA_SHADER_TESS_EVAL) {
        brw_compute_tess_vue_map(&tes_vue_map,
                                 nir->info.inputs_read,
                                 nir->info.patch_inputs_read,
                                 false);
    }

    const intel_shader_bin *bin = nullptr;
    uint32_t backend_used = NM_INTEL_BACKEND_BRW;

    bool nir_has_wg_barrier = false;
    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
        if (nir_function_impl *wg_impl = nir_shader_get_entrypoint(nir)) {
            nir_foreach_block(block, wg_impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type == nir_instr_type_intrinsic) {
                        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                        if (intr->intrinsic == nir_intrinsic_barrier &&
                            nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP) {
                            nir_has_wg_barrier = true;
                            break;
                        }
                    }
                }
                if (nir_has_wg_barrier)
                    break;
            }
        }
    }

    bool use_jay_final = use_jay;
    const uint8_t xe3_jay_required =
        NM_INTEL_XE3_OFFLOAD_XMX_DPAS | NM_INTEL_XE3_OFFLOAD_XVE_FP8 |
        NM_INTEL_XE3_OFFLOAD_HW_RAYQUERY;
    if (use_jay_final && stage == MESA_SHADER_COMPUTE &&
        (lowered.xe3_offload_flags & xe3_jay_required) == 0 &&
        !lowered.uses_ray_query_globals && !nir->info.ray_queries) {
        nir_function_impl *ep_impl = nir_shader_get_entrypoint(nir);
        if (ep_impl) {
            nir_foreach_block(block, ep_impl) {
                nir_foreach_phi(phi, block) {
                    if (phi->def.bit_size == 16 &&
                        (phi->def.num_components > 1 || nir->info.workgroup_size_variable)) {
                        use_jay_final = false;
                        break;
                    }
                }
                if (!use_jay_final)
                    break;
            }
        }
    }

    char *compile_err_str = nullptr;
    if (use_jay_final) {
        struct jay_compile_params jparams = {};
        jparams.mem_ctx = mem_ctx;
        jparams.nir = nir;
        jparams.key = &key;
        jparams.push_layout = push_layout;
        if (is_xe3 && force_simd32 && stage == MESA_SHADER_COMPUTE && !nir->info.ray_queries) {
            jparams.simd_override = 32;
        }
        if (stage == MESA_SHADER_COMPUTE) {
            jparams.cs.dispatch = cs_dispatch;
            jparams.cs.push = cs_push;
            jparams.cs.force_simd32 = force_simd32;
        }
        jparams.error_str = &compile_err_str;
        bin = jay_compile(&devinfo, &jparams);
        if (bin && bin->code && bin->code_size > 0)
            backend_used = NM_INTEL_BACKEND_JAY;
    } else {
        struct brw_compile_params bparams = {};
        bparams.mem_ctx = mem_ctx;
        bparams.nir = nir;
        bparams.key = &key.base;
        bparams.push_layout = push_layout;
        if (stage == MESA_SHADER_COMPUTE) {
            bparams.cs.dispatch = cs_dispatch;
            bparams.cs.push = cs_push;
            bparams.cs.force_simd32 = force_simd32;
        } else if (stage == MESA_SHADER_FRAGMENT) {
            bparams.fs.vue_map = &vs_vue_map;
        } else if (stage == MESA_SHADER_TESS_EVAL) {
            bparams.tes.input_vue_map = &tes_vue_map;
        } else if (stage == MESA_SHADER_MESH) {
            // Metal provoking vertex is always vertex 0; provide non-null callback for
            // GFX12.5 (DG2) Wa_18019110168 per-primitive -> per-vertex remapping.
            bparams.mesh.wa_18019110168_load_provoking_vertex =
                [](nir_builder *b, void *) -> nir_def * {
                    return nir_imm_int(b, 0);
                };
        }
        bin = brw_compile(compiler, &bparams);
        compile_err_str = bparams.error_str;
    }

    if (!bin || !bin->code || bin->code_size == 0) {
        if (compile_err_str && compile_err_str[0] != '\0')
            std::fprintf(stderr, "nm_intel_compile_shader_v1 (%s, verx10=%u, stage=%u): %s\n",
                         use_jay ? "jay" : "brw", static_cast<unsigned>(devinfo.verx10),
                         static_cast<unsigned>(req->stage), compile_err_str);
        ralloc_free(mem_ctx);
        return NM_INTEL_ERR_BACKEND_COMPILE;
    }

    auto *owned = new (std::nothrow) OwnedCompiledShader();
    if (!owned) {
        ralloc_free(mem_ctx);
        return NM_INTEL_ERR_OUT_OF_MEMORY;
    }
    owned->ralloc_ctx = mem_ctx;

    const auto &info = bin->info;
    auto &out = owned->pub;
    out.abi_version = NM_INTEL_ABI_VERSION;
    out.struct_size = sizeof(struct nm_intel_compiled_shader_v1);
    out.gfx_verx10 = static_cast<uint32_t>(devinfo.verx10);
    out.stage = req->stage;
    out.compiler_backend = backend_used;
    out.walker_kind = select_walker_kind(devinfo, stage);

    const uint8_t *code_bytes = static_cast<const uint8_t *>(bin->code);
    owned->isa_copy.assign(code_bytes, code_bytes + bin->code_size);
    out.isa_ptr = owned->isa_copy.data();
    out.isa_size = static_cast<uint32_t>(owned->isa_copy.size());

    out.const_data_offset = info.const_data_offset;
    if (info.const_data_size > 0 &&
        info.const_data_offset + info.const_data_size <= bin->code_size) {
        owned->const_data_copy.assign(
            code_bytes + info.const_data_offset,
            code_bytes + info.const_data_offset + info.const_data_size);
        out.const_data_ptr = owned->const_data_copy.data();
        out.const_data_size = static_cast<uint32_t>(owned->const_data_copy.size());
    }

    if (bin->num_relocs > 0 && bin->relocs != nullptr) {
        owned->relocs_copy.resize(bin->num_relocs);
        for (unsigned i = 0; i < bin->num_relocs; ++i) {
            owned->relocs_copy[i].id = bin->relocs[i].id;
            owned->relocs_copy[i].type = static_cast<uint16_t>(bin->relocs[i].type);
            owned->relocs_copy[i].reserved = 0;
            owned->relocs_copy[i].offset = bin->relocs[i].offset;
            owned->relocs_copy[i].delta = bin->relocs[i].delta;
        }
        out.relocs = owned->relocs_copy.data();
        out.num_relocs = static_cast<uint32_t>(owned->relocs_copy.size());
    }

    for (int i = 0; i < 4; ++i)
        out.push_sizes[i] = info.push_layout.push_sizes[i];

    out.slm_size = info.total_shared;
    out.scratch_size_per_thread = info.total_scratch;
    out.ray_query_count = static_cast<uint16_t>(std::max<unsigned>(info.ray_queries, nir->info.ray_queries));
    out.live_buffer_mask = lowered.live_buffer_mask;
    out.written_buffer_mask = lowered.written_buffer_mask;
    out.live_tex_count = lowered.live_tex_count;
    out.live_sampler_count = lowered.live_sampler_count;
    out.uses_efficient_64bit = key.base.use_efficient_64bit ? 1u : 0u;
    out.requires_astc_ldr_emu =
        isl_format_supports_sampling(&devinfo, ISL_FORMAT_ASTC_LDR_2D_4X4_FLT16) ? 0u : 1u;

    if (stage == MESA_SHADER_COMPUTE || stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) {
        out.simd_mask = info.wg.prog_mask;
        out.spilled_mask = info.wg.prog_spilled;
        out.prog_offset_16 = info.wg.prog_offset[1];
        out.prog_offset_32 = info.wg.prog_offset[2];
        out.has_barrier = (info.wg.uses_barrier || nir_has_wg_barrier) ? 1u : 0u;
        out.uses_systolic = info.wg.uses_systolic ? 1u : 0u;
        for (int i = 0; i < 3; ++i)
            out.local_size[i] = info.wg.local_size[i];

        const uint8_t default_w = select_optimal_wg_simd_width(
            out.simd_mask, out.spilled_mask, force_simd32, out.local_size);
        out.default_simd_width = default_w;
        out.grf_used[0] = static_cast<uint16_t>(info.grf_used);
        out.grf_used[1] = static_cast<uint16_t>(info.grf_used);
        out.grf_used[2] = static_cast<uint16_t>(info.grf_used);
        for (unsigned si = 0; si < bin->num_stats && si < INTEL_SHADER_BIN_MAX_STATS; ++si) {
            const uint16_t g = bin->stats[si].grf_registers;
            if (g == 0)
                continue;
            if (bin->stats[si].dispatch_width == 8)
                out.grf_used[0] = g;
            else if (bin->stats[si].dispatch_width == 16)
                out.grf_used[1] = g;
            else if (bin->stats[si].dispatch_width == 32)
                out.grf_used[2] = g;
        }
        out.right_execution_mask = compute_right_exec_mask(default_w, out.local_size);

        if (stage == MESA_SHADER_COMPUTE) {
            out.uses_btd_stack_ids = info.cs.uses_btd_stack_ids ? 1u : 0u;
            out.uses_sampler = (info.cs.uses_sampler || lowered.uses_sampler) ? 1u : 0u;
            out.force_simd32 = (info.cs.force_simd32 || force_simd32) ? 1u : 0u;
            out.cross_thread_push_regs = info.cs.push.cross_thread.regs;
            out.per_thread_push_regs = info.cs.push.per_thread.regs;
            out.generate_local_id = info.cs.generate_local_id;
            out.walk_order = static_cast<uint8_t>(info.cs.walk_order);
        } else if (stage == MESA_SHADER_TASK) {
            out.tue_size_dw = info.task.map.size_dw;
        } else if (stage == MESA_SHADER_MESH) {
            out.mue_size_bytes = info.mesh.map.size;
            out.mue_max_primitives = info.mesh.map.max_primitives;
            out.mue_max_vertices = info.mesh.map.max_vertices;
        }
    } else if (stage == MESA_SHADER_VERTEX || stage == MESA_SHADER_TESS_EVAL) {
        out.vue_urb_entry_read_length = info.vue.urb_read_length;
        out.urb_entry_size = info.vue.urb_entry_size;
        out.clip_distance_mask = info.vue.clip_distance_mask;
        out.cull_distance_mask = info.vue.cull_distance_mask;
        out.vs_dispatch_mode = static_cast<uint8_t>(info.vue.dispatch_mode);
        out.dispatch_grf_start_reg[0] = static_cast<uint8_t>(info.dispatch_grf_start_reg);
        out.grf_used[0] = static_cast<uint16_t>(info.grf_used);
        if (stage == MESA_SHADER_VERTEX) {
            out.vs_inputs_read = info.vs.inputs_read;
            out.uses_vertexid = info.vs.uses_vertexid ? 1u : 0u;
            out.uses_instanceid = info.vs.uses_instanceid ? 1u : 0u;
            out.uses_firstvertex = info.vs.uses_firstvertex ? 1u : 0u;
            out.uses_baseinstance = info.vs.uses_baseinstance ? 1u : 0u;
        }
        out.default_simd_width = (devinfo.ver >= 20) ? 16 : 8;
        out.simd_mask = (devinfo.ver >= 20) ? NM_INTEL_SIMD_16 : NM_INTEL_SIMD_8;
    } else if (stage == MESA_SHADER_FRAGMENT) {
        if (info.fs.dispatch_8)  out.simd_mask |= NM_INTEL_SIMD_8;
        if (info.fs.dispatch_16) out.simd_mask |= NM_INTEL_SIMD_16;
        if (info.fs.dispatch_32) out.simd_mask |= NM_INTEL_SIMD_32;
        out.default_simd_width = info.fs.dispatch_32 ? 32 : (info.fs.dispatch_16 ? 16 : 8);
        out.prog_offset_16 = info.fs.prog_offset_16;
        out.prog_offset_32 = info.fs.prog_offset_32;
        out.dispatch_grf_start_reg[0] = static_cast<uint8_t>(info.dispatch_grf_start_reg);
        out.dispatch_grf_start_reg[1] = info.fs.dispatch_grf_start_reg_16;
        out.dispatch_grf_start_reg[2] = info.fs.dispatch_grf_start_reg_32;
        out.grf_used[0] = static_cast<uint16_t>(info.grf_used);
        out.grf_used[1] = static_cast<uint16_t>(info.grf_used);
        out.grf_used[2] = static_cast<uint16_t>(info.grf_used);
        out.barycentric_interp_modes = info.fs.barycentric_interp_modes;
        out.flat_inputs = info.fs.flat_inputs;
        out.num_varying_inputs = info.fs.num_varying_inputs;
        out.num_per_primitive_inputs = info.fs.num_per_primitive_inputs;
        out.early_depth_stencil = info.fs.early_fragment_tests ? 1u : 0u;
        out.computed_depth_mode = info.fs.computed_depth_mode;
        out.computed_stencil = info.fs.computed_stencil ? 1u : 0u;
        out.post_depth_coverage = info.fs.post_depth_coverage ? 1u : 0u;
        out.uses_sample_mask = info.fs.uses_sample_mask ? 1u : 0u;
        out.uses_kill = info.fs.uses_kill ? 1u : 0u;
        out.has_side_effects = info.fs.has_side_effects ? 1u : 0u;
        out.persample_dispatch = info.fs.persample_dispatch ? 1u : 0u;
        out.dual_src_blend = info.fs.dual_src_blend ? 1u : 0u;
        out.uses_src_depth = info.fs.uses_src_depth ? 1u : 0u;
        out.uses_src_w = info.fs.uses_src_w ? 1u : 0u;
        out.uses_pos_offset = info.fs.uses_pos_offset ? 1u : 0u;
        out.uses_sampler = lowered.uses_sampler ? 1u : 0u;
        out.color_outputs_written = static_cast<uint32_t>(
            ((nir->info.outputs_written >> FRAG_RESULT_DATA0) & 0xffu) |
            lowered.uav_color_outputs_written);
        if (nir->info.outputs_written & BITFIELD64_BIT(FRAG_RESULT_COLOR))
            out.color_outputs_written |= 0x1u;
    }

    // Populate strictly Xe3-only (gfx_verx10 == 300) VRT & hardware offload metadata;
    // guaranteed 0 on all non-Xe3 targets.
    if (is_xe3) {
        out.ray_query_count = std::max<uint16_t>(out.ray_query_count, lowered.lowered_ray_queries);
        if (out.push_sizes[0] == 0) {
            for (int i = 0; i < 4; ++i)
                out.push_sizes[i] = push_layout.push_sizes[i];
        }
        const auto vrt = nm::intel::xe3_compute_vrt_quota(&devinfo, info.grf_used,
                                                          req->flags, req->max_threads_per_tg);
        out.xe3_vrt_reg_blocks = vrt.reg_blocks;
        out.xe3_vrt_grf_units_32 = vrt.grf_units_32;
        out.xe3_max_eu_threads = vrt.max_eu_threads;
        uint8_t xflags = lowered.xe3_offload_flags;
        if (vrt.dynamic_vrt_active)
            xflags |= NM_INTEL_XE3_OFFLOAD_VRT;
        if (out.uses_systolic)
            xflags |= NM_INTEL_XE3_OFFLOAD_XMX_DPAS;
        if ((stage == MESA_SHADER_TASK || stage == MESA_SHADER_MESH) &&
            backend_used == NM_INTEL_BACKEND_JAY) {
            xflags |= NM_INTEL_XE3_OFFLOAD_TASK_MESH_URB;
        }
        out.xe3_offload_flags = xflags;
    }

    out.fb_fetch_mask = air_meta.fb_fetch_mask;
    out.imageblock_stride = air_meta.imageblock_stride;
    out.fb_fetch_slot_base = (air_meta.fb_fetch_mask != 0u) ? nm::air::kNmFbFetchSlotBase : 0u;
    out.uses_pixel_interlock =
        (stage == MESA_SHADER_FRAGMENT &&
         (lowered.uses_pixel_interlock ||
          nir->info.fs.pixel_interlock_ordered || nir->info.fs.pixel_interlock_unordered ||
          nir->info.fs.sample_interlock_ordered || nir->info.fs.sample_interlock_unordered))
            ? 1u : 0u;
    out.tile_exec_mode = tile_exec_mode;
    out.uses_shader_side_blend =
        (stage == MESA_SHADER_FRAGMENT &&
         (lowered.uses_shader_side_blend ||
          (req->flags & NM_INTEL_REQ_FLAG_SHADER_SIDE_BLEND) != 0u))
            ? 1u : 0u;
    out.uses_non_uniform_tg_guard =
        (air_meta.has_partial_tg_guard ||
         ((req->flags & NM_INTEL_REQ_FLAG_NON_UNIFORM_TG) != 0u &&
          (stage == MESA_SHADER_COMPUTE || req->stage == NM_INTEL_STAGE_TILE)))
            ? 1u : 0u;

    uint32_t tensor_desc272_mask = 0u;
    for (const auto &b : air_meta.bindings) {
        if (b.tensor_kind == nm::air::NM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272 &&
            b.metal_index < 31u) {
            tensor_desc272_mask |= (1u << b.metal_index);
        }
    }
    uint32_t feat_flags = lowered.stage_feature_flags;
    if (air_meta.rt_uses_curve || air_meta.rt_uses_motion)
        feat_flags |= NM_INTEL_STAGE_FEAT_USES_RT_SIDECAR;
    if (!air_meta.inline_samplers.empty())
        feat_flags |= NM_INTEL_STAGE_FEAT_USES_INLINE_SAMPLER;

    uint32_t used_bytes = std::max<uint32_t>(640u, lowered.stage_table_max_byte);
    if (air_meta.uses_stage_input)
        used_bytes = std::max<uint32_t>(used_bytes, 832u);
    if (out.live_tex_count > 0u)
        used_bytes = std::max<uint32_t>(used_bytes,
                                        NM_INTEL_STAGE_TABLE_TEX_HANDLE_OFFSET +
                                            static_cast<uint32_t>(out.live_tex_count) * 4u);
    if (out.fb_fetch_mask != 0u)
        used_bytes = std::max<uint32_t>(used_bytes, NM_INTEL_STAGE_TABLE_FB_FETCH_HANDLE_OFFSET + 32u);
    if (out.uses_sampler || out.live_sampler_count > 0u || !air_meta.inline_samplers.empty())
        used_bytes = std::max<uint32_t>(used_bytes, NM_INTEL_STAGE_TABLE_INLINE_SAMPLER_OFF_OFFSET + 64u);
    uint16_t aux_flags = 0u;
    if (air_meta.mesh_requires_prim_split || air_meta.mesh_max_primitives > 256u)
        aux_flags |= NM_INTEL_AUX_FLAG_NEEDS_MESH_PRIM_SPLIT;
    if ((req->flags & NM_INTEL_REQ_FLAG_MESH_PRIM_SPLIT_PASS1) != 0u)
        aux_flags |= NM_INTEL_AUX_FLAG_MESH_PRIM_SPLIT_PASS1;
    if (lowered.stage_table_max_byte >= NM_INTEL_STAGE_TABLE_SAMPLE_POSITIONS_OFFSET)
        aux_flags |= NM_INTEL_AUX_FLAG_USES_SAMPLE_POSITIONS;
    if (tensor_desc272_mask != 0u || air_meta.uses_tier2_heap)
        used_bytes = std::max<uint32_t>(used_bytes, NM_INTEL_STAGE_TABLE_SAMPLE_POSITIONS_OFFSET);
    if ((aux_flags & NM_INTEL_AUX_FLAG_USES_SAMPLE_POSITIONS) != 0u)
        used_bytes = std::max<uint32_t>(used_bytes, NM_INTEL_STAGE_TABLE_SAMPLE_POSITIONS_OFFSET + 64u);
    if (air_meta.rt_uses_curve || air_meta.rt_uses_motion)
        used_bytes = NM_INTEL_STAGE_TABLE_TOTAL_BYTES;
    used_bytes = std::min<uint32_t>((used_bytes + 63u) & ~63u, NM_INTEL_STAGE_TABLE_TOTAL_BYTES);

    out.stage_table_used_bytes = static_cast<uint16_t>(used_bytes);
    out.aux_pass_flags = aux_flags;
    out.tensor_desc272_slot_mask = tensor_desc272_mask;
    out.stage_feature_flags = feat_flags;
    out.rt_or_icb_meta = air_meta.object_payload_size;

    if (req->flags & NM_INTEL_REQ_FLAG_CAPTURE_DISASM) {
        owned->disasm_copy = "/* ISA captured: " + std::to_string(out.isa_size) + " bytes */";
        out.disasm_ptr = owned->disasm_copy.c_str();
    }

    *out_shader = &owned->pub;
    return NM_INTEL_OK;
}

extern "C" __attribute__((visibility("default"))) void nm_intel_free_shader_v1(struct nm_intel_compiled_shader_v1 *shader) {
    if (!shader)
        return;
    auto *owned = reinterpret_cast<OwnedCompiledShader *>(shader);
    if (owned->ralloc_ctx)
        ralloc_free(owned->ralloc_ctx);
    delete owned;
}
