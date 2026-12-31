// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <string>

#include "nativemetal_intel_abi_v1.h"

#if !defined(NM_MESA_ABI_FLAGS_H)
#include "nm_mesa_abi_flags.h"
#endif

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "intel/dev/intel_device_info.h"
#include "intel/dev/intel_debug.h"
#include "intel/isl/isl.h"
#include "intel/compiler/intel_nir.h"
#include "intel/compiler/intel_shader.h"
#include "intel/compiler/brw/brw_compiler.h"
#include "intel/compiler/brw/brw_nir.h"
#include "intel/compiler/brw/brw_nir_rt.h"
extern "C" {
#include "intel/compiler/jay/jay.h"
}

static_assert(sizeof(nir_instr_type) == 1,
              "Mesa NIR ABI mismatch: nir_instr_type must be 1 byte (check nm_mesa_abi_flags.h)");

namespace nm::intel {

inline bool is_xe3_only(const struct intel_device_info *devinfo) noexcept {
    return devinfo != nullptr && devinfo->verx10 == 300;
}

struct LoweredStageInfo {
    uint32_t live_buffer_mask = 0;
    uint32_t written_buffer_mask = 0;
    uint32_t uav_color_outputs_written = 0;
    uint32_t stage_feature_flags = 0;
    uint16_t live_tex_count = 0;
    uint16_t live_sampler_count = 0;
    uint16_t lowered_ray_queries = 0;
    uint16_t stage_table_max_byte = 640u;
    bool uses_sampler = false;
    bool uses_stage_table = false;
    bool uses_ray_query_globals = false;
    bool uses_pixel_interlock = false;
    bool uses_shader_side_blend = false;
    uint8_t xe3_offload_flags = 0;
};

struct Xe3VrtQuota {
    uint8_t reg_blocks = 0;
    uint8_t grf_units_32 = 0;
    uint8_t max_eu_threads = 0;
    bool dynamic_vrt_active = false;
};

// Strictly Xe3-only (verx10 == 300): lowers Metal 4 16x16x16 cooperative-matrix
// tiles (including FP8 E4M3FN / E5M2) into 2x 8x16 Xe3 2048-bit XMX DPAS tiles
// with XVE FP8->FP16 register dequantization, and lowers scalar/vector NIR FP8
// opcodes (e4m3fn2f, e5m22f, f2e4m3fn*, f2e5m2*, *dot4_fadd). No-op on non-Xe3.
bool xe3_lower_mtl4_cmat_and_fp8(nir_shader *nir,
                                 const struct intel_device_info *devinfo,
                                 bool allow_systolic_dpas,
                                 uint8_t &out_xe3_offload_flags);

// Strictly Xe3-only (verx10 == 300): runs Mesa 27 systolic vectorization after
// cooperative-matrix lowering to fuse unrolled dot products into 2048-bit XMX DPAS.
bool xe3_opt_systolic_vectorize(nir_shader *nir,
                                const struct intel_device_info *devinfo,
                                bool allow_systolic_dpas);

// Strictly Xe3-only (verx10 == 300): offloads NIR ray queries (nir_intrinsic_rq_*)
// onto Xe3's enhanced Ray Tracing Units (6 RTUs/slice, hardware BVH traversal via
// trace_ray_intel). No-op on non-Xe3.
bool xe3_lower_hardware_ray_queries(nir_shader *nir,
                                    const struct intel_device_info *devinfo,
                                    uint8_t &out_xe3_offload_flags,
                                    bool &out_uses_rq_globals,
                                    uint16_t &out_rq_count);

// Strictly Xe3-only (verx10 == 300): computes exact non-linear hardware VRT
// RegistersPerThread block index in {0, 1, 2, 3, 4, 5, 7} (skipping illegal 224-GRF
// block 6) and concurrent XVE thread occupancy (4..10 threads/EU). Zero on non-Xe3.
Xe3VrtQuota xe3_compute_vrt_quota(const struct intel_device_info *devinfo,
                                  uint32_t grf_used,
                                  uint32_t req_flags,
                                  uint32_t max_threads_per_tg);

// Analyzes a Tile Shader (NM_INTEL_STAGE_TILE) and promotes pure per-pixel tile
// shaders (or 3D_FAST-hinted barrier-free tile shaders) to MESA_SHADER_FRAGMENT.
bool intel_analyze_and_promote_tile_shader(nir_shader *nir,
                                           uint32_t imageblock_stride,
                                           uint8_t tile_exec_mode_hint,
                                           uint8_t &out_tile_exec_mode);

// Lowers Fragment-stage Imageblock shared memory intrinsics to L3 Tile Backing Buffer
// stateless global memory backed by Stage Table slot 31 meta (byte offset 248).
bool intel_lower_fragment_imageblock_to_l3(nir_shader *nir,
                                           const struct intel_device_info *devinfo,
                                           LoweredStageInfo &out_info);

// Lowers Fragment-stage ROG / same-draw FB fetch pixel interlock and NIR Shader-Side
// Blend / Dual-Source Blend / sRGB / WriteMask / non-native LSC format packing epilogue.
bool intel_lower_fs_rog_and_shader_side_blend(nir_shader *nir,
                                              const struct intel_device_info *devinfo,
                                              const struct nm_intel_compile_req_v1 *req,
                                              uint32_t fb_fetch_mask,
                                              LoweredStageInfo &out_info);

// Runs post-AIR NIR cleanup and lowers Stage Binding Table / resource intrinsics
// into Intel 64-bit stateless global memory accesses (and bindless tex/sampler handles)
// backed by the 64-bit Stage Table VA pushed at offset 0.
bool lower_air_nir_for_intel(nir_shader *nir,
                             const struct intel_device_info *devinfo,
                             const struct brw_compiler *compiler,
                             const struct nm_intel_compile_req_v1 *req,
                             uint32_t fb_fetch_mask,
                             bool robust_buffer_access,
                             bool allow_systolic_dpas,
                             bool use_jay,
                             struct intel_cs_dispatch_params *cs_dispatch_out,
                             LoweredStageInfo &out_info,
                             std::string &out_err);

// Shared Stage Table address & buffer slot loaders used by NIR lowering and internal CS builders.
nir_def *load_stage_table_va(nir_builder *b, const struct intel_device_info *devinfo);
nir_def *load_buffer_slot_va(nir_builder *b,
                             const struct intel_device_info *devinfo,
                             LoweredStageInfo *info,
                             nir_def *table_va,
                             nir_def *slot_idx);

// Builds an internal Compute ASTC LDR 2D (all 14 block sizes 4x4..12x12) -> RGBA8 decode kernel
// reading 128-bit blocks from Stage Table buffer slot 0, metadata {width, height, blocks_x,
// dst_stride, block_w, block_h, dst_mode, flags} from slot 2, and writing RGBA8 unorm texels
// to linear buffer slot 1 (dst_mode==0) or bindless 2D storage image slot 0 (dst_mode==1).
nir_shader *build_astc_ldr_4x4_decode_cs(void *mem_ctx,
                                         const struct nir_shader_compiler_options *options,
                                         const struct intel_device_info *devinfo);

// Builds an internal Compute ASTC HDR 2D (all 14 block sizes 4x4..12x12, multi-partition 1..4,
// 16-CEM HDR + Void-Extent FP16 + LDR->FP16 promotion) -> RGBA16Float decode kernel writing
// 64-bit packed FP16x4 texels to linear buffer slot 1 (dst_mode==0) or bindless 2D storage
// image slot 0 (dst_mode==1).
nir_shader *build_astc_hdr_decode_cs(void *mem_ctx,
                                     const struct nir_shader_compiler_options *options,
                                     const struct intel_device_info *devinfo);

// Builds an internal Compute ETC2/EAC (RGB8, RGB8A1, RGBA8, EAC_R11, EAC_RG11) decode kernel
// writing RGBA8 unorm texels to linear buffer slot 1 (dst_mode==0) or bindless 2D storage
// image slot 0 (dst_mode==1).
nir_shader *build_etc2_eac_decode_cs(void *mem_ctx,
                                     const struct nir_shader_compiler_options *options,
                                     const struct intel_device_info *devinfo);

// Builds an internal RCS compute shader selected by entry_name:
//   "gx_rcs_clear_2d", "gx_rcs_blit_2d", "gx_rcs_resolve_msaa",
//   "gx_rcs_copy_buf_to_tex", "gx_rcs_copy_tex_to_buf", "gx_rcs_fill_buf".
nir_shader *build_rcs_blit_cs(void *mem_ctx,
                              const struct nir_shader_compiler_options *options,
                              const struct intel_device_info *devinfo,
                              const char *entry_name);

// Builds an internal Xe3 64-bit BTD hardware BVH builder compute shader
// supporting Triangle BLAS (QuadLeaf), Instance TLAS (128B Xe3 64-bit InstanceLeaf),
// AABB/Procedural BLAS (ProceduralLeaf), Curves ('RTCV'), and Motion ('RTMG'/'RTMT').
nir_shader *build_xe3_bvh_build_cs(void *mem_ctx,
                                   const struct nir_shader_compiler_options *options,
                                   const struct intel_device_info *devinfo);

// Builds an internal Xe3 ML Tensor GEMM compute shader (C[M,N] = A[M,K] * B[K,N])
// for MTL4MachineLearningCommandEncoder network/matrix dispatch.
nir_shader *build_xe3_ml_gemm_cs(void *mem_ctx,
                                 const struct nir_shader_compiler_options *options,
                                 const struct intel_device_info *devinfo);

} // namespace nm::intel
