// SPDX-License-Identifier: BSD-2-Clause-Patent
// Xe3 TBDR emulation NIR lowering passes:
//   - Two-tier Tile Shader analysis & _3D full-screen Fragment fast-path promotion
//   - Fragment-stage Imageblock L3 Tile Backing Buffer lowering
//   - Ordered Pixel Interlock (ROG / same-draw FB fetch) & LSC UAV read+write
//   - NIR Fragment Shader-Side Blend (all Metal blend factors/ops incl. dual-source),
//     IEC 61966-2-1 sRGB encode/decode, MTLColorWriteMask, and non-native format packing

#include "nm_mesa_intel_bridge.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace nm::intel {

namespace {

constexpr uint32_t kAirFbFetchSlotBase = 192u;
// Stage Table slot 31 meta (byte offset 248) holds the 64-bit L3 Tile Backing Buffer VA.
constexpr uint32_t kStageTableTileBackingVaOffset = NM_INTEL_STAGE_TABLE_TILE_BACKING_VA_OFFSET;
// Stage Table blend constant color (4 x float32) at [448..463] (dedicated, collision-free with RT @480).
constexpr uint32_t kStageTableBlendColorOffset = NM_INTEL_STAGE_TABLE_BLEND_COLOR_OFFSET;

// Metal MTLPixelFormat constants relevant to LSC Typed UAV packing / sRGB.
constexpr uint32_t kMtlFmtR16Float = 25u;
constexpr uint32_t kMtlFmtR32Float = 55u;
constexpr uint32_t kMtlFmtRG16Float = 65u;
constexpr uint32_t kMtlFmtRGBA8Unorm = 70u;
constexpr uint32_t kMtlFmtRGBA8UnormSrgb = 71u;
constexpr uint32_t kMtlFmtBGRA8Unorm = 80u;
constexpr uint32_t kMtlFmtBGRA8UnormSrgb = 81u;
constexpr uint32_t kMtlFmtRGB10A2Unorm = 90u;
constexpr uint32_t kMtlFmtRG11B10Float = 92u;
constexpr uint32_t kMtlFmtBGR10A2Unorm = 94u;
constexpr uint32_t kMtlFmtRG32Float = 105u;
constexpr uint32_t kMtlFmtRGBA16Float = 115u;
constexpr uint32_t kMtlFmtRGBA32Float = 125u;

// Metal MTLColorWriteMask bit positions (Red=8, Green=4, Blue=2, Alpha=1).
constexpr uint8_t kMtlWriteRed = 0x8u;
constexpr uint8_t kMtlWriteGreen = 0x4u;
constexpr uint8_t kMtlWriteBlue = 0x2u;
constexpr uint8_t kMtlWriteAlpha = 0x1u;
constexpr uint8_t kMtlWriteAll = 0xFu;

bool is_mtl_srgb_format(uint32_t fmt) {
    return fmt == kMtlFmtRGBA8UnormSrgb || fmt == kMtlFmtBGRA8UnormSrgb;
}

bool is_non_native_lsc_packed_format(uint32_t fmt) {
    switch (fmt) {
    case kMtlFmtRGBA8UnormSrgb:
    case kMtlFmtBGRA8Unorm:
    case kMtlFmtBGRA8UnormSrgb:
    case kMtlFmtRGB10A2Unorm:
    case kMtlFmtBGR10A2Unorm:
    case kMtlFmtRG11B10Float:
        return true;
    default:
        return false;
    }
}

enum pipe_format mtl_format_to_lsc_pipe_format(uint32_t fmt) {
    switch (fmt) {
    case kMtlFmtRGBA8UnormSrgb:
    case kMtlFmtBGRA8Unorm:
    case kMtlFmtBGRA8UnormSrgb:
    case kMtlFmtRGB10A2Unorm:
    case kMtlFmtBGR10A2Unorm:
    case kMtlFmtRG11B10Float:
        return PIPE_FORMAT_R32_UINT;
    case kMtlFmtRGBA8Unorm:
        return PIPE_FORMAT_R8G8B8A8_UNORM;
    case kMtlFmtRGBA16Float:
        return PIPE_FORMAT_R16G16B16A16_FLOAT;
    case kMtlFmtRGBA32Float:
        return PIPE_FORMAT_R32G32B32A32_FLOAT;
    case kMtlFmtRG32Float:
        return PIPE_FORMAT_R32G32_FLOAT;
    case kMtlFmtR32Float:
        return PIPE_FORMAT_R32_FLOAT;
    case kMtlFmtRG16Float:
        return PIPE_FORMAT_R16G16_FLOAT;
    case kMtlFmtR16Float:
        return PIPE_FORMAT_R16_FLOAT;
    default:
        return PIPE_FORMAT_R32G32B32A32_FLOAT;
    }
}

nir_def *load_fs_stage_table_va(nir_builder *b) {
    nir_def *lo = nir_load_push_data_intel(b, 1, 32, nir_imm_int(b, 0), .base = 0, .range = 8);
    nir_def *hi = nir_load_push_data_intel(b, 1, 32, nir_imm_int(b, 4), .base = 0, .range = 8);
    return nir_pack_64_2x32_split(b, lo, hi);
}

nir_def *load_fs_global_meta(nir_builder *b,
                             const struct intel_device_info *devinfo,
                             LoweredStageInfo *info,
                             unsigned num_comps,
                             unsigned bit_size,
                             nir_def *va,
                             unsigned align_bytes) {
    if (is_xe3_only(devinfo)) {
        if (info)
            info->xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C;
        return nir_load_global_constant(b, num_comps, bit_size, va,
                                        .access = static_cast<gl_access_qualifier>(
                                            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                        .align_mul = align_bytes);
    }
    return nir_load_global(b, num_comps, bit_size, va, .align_mul = align_bytes);
}

nir_def *ensure_vec4_f32(nir_builder *b, nir_def *v) {
    if (v->bit_size == 16)
        v = nir_f2f32(b, v);
    else if (v->bit_size != 32)
        v = nir_u2f32(b, v);
    if (v->num_components == 4)
        return v;
    nir_def *ch[4];
    for (unsigned i = 0; i < 4; ++i) {
        if (i < v->num_components)
            ch[i] = nir_channel(b, v, i);
        else
            ch[i] = nir_imm_float(b, i == 3 ? 1.0f : 0.0f);
    }
    return nir_vec(b, ch, 4);
}

// IEC 61966-2-1 sRGB -> Linear decode on RGB (alpha passes through unchanged).
nir_def *srgb_to_linear_rgb(nir_builder *b, nir_def *rgba) {
    nir_def *rgb = nir_channels(b, rgba, 0x7);
    nir_def *a = nir_channel(b, rgba, 3);
    nir_def *c = nir_fsat(b, rgb);
    nir_def *low = nir_fmul_imm(b, c, 1.0f / 12.92f);
    nir_def *base = nir_fmax(b, nir_fmul_imm(b, nir_fadd_imm(b, c, 0.055f), 1.0f / 1.055f),
                             nir_imm_float(b, 1e-10f));
    nir_def *high = nir_fexp2(b, nir_fmul_imm(b, nir_flog2(b, base), 2.4f));
    nir_def *lin = nir_bcsel(b, nir_flt_imm(b, c, 0.04045f), low, high);
    return nir_vec4(b, nir_channel(b, lin, 0), nir_channel(b, lin, 1), nir_channel(b, lin, 2), a);
}

// IEC 61966-2-1 Linear -> sRGB encode on RGB (alpha passes through unchanged).
nir_def *linear_to_srgb_rgb(nir_builder *b, nir_def *rgba) {
    nir_def *rgb = nir_channels(b, rgba, 0x7);
    nir_def *a = nir_channel(b, rgba, 3);
    nir_def *c = nir_fsat(b, rgb);
    nir_def *low = nir_fmul_imm(b, c, 12.92f);
    nir_def *safe_c = nir_fmax(b, c, nir_imm_float(b, 1e-10f));
    nir_def *high = nir_fadd_imm(
        b, nir_fmul_imm(b, nir_fexp2(b, nir_fmul_imm(b, nir_flog2(b, safe_c), 1.0f / 2.4f)), 1.055f),
        -0.055f);
    nir_def *enc = nir_bcsel(b, nir_flt_imm(b, c, 0.0031308f), low, high);
    return nir_vec4(b, nir_channel(b, enc, 0), nir_channel(b, enc, 1), nir_channel(b, enc, 2), a);
}

nir_def *unpack_lsc_u32_to_rgba(nir_builder *b, nir_def *packed_u32, uint32_t mtl_fmt) {
    if (mtl_fmt == kMtlFmtRGB10A2Unorm || mtl_fmt == kMtlFmtBGR10A2Unorm) {
        nir_def *c0 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, packed_u32, 0x3FFu)), 1.0f / 1023.0f);
        nir_def *c1 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, packed_u32, 10), 0x3FFu)),
                                   1.0f / 1023.0f);
        nir_def *c2 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, packed_u32, 20), 0x3FFu)),
                                   1.0f / 1023.0f);
        nir_def *ca = nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, packed_u32, 30)), 1.0f / 3.0f);
        return (mtl_fmt == kMtlFmtBGR10A2Unorm) ? nir_vec4(b, c2, c1, c0, ca)
                                                : nir_vec4(b, c0, c1, c2, ca);
    }
    if (mtl_fmt == kMtlFmtRG11B10Float) {
        // Approximate 11/11/10 unsigned float decode via mantissa/exponent bit expansion.
        auto decode_uf = [&](nir_def *bits, unsigned mant_bits) -> nir_def * {
            nir_def *exp = nir_ushr_imm(b, bits, mant_bits);
            nir_def *mant = nir_iand_imm(b, bits, (1u << mant_bits) - 1u);
            nir_def *f32_exp = nir_ishl_imm(b, nir_iadd_imm(b, exp, 112), 23);
            nir_def *f32_mant = nir_ishl_imm(b, mant, 23 - mant_bits);
            nir_def *is_zero = nir_ieq_imm(b, bits, 0);
            return nir_bcsel(b, is_zero, nir_imm_float(b, 0.0f), nir_ior(b, f32_exp, f32_mant));
        };
        nir_def *r = decode_uf(nir_iand_imm(b, packed_u32, 0x7FFu), 6);
        nir_def *g = decode_uf(nir_iand_imm(b, nir_ushr_imm(b, packed_u32, 11), 0x7FFu), 6);
        nir_def *bl = decode_uf(nir_ushr_imm(b, packed_u32, 22), 5);
        return nir_vec4(b, r, g, bl, nir_imm_float(b, 1.0f));
    }
    // 8-bit UNORM RGBA or BGRA packed in R32_UINT.
    nir_def *b0 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, packed_u32, 0xFFu)), 1.0f / 255.0f);
    nir_def *b1 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, packed_u32, 8), 0xFFu)),
                               1.0f / 255.0f);
    nir_def *b2 = nir_fmul_imm(b, nir_u2f32(b, nir_iand_imm(b, nir_ushr_imm(b, packed_u32, 16), 0xFFu)),
                               1.0f / 255.0f);
    nir_def *b3 = nir_fmul_imm(b, nir_u2f32(b, nir_ushr_imm(b, packed_u32, 24)), 1.0f / 255.0f);
    if (mtl_fmt == kMtlFmtBGRA8Unorm || mtl_fmt == kMtlFmtBGRA8UnormSrgb)
        return nir_vec4(b, b2, b1, b0, b3);
    return nir_vec4(b, b0, b1, b2, b3);
}

nir_def *pack_rgba_to_lsc_u32(nir_builder *b, nir_def *rgba, uint32_t mtl_fmt) {
    nir_def *r = nir_channel(b, rgba, 0);
    nir_def *g = nir_channel(b, rgba, 1);
    nir_def *bl = nir_channel(b, rgba, 2);
    nir_def *a = nir_channel(b, rgba, 3);
    if (mtl_fmt == kMtlFmtRGB10A2Unorm || mtl_fmt == kMtlFmtBGR10A2Unorm) {
        nir_def *c0 = (mtl_fmt == kMtlFmtBGR10A2Unorm) ? bl : r;
        nir_def *c2 = (mtl_fmt == kMtlFmtBGR10A2Unorm) ? r : bl;
        nir_def *q0 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, c0), 1023.0f)));
        nir_def *q1 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, g), 1023.0f)));
        nir_def *q2 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, c2), 1023.0f)));
        nir_def *qa = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, a), 3.0f)));
        return nir_ior(b, nir_ior(b, q0, nir_ishl_imm(b, q1, 10)),
                       nir_ior(b, nir_ishl_imm(b, q2, 20), nir_ishl_imm(b, qa, 30)));
    }
    if (mtl_fmt == kMtlFmtRG11B10Float) {
        auto encode_uf = [&](nir_def *f, unsigned mant_bits) -> nir_def * {
            nir_def *clamped = nir_fmax(b, f, nir_imm_float(b, 0.0f));
            nir_def *exp = nir_iand_imm(b, nir_ushr_imm(b, clamped, 23), 0xFFu);
            nir_def *unb = nir_iadd_imm(b, exp, -112);
            nir_def *mant = nir_ushr_imm(b, nir_iand_imm(b, clamped, 0x7FFFFFu), 23 - mant_bits);
            nir_def *under = nir_ilt_imm(b, exp, 113);
            nir_def *over = nir_ige_imm(b, exp, 143);
            nir_def *max_val = nir_imm_int(b, (30u << mant_bits) | ((1u << mant_bits) - 1u));
            nir_def *packed = nir_ior(b, nir_ishl_imm(b, unb, mant_bits), mant);
            return nir_bcsel(b, under, nir_imm_int(b, 0), nir_bcsel(b, over, max_val, packed));
        };
        nir_def *er = encode_uf(r, 6);
        nir_def *eg = encode_uf(g, 6);
        nir_def *eb = encode_uf(bl, 5);
        return nir_ior(b, er, nir_ior(b, nir_ishl_imm(b, eg, 11), nir_ishl_imm(b, eb, 22)));
    }
    // 8-bit UNORM RGBA or BGRA packed into R32_UINT.
    nir_def *c0 = (mtl_fmt == kMtlFmtBGRA8Unorm || mtl_fmt == kMtlFmtBGRA8UnormSrgb) ? bl : r;
    nir_def *c2 = (mtl_fmt == kMtlFmtBGRA8Unorm || mtl_fmt == kMtlFmtBGRA8UnormSrgb) ? r : bl;
    nir_def *q0 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, c0), 255.0f)));
    nir_def *q1 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, g), 255.0f)));
    nir_def *q2 = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, c2), 255.0f)));
    nir_def *qa = nir_f2u32(b, nir_fround_even(b, nir_fmul_imm(b, nir_fsat(b, a), 255.0f)));
    return nir_ior(b, nir_ior(b, q0, nir_ishl_imm(b, q1, 8)),
                   nir_ior(b, nir_ishl_imm(b, q2, 16), nir_ishl_imm(b, qa, 24)));
}

nir_def *eval_mtl_blend_factor(nir_builder *b,
                               uint8_t factor,
                               bool is_alpha,
                               nir_def *src0,
                               nir_def *src1,
                               nir_def *dst,
                               nir_def *blend_color) {
    nir_def *zero = nir_imm_vec4(b, 0.0f, 0.0f, 0.0f, 0.0f);
    nir_def *one = nir_imm_vec4(b, 1.0f, 1.0f, 1.0f, 1.0f);
    auto splat_a = [&](nir_def *v) -> nir_def * {
        nir_def *a = nir_channel(b, v, 3);
        return nir_vec4(b, a, a, a, a);
    };
    switch (factor) {
    case 0:  return zero;                                      // MTLBlendFactorZero
    case 1:  return one;                                       // MTLBlendFactorOne
    case 2:  return src0;                                      // MTLBlendFactorSourceColor
    case 3:  return nir_fsub(b, one, src0);                    // MTLBlendFactorOneMinusSourceColor
    case 4:  return splat_a(src0);                             // MTLBlendFactorSourceAlpha
    case 5:  return nir_fsub(b, one, splat_a(src0));           // MTLBlendFactorOneMinusSourceAlpha
    case 6:  return dst;                                       // MTLBlendFactorDestinationColor
    case 7:  return nir_fsub(b, one, dst);                     // MTLBlendFactorOneMinusDestinationColor
    case 8:  return splat_a(dst);                              // MTLBlendFactorDestinationAlpha
    case 9:  return nir_fsub(b, one, splat_a(dst));            // MTLBlendFactorOneMinusDestinationAlpha
    case 10: {                                                 // MTLBlendFactorSourceAlphaSaturated
        if (is_alpha)
            return one;
        nir_def *f = nir_fmin(b, nir_channel(b, src0, 3),
                              nir_fsub(b, nir_imm_float(b, 1.0f), nir_channel(b, dst, 3)));
        return nir_vec4(b, f, f, f, nir_imm_float(b, 1.0f));
    }
    case 11: return blend_color;                               // MTLBlendFactorBlendColor
    case 12: return nir_fsub(b, one, blend_color);             // MTLBlendFactorOneMinusBlendColor
    case 13: return splat_a(blend_color);                      // MTLBlendFactorBlendAlpha
    case 14: return nir_fsub(b, one, splat_a(blend_color));    // MTLBlendFactorOneMinusBlendAlpha
    case 15: return src1;                                      // MTLBlendFactorSource1Color
    case 16: return nir_fsub(b, one, src1);                    // MTLBlendFactorOneMinusSource1Color
    case 17: return splat_a(src1);                             // MTLBlendFactorSource1Alpha
    case 18: return nir_fsub(b, one, splat_a(src1));           // MTLBlendFactorOneMinusSource1Alpha
    default: return one;
    }
}

nir_def *apply_mtl_blend_op(nir_builder *b,
                            uint8_t op,
                            nir_def *src,
                            nir_def *dst,
                            nir_def *sf,
                            nir_def *df) {
    switch (op) {
    case 0:  return nir_fadd(b, nir_fmul(b, src, sf), nir_fmul(b, dst, df)); // Add
    case 1:  return nir_fsub(b, nir_fmul(b, src, sf), nir_fmul(b, dst, df)); // Subtract
    case 2:  return nir_fsub(b, nir_fmul(b, dst, df), nir_fmul(b, src, sf)); // ReverseSubtract
    case 3:  return nir_fmin(b, src, dst);                                   // Min
    case 4:  return nir_fmax(b, src, dst);                                   // Max
    default: return nir_fadd(b, nir_fmul(b, src, sf), nir_fmul(b, dst, df));
    }
}

bool blend_factor_uses_const_color(uint8_t factor) {
    return factor >= 11u && factor <= 14u;
}

nir_def *emit_uav_rt_load(nir_builder *b,
                          uint32_t rt_idx,
                          uint32_t mtl_fmt,
                          bool is_srgb,
                          bool is_ms,
                          nir_def *coord4,
                          nir_def *sample_id) {
    const enum pipe_format pf = mtl_format_to_lsc_pipe_format(mtl_fmt);
    const bool packed = is_non_native_lsc_packed_format(mtl_fmt);
    nir_def *img_slot = nir_imm_int(b, static_cast<int>(kAirFbFetchSlotBase + rt_idx));
    nir_def *raw = nir_image_load(
        b, 4, 32, img_slot, coord4, sample_id, nir_imm_int(b, 0),
        .image_dim = is_ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D,
        .image_array = true,
        .format = pf,
        .access = ACCESS_COHERENT,
        .dest_type = packed ? nir_type_uint32 : nir_type_float32);
    nir_def *rgba = packed ? unpack_lsc_u32_to_rgba(b, nir_channel(b, raw, 0), mtl_fmt) : raw;
    if (is_srgb)
        rgba = srgb_to_linear_rgb(b, rgba);
    return rgba;
}

void emit_uav_rt_store(nir_builder *b,
                       uint32_t rt_idx,
                       uint32_t mtl_fmt,
                       bool is_srgb,
                       bool is_ms,
                       nir_def *coord4,
                       nir_def *sample_id,
                       nir_def *rgba) {
    nir_def *out_rgba = is_srgb ? linear_to_srgb_rgb(b, rgba) : rgba;
    const enum pipe_format pf = mtl_format_to_lsc_pipe_format(mtl_fmt);
    const bool packed = is_non_native_lsc_packed_format(mtl_fmt);
    nir_def *store_val = packed
        ? nir_vec4(b, pack_rgba_to_lsc_u32(b, out_rgba, mtl_fmt),
                   nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 0))
        : out_rgba;
    nir_def *img_slot = nir_imm_int(b, static_cast<int>(kAirFbFetchSlotBase + rt_idx));
    nir_image_store(
        b, img_slot, coord4, sample_id, store_val, nir_imm_int(b, 0),
        .image_dim = is_ms ? GLSL_SAMPLER_DIM_MS : GLSL_SAMPLER_DIM_2D,
        .image_array = true,
        .format = pf,
        .access = ACCESS_COHERENT,
        .src_type = packed ? nir_type_uint32 : nir_type_float32);
}

bool unwrap_const_fb_fetch_slot(nir_def *src, uint32_t &out_rt_idx) {
    nir_def *cur = src;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (nir_src_is_const(nir_src_for_ssa(cur))) {
            uint32_t slot = static_cast<uint32_t>(nir_src_as_uint(nir_src_for_ssa(cur)));
            if (slot >= kAirFbFetchSlotBase && slot < kAirFbFetchSlotBase + NM_INTEL_MAX_COLOR_ATTACHMENTS) {
                out_rt_idx = slot - kAirFbFetchSlotBase;
                return true;
            }
            return false;
        }
        nir_instr *parent = nir_def_instr(cur);
        if (parent->type != nir_instr_type_intrinsic)
            return false;
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
        if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
            uint32_t binding = nir_intrinsic_binding(intr);
            if (nir_src_is_const(intr->src[0])) {
                uint32_t slot = binding + static_cast<uint32_t>(nir_src_as_uint(intr->src[0]));
                if (slot >= kAirFbFetchSlotBase && slot < kAirFbFetchSlotBase + NM_INTEL_MAX_COLOR_ATTACHMENTS) {
                    out_rt_idx = slot - kAirFbFetchSlotBase;
                    return true;
                }
            }
            return false;
        }
        if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
            intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            cur = intr->src[0].ssa;
            continue;
        }
        return false;
    }
    return false;
}

} // namespace

bool intel_analyze_and_promote_tile_shader(nir_shader *nir,
                                           uint32_t imageblock_stride,
                                           uint8_t tile_exec_mode_hint,
                                           uint8_t &out_tile_exec_mode) {
    out_tile_exec_mode = NM_INTEL_TILE_EXEC_GPGPU_SLM;
    if (!nir)
        return false;

    bool has_barrier = false;
    bool has_slm = (nir->info.shared_size > 0u);
    bool has_subgroups = false;

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (impl) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                switch (intr->intrinsic) {
                case nir_intrinsic_barrier:
                    if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
                        has_barrier = true;
                    break;
                case nir_intrinsic_load_shared:
                case nir_intrinsic_store_shared:
                case nir_intrinsic_shared_atomic:
                case nir_intrinsic_shared_atomic_swap:
                    has_slm = true;
                    break;
                case nir_intrinsic_shuffle:
                case nir_intrinsic_shuffle_xor:
                case nir_intrinsic_shuffle_up:
                case nir_intrinsic_shuffle_down:
                case nir_intrinsic_quad_broadcast:
                case nir_intrinsic_ballot:
                case nir_intrinsic_vote_all:
                case nir_intrinsic_vote_any:
                    has_subgroups = true;
                    break;
                default:
                    break;
                }
            }
        }
    }

    const bool pure_per_pixel = !has_barrier && !has_slm && (imageblock_stride == 0u) && !has_subgroups;
    bool use_3d_fast = false;
    if (tile_exec_mode_hint == NM_INTEL_TILE_EXEC_GPGPU_SLM) {
        use_3d_fast = false;
    } else if (tile_exec_mode_hint == NM_INTEL_TILE_EXEC_3D_FAST) {
        use_3d_fast = !has_barrier;
    } else {
        use_3d_fast = pure_per_pixel;
    }

    if (!use_3d_fast) {
        out_tile_exec_mode = NM_INTEL_TILE_EXEC_GPGPU_SLM;
        return false;
    }

    // Promote Tile Shader to _3D full-screen Fragment fast path.
    out_tile_exec_mode = NM_INTEL_TILE_EXEC_3D_FAST;
    nir->info.stage = MESA_SHADER_FRAGMENT;
    nir->info.workgroup_size[0] = 0;
    nir->info.workgroup_size[1] = 0;
    nir->info.workgroup_size[2] = 0;
    nir->info.workgroup_size_variable = false;
    nir->info.shared_size = 0;
    nir->info.cs = {};

    if (impl) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                b.cursor = nir_before_instr(instr);
                nir_def *repl = nullptr;
                switch (intr->intrinsic) {
                case nir_intrinsic_load_global_invocation_id: {
                    nir_def *fc = nir_load_frag_coord(&b);
                    nir_def *xy = nir_f2u32(&b, nir_channels(&b, fc, 0x3));
                    repl = nir_vec3(&b, nir_channel(&b, xy, 0), nir_channel(&b, xy, 1), nir_imm_int(&b, 0));
                    break;
                }
                case nir_intrinsic_load_local_invocation_id: {
                    nir_def *fc = nir_load_frag_coord(&b);
                    nir_def *xy = nir_f2u32(&b, nir_channels(&b, fc, 0x3));
                    repl = nir_vec3(&b, nir_iand_imm(&b, nir_channel(&b, xy, 0), 15),
                                    nir_iand_imm(&b, nir_channel(&b, xy, 1), 15), nir_imm_int(&b, 0));
                    break;
                }
                case nir_intrinsic_load_workgroup_id: {
                    nir_def *fc = nir_load_frag_coord(&b);
                    nir_def *xy = nir_f2u32(&b, nir_channels(&b, fc, 0x3));
                    repl = nir_vec3(&b, nir_ushr_imm(&b, nir_channel(&b, xy, 0), 4),
                                    nir_ushr_imm(&b, nir_channel(&b, xy, 1), 4), nir_imm_int(&b, 0));
                    break;
                }
                case nir_intrinsic_load_local_invocation_index: {
                    nir_def *fc = nir_load_frag_coord(&b);
                    nir_def *xy = nir_f2u32(&b, nir_channels(&b, fc, 0x3));
                    nir_def *lx = nir_iand_imm(&b, nir_channel(&b, xy, 0), 15);
                    nir_def *ly = nir_iand_imm(&b, nir_channel(&b, xy, 1), 15);
                    repl = nir_ior(&b, lx, nir_ishl_imm(&b, ly, 4));
                    break;
                }
                case nir_intrinsic_load_workgroup_size:
                    repl = nir_imm_ivec3(&b, 16, 16, 1);
                    break;
                case nir_intrinsic_load_num_workgroups:
                    repl = nir_imm_ivec3(&b, 1, 1, 1);
                    break;
                default:
                    break;
                }
                if (repl) {
                    if (repl->num_components > intr->def.num_components)
                        repl = nir_channels(&b, repl, nir_component_mask(intr->def.num_components));
                    if (repl->bit_size != intr->def.bit_size)
                        repl = nir_u2uN(&b, repl, intr->def.bit_size);
                    nir_def_replace(&intr->def, repl);
                }
            }
        }
        nir_progress(true, impl, nir_metadata_control_flow);
    }
    return true;
}

bool intel_lower_fragment_imageblock_to_l3(nir_shader *nir,
                                           const struct intel_device_info *devinfo,
                                           LoweredStageInfo &out_info) {
    if (!nir || nir->info.stage != MESA_SHADER_FRAGMENT)
        return false;
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl)
        return false;

    bool has_shared_ops = false;
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
                continue;
            switch (nir_instr_as_intrinsic(instr)->intrinsic) {
            case nir_intrinsic_load_shared:
            case nir_intrinsic_store_shared:
            case nir_intrinsic_shared_atomic:
            case nir_intrinsic_shared_atomic_swap:
                has_shared_ops = true;
                break;
            default:
                break;
            }
            if (has_shared_ops)
                break;
        }
        if (has_shared_ops)
            break;
    }
    if (!has_shared_ops)
        return false;

    nir_builder b = nir_builder_create(impl);
    b.cursor = nir_before_impl(impl);
    nir_def *table_va = load_fs_stage_table_va(&b);
    nir_def *backing_va = load_fs_global_meta(
        &b, devinfo, &out_info, 1, 64,
        nir_iadd_imm(&b, table_va, kStageTableTileBackingVaOffset), 8);
    out_info.uses_stage_table = true;

    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
                continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);
            if (intr->intrinsic == nir_intrinsic_load_shared) {
                nir_def *off64 = nir_u2u64(&b, intr->src[0].ssa);
                nir_def *addr = nir_iadd(&b, backing_va, off64);
                nir_def *val = nir_load_global(
                    &b, intr->def.num_components, intr->def.bit_size, addr,
                    .access = ACCESS_COHERENT,
                    .align_mul = nir_intrinsic_align_mul(intr),
                    .align_offset = nir_intrinsic_align_offset(intr));
                nir_def_replace(&intr->def, val);
            } else if (intr->intrinsic == nir_intrinsic_store_shared) {
                nir_def *off64 = nir_u2u64(&b, intr->src[1].ssa);
                nir_def *addr = nir_iadd(&b, backing_va, off64);
                nir_store_global(
                    &b, intr->src[0].ssa, addr,
                    .write_mask = nir_intrinsic_write_mask(intr),
                    .access = ACCESS_COHERENT,
                    .align_mul = nir_intrinsic_align_mul(intr),
                    .align_offset = nir_intrinsic_align_offset(intr));
                nir_instr_remove(instr);
            } else if (intr->intrinsic == nir_intrinsic_shared_atomic ||
                       intr->intrinsic == nir_intrinsic_shared_atomic_swap) {
                nir_def *addr = nir_iadd(&b, backing_va, nir_u2u64(&b, intr->src[0].ssa));
                nir_atomic_op op = nir_intrinsic_atomic_op(intr);
                nir_def *res = (intr->intrinsic == nir_intrinsic_shared_atomic_swap)
                    ? nir_global_atomic_swap(&b, intr->def.bit_size, addr,
                                             intr->src[1].ssa, intr->src[2].ssa, .atomic_op = op)
                    : nir_global_atomic(&b, intr->def.bit_size, addr,
                                        intr->src[1].ssa, .atomic_op = op);
                nir_def_replace(&intr->def, res);
            } else if (intr->intrinsic == nir_intrinsic_barrier) {
                unsigned modes = static_cast<unsigned>(nir_intrinsic_memory_modes(intr));
                if (modes == static_cast<unsigned>(nir_var_mem_shared)) {
                    nir_instr_remove(instr);
                }
            }
        }
    }
    nir->info.shared_size = 0;
    nir_progress(true, impl, nir_metadata_control_flow);
    return true;
}

bool intel_lower_fs_rog_and_shader_side_blend(nir_shader *nir,
                                              const struct intel_device_info *devinfo,
                                              const struct nm_intel_compile_req_v1 *req,
                                              uint32_t fb_fetch_mask,
                                              LoweredStageInfo &out_info) {
    if (!nir || !req || nir->info.stage != MESA_SHADER_FRAGMENT)
        return false;

    const bool has_rog =
        nir->info.fs.pixel_interlock_ordered || nir->info.fs.pixel_interlock_unordered ||
        nir->info.fs.sample_interlock_ordered || nir->info.fs.sample_interlock_unordered;
    const bool same_draw_fb =
        (fb_fetch_mask != 0u && req->pso.fb_fetch_mode == NM_INTEL_FB_FETCH_SAME_DRAW_PSO);
    const bool req_ssb = (req->flags & NM_INTEL_REQ_FLAG_SHADER_SIDE_BLEND) != 0u;

    const bool need_interlock = has_rog || same_draw_fb;
    const bool lower_color_to_uav = req_ssb || same_draw_fb || (has_rog && fb_fetch_mask != 0u);

    out_info.uses_pixel_interlock = need_interlock;
    out_info.uses_shader_side_blend = req_ssb;

    if (!need_interlock && !lower_color_to_uav)
        return false;

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl)
        return false;

    const bool is_ms = (req->pso.sample_count > 1u);
    nir_builder b = nir_builder_create(impl);
    bool changed = false;

    // 1. Rewrite FB fetch txf/txf_ms on kAirFbFetchSlotBase + rt_idx to coherent LSC UAV image_load
    //    when same-draw FB fetch, ROG+FB fetch, or Shader-Side Blend is active.
    if (lower_color_to_uav && fb_fetch_mask != 0u) {
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_tex)
                    continue;
                nir_tex_instr *tex = nir_instr_as_tex(instr);
                if (tex->op != nir_texop_txf && tex->op != nir_texop_txf_ms)
                    continue;
                uint32_t rt_idx = 0u;
                int th_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
                bool is_fb = false;
                if (th_idx >= 0) {
                    is_fb = unwrap_const_fb_fetch_slot(tex->src[th_idx].src.ssa, rt_idx);
                } else if (tex->texture_index >= kAirFbFetchSlotBase &&
                           tex->texture_index < kAirFbFetchSlotBase + NM_INTEL_MAX_COLOR_ATTACHMENTS) {
                    rt_idx = tex->texture_index - kAirFbFetchSlotBase;
                    is_fb = true;
                }
                if (!is_fb)
                    continue;

                int coord_idx = nir_tex_instr_src_index(tex, nir_tex_src_coord);
                if (coord_idx < 0)
                    continue;
                b.cursor = nir_before_instr(instr);
                nir_def *c_in = tex->src[coord_idx].src.ssa;
                nir_def *cx = nir_channel(&b, c_in, 0);
                nir_def *cy = nir_channel(&b, c_in, 1);
                nir_def *cz = (c_in->num_components >= 3) ? nir_channel(&b, c_in, 2) : nir_imm_int(&b, 0);
                nir_def *coord4 = nir_vec4(&b, cx, cy, cz, nir_imm_int(&b, 0));
                int ms_idx = nir_tex_instr_src_index(tex, nir_tex_src_ms_index);
                nir_def *sample_id = (ms_idx >= 0) ? tex->src[ms_idx].src.ssa : nir_imm_int(&b, 0);
                const uint32_t mtl_fmt = req->pso.rt_pixel_format[rt_idx];
                const bool is_srgb = ((req->pso.rt_srgb_mask & (1u << rt_idx)) != 0u) ||
                                     is_mtl_srgb_format(mtl_fmt);
                nir_def *loaded = emit_uav_rt_load(
                    &b, rt_idx, mtl_fmt, is_srgb, tex->op == nir_texop_txf_ms, coord4, sample_id);
                if (tex->def.bit_size == 16)
                    loaded = nir_f2f16(&b, loaded);
                if (tex->def.num_components < 4)
                    loaded = nir_channels(&b, loaded, nir_component_mask(tex->def.num_components));
                nir_def_replace(&tex->def, loaded);
                changed = true;
            }
        }
    }

    // 2. Lower Fragment color store_output -> LSC UAV epilogue with Alpha Blend (incl. Dual-Source),
    //    sRGB conversion, MTLColorWriteMask, and non-native format packing.
    if (lower_color_to_uav) {
        nir_intrinsic_instr *color_stores[NM_INTEL_MAX_COLOR_ATTACHMENTS] = {};
        nir_intrinsic_instr *dual_src_store = nullptr;
        uint32_t written_rt_mask = 0u;

        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_store_output)
                    continue;
                const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
                if (sem.location == FRAG_RESULT_DUAL_SRC_BLEND ||
                    (sem.location == FRAG_RESULT_DATA0 && sem.dual_source_blend_index == 1u)) {
                    dual_src_store = intr;
                } else if (sem.location == FRAG_RESULT_COLOR) {
                    color_stores[0] = intr;
                    written_rt_mask |= 1u;
                } else if (sem.location >= FRAG_RESULT_DATA0 &&
                           sem.location < FRAG_RESULT_DATA0 + NM_INTEL_MAX_COLOR_ATTACHMENTS) {
                    uint32_t rt = sem.location - FRAG_RESULT_DATA0;
                    color_stores[rt] = intr;
                    written_rt_mask |= (1u << rt);
                }
            }
        }

        if (written_rt_mask != 0u) {
            nir_def *src1_val = nullptr;
            if (dual_src_store) {
                b.cursor = nir_before_instr(&dual_src_store->instr);
                src1_val = ensure_vec4_f32(&b, dual_src_store->src[0].ssa);
            }

            bool any_blend_or_pack = req_ssb;
            for (uint32_t rt = 0u; rt < NM_INTEL_MAX_COLOR_ATTACHMENTS; ++rt) {
                if (!(written_rt_mask & (1u << rt)))
                    continue;
                nir_intrinsic_instr *st = color_stores[rt];
                const nm_intel_rt_blend_state_v1 &bs = req->pso.rt_blend[rt];
                const uint32_t mtl_fmt = req->pso.rt_pixel_format[rt];
                const bool is_srgb = ((req->pso.rt_srgb_mask & (1u << rt)) != 0u) ||
                                     is_mtl_srgb_format(mtl_fmt);
                const bool zero_default_pso =
                    (bs.color_write_mask == 0u && bs.blend_enabled == 0u &&
                     bs.src_rgb_blend == 0u && bs.dst_rgb_blend == 0u &&
                     bs.src_alpha_blend == 0u && bs.dst_alpha_blend == 0u &&
                     mtl_fmt == 0u);
                const uint8_t wmask = zero_default_pso ? kMtlWriteAll : (bs.color_write_mask & kMtlWriteAll);

                if (bs.blend_enabled || is_srgb || wmask != kMtlWriteAll ||
                    is_non_native_lsc_packed_format(mtl_fmt)) {
                    any_blend_or_pack = true;
                }

                b.cursor = nir_before_instr(&st->instr);
                if (wmask != 0u) {
                    nir_def *src0 = ensure_vec4_f32(&b, st->src[0].ssa);
                    nir_def *fc = nir_load_frag_coord(&b);
                    nir_def *px = nir_f2i32(&b, nir_channels(&b, fc, 0x3));
                    nir_def *coord4 = nir_vec4(&b, nir_channel(&b, px, 0), nir_channel(&b, px, 1),
                                               nir_load_layer_id(&b), nir_imm_int(&b, 0));
                    nir_def *sample_id = is_ms ? nir_load_sample_id(&b) : nir_imm_int(&b, 0);

                    const bool need_dst = (bs.blend_enabled != 0u) || (wmask != kMtlWriteAll);
                    nir_def *dst = need_dst
                        ? emit_uav_rt_load(&b, rt, mtl_fmt, is_srgb, is_ms, coord4, sample_id)
                        : nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);

                    nir_def *res = src0;
                    if (bs.blend_enabled != 0u) {
                        nir_def *s1 = (rt == 0u && src1_val)
                            ? src1_val
                            : nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
                        nir_def *blend_color = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
                        if (blend_factor_uses_const_color(bs.src_rgb_blend) ||
                            blend_factor_uses_const_color(bs.dst_rgb_blend) ||
                            blend_factor_uses_const_color(bs.src_alpha_blend) ||
                            blend_factor_uses_const_color(bs.dst_alpha_blend)) {
                            nir_def *tbl_va = load_fs_stage_table_va(&b);
                            blend_color = load_fs_global_meta(
                                &b, devinfo, &out_info, 4, 32,
                                nir_iadd_imm(&b, tbl_va, kStageTableBlendColorOffset), 16);
                            out_info.uses_stage_table = true;
                        }
                        nir_def *sf_rgb = eval_mtl_blend_factor(&b, bs.src_rgb_blend, false,
                                                                src0, s1, dst, blend_color);
                        nir_def *df_rgb = eval_mtl_blend_factor(&b, bs.dst_rgb_blend, false,
                                                                src0, s1, dst, blend_color);
                        nir_def *sf_a = eval_mtl_blend_factor(&b, bs.src_alpha_blend, true,
                                                              src0, s1, dst, blend_color);
                        nir_def *df_a = eval_mtl_blend_factor(&b, bs.dst_alpha_blend, true,
                                                              src0, s1, dst, blend_color);
                        nir_def *rgb_out = apply_mtl_blend_op(&b, bs.rgb_blend_op, src0, dst, sf_rgb, df_rgb);
                        nir_def *a_out = apply_mtl_blend_op(&b, bs.alpha_blend_op, src0, dst, sf_a, df_a);
                        res = nir_vec4(&b, nir_channel(&b, rgb_out, 0), nir_channel(&b, rgb_out, 1),
                                       nir_channel(&b, rgb_out, 2), nir_channel(&b, a_out, 3));
                    }

                    if (wmask != kMtlWriteAll) {
                        nir_def *out_ch[4];
                        const uint8_t bits[4] = {kMtlWriteRed, kMtlWriteGreen, kMtlWriteBlue, kMtlWriteAlpha};
                        for (unsigned c = 0; c < 4; ++c) {
                            out_ch[c] = (wmask & bits[c]) ? nir_channel(&b, res, c)
                                                          : nir_channel(&b, dst, c);
                        }
                        res = nir_vec(&b, out_ch, 4);
                    }

                    emit_uav_rt_store(&b, rt, mtl_fmt, is_srgb, is_ms, coord4, sample_id, res);
                }

                nir_instr_remove(&st->instr);
                nir->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
                if (rt == 0u)
                    nir->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_COLOR);
                out_info.uav_color_outputs_written |= (1u << rt);
                changed = true;
            }

            if (dual_src_store) {
                nir_instr_remove(&dual_src_store->instr);
                nir->info.outputs_written &= ~BITFIELD64_BIT(FRAG_RESULT_DUAL_SRC_BLEND);
                changed = true;
            }
            if (any_blend_or_pack)
                out_info.uses_shader_side_blend = true;
        }
    }

    // 3. Ensure ordered Pixel Interlock intrinsics bracket the critical section when ROG or
    //    same-draw FB fetch is active.
    if (need_interlock) {
        nir->info.fs.pixel_interlock_ordered = true;
        bool has_begin = false;
        bool has_end = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
                if (op == nir_intrinsic_begin_invocation_interlock)
                    has_begin = true;
                else if (op == nir_intrinsic_end_invocation_interlock)
                    has_end = true;
            }
        }
        if (!has_begin) {
            b.cursor = nir_before_impl(impl);
            nir_begin_invocation_interlock(&b);
            changed = true;
        }
        if (!has_end) {
            b.cursor = nir_after_block_before_jump(nir_impl_last_block(impl));
            nir_end_invocation_interlock(&b);
            changed = true;
        }
    }

    if (changed)
        nir_progress(true, impl, nir_metadata_control_flow);
    return changed;
}

} // namespace nm::intel
