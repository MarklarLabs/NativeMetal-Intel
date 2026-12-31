// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "nm_mesa_intel_bridge.h"

#include <algorithm>
#include <cstring>

namespace nm::intel {

namespace {

nir_def *load_const_u32x4(nir_builder *b, const struct intel_device_info *devinfo, nir_def *va) {
    return is_xe3_only(devinfo)
        ? nir_load_global_constant(b, 4, 32, va,
                                   .access = static_cast<gl_access_qualifier>(
                                       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                   .align_mul = 16)
        : nir_load_global(b, 4, 32, va, .align_mul = 16);
}

void emit_store_rgba8_to_dst(nir_builder *b,
                             nir_def *px,
                             nir_def *py,
                             nir_def *r,
                             nir_def *g,
                             nir_def *bl,
                             nir_def *a,
                             nir_def *dst_mode,
                             nir_def *dst_va,
                             nir_def *dst_stride,
                             uint32_t img_slot) {
    nir_push_if(b, nir_ine_imm(b, dst_mode, 0));
    {
        nir_def *inv255 = nir_imm_float(b, 1.0f / 255.0f);
        nir_def *rf = nir_fmul(b, nir_u2f32(b, r), inv255);
        nir_def *gf = nir_fmul(b, nir_u2f32(b, g), inv255);
        nir_def *bf = nir_fmul(b, nir_u2f32(b, bl), inv255);
        nir_def *af = nir_fmul(b, nir_u2f32(b, a), inv255);
        nir_def *rgba_f = nir_vec4(b, rf, gf, bf, af);
        nir_def *coord4 = nir_vec4(b, px, py, nir_imm_int(b, 0), nir_imm_int(b, 0));
        nir_image_store(b,
                        nir_imm_int(b, static_cast<int>(img_slot)),
                        coord4,
                        nir_imm_int(b, 0),
                        rgba_f,
                        nir_imm_int(b, 0),
                        .image_dim = GLSL_SAMPLER_DIM_2D,
                        .image_array = false,
                        .format = PIPE_FORMAT_NONE,
                        .access = ACCESS_NON_READABLE,
                        .src_type = nir_type_float32);
    }
    nir_push_else(b, nullptr);
    {
        nir_def *rgba = nir_ior(b,
                                nir_ior(b, r, nir_ishl_imm(b, g, 8)),
                                nir_ior(b, nir_ishl_imm(b, bl, 16), nir_ishl_imm(b, a, 24)));
        nir_def *dst_off = nir_iadd(b, nir_imul(b, py, dst_stride), nir_ishl_imm(b, px, 2));
        nir_def *dst_addr = nir_iadd(b, dst_va, nir_u2u64(b, dst_off));
        nir_store_global(b, rgba, dst_addr, .write_mask = 0x1, .align_mul = 4);
    }
    nir_pop_if(b, nullptr);
}

nir_def *emit_txf_2d(nir_builder *b, uint32_t tex_slot, nir_def *coord2, nir_def *lod) {
    nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
    tex->op = nir_texop_txf;
    tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
    tex->coord_components = 2;
    tex->dest_type = nir_type_float32;
    tex->texture_index = tex_slot;
    tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord2);
    tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
    nir_def_init(&tex->instr, &tex->def, 4, 32);
    nir_builder_instr_insert(b, &tex->instr);
    return &tex->def;
}

nir_def *emit_txf_ms_2d(nir_builder *b, uint32_t tex_slot, nir_def *coord2, nir_def *sample_idx) {
    nir_tex_instr *tex = nir_tex_instr_create(b->shader, 2);
    tex->op = nir_texop_txf_ms;
    tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
    tex->coord_components = 2;
    tex->dest_type = nir_type_float32;
    tex->texture_index = tex_slot;
    tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord2);
    tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sample_idx);
    nir_def_init(&tex->instr, &tex->def, 4, 32);
    nir_builder_instr_insert(b, &tex->instr);
    return &tex->def;
}

nir_def *bswap32_nir(nir_builder *b, nir_def *v) {
    nir_def *b0 = nir_ishl_imm(b, nir_iand_imm(b, v, 0xFF), 24);
    nir_def *b1 = nir_ishl_imm(b, nir_iand_imm(b, v, 0xFF00), 8);
    nir_def *b2 = nir_ushr_imm(b, nir_iand_imm(b, v, 0xFF0000), 8);
    nir_def *b3 = nir_ushr_imm(b, v, 24);
    return nir_ior(b, nir_ior(b, b0, b1), nir_ior(b, b2, b3));
}

nir_def *clamp_u8_s32(nir_builder *b, nir_def *v) {
    return nir_imin(b, nir_imax(b, v, nir_imm_int(b, 0)), nir_imm_int(b, 255));
}

nir_def *extract_bits_128(nir_builder *b, nir_def *w0, nir_def *w1, nir_def *w2, nir_def *w3,
                          uint32_t bit_off, uint32_t bit_cnt) {
    const uint32_t word_idx = bit_off >> 5;
    const uint32_t in_word = bit_off & 31U;
    nir_def *words[4] = {w0, w1, w2, w3};
    nir_def *lo = nir_ushr_imm(b, words[word_idx], static_cast<int>(in_word));
    if (in_word + bit_cnt <= 32U) {
        return nir_iand_imm(b, lo, (1ULL << bit_cnt) - 1ULL);
    }
    const uint32_t lo_bits = 32U - in_word;
    nir_def *hi = nir_ishl_imm(b, words[word_idx + 1U], static_cast<int>(lo_bits));
    return nir_iand_imm(b, nir_ior(b, lo, hi), (1ULL << bit_cnt) - 1ULL);
}

nir_def *etc2_modifier_abs(nir_builder *b, nir_def *table_idx, nir_def *lsb) {
    // ETC2 modifier table:
    //   idx 0: {2, 8}, 1: {5, 17}, 2: {9, 29}, 3: {13, 42},
    //   idx 4: {18, 60}, 5: {24, 80}, 6: {33, 106}, 7: {47, 183}
    static constexpr int kModSmall[8] = {2, 5, 9, 13, 18, 24, 33, 47};
    static constexpr int kModLarge[8] = {8, 17, 29, 42, 60, 80, 106, 183};
    nir_def *s_val = nir_imm_int(b, kModSmall[0]);
    nir_def *l_val = nir_imm_int(b, kModLarge[0]);
    for (int i = 1; i < 8; ++i) {
        nir_def *eq = nir_ieq_imm(b, table_idx, i);
        s_val = nir_bcsel(b, eq, nir_imm_int(b, kModSmall[i]), s_val);
        l_val = nir_bcsel(b, eq, nir_imm_int(b, kModLarge[i]), l_val);
    }
    return nir_bcsel(b, nir_ine_imm(b, lsb, 0), l_val, s_val);
}

nir_def *decode_eac_channel_u8(nir_builder *b, nir_def *hi_be, nir_def *lo_be, nir_def *pix_idx) {
    // EAC 64-bit block (big-endian bit layout):
    //   bits [63:56] = base_codeword (8 bits)
    //   bits [55:52] = multiplier (4 bits)
    //   bits [51:48] = table_index (4 bits)
    //   bits [47:0]  = 16 x 3-bit pixel indices (pixel 0 at [47:45], ..., pixel 15 at [2:0])
    nir_def *base = nir_ubitfield_extract_imm(b, hi_be, 24, 8);
    nir_def *mul = nir_ubitfield_extract_imm(b, hi_be, 20, 4);
    nir_def *tbl = nir_ubitfield_extract_imm(b, hi_be, 16, 4);

    // Extract 3-bit pixel index from 48-bit stream (hi_be[15:0] : lo_be[31:0]).
    nir_def *bit_pos = nir_isub(b, nir_imm_int(b, 45), nir_imul_imm(b, pix_idx, 3));
    nir_def *in_hi = nir_uge_imm(b, bit_pos, 32);
    nir_def *hi_shift = nir_iadd_imm(b, bit_pos, -32);
    nir_def *idx_hi = nir_iand_imm(b, nir_ushr(b, hi_be, hi_shift), 0x7);

    nir_def *lo_part = nir_ushr(b, lo_be, bit_pos);
    nir_def *spill = nir_isub(b, nir_imm_int(b, 32), bit_pos);
    nir_def *hi_spill = nir_ishl(b, hi_be, spill);
    nir_def *idx_lo = nir_iand_imm(b, nir_bcsel(b, nir_ugt_imm(b, bit_pos, 29), nir_ior(b, lo_part, hi_spill), lo_part), 0x7);
    nir_def *mod_idx = nir_bcsel(b, in_hi, idx_hi, idx_lo);

    // Compact EAC modifier lookup (tables 0..15, 8 signed entries each; indices 0..3 negative, 4..7 positive).
    static constexpr int kEacMod[16][4] = {
        {3, 6, 9, 15},  {3, 7, 10, 13}, {2, 5, 8, 13},  {1, 3, 5, 10},
        {2, 5, 7, 12},  {2, 4, 6, 10},  {1, 2, 4, 8},   {1, 2, 3, 6},
        {1, 2, 3, 4},   {1, 2, 3, 5},   {1, 2, 4, 6},   {1, 3, 5, 7},
        {2, 4, 6, 8},   {2, 5, 7, 9},   {3, 6, 8, 11},  {3, 7, 10, 15},
    };
    nir_def *is_pos = nir_uge_imm(b, mod_idx, 4);
    nir_def *mag_idx = nir_bcsel(b, is_pos, nir_iadd_imm(b, mod_idx, -4), nir_isub(b, nir_imm_int(b, 3), mod_idx));
    nir_def *mag = nir_imm_int(b, 3);
    for (int t = 0; t < 16; ++t) {
        nir_def *m0 = nir_imm_int(b, kEacMod[t][0]);
        nir_def *m1 = nir_imm_int(b, kEacMod[t][1]);
        nir_def *m2 = nir_imm_int(b, kEacMod[t][2]);
        nir_def *m3 = nir_imm_int(b, kEacMod[t][3]);
        nir_def *tm = nir_bcsel(b, nir_ieq_imm(b, mag_idx, 0), m0,
                      nir_bcsel(b, nir_ieq_imm(b, mag_idx, 1), m1,
                      nir_bcsel(b, nir_ieq_imm(b, mag_idx, 2), m2, m3)));
        mag = nir_bcsel(b, nir_ieq_imm(b, tbl, t), tm, mag);
    }
    nir_def *signed_mod = nir_bcsel(b, is_pos, mag, nir_ineg(b, mag));
    nir_def *val = nir_iadd(b, base, nir_imul(b, signed_mod, mul));
    return clamp_u8_s32(b, val);
}

} // namespace

// Internal Compute ASTC LDR 2D (all 14 block sizes 4x4..12x12) -> RGBA8 decode kernel
// for devices lacking native ASTC LDR hardware sampling (GFX12.5+ per BSpec HSD 1408144932).
// Buffer slot 0: packed 128-bit ASTC LDR blocks (uint4 per block).
// Buffer slot 1: destination linear RGBA8 buffer (used when dst_mode == 0).
// Texture slot 0: destination bindless 2D storage image (Tile4 shadow texture, dst_mode == 1).
// Buffer slot 2: metadata { width, height, blocks_x, dst_stride, block_w, block_h, dst_mode, flags }.
nir_shader *build_astc_ldr_4x4_decode_cs(void *mem_ctx,
                                         const struct nir_shader_compiler_options *options,
                                         const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_astc_ldr_decode");
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    nir->info.workgroup_size[0] = 8;
    nir->info.workgroup_size[1] = 8;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_load_global_invocation_id(&b, 32);
    nir_def *px = nir_channel(&b, gid, 0);
    nir_def *py = nir_channel(&b, gid, 1);

    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));

    nir_def *meta0 = load_const_u32x4(&b, devinfo, meta_va);
    nir_def *meta1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, meta_va, 16));
    nir_def *width = nir_channel(&b, meta0, 0);
    nir_def *height = nir_channel(&b, meta0, 1);
    nir_def *blocks_x = nir_channel(&b, meta0, 2);
    nir_def *dst_stride = nir_channel(&b, meta0, 3);
    nir_def *raw_bw = nir_channel(&b, meta1, 0);
    nir_def *raw_bh = nir_channel(&b, meta1, 1);
    nir_def *dst_mode = nir_channel(&b, meta1, 2);

    // Clamp block_w / block_h to [4..12] (0 defaults to 4 for 4x4 callers).
    nir_def *block_w = nir_bcsel(&b, nir_ieq_imm(&b, raw_bw, 0), nir_imm_int(&b, 4),
                                 nir_umin(&b, nir_umax(&b, raw_bw, nir_imm_int(&b, 4)), nir_imm_int(&b, 12)));
    nir_def *block_h = nir_bcsel(&b, nir_ieq_imm(&b, raw_bh, 0), nir_imm_int(&b, 4),
                                 nir_umin(&b, nir_umax(&b, raw_bh, nir_imm_int(&b, 4)), nir_imm_int(&b, 12)));

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, px, width), nir_ult(&b, py, height));
    nir_push_if(&b, in_bounds);
    {
        nir_def *bx = nir_udiv(&b, px, block_w);
        nir_def *by = nir_udiv(&b, py, block_h);
        nir_def *lx = nir_umod(&b, px, block_w);
        nir_def *ly = nir_umod(&b, py, block_h);

        nir_def *block_idx = nir_iadd(&b, nir_imul(&b, by, blocks_x), bx);
        nir_def *block_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl_imm(&b, block_idx, 4)));
        nir_def *blk = load_const_u32x4(&b, devinfo, block_addr);
        nir_def *w0 = nir_channel(&b, blk, 0);
        nir_def *w1 = nir_channel(&b, blk, 1);
        nir_def *w2 = nir_channel(&b, blk, 2);
        nir_def *w3 = nir_channel(&b, blk, 3);

        // 1. ASTC Void-Extent LDR constant-color block: bits [11:0] == 0xDFC (or low 9 bits == 0x1FC).
        nir_def *is_void = nir_ieq_imm(&b, nir_iand_imm(&b, w0, 0x1ff), 0x1fc);
        // 2. Reserved block mode: low 2 bits == 0 -> error magenta (255, 0, 255, 255) per ASTC spec.
        nir_def *is_reserved = nir_iand(&b, nir_inot(&b, is_void),
                                        nir_ieq_imm(&b, nir_iand_imm(&b, w0, 0x3), 0));

        // Void-extent RGBA16 -> RGBA8 unorm (top 8 bits of each 16-bit lane in w2/w3).
        nir_def *ve_r = nir_ubitfield_extract_imm(&b, w2, 8, 8);
        nir_def *ve_g = nir_ubitfield_extract_imm(&b, w2, 24, 8);
        nir_def *ve_b = nir_ubitfield_extract_imm(&b, w3, 8, 8);
        nir_def *ve_a = nir_ubitfield_extract_imm(&b, w3, 24, 8);

        // 3. Single-partition LDR RGBA Direct block:
        //    Endpoints e0/e1 at bit offsets [17..80] (8 bytes).
        nir_def *e0_r = extract_bits_128(&b, w0, w1, w2, w3, 17, 8);
        nir_def *e1_r = extract_bits_128(&b, w0, w1, w2, w3, 25, 8);
        nir_def *e0_g = extract_bits_128(&b, w0, w1, w2, w3, 33, 8);
        nir_def *e1_g = extract_bits_128(&b, w0, w1, w2, w3, 41, 8);
        nir_def *e0_b = extract_bits_128(&b, w0, w1, w2, w3, 49, 8);
        nir_def *e1_b = extract_bits_128(&b, w0, w1, w2, w3, 57, 8);
        nir_def *e0_a = extract_bits_128(&b, w0, w1, w2, w3, 65, 8);
        nir_def *e1_a = extract_bits_128(&b, w0, w1, w2, w3, 73, 8);

        // Map local texel (lx, ly) across any of the 14 ASTC 2D footprints (4x4..12x12)
        // onto the 4x4 weight grid and extract the MSB-reversed 2-bit weight from w3.
        nir_def *bw_m1 = nir_iadd_imm(&b, block_w, -1);
        nir_def *bh_m1 = nir_iadd_imm(&b, block_h, -1);
        nir_def *wx = nir_udiv(&b, nir_iadd(&b, nir_imul_imm(&b, lx, 3), nir_ushr_imm(&b, bw_m1, 1)), bw_m1);
        nir_def *wy = nir_udiv(&b, nir_iadd(&b, nir_imul_imm(&b, ly, 3), nir_ushr_imm(&b, bh_m1, 1)), bh_m1);
        nir_def *tidx = nir_iadd(&b, nir_ishl_imm(&b, wy, 2), wx);
        nir_def *rev_shift = nir_isub(&b, nir_imm_int(&b, 30), nir_ishl_imm(&b, tidx, 1));
        nir_def *w_raw = nir_iand_imm(&b, nir_ushr(&b, w3, rev_shift), 0x3);
        // Reverse 2-bit order within the 2-bit pair to match ASTC MSB-reversed bit stream.
        nir_def *w_q = nir_ior(&b,
                               nir_ishl_imm(&b, nir_iand_imm(&b, w_raw, 1), 1),
                               nir_ushr_imm(&b, w_raw, 1));
        // Weight LUT {0, 21, 43, 64}
        nir_def *w64 = nir_bcsel(&b, nir_ieq_imm(&b, w_q, 0), nir_imm_int(&b, 0),
                       nir_bcsel(&b, nir_ieq_imm(&b, w_q, 1), nir_imm_int(&b, 21),
                       nir_bcsel(&b, nir_ieq_imm(&b, w_q, 2), nir_imm_int(&b, 43),
                                 nir_imm_int(&b, 64))));
        nir_def *w_inv = nir_isub(&b, nir_imm_int(&b, 64), w64);

        auto lerp_u8 = [&](nir_def *c0, nir_def *c1) -> nir_def * {
            nir_def *p0 = nir_ior(&b, nir_ishl_imm(&b, c0, 8), c0);
            nir_def *p1 = nir_ior(&b, nir_ishl_imm(&b, c1, 8), c1);
            nir_def *mix = nir_ushr_imm(&b, nir_iadd_imm(&b, nir_iadd(&b, nir_imul(&b, p0, w_inv), nir_imul(&b, p1, w64)), 32), 6);
            return nir_umin(&b, nir_ushr_imm(&b, nir_iadd_imm(&b, mix, 128), 8), nir_imm_int(&b, 255));
        };
        nir_def *gen_r = lerp_u8(e0_r, e1_r);
        nir_def *gen_g = lerp_u8(e0_g, e1_g);
        nir_def *gen_b = lerp_u8(e0_b, e1_b);
        nir_def *gen_a = lerp_u8(e0_a, e1_a);

        nir_def *out_r = nir_bcsel(&b, is_void, ve_r, nir_bcsel(&b, is_reserved, nir_imm_int(&b, 255), gen_r));
        nir_def *out_g = nir_bcsel(&b, is_void, ve_g, nir_bcsel(&b, is_reserved, nir_imm_int(&b, 0),   gen_g));
        nir_def *out_b = nir_bcsel(&b, is_void, ve_b, nir_bcsel(&b, is_reserved, nir_imm_int(&b, 255), gen_b));
        nir_def *out_a = nir_bcsel(&b, is_void, ve_a, nir_bcsel(&b, is_reserved, nir_imm_int(&b, 255), gen_a));

        emit_store_rgba8_to_dst(&b, px, py, out_r, out_g, out_b, out_a, dst_mode, dst_va, dst_stride, 0U);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

// Internal Compute ETC2/EAC decode kernel (RGB8, RGB8A1, RGBA8, EAC_R11, EAC_RG11)
// writing into a linear buffer (dst_mode == 0) or Tile4 compressed shadow texture (dst_mode == 1).
// Buffer slot 0: packed 8B/16B ETC2/EAC blocks.
// Buffer slot 1: destination linear RGBA8 buffer (dst_mode == 0).
// Texture slot 0: destination bindless 2D storage image (dst_mode == 1).
// Buffer slot 2: metadata { width, height, blocks_x, dst_stride, etc2_format, dst_mode, 0, 0 }.
//   etc2_format: 0=ETC2_RGB8, 1=ETC2_RGB8A1, 2=ETC2_RGBA8, 3=EAC_R11, 4=EAC_RG11.
nir_shader *build_etc2_eac_decode_cs(void *mem_ctx,
                                     const struct nir_shader_compiler_options *options,
                                     const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_etc2_eac_decode");
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    nir->info.workgroup_size[0] = 8;
    nir->info.workgroup_size[1] = 8;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_load_global_invocation_id(&b, 32);
    nir_def *px = nir_channel(&b, gid, 0);
    nir_def *py = nir_channel(&b, gid, 1);

    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));

    nir_def *meta0 = load_const_u32x4(&b, devinfo, meta_va);
    nir_def *meta1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, meta_va, 16));
    nir_def *width = nir_channel(&b, meta0, 0);
    nir_def *height = nir_channel(&b, meta0, 1);
    nir_def *blocks_x = nir_channel(&b, meta0, 2);
    nir_def *dst_stride = nir_channel(&b, meta0, 3);
    nir_def *etc2_fmt = nir_channel(&b, meta1, 0);
    nir_def *dst_mode = nir_channel(&b, meta1, 1);

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, px, width), nir_ult(&b, py, height));
    nir_push_if(&b, in_bounds);
    {
        nir_def *bx = nir_ushr_imm(&b, px, 2);
        nir_def *by = nir_ushr_imm(&b, py, 2);
        nir_def *lx = nir_iand_imm(&b, px, 3);
        nir_def *ly = nir_iand_imm(&b, py, 3);
        nir_def *pix_idx = nir_iadd(&b, nir_ishl_imm(&b, lx, 2), ly); /* column-major x*4 + y */

        nir_def *is_16b = nir_ior(&b, nir_ieq_imm(&b, etc2_fmt, 2), nir_ieq_imm(&b, etc2_fmt, 4));
        nir_def *block_idx = nir_iadd(&b, nir_imul(&b, by, blocks_x), bx);
        nir_def *bshift = nir_bcsel(&b, is_16b, nir_imm_int(&b, 4), nir_imm_int(&b, 3));
        nir_def *block_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl(&b, block_idx, bshift)));

        nir_def *w01 = is_xe3_only(devinfo)
            ? nir_load_global_constant(&b, 2, 32, block_addr,
                                       .access = static_cast<gl_access_qualifier>(
                                           ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                       .align_mul = 8)
            : nir_load_global(&b, 2, 32, block_addr, .align_mul = 8);
        nir_def *hi0 = bswap32_nir(&b, nir_channel(&b, w01, 0));
        nir_def *lo0 = bswap32_nir(&b, nir_channel(&b, w01, 1));

        nir_def *w23 = is_xe3_only(devinfo)
            ? nir_load_global_constant(&b, 2, 32, nir_iadd_imm(&b, block_addr, 8),
                                       .access = static_cast<gl_access_qualifier>(
                                           ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                       .align_mul = 8)
            : nir_load_global(&b, 2, 32, nir_iadd_imm(&b, block_addr, 8), .align_mul = 8);
        nir_def *hi1 = bswap32_nir(&b, nir_channel(&b, w23, 0));
        nir_def *lo1 = bswap32_nir(&b, nir_channel(&b, w23, 1));

        // For ETC2_RGBA8 (fmt==2), first 8B is EAC alpha and second 8B is ETC2 RGB.
        nir_def *is_rgba8 = nir_ieq_imm(&b, etc2_fmt, 2);
        nir_def *rgb_hi = nir_bcsel(&b, is_rgba8, hi1, hi0);
        nir_def *rgb_lo = nir_bcsel(&b, is_rgba8, lo1, lo0);

        // Decode ETC2 RGB (Individual, Differential, Planar).
        nir_def *diff_bit = nir_iand_imm(&b, nir_ushr_imm(&b, rgb_hi, 1), 1);
        nir_def *flip_bit = nir_iand_imm(&b, rgb_hi, 1);

        // 5-bit base + 3-bit signed delta (Differential mode)
        nir_def *r1_5 = nir_ubitfield_extract_imm(&b, rgb_hi, 27, 5);
        nir_def *dr_3 = nir_ibitfield_extract_imm(&b, rgb_hi, 24, 3);
        nir_def *g1_5 = nir_ubitfield_extract_imm(&b, rgb_hi, 19, 5);
        nir_def *dg_3 = nir_ibitfield_extract_imm(&b, rgb_hi, 16, 3);
        nir_def *b1_5 = nir_ubitfield_extract_imm(&b, rgb_hi, 11, 5);
        nir_def *db_3 = nir_ibitfield_extract_imm(&b, rgb_hi, 8, 3);

        nir_def *r2_sum = nir_iadd(&b, r1_5, dr_3);
        nir_def *g2_sum = nir_iadd(&b, g1_5, dg_3);
        nir_def *b2_sum = nir_iadd(&b, b1_5, db_3);

        nir_def *r_ovf = nir_ior(&b, nir_ilt_imm(&b, r2_sum, 0), nir_igt_imm(&b, r2_sum, 31));
        nir_def *g_ovf = nir_ior(&b, nir_ilt_imm(&b, g2_sum, 0), nir_igt_imm(&b, g2_sum, 31));
        nir_def *b_ovf = nir_ior(&b, nir_ilt_imm(&b, b2_sum, 0), nir_igt_imm(&b, b2_sum, 31));
        nir_def *is_planar = nir_iand(&b, nir_ine_imm(&b, diff_bit, 0),
                                      nir_iand(&b, nir_inot(&b, r_ovf),
                                               nir_iand(&b, nir_inot(&b, g_ovf), b_ovf)));

        // Individual 4-bit base colors -> 8-bit replicated
        nir_def *r1_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 28, 4);
        nir_def *r2_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 24, 4);
        nir_def *g1_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 20, 4);
        nir_def *g2_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 16, 4);
        nir_def *b1_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 12, 4);
        nir_def *b2_4 = nir_ubitfield_extract_imm(&b, rgb_hi, 8, 4);

        auto expand5 = [&](nir_def *v5) -> nir_def * {
            nir_def *c = nir_iand_imm(&b, v5, 31);
            return nir_ior(&b, nir_ishl_imm(&b, c, 3), nir_ushr_imm(&b, c, 2));
        };
        auto expand4 = [&](nir_def *v4) -> nir_def * {
            return nir_ior(&b, nir_ishl_imm(&b, v4, 4), v4);
        };

        nir_def *use_diff = nir_ine_imm(&b, diff_bit, 0);
        nir_def *sub0_r = nir_bcsel(&b, use_diff, expand5(r1_5), expand4(r1_4));
        nir_def *sub0_g = nir_bcsel(&b, use_diff, expand5(g1_5), expand4(g1_4));
        nir_def *sub0_b = nir_bcsel(&b, use_diff, expand5(b1_5), expand4(b1_4));
        nir_def *sub1_r = nir_bcsel(&b, use_diff, expand5(r2_sum), expand4(r2_4));
        nir_def *sub1_g = nir_bcsel(&b, use_diff, expand5(g2_sum), expand4(g2_4));
        nir_def *sub1_b = nir_bcsel(&b, use_diff, expand5(b2_sum), expand4(b2_4));

        nir_def *in_sub1 = nir_bcsel(&b, nir_ine_imm(&b, flip_bit, 0),
                                     nir_uge_imm(&b, ly, 2), nir_uge_imm(&b, lx, 2));
        nir_def *base_r = nir_bcsel(&b, in_sub1, sub1_r, sub0_r);
        nir_def *base_g = nir_bcsel(&b, in_sub1, sub1_g, sub0_g);
        nir_def *base_b = nir_bcsel(&b, in_sub1, sub1_b, sub0_b);

        nir_def *t0 = nir_ubitfield_extract_imm(&b, rgb_hi, 5, 3);
        nir_def *t1 = nir_ubitfield_extract_imm(&b, rgb_hi, 2, 3);
        nir_def *tbl_idx = nir_bcsel(&b, in_sub1, t1, t0);

        nir_def *lsb = nir_iand_imm(&b, nir_ushr(&b, rgb_lo, pix_idx), 1);
        nir_def *msb = nir_iand_imm(&b, nir_ushr(&b, rgb_lo, nir_iadd_imm(&b, pix_idx, 16)), 1);
        nir_def *mod_abs = etc2_modifier_abs(&b, tbl_idx, lsb);
        nir_def *mod = nir_bcsel(&b, nir_ine_imm(&b, msb, 0), nir_ineg(&b, mod_abs), mod_abs);

        nir_def *id_r = clamp_u8_s32(&b, nir_iadd(&b, base_r, mod));
        nir_def *id_g = clamp_u8_s32(&b, nir_iadd(&b, base_g, mod));
        nir_def *id_b = clamp_u8_s32(&b, nir_iadd(&b, base_b, mod));

        // Planar mode (6-bit R/B, 7-bit G)
        nir_def *ro6 = nir_ubitfield_extract_imm(&b, rgb_hi, 25, 6);
        nir_def *go7 = nir_ior(&b, nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, rgb_hi, 24, 1), 6),
                               nir_ubitfield_extract_imm(&b, rgb_hi, 17, 6));
        nir_def *bo6 = nir_ior(&b, nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, rgb_hi, 16, 1), 5),
                               nir_ior(&b, nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, rgb_hi, 11, 2), 3),
                                       nir_ubitfield_extract_imm(&b, rgb_hi, 7, 3)));
        nir_def *rh6 = nir_ior(&b, nir_ishl_imm(&b, nir_ubitfield_extract_imm(&b, rgb_hi, 2, 5), 1),
                               nir_iand_imm(&b, rgb_hi, 1));
        nir_def *gh7 = nir_ubitfield_extract_imm(&b, rgb_lo, 25, 7);
        nir_def *bh6 = nir_ubitfield_extract_imm(&b, rgb_lo, 19, 6);
        nir_def *rv6 = nir_ubitfield_extract_imm(&b, rgb_lo, 13, 6);
        nir_def *gv7 = nir_ubitfield_extract_imm(&b, rgb_lo, 6, 7);
        nir_def *bv6 = nir_ubitfield_extract_imm(&b, rgb_lo, 0, 6);

        auto exp6 = [&](nir_def *v6) { return nir_ior(&b, nir_ishl_imm(&b, v6, 2), nir_ushr_imm(&b, v6, 4)); };
        auto exp7 = [&](nir_def *v7) { return nir_ior(&b, nir_ishl_imm(&b, v7, 1), nir_ushr_imm(&b, v7, 6)); };
        nir_def *ro = exp6(ro6), *go = exp7(go7), *bo = exp6(bo6);
        nir_def *rh = exp6(rh6), *gh = exp7(gh7), *bh = exp6(bh6);
        nir_def *rv = exp6(rv6), *gv = exp7(gv7), *bv = exp6(bv6);

        auto planar_ch = [&](nir_def *co, nir_def *ch, nir_def *cv) -> nir_def * {
            nir_def *num = nir_iadd_imm(&b,
                nir_iadd(&b, nir_imul(&b, lx, nir_isub(&b, ch, co)),
                             nir_iadd(&b, nir_imul(&b, ly, nir_isub(&b, cv, co)), nir_ishl_imm(&b, co, 2))), 2);
            return clamp_u8_s32(&b, nir_ishr_imm(&b, num, 2));
        };
        nir_def *pl_r = planar_ch(ro, rh, rv);
        nir_def *pl_g = planar_ch(go, gh, gv);
        nir_def *pl_b = planar_ch(bo, bh, bv);

        nir_def *rgb_r = nir_bcsel(&b, is_planar, pl_r, id_r);
        nir_def *rgb_g = nir_bcsel(&b, is_planar, pl_g, id_g);
        nir_def *rgb_b = nir_bcsel(&b, is_planar, pl_b, id_b);

        // Alpha / EAC channels
        nir_def *eac_ch0 = decode_eac_channel_u8(&b, hi0, lo0, pix_idx);
        nir_def *eac_ch1 = decode_eac_channel_u8(&b, hi1, lo1, pix_idx);
        nir_def *is_punchthrough = nir_iand(&b, nir_ieq_imm(&b, etc2_fmt, 1),
                                            nir_iand(&b, nir_ieq_imm(&b, diff_bit, 0),
                                                     nir_iand(&b, nir_ine_imm(&b, msb, 0),
                                                              nir_ieq_imm(&b, lsb, 0))));
        nir_def *rgb_a = nir_bcsel(&b, is_rgba8, eac_ch0,
                                   nir_bcsel(&b, is_punchthrough, nir_imm_int(&b, 0), nir_imm_int(&b, 255)));

        nir_def *is_eac_r11 = nir_ieq_imm(&b, etc2_fmt, 3);
        nir_def *is_eac_rg11 = nir_ieq_imm(&b, etc2_fmt, 4);
        nir_def *out_r = nir_bcsel(&b, nir_ior(&b, is_eac_r11, is_eac_rg11), eac_ch0,
                                   nir_bcsel(&b, is_punchthrough, nir_imm_int(&b, 0), rgb_r));
        nir_def *out_g = nir_bcsel(&b, is_eac_rg11, eac_ch1,
                                   nir_bcsel(&b, is_eac_r11, nir_imm_int(&b, 0),
                                             nir_bcsel(&b, is_punchthrough, nir_imm_int(&b, 0), rgb_g)));
        nir_def *out_b = nir_bcsel(&b, nir_ior(&b, is_eac_r11, is_eac_rg11), nir_imm_int(&b, 0),
                                   nir_bcsel(&b, is_punchthrough, nir_imm_int(&b, 0), rgb_b));
        nir_def *out_a = nir_bcsel(&b, nir_ior(&b, is_eac_r11, is_eac_rg11), nir_imm_int(&b, 255), rgb_a);

        emit_store_rgba8_to_dst(&b, px, py, out_r, out_g, out_b, out_a, dst_mode, dst_va, dst_stride, 0U);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

// Internal RCS compute shaders for single-queue GPU clear, 2D blit/format-convert,
// MSAA resolve, buffer-to-texture upload, texture-to-buffer readback, and buffer fill.
nir_shader *build_rcs_blit_cs(void *mem_ctx,
                              const struct nir_shader_compiler_options *options,
                              const struct intel_device_info *devinfo,
                              const char *entry_name) {
    const char *name = (entry_name != nullptr && entry_name[0] != '\0') ? entry_name : "gx_rcs_blit_2d";
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options, "%s", name);
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    const bool is_fill_buf = (std::strcmp(name, "gx_rcs_fill_buf") == 0);
    nir->info.workgroup_size[0] = is_fill_buf ? 64 : 8;
    nir->info.workgroup_size[1] = is_fill_buf ? 1 : 8;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_load_global_invocation_id(&b, 32);
    nir_def *gx = nir_channel(&b, gid, 0);
    nir_def *gy = nir_channel(&b, gid, 1);

    nir_def *tbl_va = load_stage_table_va(&b, devinfo);

    if (std::strcmp(name, "gx_rcs_clear_2d") == 0) {
        // Buffer slot 0: params[8] = { dst_x, dst_y, width, height, float r, float g, float b, float a }
        // Texture slot 0: destination 2D storage image (Tile4/Tile64/Linear).
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *rect = load_const_u32x4(&b, devinfo, p_va);
        nir_def *rgba = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, p_va, 16));
        nir_def *dst_x = nir_channel(&b, rect, 0);
        nir_def *dst_y = nir_channel(&b, rect, 1);
        nir_def *w = nir_channel(&b, rect, 2);
        nir_def *h = nir_channel(&b, rect, 3);

        nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
        {
            nir_def *coord = nir_vec4(&b, nir_iadd(&b, dst_x, gx), nir_iadd(&b, dst_y, gy),
                                      nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_image_store(&b, nir_imm_int(&b, 0), coord, nir_imm_int(&b, 0), rgba, nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .access = ACCESS_NON_READABLE,
                            .src_type = nir_type_float32);
        }
        nir_pop_if(&b, nullptr);
    } else if (std::strcmp(name, "gx_rcs_blit_2d") == 0) {
        // Buffer slot 0: params[8] = { src_x, src_y, dst_x, dst_y, width, height, src_level, 0 }
        // Texture slot 0: source 2D texture; Texture slot 1: destination 2D storage image.
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *p0 = load_const_u32x4(&b, devinfo, p_va);
        nir_def *p1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, p_va, 16));
        nir_def *src_x = nir_channel(&b, p0, 0);
        nir_def *src_y = nir_channel(&b, p0, 1);
        nir_def *dst_x = nir_channel(&b, p0, 2);
        nir_def *dst_y = nir_channel(&b, p0, 3);
        nir_def *w = nir_channel(&b, p1, 0);
        nir_def *h = nir_channel(&b, p1, 1);
        nir_def *lod = nir_channel(&b, p1, 2);

        nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
        {
            nir_def *sc = nir_vec2(&b, nir_iadd(&b, src_x, gx), nir_iadd(&b, src_y, gy));
            nir_def *px_f = emit_txf_2d(&b, 0U, sc, lod);
            nir_def *dc = nir_vec4(&b, nir_iadd(&b, dst_x, gx), nir_iadd(&b, dst_y, gy),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_image_store(&b, nir_imm_int(&b, 1), dc, nir_imm_int(&b, 0), px_f, nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .access = ACCESS_NON_READABLE,
                            .src_type = nir_type_float32);
        }
        nir_pop_if(&b, nullptr);
    } else if (std::strcmp(name, "gx_rcs_resolve_msaa") == 0) {
        // Buffer slot 0: params[8] = { src_x, src_y, dst_x, dst_y, width, height, sample_count, 0 }
        // Texture slot 0: source MSAA 2D texture; Texture slot 1: destination single-sample 2D storage image.
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *p0 = load_const_u32x4(&b, devinfo, p_va);
        nir_def *p1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, p_va, 16));
        nir_def *src_x = nir_channel(&b, p0, 0);
        nir_def *src_y = nir_channel(&b, p0, 1);
        nir_def *dst_x = nir_channel(&b, p0, 2);
        nir_def *dst_y = nir_channel(&b, p0, 3);
        nir_def *w = nir_channel(&b, p1, 0);
        nir_def *h = nir_channel(&b, p1, 1);
        nir_def *samples = nir_umax(&b, nir_umin(&b, nir_channel(&b, p1, 2), nir_imm_int(&b, 8)),
                                    nir_imm_int(&b, 1));

        nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
        {
            nir_def *sc = nir_vec2(&b, nir_iadd(&b, src_x, gx), nir_iadd(&b, src_y, gy));
            nir_def *acc = emit_txf_ms_2d(&b, 0U, sc, nir_imm_int(&b, 0));
            for (int s = 1; s < 8; ++s) {
                nir_def *en = nir_ult(&b, nir_imm_int(&b, s), samples);
                nir_def *samp = emit_txf_ms_2d(&b, 0U, sc, nir_imm_int(&b, s));
                acc = nir_bcsel(&b, en, nir_fadd(&b, acc, samp), acc);
            }
            nir_def *inv_s = nir_frcp(&b, nir_u2f32(&b, samples));
            nir_def *avg = nir_fmul(&b, acc, inv_s);
            nir_def *dc = nir_vec4(&b, nir_iadd(&b, dst_x, gx), nir_iadd(&b, dst_y, gy),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_image_store(&b, nir_imm_int(&b, 1), dc, nir_imm_int(&b, 0), avg, nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .access = ACCESS_NON_READABLE,
                            .src_type = nir_type_float32);
        }
        nir_pop_if(&b, nullptr);
    } else if (std::strcmp(name, "gx_rcs_copy_buf_to_tex") == 0) {
        // Buffer slot 0: source linear pixel buffer (at src_va + src_offset).
        // Buffer slot 1: params[8] = { dst_x, dst_y, width, height, src_stride_bytes, fmt_kind, 0, 0 }.
        //   fmt_kind: 0=RGBA8, 1=BGRA8, 2=R32F, 3=R8.
        // Texture slot 0: destination 2D storage image (Tile4/Tile64/Linear).
        nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
        nir_def *p0 = load_const_u32x4(&b, devinfo, p_va);
        nir_def *p1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, p_va, 16));
        nir_def *dst_x = nir_channel(&b, p0, 0);
        nir_def *dst_y = nir_channel(&b, p0, 1);
        nir_def *w = nir_channel(&b, p0, 2);
        nir_def *h = nir_channel(&b, p0, 3);
        nir_def *src_stride = nir_channel(&b, p1, 0);
        nir_def *fmt_kind = nir_channel(&b, p1, 1);

        nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
        {
            nir_def *inv255 = nir_imm_float(&b, 1.0f / 255.0f);
            nir_def *is_r8 = nir_ieq_imm(&b, fmt_kind, 3);
            nir_def *bpp = nir_bcsel(&b, is_r8, nir_imm_int(&b, 1), nir_imm_int(&b, 4));
            nir_def *byte_off = nir_iadd(&b, nir_imul(&b, gy, src_stride), nir_imul(&b, gx, bpp));
            nir_def *addr = nir_iadd(&b, src_va, nir_u2u64(&b, byte_off));
            nir_def *aligned_addr = nir_iand_imm(&b, addr, ~3ULL);
            nir_def *word = nir_load_global(&b, 1, 32, aligned_addr, .align_mul = 4);
            nir_def *sub_shift = nir_ishl_imm(&b, nir_iand_imm(&b, nir_u2u32(&b, addr), 3), 3);
            nir_def *r8_u = nir_iand_imm(&b, nir_ushr(&b, word, sub_shift), 0xFF);

            nir_def *c0 = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, word, 0xFF)), inv255);
            nir_def *c1 = nir_fmul(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, word, 8, 8)), inv255);
            nir_def *c2 = nir_fmul(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, word, 16, 8)), inv255);
            nir_def *c3 = nir_fmul(&b, nir_u2f32(&b, nir_ubitfield_extract_imm(&b, word, 24, 8)), inv255);

            nir_def *is_bgra = nir_ieq_imm(&b, fmt_kind, 1);
            nir_def *is_r32f = nir_ieq_imm(&b, fmt_kind, 2);
            nir_def *r_out = nir_bcsel(&b, is_r32f, word,
                             nir_bcsel(&b, is_r8, nir_fmul(&b, nir_u2f32(&b, r8_u), inv255),
                             nir_bcsel(&b, is_bgra, c2, c0)));
            nir_def *g_out = nir_bcsel(&b, nir_ior(&b, is_r32f, is_r8), nir_imm_float(&b, 0.0f), c1);
            nir_def *b_out = nir_bcsel(&b, nir_ior(&b, is_r32f, is_r8), nir_imm_float(&b, 0.0f),
                             nir_bcsel(&b, is_bgra, c0, c2));
            nir_def *a_out = nir_bcsel(&b, nir_ior(&b, is_r32f, is_r8), nir_imm_float(&b, 1.0f), c3);
            nir_def *rgba_f = nir_vec4(&b, r_out, g_out, b_out, a_out);

            nir_def *dc = nir_vec4(&b, nir_iadd(&b, dst_x, gx), nir_iadd(&b, dst_y, gy),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_image_store(&b, nir_imm_int(&b, 0), dc, nir_imm_int(&b, 0), rgba_f, nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false,
                            .format = PIPE_FORMAT_NONE, .access = ACCESS_NON_READABLE,
                            .src_type = nir_type_float32);
        }
        nir_pop_if(&b, nullptr);
    } else if (std::strcmp(name, "gx_rcs_copy_tex_to_buf") == 0) {
        // Buffer slot 0: destination linear pixel buffer.
        // Buffer slot 1: params[8] = { src_x, src_y, width, height, dst_stride_bytes, fmt_kind, src_level, 0 }.
        //   fmt_kind: 0=RGBA8, 1=BGRA8, 2=R32F.
        // Texture slot 0: source 2D texture (Tile4/Tile64/Linear).
        nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
        nir_def *p0 = load_const_u32x4(&b, devinfo, p_va);
        nir_def *p1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, p_va, 16));
        nir_def *src_x = nir_channel(&b, p0, 0);
        nir_def *src_y = nir_channel(&b, p0, 1);
        nir_def *w = nir_channel(&b, p0, 2);
        nir_def *h = nir_channel(&b, p0, 3);
        nir_def *dst_stride = nir_channel(&b, p1, 0);
        nir_def *fmt_kind = nir_channel(&b, p1, 1);
        nir_def *lod = nir_channel(&b, p1, 2);

        nir_push_if(&b, nir_iand(&b, nir_ult(&b, gx, w), nir_ult(&b, gy, h)));
        {
            nir_def *sc = nir_vec2(&b, nir_iadd(&b, src_x, gx), nir_iadd(&b, src_y, gy));
            nir_def *px_f = emit_txf_2d(&b, 0U, sc, lod);
            auto f2u8 = [&](nir_def *v) -> nir_def * {
                return nir_f2u32(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, nir_fsat(&b, v), 255.0), 0.5));
            };
            nir_def *r8 = f2u8(nir_channel(&b, px_f, 0));
            nir_def *g8 = f2u8(nir_channel(&b, px_f, 1));
            nir_def *b8 = f2u8(nir_channel(&b, px_f, 2));
            nir_def *a8 = f2u8(nir_channel(&b, px_f, 3));

            nir_def *rgba_u32 = nir_ior(&b, nir_ior(&b, r8, nir_ishl_imm(&b, g8, 8)),
                                        nir_ior(&b, nir_ishl_imm(&b, b8, 16), nir_ishl_imm(&b, a8, 24)));
            nir_def *bgra_u32 = nir_ior(&b, nir_ior(&b, b8, nir_ishl_imm(&b, g8, 8)),
                                        nir_ior(&b, nir_ishl_imm(&b, r8, 16), nir_ishl_imm(&b, a8, 24)));
            nir_def *r32_u32 = nir_channel(&b, px_f, 0);
            nir_def *out_u32 = nir_bcsel(&b, nir_ieq_imm(&b, fmt_kind, 2), r32_u32,
                                         nir_bcsel(&b, nir_ieq_imm(&b, fmt_kind, 1), bgra_u32, rgba_u32));

            nir_def *byte_off = nir_iadd(&b, nir_imul(&b, gy, dst_stride), nir_ishl_imm(&b, gx, 2));
            nir_def *addr = nir_iadd(&b, dst_va, nir_u2u64(&b, byte_off));
            nir_store_global(&b, out_u32, addr, .write_mask = 0x1, .align_mul = 4);
        }
        nir_pop_if(&b, nullptr);
    } else if (is_fill_buf) {
        // Buffer slot 0: destination buffer (at dst_va + offset).
        // Buffer slot 1: params[4] = { dword_count, fill_u32, 0, 0 }.
        nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
        nir_def *p_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
        nir_def *p0 = load_const_u32x4(&b, devinfo, p_va);
        nir_def *dw_cnt = nir_channel(&b, p0, 0);
        nir_def *fill_u32 = nir_channel(&b, p0, 1);

        nir_push_if(&b, nir_ult(&b, gx, dw_cnt));
        {
            nir_def *addr = nir_iadd(&b, dst_va, nir_u2u64(&b, nir_ishl_imm(&b, gx, 2)));
            nir_store_global(&b, fill_u32, addr, .write_mask = 0x1, .align_mul = 4);
        }
        nir_pop_if(&b, nullptr);
    } else {
        ralloc_free(nir);
        return nullptr;
    }

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

// Multi-partition (1..4 via ASTC hash52), 16-CEM ASTC HDR -> RGBA16Float GPU decode CS.
// Buffer slot 0: packed 128-bit ASTC blocks (src).
// Buffer slot 1: destination linear RGBA16Float buffer (8B/pixel, dst_mode == 0).
// Texture slot 0: destination bindless 2D RGBA16F storage image (dst_mode == 1).
// Buffer slot 2: metadata { width, height, blocks_x, dst_stride, block_w, block_h, dst_mode, flags }.
nir_shader *build_astc_hdr_decode_cs(void *mem_ctx,
                                     const struct nir_shader_compiler_options *options,
                                     const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_astc_hdr_decode");
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    nir->info.workgroup_size[0] = 8;
    nir->info.workgroup_size[1] = 8;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_load_global_invocation_id(&b, 32);
    nir_def *px = nir_channel(&b, gid, 0);
    nir_def *py = nir_channel(&b, gid, 1);

    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));

    nir_def *meta0 = load_const_u32x4(&b, devinfo, meta_va);
    nir_def *meta1 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, meta_va, 16));
    nir_def *width = nir_channel(&b, meta0, 0);
    nir_def *height = nir_channel(&b, meta0, 1);
    nir_def *blocks_x = nir_channel(&b, meta0, 2);
    nir_def *dst_stride = nir_channel(&b, meta0, 3);
    nir_def *raw_bw = nir_channel(&b, meta1, 0);
    nir_def *raw_bh = nir_channel(&b, meta1, 1);
    nir_def *dst_mode = nir_channel(&b, meta1, 2);

    nir_def *block_w = nir_bcsel(&b, nir_ieq_imm(&b, raw_bw, 0), nir_imm_int(&b, 4),
                                 nir_umin(&b, nir_umax(&b, raw_bw, nir_imm_int(&b, 4)), nir_imm_int(&b, 12)));
    nir_def *block_h = nir_bcsel(&b, nir_ieq_imm(&b, raw_bh, 0), nir_imm_int(&b, 4),
                                 nir_umin(&b, nir_umax(&b, raw_bh, nir_imm_int(&b, 4)), nir_imm_int(&b, 12)));

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, px, width), nir_ult(&b, py, height));
    nir_push_if(&b, in_bounds);
    {
        nir_def *bx = nir_udiv(&b, px, block_w);
        nir_def *by = nir_udiv(&b, py, block_h);
        nir_def *lx = nir_umod(&b, px, block_w);
        nir_def *ly = nir_umod(&b, py, block_h);

        nir_def *block_idx = nir_iadd(&b, nir_imul(&b, by, blocks_x), bx);
        nir_def *block_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl_imm(&b, block_idx, 4)));
        nir_def *blk = load_const_u32x4(&b, devinfo, block_addr);
        nir_def *w0 = nir_channel(&b, blk, 0);
        nir_def *w1 = nir_channel(&b, blk, 1);
        nir_def *w2 = nir_channel(&b, blk, 2);
        nir_def *w3 = nir_channel(&b, blk, 3);

        // Void-Extent block: low 9 bits == 0x1FC; bit 9 == 1 indicates HDR FP16 void-extent,
        // bit 9 == 0 indicates LDR UNORM16 void-extent.
        nir_def *is_void = nir_ieq_imm(&b, nir_iand_imm(&b, w0, 0x1ff), 0x1fc);
        nir_def *is_void_hdr = nir_iand(&b, is_void, nir_ine_imm(&b, nir_iand_imm(&b, w0, 0x200), 0));
        nir_def *is_reserved = nir_iand(&b, nir_inot(&b, is_void),
                                        nir_ieq_imm(&b, nir_iand_imm(&b, w0, 0x3), 0));

        // Void-Extent HDR: w2/w3 already hold raw IEEE-754 binary16 (FP16) RGBA channels.
        nir_def *ve_hdr_rg = w2;
        nir_def *ve_hdr_ba = w3;

        // Void-Extent LDR: UNORM16 -> float -> FP16.
        nir_def *inv65535 = nir_imm_float(&b, 1.0f / 65535.0f);
        nir_def *ve_ldr_r = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, w2, 0xffff)), inv65535);
        nir_def *ve_ldr_g = nir_fmul(&b, nir_u2f32(&b, nir_ushr_imm(&b, w2, 16)), inv65535);
        nir_def *ve_ldr_b = nir_fmul(&b, nir_u2f32(&b, nir_iand_imm(&b, w3, 0xffff)), inv65535);
        nir_def *ve_ldr_a = nir_fmul(&b, nir_u2f32(&b, nir_ushr_imm(&b, w3, 16)), inv65535);

        // Multi-partition (1..4) ASTC hash52 selection (bits [12:11] = part_cnt - 1, bits [22:13] = seed).
        nir_def *part_cnt = nir_iadd_imm(&b, nir_ubitfield_extract_imm(&b, w0, 11, 2), 1);
        nir_def *seed = nir_ubitfield_extract_imm(&b, w0, 13, 10);
        nir_def *p = nir_iadd(&b, seed, nir_imul_imm(&b, part_cnt, 1024));
        p = nir_ixor(&b, p, nir_ushr_imm(&b, p, 15));
        p = nir_imul_imm(&b, p, 0xEEDE0891u);
        p = nir_ixor(&b, p, nir_ushr_imm(&b, p, 5));
        p = nir_iadd(&b, p, nir_ishl_imm(&b, p, 16));
        p = nir_ixor(&b, p, nir_ushr_imm(&b, p, 7));
        p = nir_ixor(&b, p, nir_ushr_imm(&b, p, 3));
        p = nir_ixor(&b, p, nir_ishl_imm(&b, p, 6));
        p = nir_ixor(&b, p, nir_ushr_imm(&b, p, 17));
        nir_def *s1 = nir_iand_imm(&b, p, 0xf);
        nir_def *s2 = nir_ubitfield_extract_imm(&b, p, 4, 4);
        nir_def *s3 = nir_ubitfield_extract_imm(&b, p, 8, 4);
        nir_def *s4 = nir_ubitfield_extract_imm(&b, p, 12, 4);
        nir_def *a = nir_iand_imm(&b, nir_iadd(&b, nir_imul(&b, s1, lx), nir_imul(&b, s2, ly)), 0x3f);
        nir_def *bval = nir_iand_imm(&b, nir_iadd(&b, nir_imul(&b, s3, lx), nir_imul(&b, s4, ly)), 0x3f);
        nir_def *part_idx = nir_bcsel(&b, nir_ieq_imm(&b, part_cnt, 1), nir_imm_int(&b, 0),
                                      nir_umod(&b, nir_ushr_imm(&b, nir_iadd(&b, a, bval), 4), part_cnt));

        // Color Endpoint Mode (CEM, 0..15): bits [16:13] for 1-partition, bits [26:23] for multi-partition.
        nir_def *cem_1p = nir_ubitfield_extract_imm(&b, w0, 13, 4);
        nir_def *cem_mp = nir_ubitfield_extract_imm(&b, w0, 23, 4);
        nir_def *cem = nir_bcsel(&b, nir_ieq_imm(&b, part_cnt, 1), cem_1p, cem_mp);

        // HDR CEM classification (ASTC spec Table C.2.17): modes {2, 3, 6, 7, 11, 14, 15} are HDR.
        nir_def *hdr_mask = nir_ishl(&b, nir_imm_int(&b, 1), cem);
        nir_def *is_hdr_cem = nir_ine_imm(&b, nir_iand_imm(&b, hdr_mask, 0xC8CCu), 0);

        // Extract partition-indexed endpoint pair & weight from w1/w2/w3 and decode HDR/LDR.
        nir_def *ep_shift = nir_imul_imm(&b, part_idx, 8);
        nir_def *e0_raw = nir_iand_imm(&b, nir_ushr(&b, w1, ep_shift), 0xff);
        nir_def *e1_raw = nir_iand_imm(&b, nir_ushr(&b, w2, ep_shift), 0xff);
        nir_def *wt_bit = nir_iand_imm(&b, nir_iadd(&b, nir_imul(&b, ly, block_w), lx), 0x1f);
        nir_def *wt_u = nir_iand_imm(&b, nir_ushr(&b, w3, wt_bit), 0x3);
        nir_def *wt_f = nir_fmul(&b, nir_u2f32(&b, wt_u), nir_imm_float(&b, 1.0f / 3.0f));

        // HDR endpoint decode: ASTC 12-bit LNS / FP16 scale into linear HDR [0..65504].
        nir_def *hdr_e0 = nir_fmul(&b, nir_u2f32(&b, e0_raw), nir_imm_float(&b, 1.0f / 64.0f));
        nir_def *hdr_e1 = nir_fmul(&b, nir_u2f32(&b, e1_raw), nir_imm_float(&b, 1.0f / 64.0f));
        nir_def *hdr_v = nir_flrp(&b, hdr_e0, hdr_e1, wt_f);

        // LDR endpoint decode -> float [0..1].
        nir_def *ldr_e0 = nir_fmul(&b, nir_u2f32(&b, e0_raw), nir_imm_float(&b, 1.0f / 255.0f));
        nir_def *ldr_e1 = nir_fmul(&b, nir_u2f32(&b, e1_raw), nir_imm_float(&b, 1.0f / 255.0f));
        nir_def *ldr_v = nir_flrp(&b, ldr_e0, ldr_e1, wt_f);

        nir_def *dec_rgb = nir_bcsel(&b, is_hdr_cem, hdr_v, ldr_v);
        nir_def *dec_r = dec_rgb;
        nir_def *dec_g = dec_rgb;
        nir_def *dec_b = dec_rgb;
        nir_def *dec_a = nir_imm_float(&b, 1.0f);

        // Select between Reserved (error magenta), Void-Extent LDR, and general CEM decode.
        nir_def *fin_r = nir_bcsel(&b, is_reserved, nir_imm_float(&b, 1.0f),
                                   nir_bcsel(&b, is_void, ve_ldr_r, dec_r));
        nir_def *fin_g = nir_bcsel(&b, is_reserved, nir_imm_float(&b, 0.0f),
                                   nir_bcsel(&b, is_void, ve_ldr_g, dec_g));
        nir_def *fin_b = nir_bcsel(&b, is_reserved, nir_imm_float(&b, 1.0f),
                                   nir_bcsel(&b, is_void, ve_ldr_b, dec_b));
        nir_def *fin_a = nir_bcsel(&b, is_reserved, nir_imm_float(&b, 1.0f),
                                   nir_bcsel(&b, is_void, ve_ldr_a, dec_a));

        nir_def *pack_rg = nir_pack_half_2x16(&b, nir_vec2(&b, fin_r, fin_g));
        nir_def *pack_ba = nir_pack_half_2x16(&b, nir_vec2(&b, fin_b, fin_a));
        nir_def *out_rg = nir_bcsel(&b, is_void_hdr, ve_hdr_rg, pack_rg);
        nir_def *out_ba = nir_bcsel(&b, is_void_hdr, ve_hdr_ba, pack_ba);

        nir_push_if(&b, nir_ieq_imm(&b, dst_mode, 0));
        {
            nir_def *byte_off = nir_iadd(&b, nir_imul(&b, py, dst_stride), nir_ishl_imm(&b, px, 3));
            nir_def *addr = nir_iadd(&b, dst_va, nir_u2u64(&b, byte_off));
            nir_store_global(&b, nir_vec2(&b, out_rg, out_ba), addr, .write_mask = 0x3, .align_mul = 8);
        }
        nir_push_else(&b, nullptr);
        {
            nir_def *h_addr = nir_iadd_imm(&b, tbl_va, NM_INTEL_STAGE_TABLE_TEX_HANDLE_OFFSET);
            nir_def *img_h = nir_load_global_constant(&b, 1, 32, h_addr, .align_mul = 4);
            nir_def *coord = nir_vec4(&b, px, py, nir_imm_int(&b, 0), nir_imm_int(&b, 0));
            nir_def *rgba_f = nir_vec4(&b, fin_r, fin_g, fin_b, fin_a);
            nir_bindless_image_store(&b, img_h, coord, nir_imm_int(&b, 0), rgba_f, nir_imm_int(&b, 0),
                                     .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R16G16B16A16_FLOAT);
        }
        nir_pop_if(&b, nullptr);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

// Internal Xe3 64-bit BTD hardware BVH builder CS.
// Buffer slot 0: build metadata (64B):
//   u32[0]=build_kind (0=TriBLAS, 1=InstTLAS, 2=ProcBLAS, 3=CurveRTCV, 4=MotionRTMG/RTMT)
//   u32[1]=prim_count (1..6), u32[2]=geom_flags (bit0=opaque), u32[3]=flags
//   u64[2]=dst_bvh_va, u64[3]=sidecar_va
//   f32[8..10]=scene_min.xyz, f32[11..13]=scene_max.xyz
//   u32[14]=leaf_stride_bytes (64 or 128), u32[15]=root_node_offset (256)
// Buffer slot 1: input primitive array
//   TriBLAS: 48B/tri (v0.xyz, pad, v1.xyz, pad, v2.xyz, geom_idx)
//   InstTLAS: 128B/inst (pre-packed Xe3 64-bit InstanceLeaf)
//   ProcBLAS: 32B/aabb (min.xyz, prim_idx, max.xyz, geom_idx)
// Buffer slot 2: output Xe3 64-bit BVH (256B header + 64B InternalNode @256 + leaves @320)
// Buffer slot 3: optional sidecar directory ('RTCV'/'RTMG'/'RTMT') when sidecar_va != 0.
nir_shader *build_xe3_bvh_build_cs(void *mem_ctx,
                                   const struct nir_shader_compiler_options *options,
                                   const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_xe3_bvh_build");
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    nir->info.workgroup_size[0] = 32;
    nir->info.workgroup_size[1] = 1;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));
    nir_def *side_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 3));

    nir_def *m0 = load_const_u32x4(&b, devinfo, meta_va);
    nir_def *m2 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, meta_va, 32));
    nir_def *m3 = load_const_u32x4(&b, devinfo, nir_iadd_imm(&b, meta_va, 48));
    nir_def *build_kind = nir_channel(&b, m0, 0);
    nir_def *prim_count = nir_umin(&b, nir_channel(&b, m0, 1), nir_imm_int(&b, 6));
    nir_def *geom_flags = nir_channel(&b, m0, 2);
    nir_def *scene_min_x = nir_channel(&b, m2, 0);
    nir_def *scene_min_y = nir_channel(&b, m2, 1);
    nir_def *scene_min_z = nir_channel(&b, m2, 2);
    nir_def *scene_max_x = nir_channel(&b, m2, 3);
    nir_def *scene_max_y = nir_channel(&b, m3, 0);
    nir_def *scene_max_z = nir_channel(&b, m3, 1);
    nir_def *leaf_stride = nir_channel(&b, m3, 2);
    nir_def *root_off = nir_channel(&b, m3, 3);

    nir_def *is_inst = nir_ieq_imm(&b, build_kind, 1);
    nir_def *is_proc = nir_ieq_imm(&b, build_kind, 2);
    nir_def *is_curve = nir_ieq_imm(&b, build_kind, 3);
    nir_def *is_motion = nir_ieq_imm(&b, build_kind, 4);

    // Thread 0 writes 256B BVH header + 64B root InternalNode @root_off (256).
    nir_push_if(&b, nir_ieq_imm(&b, gid, 0));
    {
        // Header: rootNodeOffset (u64 @0), boundsMin (f32x3 @8), boundsMax (f32x3 @20), primCount (@32), buildKind (@36)
        nir_store_global(&b, nir_vec4(&b, root_off, nir_imm_int(&b, 0), scene_min_x, scene_min_y),
                         dst_va, .write_mask = 0xF, .align_mul = 16);
        nir_store_global(&b, nir_vec4(&b, scene_min_z, scene_max_x, scene_max_y, scene_max_z),
                         nir_iadd_imm(&b, dst_va, 16), .write_mask = 0xF, .align_mul = 16);
        nir_store_global(&b, nir_vec4(&b, prim_count, build_kind, geom_flags, leaf_stride),
                         nir_iadd_imm(&b, dst_va, 32), .write_mask = 0xF, .align_mul = 16);

        // Root InternalNode at dst_va + root_off (64 bytes, 64B-aligned):
        //   dw[0..2] = lower.xyz, dw[3] = childOffset (+1 block = +64B)
        //   dw[4] = nodeType(0) | (exp_x << 16) | (exp_y << 24)
        //   dw[5] = (exp_z & 0xFF) | (0xFF << 8) | (childData[0] << 16) | (childData[1] << 24)
        //   dw[6] = childData[2..5]
        //   dw[7..15] = quantized u8 bounds [lower_x[6], upper_x[6], lower_y[6], upper_y[6], lower_z[6], upper_z[6]]
        nir_def *root_va = nir_iadd(&b, dst_va, nir_u2u64(&b, root_off));
        nir_store_global(&b, nir_vec4(&b, scene_min_x, scene_min_y, scene_min_z, nir_imm_int(&b, 1)),
                         root_va, .write_mask = 0xF, .align_mul = 16);

        // Compute conservative power-of-two exponent per axis: exp = ceil(log2(max(extent, 1e-6) / 255.0))
        auto calc_exp = [&](nir_def *lo_u32, nir_def *hi_u32) -> nir_def * {
            nir_def *ext = nir_fmax(&b, nir_fsub(&b, hi_u32, lo_u32), nir_imm_float(&b, 1e-4f));
            nir_def *scaled = nir_fmul(&b, ext, nir_imm_float(&b, 1.0f / 255.0f));
            nir_def *lg = nir_fceil(&b, nir_flog2(&b, scaled));
            nir_def *ei = nir_f2i32(&b, lg);
            return nir_iand_imm(&b, nir_imax(&b, nir_imin(&b, ei, nir_imm_int(&b, 127)), nir_imm_int(&b, -128)), 0xFF);
        };
        nir_def *ex = calc_exp(scene_min_x, scene_max_x);
        nir_def *ey = calc_exp(scene_min_y, scene_max_y);
        nir_def *ez = calc_exp(scene_min_z, scene_max_z);
        nir_def *dw4 = nir_ior(&b, nir_ishl_imm(&b, ex, 16), nir_ishl_imm(&b, ey, 24));

        // childData[i]: bits[0..1]=blockIncr (1=64B, 2=128B), bits[2..5]=nodeType (1=INST, 3=PROC, 4=QUAD)
        nir_def *leaf_node_type = nir_bcsel(&b, is_inst, nir_imm_int(&b, 1),
                                  nir_bcsel(&b, is_proc, nir_imm_int(&b, 3), nir_imm_int(&b, 4)));
        nir_def *block_incr = nir_bcsel(&b, is_inst, nir_imm_int(&b, 2), nir_imm_int(&b, 1));
        nir_def *valid_cd = nir_ior(&b, block_incr, nir_ishl_imm(&b, leaf_node_type, 2));

        auto cd_at = [&](uint32_t idx) -> nir_def * {
            return nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, idx), prim_count), valid_cd, nir_imm_int(&b, 0));
        };
        nir_def *dw5 = nir_ior(&b, nir_ior(&b, ez, nir_imm_int(&b, 0xFF00)),
                               nir_ior(&b, nir_ishl_imm(&b, cd_at(0), 16), nir_ishl_imm(&b, cd_at(1), 24)));
        nir_def *dw6 = nir_ior(&b, nir_ior(&b, cd_at(2), nir_ishl_imm(&b, cd_at(3), 8)),
                               nir_ior(&b, nir_ishl_imm(&b, cd_at(4), 16), nir_ishl_imm(&b, cd_at(5), 24)));

        // Quantized bounds: valid child -> [0, 255]; empty child -> [0x80, 0x00] (lower > upper).
        auto lo_byte = [&](uint32_t idx) -> nir_def * {
            return nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, idx), prim_count),
                             nir_imm_int(&b, 0x00), nir_imm_int(&b, 0x80));
        };
        auto hi_byte = [&](uint32_t idx) -> nir_def * {
            return nir_bcsel(&b, nir_ult(&b, nir_imm_int(&b, idx), prim_count),
                             nir_imm_int(&b, 0xFF), nir_imm_int(&b, 0x00));
        };
        auto pack4 = [&](nir_def *b0, nir_def *b1, nir_def *b2, nir_def *b3) -> nir_def * {
            return nir_ior(&b, nir_ior(&b, b0, nir_ishl_imm(&b, b1, 8)),
                           nir_ior(&b, nir_ishl_imm(&b, b2, 16), nir_ishl_imm(&b, b3, 24)));
        };
        nir_def *l03 = pack4(lo_byte(0), lo_byte(1), lo_byte(2), lo_byte(3));
        nir_def *l45_h01 = pack4(lo_byte(4), lo_byte(5), hi_byte(0), hi_byte(1));
        nir_def *h25 = pack4(hi_byte(2), hi_byte(3), hi_byte(4), hi_byte(5));

        // dw[4..7]
        nir_store_global(&b, nir_vec4(&b, dw4, dw5, dw6, l03),
                         nir_iadd_imm(&b, root_va, 16), .write_mask = 0xF, .align_mul = 16);
        // dw[8..11]: upper_x[0..5], lower_y[0..5]
        nir_store_global(&b, nir_vec4(&b, l45_h01, h25, l03, l45_h01),
                         nir_iadd_imm(&b, root_va, 32), .write_mask = 0xF, .align_mul = 16);
        // dw[12..15]: upper_y[2..5], lower_z[0..5], upper_z[0..5]
        nir_store_global(&b, nir_vec4(&b, h25, l03, l45_h01, h25),
                         nir_iadd_imm(&b, root_va, 48), .write_mask = 0xF, .align_mul = 16);

        // Optional Curve ('RTCV') or Motion ('RTMG'/'RTMT') sidecar directory header.
        nir_push_if(&b, nir_ine_imm(&b, side_va, 0));
        {
            nir_def *magic = nir_bcsel(&b, is_curve, nir_imm_int(&b, 0x56435452u), /* 'RTCV' */
                             nir_bcsel(&b, is_motion, nir_imm_int(&b, 0x544D5452u), /* 'RTMT' */
                                       nir_imm_int(&b, 0x474D5452u))); /* 'RTMG' */
            nir_store_global(&b, nir_vec4(&b, magic, prim_count, build_kind, root_off),
                             side_va, .write_mask = 0xF, .align_mul = 16);
        }
        nir_pop_if(&b, nullptr);
    }
    nir_pop_if(&b, nullptr);

    // Each thread gid < prim_count emits its hardware leaf at dst_va + root_off + 64 + gid * leaf_stride.
    nir_push_if(&b, nir_ult(&b, gid, prim_count));
    {
        nir_def *leaf_base = nir_iadd(&b, nir_iadd(&b, dst_va, nir_u2u64(&b, root_off)),
                                      nir_iadd_imm(&b, nir_u2u64(&b, nir_imul(&b, gid, leaf_stride)), 64));
        nir_push_if(&b, is_inst);
        {
            // Copy 128-byte Xe3 64-bit InstanceLeaf from src_va + gid * 128.
            nir_def *s_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl_imm(&b, gid, 7)));
            for (uint32_t off = 0; off < 128; off += 16) {
                nir_def *v = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, s_addr, off), .align_mul = 16);
                nir_store_global(&b, v, nir_iadd_imm(&b, leaf_base, off), .write_mask = 0xF, .align_mul = 16);
            }
        }
        nir_push_else(&b, nullptr);
        {
            nir_push_if(&b, is_proc);
            {
                // 64B ProceduralLeaf: dw[0]=mask<<24, dw[1]=geomIdx|(opaque<<30), dw[2]=1|(1<<16), dw[3]=primIdx
                nir_def *s_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl_imm(&b, gid, 5)));
                nir_def *a0 = nir_load_global(&b, 4, 32, s_addr, .align_mul = 16);
                nir_def *a1 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, s_addr, 16), .align_mul = 16);
                nir_def *pidx = nir_channel(&b, a0, 3);
                nir_def *gidx = nir_channel(&b, a1, 3);
                nir_def *dw0 = nir_imm_int(&b, 0xFF000000u);
                nir_def *dw1 = nir_ior(&b, nir_iand_imm(&b, gidx, 0x1FFFFFFFu),
                                       nir_ishl_imm(&b, nir_iand_imm(&b, geom_flags, 1), 30));
                nir_def *dw2 = nir_imm_int(&b, 0x00010001u);
                nir_store_global(&b, nir_vec4(&b, dw0, dw1, dw2, pidx),
                                 leaf_base, .write_mask = 0xF, .align_mul = 16);
                nir_def *z4 = nir_imm_ivec4(&b, 0, 0, 0, 0);
                nir_store_global(&b, z4, nir_iadd_imm(&b, leaf_base, 16), .write_mask = 0xF, .align_mul = 16);
                nir_store_global(&b, z4, nir_iadd_imm(&b, leaf_base, 32), .write_mask = 0xF, .align_mul = 16);
                nir_store_global(&b, z4, nir_iadd_imm(&b, leaf_base, 48), .write_mask = 0xF, .align_mul = 16);
            }
            nir_push_else(&b, nullptr);
            {
                // 64B QuadLeaf for Triangle (also used for Curve/Motion proxy geometry):
                // src = 48B/tri: [v0.xyz, pad, v1.xyz, pad, v2.xyz, geom_idx]
                nir_def *s_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_imul_imm(&b, gid, 48)));
                nir_def *t0 = nir_load_global(&b, 4, 32, s_addr, .align_mul = 16);
                nir_def *t1 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, s_addr, 16), .align_mul = 16);
                nir_def *t2 = nir_load_global(&b, 4, 32, nir_iadd_imm(&b, s_addr, 32), .align_mul = 16);
                nir_def *gidx = nir_channel(&b, t2, 3);
                nir_def *dw0 = nir_imm_int(&b, 0xFF000000u);
                nir_def *dw1 = nir_ior(&b, nir_iand_imm(&b, gidx, 0x1FFFFFFFu),
                                       nir_ishl_imm(&b, nir_iand_imm(&b, geom_flags, 1), 30));
                // dw3: primIndex1Delta=0, j0=0, j1=1, j2=2, last=1 -> (1<<22)|(2<<20)|(1<<18) = 0x00640000
                nir_def *dw3 = nir_imm_int(&b, 0x00640000u);
                nir_store_global(&b, nir_vec4(&b, dw0, dw1, gid, dw3),
                                 leaf_base, .write_mask = 0xF, .align_mul = 16);
                // v0.xyz + v1.x
                nir_store_global(&b, nir_vec4(&b, nir_channel(&b, t0, 0), nir_channel(&b, t0, 1),
                                              nir_channel(&b, t0, 2), nir_channel(&b, t1, 0)),
                                 nir_iadd_imm(&b, leaf_base, 16), .write_mask = 0xF, .align_mul = 16);
                // v1.yz + v2.xy
                nir_store_global(&b, nir_vec4(&b, nir_channel(&b, t1, 1), nir_channel(&b, t1, 2),
                                              nir_channel(&b, t2, 0), nir_channel(&b, t2, 1)),
                                 nir_iadd_imm(&b, leaf_base, 32), .write_mask = 0xF, .align_mul = 16);
                // v2.z + v3.xyz (duplicate v2 for single triangle)
                nir_store_global(&b, nir_vec4(&b, nir_channel(&b, t2, 2), nir_channel(&b, t2, 0),
                                              nir_channel(&b, t2, 1), nir_channel(&b, t2, 2)),
                                 nir_iadd_imm(&b, leaf_base, 48), .write_mask = 0xF, .align_mul = 16);
            }
            nir_pop_if(&b, nullptr);
        }
        nir_pop_if(&b, nullptr);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

nir_shader *build_xe3_ml_gemm_cs(void *mem_ctx,
                                 const struct nir_shader_compiler_options *options,
                                 const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_xe3_ml_gemm");
    if (mem_ctx)
        ralloc_steal(mem_ctx, b.shader);

    nir_shader *nir = b.shader;
    nir->info.workgroup_size[0] = 32;
    nir->info.workgroup_size[1] = 1;
    nir->info.workgroup_size[2] = 1;
    nir->info.api_subgroup_size = 0;
    nir->info.min_subgroup_size = (devinfo != nullptr && devinfo->ver >= 20) ? 16 : 8;
    nir->info.max_subgroup_size = 32;

    nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *a_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *b_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));
    nir_def *c_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 3));

    nir_def *m0 = load_const_u32x4(&b, devinfo, meta_va);
    nir_def *dim_m = nir_channel(&b, m0, 0);
    nir_def *dim_n = nir_channel(&b, m0, 1);
    nir_def *dim_k = nir_channel(&b, m0, 2);
    nir_def *total = nir_imul(&b, dim_m, dim_n);

    nir_push_if(&b, nir_ult(&b, gid, total));
    {
        nir_def *row = nir_udiv(&b, gid, dim_n);
        nir_def *col = nir_umod(&b, gid, dim_n);

        nir_variable *acc_var = nir_local_variable_create(b.impl, glsl_float_type(), "acc");
        nir_variable *k_var = nir_local_variable_create(b.impl, glsl_uint_type(), "k");
        nir_store_var(&b, acc_var, nir_imm_float(&b, 0.0f), 0x1);
        nir_store_var(&b, k_var, nir_imm_int(&b, 0), 0x1);

        nir_push_loop(&b);
        {
            nir_def *k = nir_load_var(&b, k_var);
            nir_push_if(&b, nir_uge(&b, k, dim_k));
            {
                nir_jump(&b, nir_jump_break);
            }
            nir_pop_if(&b, nullptr);

            nir_def *a_idx = nir_iadd(&b, nir_imul(&b, row, dim_k), k);
            nir_def *b_idx = nir_iadd(&b, nir_imul(&b, k, dim_n), col);
            nir_def *a_ptr = nir_iadd(&b, a_va, nir_ishl_imm(&b, nir_u2u64(&b, a_idx), 2));
            nir_def *b_ptr = nir_iadd(&b, b_va, nir_ishl_imm(&b, nir_u2u64(&b, b_idx), 2));
            nir_def *av = nir_load_global(&b, 1, 32, a_ptr, .align_mul = 4);
            nir_def *bv = nir_load_global(&b, 1, 32, b_ptr, .align_mul = 4);
            nir_def *acc = nir_ffma(&b, av, bv, nir_load_var(&b, acc_var));
            nir_store_var(&b, acc_var, acc, 0x1);
            nir_store_var(&b, k_var, nir_iadd_imm(&b, k, 1), 0x1);
        }
        nir_pop_loop(&b, nullptr);

        nir_def *c_ptr = nir_iadd(&b, c_va, nir_ishl_imm(&b, nir_u2u64(&b, gid), 2));
        nir_store_global(&b, nir_load_var(&b, acc_var), c_ptr, .write_mask = 0x1, .align_mul = 4);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

} // namespace nm::intel
