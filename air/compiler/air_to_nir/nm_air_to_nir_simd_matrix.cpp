// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// 8x8 simdgroup matrices (simdgroup_float8x8, simdgroup_half8x8, simdgroup_bfloat8x8, int8/uint8).
//
// In AIR a matrix is a <64 x T> of which each of the 32 threads owns elements 0 and 1: two neighbours of
// one row, at the position matrix_position() returns. This is the layout Apple's own kernels rely on when
// they fill matrices through thread_elements(). A value is held in one of two forms:
//   cmat_lane  this thread's two elements, as a vec2
//   cmat_var   a 16x16 GFX12 Wave32 cooperative matrix with the 8x8 tile in rows/cols 0..7 and zeros
//              outside, kept purely in VGPRs so chains of products accumulate without LDS or barriers
//
// GFX12 Wave32 16x16 nir_cmat VGPR layout (ac_nir_lower_cooperative_matrix):
//   - USE_A:            lane L in 0..31, elem i in 0..7 => row = L & 15, col = (L >> 4) * 8 + i
//   - USE_B / USE_ACC:  lane L in 0..31, elem i in 0..7 => row = (L >> 4) * 8 + i, col = L & 15
// Therefore the top-left 8x8 submatrix lives exclusively in lanes 0..7 (elems 0..7), and lanes 8..31 are 0.
//
// Materialization and readback use direct VGPR loads when load provenance proves it safe (and zero-LDS
// register-only lane permutes otherwise), eliminating per-wave LDS staging and subgroup barriers so
// hardware WMMA works for all compute workgroup sizes (including 512/1024 threads and variable sizes).
#include "nm_air_to_nir_internal.h"

namespace nm::air {
#ifdef NM_AIR_HAS_MESA
namespace detail {

namespace {

unsigned elem_bytes(enum glsl_base_type e) {
    switch (e) {
        case GLSL_TYPE_INT8:
        case GLSL_TYPE_UINT8: return 1;
        case GLSL_TYPE_FLOAT16:
        case GLSL_TYPE_BFLOAT16: return 2;
        default: return 4;
    }
}

bool is_byte(enum glsl_base_type e) { return e == GLSL_TYPE_INT8 || e == GLSL_TYPE_UINT8; }

bool elem_storage_matches(enum glsl_base_type a, enum glsl_base_type b) {
    return a == b || (is_byte(a) && is_byte(b));
}

void matrix_position(nir_builder &b, nir_def *&row, nir_def *&col) {
    nir_def *lane = nir_load_subgroup_invocation(&b), *quarter = nir_ushr_imm(&b, lane, 2);
    row = nir_ior(&b, nir_iand_imm(&b, nir_ushr_imm(&b, lane, 1), 3), nir_iand_imm(&b, quarter, 4));
    col = nir_ishl_imm(&b, nir_ior(&b, nir_iand_imm(&b, quarter, 2), nir_iand_imm(&b, lane, 1)), 1);
}

// Two elements as one or two 32-bit registers.
unsigned to_words(nir_builder &b, nir_def *pair, nir_def **words) {
    if (pair->bit_size == 32) {
        words[0] = nir_channel(&b, pair, 0);
        words[1] = nir_channel(&b, pair, 1);
        return 2;
    }
    words[0] = pair->bit_size == 16 ? nir_pack_32_2x16(&b, pair)
                                    : nir_u2u32(&b, nir_pack_bits(&b, pair, 16));
    return 1;
}

nir_def *from_words(nir_builder &b, nir_def *const *words, unsigned bits) {
    if (bits == 32) return nir_vec2(&b, words[0], words[1]);
    if (bits == 16) return nir_unpack_32_2x16(&b, words[0]);
    return nir_unpack_bits(&b, nir_u2u16(&b, words[0]), 8);
}

bool use_amd_lane_ops();

// Every thread reads thread (own & keep) | base of its half of the simdgroup.
nir_def *permute(nir_builder &b, nir_def *word, unsigned keep, unsigned base) {
    if (!use_amd_lane_ops()) {
        nir_def *own = nir_load_subgroup_invocation(&b);
        nir_def *half_base = nir_iand_imm(&b, own, 16);
        nir_def *intra = nir_ior_imm(&b, nir_iand_imm(&b, own, keep), base);
        return _nir_build_shuffle(&b, word, nir_ior(&b, half_base, intra));
    }
    uint32_t select[2] = {0, 0};
    for (unsigned i = 0; i < 16; ++i) select[i / 8] |= ((i & keep) | base) << (i % 8 * 4);
    return nir_lane_permute_16_amd(&b, word, nir_imm_int(&b, static_cast<int>(select[0])),
                                   nir_imm_int(&b, static_cast<int>(select[1])));
}

// General 16-lane intra-half permute (single v_permlane16_b32 on GFX12).
nir_def *lane_permute(nir_builder &b, nir_def *word, const uint8_t sel[16]) {
    if (!use_amd_lane_ops()) {
        nir_def *own = nir_load_subgroup_invocation(&b);
        nir_def *half_base = nir_iand_imm(&b, own, 16);
        nir_def *lo = nir_iand_imm(&b, own, 15);
        nir_def *mapped = nir_imm_int(&b, sel[0] & 15u);
        for (unsigned i = 1; i < 16; ++i) {
            mapped = nir_bcsel(&b, nir_ieq_imm(&b, lo, i), nir_imm_int(&b, sel[i] & 15u), mapped);
        }
        return _nir_build_shuffle(&b, word, nir_ior(&b, half_base, mapped));
    }
    uint32_t select[2] = {0, 0};
    for (unsigned i = 0; i < 16; ++i) select[i / 8] |= uint32_t(sel[i] & 15u) << ((i % 8) * 4);
    return nir_lane_permute_16_amd(&b, word, nir_imm_int(&b, static_cast<int>(select[0])),
                                   nir_imm_int(&b, static_cast<int>(select[1])));
}

// Lane XOR swizzle within wave32 (single DPP/v_permlanex16_b32 on GFX12 for xor_mask < 32).
nir_def *swap_lanes(nir_builder &b, nir_def *word, unsigned xor_mask) {
    if (!use_amd_lane_ops()) {
        nir_def *own = nir_load_subgroup_invocation(&b);
        return _nir_build_shuffle(&b, word, nir_ixor(&b, own, nir_imm_int(&b, static_cast<int>(xor_mask))));
    }
    return nir_masked_swizzle_amd(&b, word, .swizzle_mask = 0x1fu | (xor_mask << 10), .fetch_inactive = 1);
}

nir_def *widen(nir_builder &b, nir_def *pair, enum glsl_base_type e, bool is_signed) {
    switch (e) {
        case GLSL_TYPE_FLOAT16: return nir_f2f32(&b, pair);
        case GLSL_TYPE_BFLOAT16: return nir_bf2f(&b, pair);
        case GLSL_TYPE_INT8:
        case GLSL_TYPE_UINT8: return is_signed ? nir_i2i32(&b, pair) : nir_u2u32(&b, pair);
        default: return pair;
    }
}

// Conservative power-of-2 divisibility proof (capped at 16) for shared-memory alignment.
uint32_t proven_pow2_align(nir_def *d, int depth = 0) {
    if (!d || depth > 8) return 1u;
    uint64_t c = 0;
    if (eval_const_u64(d, c)) {
        if (c == 0) return 16u;
        const uint64_t lsb = c & (~c + 1u);
        return lsb >= 16u ? 16u : static_cast<uint32_t>(lsb);
    }
    nir_instr *ins = nir_def_instr(d);
    if (!ins || ins->type != nir_instr_type_alu) return 1u;
    const auto *alu = nir_instr_as_alu(ins);
    switch (alu->op) {
        case nir_op_mov:
        case nir_op_u2u32:
        case nir_op_i2i32:
            return proven_pow2_align(alu->src[0].src.ssa, depth + 1);
        case nir_op_ishl: {
            uint64_t sh = 0;
            if (eval_const_u64(alu->src[1].src.ssa, sh))
                return sh >= 4u ? 16u : (1u << static_cast<uint32_t>(sh));
            return proven_pow2_align(alu->src[0].src.ssa, depth + 1);
        }
        case nir_op_imul: {
            const uint32_t a = proven_pow2_align(alu->src[0].src.ssa, depth + 1);
            const uint32_t b = proven_pow2_align(alu->src[1].src.ssa, depth + 1);
            const uint32_t prod = a * b;
            return prod >= 16u ? 16u : prod;
        }
        case nir_op_iadd:
        case nir_op_isub:
            return std::min(proven_pow2_align(alu->src[0].src.ssa, depth + 1),
                            proven_pow2_align(alu->src[1].src.ssa, depth + 1));
        case nir_op_iand: {
            uint64_t mask = 0;
            if (eval_const_u64(alu->src[1].src.ssa, mask) && mask != 0) {
                const uint64_t lsb = mask & (~mask + 1u);
                if (lsb >= 16u) return 16u;
                return std::max(static_cast<uint32_t>(lsb),
                                proven_pow2_align(alu->src[0].src.ssa, depth + 1));
            }
            return 1u;
        }
        default:
            return 1u;
    }
}

// File-local load provenance and per-block cmat materialization cache, automatically reset per shader.
struct SimdLoadProv {
    nir_block *block = nullptr;
    nir_instr *last_instr = nullptr;
    bool shared = false;
    bool has_bounds = false;
    PointerRef ptr{};
    nir_def *base = nullptr;        // 64-bit VA (global) or 32-bit byte offset (shared)
    uint32_t base_align = 1u;       // proven byte alignment of base
    nir_def *origin_x = nullptr;    // 32-bit col origin
    nir_def *origin_y = nullptr;    // 32-bit row origin
    nir_def *col_stride = nullptr;  // 32-bit col stride (elements)
    nir_def *row_stride = nullptr;  // 32-bit row stride (elements)
    uint64_t bounds_x = 0;
    uint64_t bounds_y = 0;
    enum glsl_base_type elem = GLSL_TYPE_FLOAT;
    unsigned bits = 0;
};

struct CmatCacheKey {
    const nir_def *lane = nullptr;
    enum glsl_base_type elem = GLSL_TYPE_FLOAT;
    enum glsl_cmat_use use = GLSL_CMAT_USE_A;
    bool operator==(const CmatCacheKey &o) const {
        return lane == o.lane && elem == o.elem && use == o.use;
    }
};

struct CmatCacheHash {
    size_t operator()(const CmatCacheKey &k) const {
        size_t h = std::hash<const void *>{}(k.lane);
        h ^= static_cast<size_t>(k.elem) * 2654435761u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.use) * 40503u + (h << 6) + (h >> 2);
        return h;
    }
};

struct CachedCmat {
    nir_block *block = nullptr;
    nir_instr *def_instr = nullptr;
    nir_variable *var = nullptr;
};

struct SimdShaderState {
    const nir_shader *shader = nullptr;
    const nir_function_impl *impl = nullptr;
    NmAirMatrixTargetPolicy policy = NM_MATRIX_AMD_WMMA_16X16_W32;
    uint32_t intel_exec_size = 16u;
    std::unordered_map<const nir_def *, SimdLoadProv> loads;
    std::unordered_map<CmatCacheKey, CachedCmat, CmatCacheHash> cmat_cache;

    void bind(const nir_builder &b, const NmAirCompilerOptions &opts) {
        policy = opts.matrix_policy;
        intel_exec_size = (opts.intel_dpas_exec_size == 8u) ? 8u : 16u;
        if (shader != b.shader || impl != b.impl) {
            shader = b.shader;
            impl = b.impl;
            loads.clear();
            cmat_cache.clear();
        }
    }
};

thread_local SimdShaderState g_simd_state;

bool use_amd_lane_ops() {
    return g_simd_state.policy == NM_MATRIX_AMD_WMMA_16X16_W32;
}

// Conservative check that an instruction cannot write memory, synchronize, or trap.
bool instr_is_memory_read_only(const nir_instr *ins) {
    switch (ins->type) {
        case nir_instr_type_alu:
        case nir_instr_type_load_const:
        case nir_instr_type_undef:
        case nir_instr_type_deref:
        case nir_instr_type_phi:
            return true;
        case nir_instr_type_intrinsic: {
            const auto *intr = nir_instr_as_intrinsic(ins);
            switch (intr->intrinsic) {
                case nir_intrinsic_load_global:
                case nir_intrinsic_load_shared:
                case nir_intrinsic_load_ubo:
                case nir_intrinsic_load_ssbo:
                case nir_intrinsic_load_deref:
                case nir_intrinsic_vulkan_resource_index:
                case nir_intrinsic_load_vulkan_descriptor:
                case nir_intrinsic_load_subgroup_invocation:
                case nir_intrinsic_load_subgroup_id:
                case nir_intrinsic_load_subgroup_size:
                case nir_intrinsic_load_num_subgroups:
                case nir_intrinsic_load_local_invocation_id:
                case nir_intrinsic_load_local_invocation_index:
                case nir_intrinsic_load_workgroup_id:
                case nir_intrinsic_load_global_invocation_id:
                case nir_intrinsic_load_workgroup_size:
                case nir_intrinsic_lane_permute_16_amd:
                case nir_intrinsic_masked_swizzle_amd:
                case nir_intrinsic_shuffle:
                case nir_intrinsic_cmat_construct:
                case nir_intrinsic_cmat_insert:
                case nir_intrinsic_cmat_extract:
                case nir_intrinsic_cmat_copy:
                case nir_intrinsic_cmat_muladd:
                case nir_intrinsic_cmat_load:
                    return true;
                case nir_intrinsic_store_deref: {
                    const nir_deref_instr *d = nir_src_as_deref(intr->src[0]);
                    return d && d->modes == nir_var_function_temp;
                }
                default:
                    return false;
            }
        }
        default:
            return false;
    }
}

// Checks that a structured nir_if contains only single-block, jump-free (and optionally read-only) ops.
bool if_node_is_transparent(const nir_if *nif, bool require_read_only) {
    auto check_list = [&](const struct exec_list *list) -> bool {
        foreach_list_typed (nir_cf_node, node, node, list) {
            if (node->type != nir_cf_node_block) return false;
            nir_block *blk = nir_cf_node_as_block(node);
            nir_foreach_instr (ins, blk) {
                if (ins->type == nir_instr_type_jump) return false;
                if (require_read_only && !instr_is_memory_read_only(ins)) return false;
            }
        }
        return true;
    };
    return check_list(&nif->then_list) && check_list(&nif->else_list);
}

// Verifies that `target` was emitted earlier in the same structured CF list (crossing only
// jump-free read-only structured nir_if diamonds such as our own lane < 8 direct-load guards)
// with no intervening store, atomic, barrier, or loop between `target` and `b.cursor`.
bool instr_precedes_cleanly(const nir_builder &b, const nir_block *block, const nir_instr *target,
                            bool require_read_only) {
    if (!block || !target) return false;
    nir_block *cur_blk = nir_cursor_current_block(b.cursor);
    if (!cur_blk) return false;

    const nir_instr *cur = nullptr;
    if (b.cursor.option == nir_cursor_after_block) {
        cur = nir_block_last_instr(cur_blk);
    } else if (b.cursor.option == nir_cursor_after_instr) {
        cur = b.cursor.instr;
    } else if (b.cursor.option == nir_cursor_before_instr) {
        cur = nir_instr_prev(b.cursor.instr);
    } else {
        return false;
    }

    unsigned budget = 512u;
    while (cur_blk && budget) {
        while (cur && budget--) {
            if (cur == target) return cur_blk == block;
            if (require_read_only && !instr_is_memory_read_only(cur)) return false;
            cur = nir_instr_prev(const_cast<nir_instr *>(cur));
        }
        if (cur_blk == block) return false;
        nir_cf_node *prev = nir_cf_node_prev(&cur_blk->cf_node);
        if (!prev || prev->type != nir_cf_node_if) return false;
        if (!if_node_is_transparent(nir_cf_node_as_if(prev), require_read_only)) return false;
        nir_cf_node *before_if = nir_cf_node_prev(prev);
        if (!before_if || before_if->type != nir_cf_node_block) return false;
        cur_blk = nir_cf_node_as_block(before_if);
        cur = nir_block_last_instr(cur_blk);
    }
    return false;
}

// Check if `a` and `b` represent the same value or constant offset difference `b - a == delta`.
bool is_const_offset_from(nir_def *base, nir_def *cand, int64_t delta) {
    if (!base || !cand) return false;
    if (delta == 0 && base == cand) return true;
    uint64_t cb = 0, cc = 0;
    if (eval_const_u64(base, cb) && eval_const_u64(cand, cc))
        return static_cast<int64_t>(cc) - static_cast<int64_t>(cb) == delta;
    nir_instr *ins = nir_def_instr(cand);
    if (ins && ins->type == nir_instr_type_alu) {
        const auto *alu = nir_instr_as_alu(ins);
        if (alu->op == nir_op_iadd) {
            uint64_t imm = 0;
            if (alu->src[0].src.ssa == base && eval_const_u64(alu->src[1].src.ssa, imm) &&
                static_cast<int64_t>(imm) == delta)
                return true;
            if (alu->src[1].src.ssa == base && eval_const_u64(alu->src[0].src.ssa, imm) &&
                static_cast<int64_t>(imm) == delta)
                return true;
        }
    }
    return false;
}

bool same_load_base(const SimdLoadProv &a, const SimdLoadProv &b) {
    if (a.shared != b.shared) return false;
    if (a.base == b.base) return true;
    if (!ptr_same_storage_base(a.ptr, b.ptr)) return false;
    if (a.ptr.kind == PtrKind::GlobalAddr && a.ptr.global_va != b.ptr.global_va) return false;
    if (!a.ptr.byte_offset && !b.ptr.byte_offset) return true;
    return is_const_offset_from(a.ptr.byte_offset, b.ptr.byte_offset, 0);
}

// Checks whether a 2x2 grid of adjacent 8x8 loads ((+0,+0), (+8,+0), (+0,+8), (+8,+8)) from the same
// base and strides was emitted in the current block with no intervening writes/barriers, proving
// the full 16x16 region starting at `prov`'s origin is in-bounds in memory.
bool has_2x2_sibling_quadrants(const nir_builder &b, const SimdLoadProv &prov) {
    bool found[3] = {false, false, false}; // (+8,0), (0,+8), (+8,+8)
    for (const auto &kv : g_simd_state.loads) {
        const SimdLoadProv &o = kv.second;
        if (o.block != prov.block || !same_load_base(prov, o) ||
            o.bits != prov.bits || !elem_storage_matches(o.elem, prov.elem))
            continue;
        if (!is_const_offset_from(prov.col_stride, o.col_stride, 0) ||
            !is_const_offset_from(prov.row_stride, o.row_stride, 0))
            continue;
        if (!instr_precedes_cleanly(b, o.block, o.last_instr, true)) continue;
        if (is_const_offset_from(prov.origin_x, o.origin_x, 8) &&
            is_const_offset_from(prov.origin_y, o.origin_y, 0))
            found[0] = true;
        else if (is_const_offset_from(prov.origin_x, o.origin_x, 0) &&
                 is_const_offset_from(prov.origin_y, o.origin_y, 8))
            found[1] = true;
        else if (is_const_offset_from(prov.origin_x, o.origin_x, 8) &&
                 is_const_offset_from(prov.origin_y, o.origin_y, 8))
            found[2] = true;
    }
    return found[0] && found[1] && found[2];
}

// Materializes a 16x16 nir_cmat from an 8-element per-lane array (only lanes 0..7 carry 8x8 data).
void store_cmat_elems(nir_builder &b, nir_def *matrix, nir_def *const elems[8], unsigned bits) {
    nir_cmat_construct(&b, matrix, nir_imm_zero(&b, 1, bits));
    for (unsigned i = 0; i < 8; ++i)
        nir_cmat_insert(&b, matrix, elems[i], matrix, nir_imm_int(&b, static_cast<int>(i)));
}

nir_def *shuffle_scalar_bits(nir_builder &b, nir_def *val, nir_def *idx, unsigned bits) {
    nir_def *w = (bits == 32) ? val : nir_u2u32(&b, val);
    nir_def *s = _nir_build_shuffle(&b, w, idx);
    if (bits == 16) return nir_u2u16(&b, s);
    if (bits == 8) return nir_u2u8(&b, s);
    return s;
}

nir_def *fetch_cmat_lane_at_intel(nir_builder &b, nir_def *lane_val, nir_def *r_expr,
                                  nir_def *c_expr, nir_def *in_tile, unsigned bits) {
    nir_def *r_clamped = nir_iand_imm(&b, r_expr, 7);
    nir_def *c_clamped = nir_iand_imm(&b, c_expr, 7);
    nir_def *src_idx = nir_ior(&b,
        nir_ior(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, r_clamped, 2), 4),
                    nir_ishl_imm(&b, nir_ushr_imm(&b, c_clamped, 2), 3)),
        nir_ior(&b, nir_ishl_imm(&b, nir_iand_imm(&b, r_clamped, 3), 1),
                    nir_iand_imm(&b, nir_ushr_imm(&b, c_clamped, 1), 1)));
    nir_def *ch0 = shuffle_scalar_bits(b, nir_channel(&b, lane_val, 0), src_idx, bits);
    nir_def *ch1 = shuffle_scalar_bits(b, nir_channel(&b, lane_val, 1), src_idx, bits);
    nir_def *odd_c = nir_ine_imm(&b, nir_iand_imm(&b, c_clamped, 1), 0);
    nir_def *picked = nir_bcsel(&b, odd_c, ch1, ch0);
    return nir_bcsel(&b, in_tile, picked, nir_imm_zero(&b, 1, bits));
}

nir_def *readback_cmat_to_lane_intel_dpas(nir_builder &b, nir_variable *var, enum glsl_base_type elem) {
    const unsigned bits = elem_bytes(elem) * 8u;
    const unsigned pf = 32u / bits;
    const unsigned n_cols = g_simd_state.intel_exec_size;
    const unsigned cols_dw = n_cols / pf;
    const unsigned rows_per_comp = 32u / cols_dw;
    const unsigned total_elems = (8u * n_cols) / 32u;
    nir_def *matrix = &nir_build_deref_var(&b, var)->def;
    nir_def *ext[8] = {};
    for (unsigned idx = 0; idx < total_elems; ++idx) {
        ext[idx] = nir_cmat_extract(&b, bits, matrix, nir_imm_int(&b, static_cast<int>(idx)));
    }
    nir_def *row = nullptr, *col = nullptr;
    matrix_position(b, row, col);
    nir_def *target_i = nir_udiv_imm(&b, row, rows_per_comp);
    nir_def *row_rem = nir_umod_imm(&b, row, rows_per_comp);
    nir_def *out_ch[2] = {};
    for (unsigned ce = 0; ce < 2; ++ce) {
        nir_def *c = nir_iadd_imm(&b, col, ce);
        nir_def *dw_c = nir_udiv_imm(&b, c, pf);
        nir_def *sub_p = nir_umod_imm(&b, c, pf);
        nir_def *target_t = nir_iadd(&b, nir_imul_imm(&b, row_rem, cols_dw), dw_c);
        nir_def *want_idx = nir_iadd(&b, nir_imul_imm(&b, target_i, pf), sub_p);
        nir_def *acc = shuffle_scalar_bits(b, ext[0], target_t, bits);
        for (unsigned idx = 1; idx < total_elems; ++idx) {
            nir_def *cand = shuffle_scalar_bits(b, ext[idx], target_t, bits);
            acc = nir_bcsel(&b, nir_ieq_imm(&b, want_idx, idx), cand, acc);
        }
        out_ch[ce] = acc;
    }
    return nir_vec2(&b, out_ch[0], out_ch[1]);
}

void materialize_lane_to_cmat_intel_dpas(nir_builder &b, nir_def *lane_val, nir_def *matrix,
                                         enum glsl_cmat_use use, unsigned bits) {
    const unsigned pf = 32u / bits;
    const unsigned n_cols = g_simd_state.intel_exec_size;
    nir_def *lane = nir_load_subgroup_invocation(&b);
    nir_cmat_construct(&b, matrix, nir_imm_zero(&b, 1, bits));
    if (use == GLSL_CMAT_USE_A) {
        const unsigned total_elems = 2u * pf;
        for (unsigned idx = 0; idx < total_elems; ++idx) {
            const unsigned i = idx / pf;
            const unsigned p = idx % pf;
            nir_def *r_expr = nir_iadd_imm(&b, nir_ushr_imm(&b, lane, 3), 4u * i);
            nir_def *c_expr = nir_iadd_imm(&b, nir_imul_imm(&b, nir_iand_imm(&b, lane, 7), pf), p);
            nir_def *in_tile = nir_ult_imm(&b, c_expr, 8);
            nir_def *val = fetch_cmat_lane_at_intel(b, lane_val, r_expr, c_expr, in_tile, bits);
            nir_cmat_insert(&b, matrix, val, matrix, nir_imm_int(&b, static_cast<int>(idx)));
        }
        return;
    }
    if (use == GLSL_CMAT_USE_B) {
        const unsigned num_comp = (8u * n_cols) / 32u;
        const unsigned total_elems = num_comp * pf;
        const unsigned r_shift = (n_cols == 16u) ? 4u : 3u;
        const unsigned r_step = 32u / n_cols;
        for (unsigned idx = 0; idx < total_elems; ++idx) {
            const unsigned i = idx / pf;
            const unsigned p = idx % pf;
            nir_def *c_expr = nir_iand_imm(&b, lane, n_cols - 1u);
            nir_def *r_dw = nir_iadd_imm(&b, nir_ushr_imm(&b, lane, r_shift), r_step * i);
            nir_def *r_expr = nir_iadd_imm(&b, nir_imul_imm(&b, r_dw, pf), p);
            nir_def *in_tile = nir_iand(&b, nir_ult_imm(&b, r_expr, 8), nir_ult_imm(&b, c_expr, 8));
            nir_def *val = fetch_cmat_lane_at_intel(b, lane_val, r_expr, c_expr, in_tile, bits);
            nir_cmat_insert(&b, matrix, val, matrix, nir_imm_int(&b, static_cast<int>(idx)));
        }
        return;
    }
    const unsigned cols_dw = n_cols / pf;
    const unsigned rows_per_comp = 32u / cols_dw;
    const unsigned total_elems = (8u * n_cols) / 32u;
    for (unsigned idx = 0; idx < total_elems; ++idx) {
        const unsigned i = idx / pf;
        const unsigned p = idx % pf;
        nir_def *r_expr = nir_iadd_imm(&b, nir_udiv_imm(&b, lane, cols_dw), rows_per_comp * i);
        nir_def *c_expr = nir_iadd_imm(&b, nir_imul_imm(&b, nir_umod_imm(&b, lane, cols_dw), pf), p);
        nir_def *in_tile = nir_ult_imm(&b, c_expr, 8);
        nir_def *val = fetch_cmat_lane_at_intel(b, lane_val, r_expr, c_expr, in_tile, bits);
        nir_cmat_insert(&b, matrix, val, matrix, nir_imm_int(&b, static_cast<int>(idx)));
    }
}

// Pure register-only readback from GFX12 Wave32 16x16 USE_ACCUMULATOR nir_cmat to 8x8 cmat_lane (vec2).
nir_def *readback_cmat_to_lane(nir_builder &b, nir_variable *var, enum glsl_base_type elem) {
    if (g_simd_state.policy == NM_MATRIX_INTEL_DPAS_SX8) {
        return readback_cmat_to_lane_intel_dpas(b, var, elem);
    }
    const unsigned bits = elem_bytes(elem) * 8u;
    nir_def *matrix = &nir_build_deref_var(&b, var)->def;
    nir_def *e[8];
    for (unsigned i = 0; i < 8; ++i) {
        e[i] = nir_cmat_extract(&b, bits, matrix, nir_imm_int(&b, static_cast<int>(i)));
        if (bits == 8) e[i] = nir_u2u16(&b, e[i]);
    }
    nir_def *lane = nir_load_subgroup_invocation(&b);
    nir_def *lower16 = nir_ult_imm(&b, lane, 16);
    nir_def *lower8 = nir_ult_imm(&b, nir_iand_imm(&b, lane, 15), 8);

    if (bits <= 16) {
        // Pack row pairs (0,1), (2,3), (4,5), (6,7) into 32-bit VGPRs: 5 cross-lane ops total.
        nir_def *p01_lo = nir_pack_32_2x16(&b, nir_vec2(&b, e[0], e[1]));
        nir_def *p23_lo = nir_pack_32_2x16(&b, nir_vec2(&b, e[2], e[3]));
        nir_def *p01_hi = nir_pack_32_2x16(&b, nir_vec2(&b, e[4], e[5]));
        nir_def *p23_hi = nir_pack_32_2x16(&b, nir_vec2(&b, e[6], e[7]));

        nir_def *lo = nir_bcsel(&b, lower8, p01_lo, swap_lanes(b, p23_lo, 8));
        nir_def *hi = nir_bcsel(&b, lower8, p01_hi, swap_lanes(b, p23_hi, 8));
        nir_def *all = nir_bcsel(&b, lower16, lo, swap_lanes(b, hi, 16));

        uint8_t sel_even[16], sel_odd[16];
        for (unsigned j = 0; j < 16; ++j) {
            const uint8_t bank = (j & 4u) ? 8u : 0u;
            const uint8_t col = static_cast<uint8_t>(((j & 8u) >> 1) | ((j & 1u) << 1));
            sel_even[j] = bank | col;
            sel_odd[j] = bank | col | 1u;
        }
        nir_def *u0 = nir_unpack_32_2x16(&b, lane_permute(b, all, sel_even));
        nir_def *u1 = nir_unpack_32_2x16(&b, lane_permute(b, all, sel_odd));
        nir_def *odd_row = nir_ine_imm(&b, nir_iand_imm(&b, lane, 2), 0);
        nir_def *out0 = nir_bcsel(&b, odd_row, nir_channel(&b, u0, 1), nir_channel(&b, u0, 0));
        nir_def *out1 = nir_bcsel(&b, odd_row, nir_channel(&b, u1, 1), nir_channel(&b, u1, 0));
        nir_def *res = nir_vec2(&b, out0, out1);
        return bits == 8 ? nir_u2u8(&b, res) : res;
    }

    // 32-bit accumulator (f32 / i32): pack rows (0,1) and (2,3) into lanes (0..7, 8..15),
    // and rows (4,5) and (6,7) into lanes (16..23, 24..31): 10 cross-lane ops total.
    nir_def *r01_lo = nir_bcsel(&b, lower8, e[0], swap_lanes(b, e[1], 8));
    nir_def *r23_lo = nir_bcsel(&b, lower8, e[2], swap_lanes(b, e[3], 8));
    nir_def *r01_hi = nir_bcsel(&b, lower8, e[4], swap_lanes(b, e[5], 8));
    nir_def *r23_hi = nir_bcsel(&b, lower8, e[6], swap_lanes(b, e[7], 8));

    nir_def *r01 = nir_bcsel(&b, lower16, r01_lo, swap_lanes(b, r01_hi, 16));
    nir_def *r23 = nir_bcsel(&b, lower16, r23_lo, swap_lanes(b, r23_hi, 16));

    uint8_t sel_even[16], sel_odd[16];
    for (unsigned j = 0; j < 16; ++j) {
        const uint8_t bank = (j & 2u) ? 8u : 0u;
        const uint8_t col = static_cast<uint8_t>(((j & 8u) >> 1) | ((j & 1u) << 1));
        sel_even[j] = bank | col;
        sel_odd[j] = bank | col | 1u;
    }
    nir_def *v0_01 = lane_permute(b, r01, sel_even);
    nir_def *v1_01 = lane_permute(b, r01, sel_odd);
    nir_def *v0_23 = lane_permute(b, r23, sel_even);
    nir_def *v1_23 = lane_permute(b, r23, sel_odd);
    nir_def *row_hi2 = nir_ine_imm(&b, nir_iand_imm(&b, lane, 4), 0);
    nir_def *out0 = nir_bcsel(&b, row_hi2, v0_23, v0_01);
    nir_def *out1 = nir_bcsel(&b, row_hi2, v1_23, v1_01);
    return nir_vec2(&b, out0, out1);
}

// Pure register-only materialization from 8x8 cmat_lane (vec2) into Wave32/SIMD32 nir_cmat.
void materialize_lane_to_cmat(nir_builder &b, nir_def *lane_val, nir_def *matrix,
                              enum glsl_cmat_use use, unsigned bits) {
    if (g_simd_state.policy == NM_MATRIX_INTEL_DPAS_SX8) {
        materialize_lane_to_cmat_intel_dpas(b, lane_val, matrix, use, bits);
        return;
    }
    nir_def *words[2];
    const unsigned count = to_words(b, lane_val, words);
    nir_def *lane = nir_load_subgroup_invocation(&b);
    nir_def *in8 = nir_ult_imm(&b, lane, 8);
    nir_def *zero = nir_imm_zero(&b, 1, bits);
    nir_def *elems[8];

    if (use == GLSL_CMAT_USE_A) {
        // USE_A: lane L in 0..7 holds A[row=L][col=0..7].
        // Pair p in 0..3 (cols 2p, 2p+1) lives in a single cmat_lane source lane:
        //   src_lane(L, p) = 16*(L>>2) + 8*(p>>1) + 2*(L&3) + (p&1).
        // Lanes 0..3 read lower half; lanes 20..23 read upper half then swap_lanes(16) into 4..7.
        nir_def *in4 = nir_ult_imm(&b, lane, 4);
        nir_def *zero32 = nir_imm_int(&b, 0);
        for (unsigned p = 0; p < 4; ++p) {
            uint8_t sel[16];
            for (unsigned j = 0; j < 16; ++j)
                sel[j] = static_cast<uint8_t>(((p & 2u) << 2) | ((j & 3u) << 1) | (p & 1u));
            nir_def *moved[2];
            for (unsigned w = 0; w < count; ++w) {
                nir_def *tmp = lane_permute(b, words[w], sel);
                nir_def *tmp_hi = swap_lanes(b, tmp, 16);
                moved[w] = nir_bcsel(&b, in8, nir_bcsel(&b, in4, tmp, tmp_hi), zero32);
            }
            nir_def *pair = from_words(b, moved, bits);
            elems[2 * p + 0] = nir_channel(&b, pair, 0);
            elems[2 * p + 1] = nir_channel(&b, pair, 1);
        }
    } else {
        // USE_B / USE_ACCUMULATOR: lane L in 0..7 holds M[row=i][col=L] for i in 0..7.
        // In cmat_lane: M[i][L] lives in source lane:
        //   src_lane(i, L) = 16*(i>>2) + 8*(L>>2) + 2*(i&3) + ((L>>1)&1), element (L & 1).
        nir_def *hi_words[2];
        for (unsigned w = 0; w < count; ++w) hi_words[w] = swap_lanes(b, words[w], 16);
        nir_def *odd_col = nir_ine_imm(&b, nir_iand_imm(&b, lane, 1), 0);
        for (unsigned r_half = 0; r_half < 4; ++r_half) {
            uint8_t sel[16];
            for (unsigned j = 0; j < 16; ++j)
                sel[j] = static_cast<uint8_t>(((j & 4u) << 1) | (r_half << 1) | ((j >> 1) & 1u));
            for (unsigned half = 0; half < 2; ++half) {
                nir_def *const *src_w = half == 0 ? words : hi_words;
                nir_def *val = nullptr;
                if (count == 1) {
                    nir_def *p = lane_permute(b, src_w[0], sel);
                    nir_def *pair = from_words(b, &p, bits);
                    val = nir_bcsel(&b, odd_col, nir_channel(&b, pair, 1), nir_channel(&b, pair, 0));
                } else {
                    nir_def *p0 = lane_permute(b, src_w[0], sel);
                    nir_def *p1 = lane_permute(b, src_w[1], sel);
                    val = nir_bcsel(&b, odd_col, p1, p0);
                }
                elems[4 * half + r_half] = nir_bcsel(&b, in8, val, zero);
            }
        }
    }
    store_cmat_elems(b, matrix, elems, bits);
}

// Try direct-to-WMMA VGPR load (or hardware transposed nir_cmat_load) from proven-safe load provenance.
bool try_materialize_direct_load(nir_builder &b, const SimdLoadProv &prov, nir_def *matrix,
                                 enum glsl_base_type elem, enum glsl_cmat_use use) {
    const unsigned bytes = elem_bytes(elem);
    const unsigned bits = bytes * 8u;
    if (prov.bits != bits || !elem_storage_matches(prov.elem, elem)) return false;
    if (!instr_precedes_cleanly(b, prov.block, prov.last_instr, true)) return false;

    uint64_t cs = 0, rs = 0;
    const bool col_unit = eval_const_u64(prov.col_stride, cs) && cs == 1u;
    const bool row_unit = eval_const_u64(prov.row_stride, rs) && rs == 1u;

    // Path 1: Contiguous-axis direct VGPR load (100% bounds-safe for any 8x8 buffer, zero permutes).
    // - USE_A with col_stride == 1 (row-major A): lane L in 0..7 loads A[oy+L][ox..ox+7]
    // - USE_B / USE_ACC with row_stride == 1 (transposed B/C): lane L in 0..7 loads M[oy..oy+7][ox+L]
    const bool contiguous_a = use == GLSL_CMAT_USE_A && col_unit;
    const bool contiguous_bc = use != GLSL_CMAT_USE_A && row_unit;
    if (contiguous_a || contiguous_bc) {
        nir_def *lane = nir_load_subgroup_invocation(&b);
        nir_def *in8 = nir_ult_imm(&b, lane, 8);
        nir_def *major_idx = contiguous_a ? nir_iadd(&b, prov.origin_y, lane)
                                          : nir_iadd(&b, prov.origin_x, lane);
        nir_def *major_stride = contiguous_a ? prov.row_stride : prov.col_stride;
        nir_def *minor_origin = contiguous_a ? prov.origin_x : prov.origin_y;
        nir_def *elem_off = nir_iadd(&b, nir_imul(&b, major_idx, major_stride), minor_origin);
        nir_def *byte_off = nir_imul_imm(&b, elem_off, bytes);

        unsigned shared_align = bytes;
        if (prov.shared) {
            const uint32_t major_step = std::min(16u, proven_pow2_align(major_stride) * bytes);
            const uint32_t minor_al = std::min(16u, proven_pow2_align(minor_origin) * bytes);
            shared_align = std::max(bytes, std::min({16u, prov.base_align, major_step, minor_al}));
        }

        nir_if *nif = nir_push_if(&b, in8);
        nir_def *loaded[8];
        if (bits <= 16) {
            nir_def *vec = nullptr;
            if (prov.shared) {
                nir_def *at = nir_iadd(&b, prov.base, byte_off);
                vec = nir_load_shared(&b, 8, bits, at, .align_mul = shared_align);
            } else {
                // Global memory supports unaligned b128/b64 on GFX12; align_mul=4 selects vectorized
                // global_load_b128 (16-bit) / global_load_b64 (8-bit) while keeping def.bit_size==bits.
                nir_def *at = nir_iadd(&b, prov.base, nir_u2u64(&b, byte_off));
                vec = nir_load_global(&b, 8, bits, at, .align_mul = 4);
            }
            for (unsigned i = 0; i < 8; ++i) loaded[i] = nir_channel(&b, vec, i);
        } else {
            // 32-bit transposed accumulator: two 4x32-bit contiguous loads (2x128-bit).
            for (unsigned h = 0; h < 2; ++h) {
                nir_def *off = h == 0 ? byte_off : nir_iadd_imm(&b, byte_off, 16);
                nir_def *v4 = nullptr;
                if (prov.shared) {
                    v4 = nir_load_shared(&b, 4, 32, nir_iadd(&b, prov.base, off), .align_mul = shared_align);
                } else {
                    v4 = nir_load_global(&b, 4, 32, nir_iadd(&b, prov.base, nir_u2u64(&b, off)), .align_mul = 4);
                }
                for (unsigned c = 0; c < 4; ++c) loaded[h * 4 + c] = nir_channel(&b, v4, c);
            }
        }
        nir_def *loaded_vec = nir_vec(&b, loaded, 8);
        nir_push_else(&b, nif);
        nir_def *zero_vec = nir_imm_zero(&b, 8, bits);
        nir_pop_if(&b, nif);

        nir_def *vals = nir_if_phi(&b, loaded_vec, zero_vec);
        nir_def *elems[8];
        for (unsigned i = 0; i < 8; ++i) elems[i] = nir_channel(&b, vals, i);
        store_cmat_elems(b, matrix, elems, bits);
        return true;
    }

    // Path 2: Hardware transposed nir_cmat_load (global_load_tr_b128 / global_load_tr_b64 on GFX12)
    // when 16x16 memory safety and 8-byte alignment are statically proven (explicit bounds >= origin+16
    // or 2x2 sibling 8x8 loads in the same block). Outer quadrants are masked to 0 for 8x8 semantics.
    const bool tr_b = use == GLSL_CMAT_USE_B && col_unit;
    const bool tr_a = use == GLSL_CMAT_USE_A && row_unit;
    if (!prov.shared && bits < 32 && (tr_b || tr_a)) {
        nir_def *stride_def = tr_b ? prov.row_stride : prov.col_stride;
        uint64_t stride_val = 0;
        if (!eval_const_u64(stride_def, stride_val) || stride_val < 16u || (stride_val * bytes) % 8u != 0u)
            return false;

        uint64_t ox = 0, oy = 0;
        const bool const_orig = eval_const_u64(prov.origin_x, ox) && eval_const_u64(prov.origin_y, oy);
        const bool bounds_ok = prov.has_bounds && const_orig &&
                               ox + 16u <= prov.bounds_x && oy + 16u <= prov.bounds_y;
        const bool quad_ok = !bounds_ok && has_2x2_sibling_quadrants(b, prov);
        if (!bounds_ok && !quad_ok) return false;

        // Require proven 8-byte alignment of the tile start address for global_load_tr_b128/b64.
        const uint32_t ox_al = std::min(16u, proven_pow2_align(prov.origin_x) * (tr_b ? bytes : static_cast<uint32_t>(stride_val * bytes)));
        const uint32_t oy_al = std::min(16u, proven_pow2_align(prov.origin_y) * (tr_b ? static_cast<uint32_t>(stride_val * bytes) : bytes));
        if (std::min({prov.base_align, ox_al, oy_al}) < 8u) return false;

        nir_def *elem_off = nir_iadd(&b, nir_imul(&b, prov.origin_y, prov.row_stride),
                                     nir_imul(&b, prov.origin_x, prov.col_stride));
        nir_def *tile_va = nir_iadd(&b, prov.base, nir_u2u64(&b, nir_imul_imm(&b, elem_off, bytes)));
        nir_deref_instr *mem =
            nir_build_deref_cast(&b, tile_va, nir_var_mem_global, glsl_scalar_type(elem), bytes);
        const enum glsl_matrix_layout layout =
            tr_b ? GLSL_MATRIX_LAYOUT_ROW_MAJOR : GLSL_MATRIX_LAYOUT_COLUMN_MAJOR;
        nir_cmat_load(&b, matrix, &mem->def, stride_def, .matrix_layout = layout);

        // Zero outer quadrants (lanes 8..31) so the 16x16 WMMA computes the exact 8x8 product.
        nir_def *in8 = nir_ult_imm(&b, nir_load_subgroup_invocation(&b), 8);
        nir_def *zero = nir_imm_zero(&b, 1, bits);
        nir_def *elems[8];
        for (unsigned i = 0; i < 8; ++i) {
            nir_def *v = nir_cmat_extract(&b, bits, matrix, nir_imm_int(&b, static_cast<int>(i)));
            elems[i] = nir_bcsel(&b, in8, v, zero);
        }
        store_cmat_elems(b, matrix, elems, bits);
        return true;
    }

    return false;
}

} // namespace

bool AirToNirLowerer::simd_matrix_elem(uint32_t type_id, enum glsl_base_type &elem) const {
    if (type_id >= cur_mod_->types.size() || cur_mod_->types[type_id].kind != TypeKind::Vector) return false;
    const AirType &e = cur_mod_->types[cur_mod_->types[type_id].elem_type];
    switch (e.kind) {
        case TypeKind::Float: elem = GLSL_TYPE_FLOAT; return true;
        case TypeKind::Half: elem = GLSL_TYPE_FLOAT16; return true;
        case TypeKind::BFloat16: elem = GLSL_TYPE_BFLOAT16; return true;
        case TypeKind::Integer:
            elem = e.bit_width == 8 ? GLSL_TYPE_INT8 : GLSL_TYPE_INT;
            return e.bit_width == 8 || e.bit_width == 32;
        default: return false;
    }
}

// Other code may use <64 x T> as an ordinary vector, so the module has to use matrices at all.
bool AirToNirLowerer::is_simd_matrix_type(uint32_t type_id) const {
    enum glsl_base_type elem;
    if (!simd_matrix_elem(type_id, elem) || cur_mod_->types[type_id].count != 64) return false;
    auto [it, added] = matrix_modules_.try_emplace(cur_mod_, false);
    if (added)
        for (const AirFunction &f : cur_mod_->functions)
            it->second |= starts_with(f.name, "air.simdgroup_matrix_8x8_");
    return it->second;
}

// Whether `callee` returns a matrix, and whether the hardware instruction computes it.
bool AirToNirLowerer::simd_matrix_call(const AirFunction &callee, enum glsl_base_type &elem, bool &hardware) const {
    if (!starts_with(callee.name, "air.simdgroup_matrix_8x8_") || callee.func_type_id >= cur_mod_->types.size())
        return false;
    const AirType &type = cur_mod_->types[callee.func_type_id];
    if (!simd_matrix_elem(type.elem_type, elem)) return false;
    hardware = false;
    enum glsl_base_type a, b, c = elem;
    if (!starts_with(callee.name, "air.simdgroup_matrix_8x8_multiply") || type.fields.size() < 2 ||
        !simd_matrix_elem(type.fields[0], a) || !simd_matrix_elem(type.fields[1], b) ||
        (type.fields.size() > 2 && !simd_matrix_elem(type.fields[2], c)))
        return true;
    const shader_info &info = b_.shader->info;
    if (compiler_opts_.matrix_policy == NM_MATRIX_FMA_SCALAR) {
        hardware = false;
        return true;
    }
    if (compiler_opts_.matrix_policy == NM_MATRIX_INTEL_DPAS_SX8) {
        const bool fp16_acc_ok = (compiler_opts_.intel_dpas_exec_size >= 16u);
        const bool bf16_ok = compiler_opts_.intel_dpas_has_bf16;
        hardware = a == b && c == elem && info.stage == MESA_SHADER_COMPUTE &&
                   ((a == GLSL_TYPE_FLOAT16 && (elem == GLSL_TYPE_FLOAT || (fp16_acc_ok && elem == GLSL_TYPE_FLOAT16))) ||
                    (bf16_ok && a == GLSL_TYPE_BFLOAT16 && (elem == GLSL_TYPE_FLOAT || (fp16_acc_ok && elem == GLSL_TYPE_BFLOAT16))) ||
                    (a == GLSL_TYPE_INT8 && elem == GLSL_TYPE_INT));
        return true;
    }
    // Zero-LDS VGPR materialization removes the old 256-thread / fixed-workgroup staging cap.
    hardware = a == b && c == elem && info.stage == MESA_SHADER_COMPUTE &&
               ((a == GLSL_TYPE_FLOAT16 && (elem == GLSL_TYPE_FLOAT || elem == GLSL_TYPE_FLOAT16)) ||
                (a == GLSL_TYPE_BFLOAT16 && (elem == GLSL_TYPE_FLOAT || elem == GLSL_TYPE_BFLOAT16)) ||
                (a == GLSL_TYPE_INT8 && elem == GLSL_TYPE_INT));
    return true;
}

nir_variable *AirToNirLowerer::create_cmat_accumulator(enum glsl_base_type elem, enum glsl_cmat_use use,
                                                       const char *label) {
    g_simd_state.bind(b_, compiler_opts_);
    struct glsl_cmat_description desc{};
    desc.element_type = elem;
    desc.scope = SCOPE_SUBGROUP;
    desc.use = use;
    if (compiler_opts_.matrix_policy == NM_MATRIX_INTEL_DPAS_SX8) {
        const unsigned pf = 32u / (elem_bytes(elem) * 8u);
        const unsigned n_cols = (compiler_opts_.intel_dpas_exec_size == 8u) ? 8u : 16u;
        if (use == GLSL_CMAT_USE_A) {
            desc.rows = 8;
            desc.cols = 8u * pf;
        } else if (use == GLSL_CMAT_USE_B) {
            desc.rows = 8u * pf;
            desc.cols = n_cols;
        } else {
            desc.rows = 8;
            desc.cols = n_cols;
        }
    } else {
        desc.rows = 16;
        desc.cols = 16;
    }
    return nir_local_variable_create(b_.impl, glsl_cmat_type(&desc), label);
}

nir_def *AirToNirLowerer::simd_matrix_lane(const AirVal &v) {
    g_simd_state.bind(b_, compiler_opts_);
    if (v.cmat_lane) return v.cmat_lane;
    if (v.is_agg && v.agg.size() == 64 && v.agg[0].ssa && v.agg[1].ssa)
        return nir_vec2(&b_, v.agg[0].ssa, v.agg[1].ssa);
    if (v.ssa) { // only zero has the same elements in every layout
        for (unsigned c = 0; c < v.ssa->num_components; ++c)
            if (uint64_t bits = 0; !eval_const_u64(v.ssa, bits, c) || bits) return nullptr;
        return nir_imm_zero(&b_, 2, v.ssa->bit_size);
    }
    if (!v.cmat_var) return nullptr;
    return readback_cmat_to_lane(b_, v.cmat_var, v.cmat_elem);
}

nir_variable *AirToNirLowerer::simd_matrix_cmat(const AirVal &v, enum glsl_base_type elem, enum glsl_cmat_use use) {
    g_simd_state.bind(b_, compiler_opts_);
    if (v.cmat_var && elem_storage_matches(v.cmat_elem, elem)) {
        if (use == GLSL_CMAT_USE_ACCUMULATOR) return v.cmat_var;
        if (use == GLSL_CMAT_USE_B && compiler_opts_.matrix_policy == NM_MATRIX_AMD_WMMA_16X16_W32) {
            // GFX12 USE_B and USE_ACCUMULATOR share the identical VGPR layout; mask lanes >= 8 to 0
            // in case the accumulator carried non-zero constant padding.
            nir_variable *var = create_cmat_accumulator(elem, use, "simd_matrix");
            nir_def *dst = &nir_build_deref_var(&b_, var)->def;
            nir_def *src = &nir_build_deref_var(&b_, v.cmat_var)->def;
            const unsigned bits = elem_bytes(elem) * 8u;
            nir_def *in8 = nir_ult_imm(&b_, nir_load_subgroup_invocation(&b_), 8);
            nir_def *zero = nir_imm_zero(&b_, 1, bits);
            nir_def *elems[8];
            for (unsigned i = 0; i < 8; ++i) {
                nir_def *val = nir_cmat_extract(&b_, bits, src, nir_imm_int(&b_, static_cast<int>(i)));
                elems[i] = nir_bcsel(&b_, in8, val, zero);
            }
            store_cmat_elems(b_, dst, elems, bits);
            return var;
        }
    }

    nir_def *lane = simd_matrix_lane(v);
    const unsigned bytes = elem_bytes(elem);
    const unsigned bits = bytes * 8u;
    if (!lane || lane->bit_size != bits) return nullptr;

    // Reuse an already-materialized read-only A/B matrix within the same basic block (e.g. 2x2 tiles).
    const CmatCacheKey cache_key{lane, elem, use};
    if (use != GLSL_CMAT_USE_ACCUMULATOR) {
        if (auto it = g_simd_state.cmat_cache.find(cache_key); it != g_simd_state.cmat_cache.end()) {
            if (instr_precedes_cleanly(b_, it->second.block, it->second.def_instr, false))
                return it->second.var;
        }
    }

    nir_variable *var = create_cmat_accumulator(elem, use, "simd_matrix");
    nir_def *matrix = &nir_build_deref_var(&b_, var)->def;

    uint64_t first = 0, second = 0;
    const bool constant = eval_const_u64(lane, first, 0) && eval_const_u64(lane, second, 1);
    if (constant && first == second) {
        nir_def *val = nir_imm_intN_t(&b_, first, bits);
        if ((use == GLSL_CMAT_USE_ACCUMULATOR && compiler_opts_.matrix_policy == NM_MATRIX_AMD_WMMA_16X16_W32) || !first) {
            nir_cmat_construct(&b_, matrix, val);
        } else if (compiler_opts_.matrix_policy == NM_MATRIX_AMD_WMMA_16X16_W32) {
            nir_def *in8 = nir_ult_imm(&b_, nir_load_subgroup_invocation(&b_), 8);
            nir_cmat_construct(&b_, matrix, nir_bcsel(&b_, in8, val, nir_imm_zero(&b_, 1, bits)));
        } else {
            materialize_lane_to_cmat(b_, lane, matrix, use, bits);
        }
    } else {
        bool materialized = false;
        if (v.cmat_lane && compiler_opts_.matrix_policy == NM_MATRIX_AMD_WMMA_16X16_W32) {
            if (auto it = g_simd_state.loads.find(v.cmat_lane); it != g_simd_state.loads.end())
                materialized = try_materialize_direct_load(b_, it->second, matrix, elem, use);
        }
        if (!materialized)
            materialize_lane_to_cmat(b_, lane, matrix, use, bits);
    }

    if (use != GLSL_CMAT_USE_ACCUMULATOR) {
        nir_block *blk = nir_cursor_current_block(b_.cursor);
        nir_instr *tail = blk ? nir_block_last_instr(blk) : nullptr;
        if (blk && tail) g_simd_state.cmat_cache[cache_key] = CachedCmat{blk, tail, var};
    }
    return var;
}

// d[r][c] = c[r][c] + a[r][0] * b[0][c] + ... + a[r][7] * b[7][c], added in this order.
nir_def *AirToNirLowerer::simd_matrix_product(const AirVal &a, const AirVal &b, nir_def *sum) {
    nir_def *lanes[2] = {simd_matrix_lane(a), simd_matrix_lane(b)};
    if (!lanes[0] || !lanes[1]) return nullptr;
    nir_def *words[2][2];
    const unsigned count_a = to_words(b_, lanes[0], words[0]), count_b = to_words(b_, lanes[1], words[1]);
    // Rows 0..3 of b are in the lower half of the simdgroup, rows 4..7 in the upper half.
    nir_def *lower = nir_ult_imm(&b_, nir_load_subgroup_invocation(&b_), 16), *half[2][2];
    for (unsigned w = 0; w < count_b; ++w) {
        nir_def *own = words[1][w];
        nir_def *other = swap_lanes(b_, own, 16);
        half[0][w] = nir_bcsel(&b_, lower, own, other);
        half[1][w] = nir_bcsel(&b_, lower, other, own);
    }
    const bool integer = is_byte(a.cmat_elem);
    for (unsigned k = 0; k < 8; k += 2) {
        nir_def *moved[2];
        for (unsigned w = 0; w < count_a; ++w)
            moved[w] = permute(b_, words[0][w], 6, (k & 4) << 1 | (k & 2) >> 1);
        nir_def *left = widen(b_, from_words(b_, moved, lanes[0]->bit_size), a.cmat_elem, a.cmat_is_signed);
        for (unsigned e = 0; e < 2; ++e) {
            for (unsigned w = 0; w < count_b; ++w)
                moved[w] = permute(b_, half[(k + e) / 4][w], 9, (k + e) % 4 << 1);
            nir_def *right = widen(b_, from_words(b_, moved, lanes[1]->bit_size), b.cmat_elem, b.cmat_is_signed);
            nir_def *factor = nir_replicate(&b_, nir_channel(&b_, left, e), 2);
            sum = integer ? nir_iadd(&b_, sum, nir_imul(&b_, factor, right)) : nir_ffma(&b_, factor, right, sum);
        }
    }
    return sum;
}

// Loads or stores this thread's two elements. Two operand lists exist:
//   (pointer, bounds, strides {column, row}, origin), all <2 x i64>, from Metal's compiler
//   (pointer, origin <2 x i32>, row stride, transpose)
nir_def *AirToNirLowerer::simd_matrix_memory(const std::vector<AirVal> &args, size_t pointer, nir_def *store,
                                             unsigned bits) {
    g_simd_state.bind(b_, compiler_opts_);
    const PointerRef &p = args[pointer].ptr;
    nir_def *row, *col, *origin, *strides[2] = {nir_imm_int(&b_, 1), nir_imm_int(&b_, 8)};
    matrix_position(b_, row, col);
    const auto operand = [&](size_t i) { return pointer + i < args.size() ? args[pointer + i].ssa : nullptr; };
    const auto channel32 = [&](nir_def *v, unsigned c) { return as_u32(nir_channel(&b_, v, c)); };
    bool has_bounds = false;
    uint64_t bounds_x = 0, bounds_y = 0;
    if (operand(3) && operand(3)->num_components >= 2 && operand(2) && operand(2)->num_components >= 2) {
        origin = operand(3);
        for (unsigned i = 0; i < 2; ++i) strides[i] = channel32(operand(2), i);
        if (operand(1) && operand(1)->num_components >= 2 &&
            eval_const_u64(operand(1), bounds_x, 0) && eval_const_u64(operand(1), bounds_y, 1)) {
            has_bounds = true;
        }
    } else {
        origin = operand(1);
        if (!origin || origin->num_components < 2) return nullptr;
        if (operand(2)) strides[1] = channel32(operand(2), 0);
        bool transpose = false;
        if (operand(3) && !eval_const_bool(operand(3), transpose)) return nullptr;
        if (transpose) {
            std::swap(strides[0], strides[1]);
            origin = nir_vec2(&b_, nir_channel(&b_, origin, 1), nir_channel(&b_, origin, 0));
        }
    }
    const unsigned bytes = bits / 8;
    nir_def *origin_x = channel32(origin, 0);
    nir_def *origin_y = channel32(origin, 1);
    nir_def *first = nir_iadd(&b_, nir_imul(&b_, nir_iadd(&b_, origin_y, row), strides[1]),
                              nir_imul(&b_, nir_iadd(&b_, origin_x, col), strides[0]));
    nir_def *offsets[2] = {nir_imul_imm(&b_, first, bytes),
                           nir_imul_imm(&b_, nir_iadd(&b_, first, strides[0]), bytes)};
    uint64_t column = 0;
    const unsigned parts = eval_const_u64(strides[0], column) && column == 1 ? 1 : 2;
    const bool shared = p.kind == PtrKind::ThreadgroupBuffer;
    nir_def *va = shared ? nullptr : materialize_buffer_va(p), *loaded[2];
    if (!shared && !va) return nullptr;
    nir_def *base = shared ? threadgroup_offset(p, p.byte_offset ? p.byte_offset : nir_imm_int(&b_, 0)) : nullptr;
    // Global memory takes a pair of 16-bit elements in one access even when it is not 4-byte aligned.
    const unsigned align = !shared && parts == 1 && bytes == 2 ? 4 : bytes, count = 3 - parts;
    for (unsigned i = 0; i < parts; ++i) {
        nir_def *value = store ? (parts == 1 ? store : nir_channel(&b_, store, i)) : nullptr;
        nir_def *at = shared ? nir_iadd(&b_, base, offsets[i]) : nir_iadd(&b_, va, nir_u2u64(&b_, offsets[i]));
        if (store && shared) nir_store_shared(&b_, value, at, .align_mul = align);
        else if (store) nir_store_global(&b_, value, at, .align_mul = align);
        else if (shared) loaded[i] = nir_load_shared(&b_, count, bits, at, .align_mul = align);
        else loaded[i] = nir_load_global(&b_, count, bits, at, .align_mul = align);
    }
    if (store) return store;
    nir_def *result = parts == 1 ? loaded[0] : nir_vec2(&b_, loaded[0], loaded[1]);

    // Record load provenance for downstream direct-to-WMMA VGPR materialization.
    nir_block *blk = nir_cursor_current_block(b_.cursor);
    nir_instr *tail = blk ? nir_block_last_instr(blk) : nullptr;
    if (blk && tail) {
        SimdLoadProv prov{};
        prov.block = blk;
        prov.last_instr = tail;
        prov.shared = shared;
        prov.has_bounds = has_bounds;
        prov.ptr = p;
        prov.base = shared ? base : va;
        if (shared) {
            prov.base_align = proven_pow2_align(base);
        } else {
            // Metal device/constant buffers are 16B+ aligned; track proven offset alignment.
            const uint32_t off_al = p.byte_offset ? proven_pow2_align(p.byte_offset) : 16u;
            prov.base_align = p.kind == PtrKind::GlobalAddr ? 1u : off_al;
        }
        prov.origin_x = origin_x;
        prov.origin_y = origin_y;
        prov.col_stride = strides[0];
        prov.row_stride = strides[1];
        prov.bounds_x = bounds_x;
        prov.bounds_y = bounds_y;
        prov.bits = bits;
        g_simd_state.loads[result] = prov;
    }
    return result;
}

bool AirToNirLowerer::lower_simd_matrix(const std::string &name, const AirInst &inst, const std::vector<AirVal> &args,
                                        AirVal &out) {
    g_simd_state.bind(b_, compiler_opts_);
    const std::string op = name.substr(sizeof("air.simdgroup_matrix_8x8_") - 1);
    const auto unsupported = [&] {
        return status_ == NM_AIR_OK && fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC, "UNSUPPORTED(simdgroup: " + name + ")");
    };
    meta_.uses_subgroups = true;
    meta_.requires_simdgroup_32 = true;
    shader_info &info = b_.shader->info;
    info.min_subgroup_size = info.max_subgroup_size = 32;
    info.api_subgroup_size = 32;

    const AirFunction *callee = cur_mod_->lookup_function(inst.callee_val_id);
    enum glsl_base_type elem = GLSL_TYPE_FLOAT;
    bool hardware = false;
    if (starts_with(op, "store.")) {
        if (args.size() < 4 || !args[1].is_ptr) return unsupported();
        nir_def *lane = simd_matrix_lane(args[0]);
        return (lane && simd_matrix_memory(args, 1, lane, lane->bit_size)) || unsupported();
    }
    if (!callee || !simd_matrix_call(*callee, elem, hardware)) return unsupported();
    out.is_cmat = true;
    out.cmat_elem = elem;
    out.cmat_is_signed = op.find(".u8") == std::string::npos && op.find(".v64u8") == std::string::npos;

    if (starts_with(op, "load.")) {
        if (args.size() < 3 || !args[0].is_ptr) return unsupported();
        out.cmat_lane = simd_matrix_memory(args, 0, nullptr, elem_bytes(elem) * 8);
        if (out.cmat_lane) {
            if (auto it = g_simd_state.loads.find(out.cmat_lane); it != g_simd_state.loads.end())
                it->second.elem = (elem == GLSL_TYPE_INT8 && !out.cmat_is_signed) ? GLSL_TYPE_UINT8 : elem;
        }
        return out.cmat_lane || unsupported();
    }
    if (starts_with(op, "init_")) {
        if (args.empty() || !args[0].ssa || args[0].ssa->bit_size != elem_bytes(elem) * 8) return unsupported();
        nir_def *value[2] = {args[0].ssa, args[0].ssa};
        uint64_t bits = 0;
        if (!starts_with(op, "init_filled.") && !(eval_const_u64(value[0], bits) && !bits)) {
            nir_def *row, *col, *zero = nir_imm_zero(&b_, 1, value[0]->bit_size);
            matrix_position(b_, row, col);
            for (unsigned i = 0; i < 2; ++i)
                value[i] = nir_bcsel(&b_, nir_ieq(&b_, row, nir_iadd_imm(&b_, col, i)), value[i], zero);
        }
        out.cmat_lane = nir_vec2(&b_, value[0], value[1]);
        return true;
    }
    if (!starts_with(op, "multiply.") && !starts_with(op, "multiply_accumulate.")) return unsupported();
    AirVal in[3];
    const bool accumulate = starts_with(op, "multiply_accumulate.");
    if (args.size() < (accumulate ? 3u : 2u)) return unsupported();
    for (unsigned i = 0; i < (accumulate ? 3u : 2u); ++i) {
        in[i] = args[i];
        const AirType &type = cur_mod_->types[callee->func_type_id];
        if (!in[i].is_cmat && !simd_matrix_elem(type.fields[i], in[i].cmat_elem)) return unsupported();
    }
    if (!accumulate) {
        in[2].cmat_elem = elem;
        in[2].cmat_lane = nir_imm_zero(&b_, 2, elem_bytes(elem) * 8);
    }
    if (hardware && compiler_opts_.matrix_policy == NM_MATRIX_INTEL_DPAS_SX8 &&
        elem == GLSL_TYPE_INT && in[0].cmat_is_signed != in[1].cmat_is_signed) {
        // Intel DPAS requires homogeneous A/B signedness; mixed s8*u8 uses register dot-product.
        hardware = false;
    }
    if (!hardware) {
        nir_def *sum = simd_matrix_lane(in[2]);
        if (!sum) return unsupported();
        sum = simd_matrix_product(in[0], in[1], widen(b_, sum, in[2].cmat_elem, true));
        if (!sum) return unsupported();
        out.cmat_lane = elem == GLSL_TYPE_FLOAT16    ? nir_f2f16(&b_, sum)
                        : elem == GLSL_TYPE_BFLOAT16 ? air_to_nir_f32_to_bfloat_rte(&b_, sum)
                                                     : sum;
        return true;
    }
    info.cs.has_cooperative_matrix = true;
    const bool intel_unsigned_i32 =
        (compiler_opts_.matrix_policy == NM_MATRIX_INTEL_DPAS_SX8 &&
         elem == GLSL_TYPE_INT && !in[0].cmat_is_signed);
    const enum glsl_base_type acc_elem = intel_unsigned_i32 ? GLSL_TYPE_UINT : elem;
    nir_variable *vars[3];
    const enum glsl_cmat_use uses[3] = {GLSL_CMAT_USE_A, GLSL_CMAT_USE_B, GLSL_CMAT_USE_ACCUMULATOR};
    for (unsigned i = 0; i < 3; ++i) {
        enum glsl_base_type mat_elem = (i == 2) ? acc_elem : in[i].cmat_elem;
        if (mat_elem == GLSL_TYPE_INT8 && !in[i].cmat_is_signed) mat_elem = GLSL_TYPE_UINT8;
        vars[i] = simd_matrix_cmat(in[i], mat_elem, uses[i]);
        if (!vars[i]) return unsupported();
    }
    unsigned sign = 0;
    if (elem == GLSL_TYPE_INT) {
        if (intel_unsigned_i32) {
            sign = 0u;
        } else {
            sign = NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED;
            if (in[0].cmat_is_signed) sign |= NIR_CMAT_A_SIGNED;
            if (in[1].cmat_is_signed) sign |= NIR_CMAT_B_SIGNED;
        }
    }
    out.cmat_var = create_cmat_accumulator(acc_elem, GLSL_CMAT_USE_ACCUMULATOR, "simd_matrix_product");
    out.cmat_elem = acc_elem;
    nir_cmat_muladd(&b_, &nir_build_deref_var(&b_, out.cmat_var)->def, &nir_build_deref_var(&b_, vars[0])->def,
                    &nir_build_deref_var(&b_, vars[1])->def, &nir_build_deref_var(&b_, vars[2])->def,
                    .saturate = false, .cmat_signed_mask = static_cast<nir_cmat_signed>(sign));
    return true;
}

// Arrays of matrices in thread memory keep the two owned elements of each matrix only.
bool AirToNirLowerer::simd_matrix_array(uint32_t type_id, uint64_t &count, uint32_t &matrix_type) const {
    if (is_simd_matrix_type(type_id)) {
        if (count && matrix_type != type_id) return false;
        matrix_type = type_id;
        ++count;
        return true;
    }
    if (type_id >= cur_mod_->types.size()) return false;
    const AirType &t = cur_mod_->types[type_id];
    if (t.kind == TypeKind::Struct) {
        for (uint32_t field : t.fields)
            if (!simd_matrix_array(field, count, matrix_type)) return false;
        return !t.fields.empty();
    }
    if (t.kind != TypeKind::Array || !t.count) return false;
    uint64_t each = 0;
    if (!simd_matrix_array(t.elem_type, each, matrix_type)) return false;
    count += each * t.count;
    return true;
}

// Offset inside the reduced array. `owned` stays null when the access certainly hits owned elements.
nir_def *AirToNirLowerer::simd_matrix_array_offset(uint32_t stride, nir_def *offset, nir_def *&owned) {
    const uint32_t kept = stride / 32;
    nir_def *index = nir_udiv_imm(&b_, offset, stride), *rest = nir_umod_imm(&b_, offset, stride);
    uint64_t constant = 0;
    if (!eval_const_u64(rest, constant) || constant >= kept) owned = nir_ult_imm(&b_, rest, kept);
    return nir_iadd(&b_, nir_imul_imm(&b_, index, kept), nir_umin(&b_, rest, nir_imm_int(&b_, kept - 1)));
}

} // namespace detail
#endif // NM_AIR_HAS_MESA
} // namespace nm::air
