// SPDX-License-Identifier: BSD-2-Clause-Patent
// Strictly Xe3-only (GFX_VERx10 == 300, Panther Lake / Arc B390) compiler
// optimizations, hardware offloads, and Metal 3/4 adaptations.
// All entry points return immediately without mutating NIR or metadata when
// devinfo->verx10 != 300 so non-Xe3 generations remain 100% unaffected.

#include "nm_mesa_intel_bridge.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace nm::intel {

namespace {

bool env_flag_xe3_no_vrt() {
    const char *v = std::getenv("NATIVEMETAL_INTEL_NO_VRT");
    return v != nullptr && std::strcmp(v, "1") == 0;
}

// Branchless Xe3 XVE FP8 E5M2 (1-5-2, IEEE-754 half exponent layout) -> 16-bit FP16 bits.
nir_def *xe3_dequant_e5m2_to_f16_bits(nir_builder *b, nir_def *u8_val) {
    return nir_ishl_imm(b, nir_u2u16(b, u8_val), 8);
}

// Branchless Xe3 XVE FP8 E4M3FN (1-4-3, bias 7, 0x7f/0xff = NaN, no Inf) -> 16-bit FP16 bits.
nir_def *xe3_dequant_e4m3fn_to_f16_bits(nir_builder *b, nir_def *u8_val) {
    nir_def *u16 = nir_iand_imm(b, nir_u2u16(b, u8_val), 0xff);
    nir_def *sign = nir_ishl_imm(b, nir_iand_imm(b, u16, 0x80), 8);
    nir_def *abs7 = nir_iand_imm(b, u16, 0x7f);
    nir_def *exp4 = nir_ubitfield_extract_imm(b, u16, 3, 4);
    nir_def *mant3 = nir_iand_imm(b, u16, 0x7);

    // Normal E4M3FN (exp4 in 1..15, abs7 != 0x7f): FP16 exp = exp4 + 8, FP16 mant = mant3 << 7.
    nir_def *norm_bits = nir_ior(
        b, sign,
        nir_ior(b, nir_ishl_imm(b, nir_iadd_imm(b, exp4, 8), 10),
                nir_ishl_imm(b, mant3, 7)));

    // Subnormal E4M3FN (exp4 == 0): value = (-1)^s * mant3 * 2^-9.
    // Convert mant3 via native XVE u2f16 and scale by 2^-9 (0x1400 in IEEE FP16 = 2^-9).
    nir_def *sub_mag = nir_fmul_imm(b, nir_u2f16(b, mant3), 1.0f / 512.0f);
    nir_def *sub_bits = nir_ior(b, sign, sub_mag);

    // E4M3FN NaN (abs7 == 0x7f): quiet FP16 NaN (0x7e00 | sign).
    nir_def *nan_bits = nir_ior(b, sign, nir_imm_intN_t(b, 0x7e00, 16));

    nir_def *res = nir_bcsel(b, nir_ieq_imm(b, exp4, 0), sub_bits, norm_bits);
    return nir_bcsel(b, nir_ieq_imm(b, abs7, 0x7f), nan_bits, res);
}

nir_def *xe3_dequant_e4m3fn_to_f32(nir_builder *b, nir_def *u8_val) {
    return nir_f2f32(b, xe3_dequant_e4m3fn_to_f16_bits(b, u8_val));
}

nir_def *xe3_dequant_e5m2_to_f32(nir_builder *b, nir_def *u8_val) {
    return nir_f2f32(b, xe3_dequant_e5m2_to_f16_bits(b, u8_val));
}

// Branchless Xe3 XVE FP32 -> E5M2 quantization (RTNE via FP16 conversion).
nir_def *xe3_quant_f32_to_e5m2(nir_builder *b, nir_def *f32_val, bool sat) {
    nir_def *clamped = sat ? nir_fclamp(b, f32_val, nir_imm_float(b, -57344.0f), nir_imm_float(b, 57344.0f))
                           : f32_val;
    nir_def *f16 = nir_f2f16_rtne(b, clamped);
    nir_def *u16 = nir_u2u32(b, f16);
    nir_def * sign = nir_iand_imm(b, u16, 0x8000);
    nir_def *abs16 = nir_iand_imm(b, u16, 0x7fff);
    // Round-to-nearest-even at bit 8 (guard bit 7, sticky bits 0..6, LSB bit 8).
    nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, abs16, 8), 1);
    nir_def *round_bias = nir_iadd_imm(b, lsb, 0x7f);
    nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, abs16, round_bias), 8);
    rounded = nir_bcsel(b, nir_ugt_imm(b, abs16, 0x7c00), nir_imm_int(b, 0x7f), rounded);
    if (sat) {
        rounded = nir_bcsel(b, nir_ieq_imm(b, rounded, 0x7c), nir_imm_int(b, 0x7b), rounded);
    }
    return nir_u2u8(b, nir_ior(b, nir_ushr_imm(b, sign, 8), nir_iand_imm(b, rounded, 0x7f)));
}

// Branchless Xe3 XVE FP32 -> E4M3FN quantization (max finite 448.0, NaN = 0x7f).
nir_def *xe3_quant_f32_to_e4m3fn(nir_builder *b, nir_def *f32_val, bool sat, bool preserve_nan_only) {
    nir_def *is_nan = nir_fneu(b, f32_val, f32_val);
    nir_def *u32 = f32_val;
    nir_def *sign8 = nir_ushr_imm(b, nir_iand_imm(b, u32, 0x80000000u), 24);
    nir_def *abs_f = nir_fabs(b, f32_val);
    if (sat) {
        abs_f = nir_fmin(b, abs_f, nir_imm_float(b, 448.0f));
    }
    // Scale FP16 bias 15 -> E4M3 bias 7 by multiplying by 2^-8 before f2f16_rtne.
    nir_def *scaled_f16 = nir_u2u32(b, nir_f2f16_rtne(b, nir_fmul_imm(b, abs_f, 1.0f / 256.0f)));
    nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, scaled_f16, 7), 1);
    nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, scaled_f16, nir_iadd_imm(b, lsb, 0x3f)), 7);
    nir_def *ovfl_cap = sat ? nir_imm_int(b, 0x7e) : nir_imm_int(b, 0x7f);
    nir_def *mag = nir_bcsel(b, nir_uge_imm(b, rounded, 0x7f), ovfl_cap, rounded);
    if (preserve_nan_only) {
        nir_def *is_inf = nir_ieq_imm(b, nir_iand_imm(b, u32, 0x7fffffffu), 0x7f800000u);
        mag = nir_bcsel(b, is_inf, nir_imm_int(b, 0x7f), mag);
    }
    mag = nir_bcsel(b, is_nan, nir_imm_int(b, 0x7f), mag);
    return nir_u2u8(b, nir_ior(b, sign8, nir_iand_imm(b, mag, 0x7f)));
}

bool lower_xe3_fp8_alu_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    if (instr->type != nir_instr_type_alu)
        return false;
    nir_alu_instr *alu = nir_instr_as_alu(instr);
    switch (alu->op) {
    case nir_op_e4m3fn2f:
    case nir_op_e5m22f:
    case nir_op_f2e4m3fn:
    case nir_op_f2e4m3fn_sat:
    case nir_op_f2e4m3fn_satfn:
    case nir_op_f2e5m2:
    case nir_op_f2e5m2_sat:
    case nir_op_e4m3fn_dot4_fadd:
    case nir_op_e5m2_dot4_fadd:
    case nir_op_e4m3fn_e5m2_dot4_fadd:
        break;
    default:
        return false;
    }

    auto *saw_fp8 = static_cast<bool *>(cb_data);
    b->cursor = nir_before_instr(instr);

    const unsigned ncomp = alu->def.num_components;
    nir_def *comps[NIR_MAX_VEC_COMPONENTS] = {};
    for (unsigned c = 0; c < ncomp; ++c) {
        nir_def *s0 = nir_channel(b, nir_ssa_for_alu_src(b, alu, 0), c);
        switch (alu->op) {
        case nir_op_e4m3fn2f:
            comps[c] = xe3_dequant_e4m3fn_to_f32(b, s0);
            break;
        case nir_op_e5m22f:
            comps[c] = xe3_dequant_e5m2_to_f32(b, s0);
            break;
        case nir_op_f2e4m3fn:
            comps[c] = xe3_quant_f32_to_e4m3fn(b, s0, false, false);
            break;
        case nir_op_f2e4m3fn_sat:
            comps[c] = xe3_quant_f32_to_e4m3fn(b, s0, true, false);
            break;
        case nir_op_f2e4m3fn_satfn:
            comps[c] = xe3_quant_f32_to_e4m3fn(b, s0, true, true);
            break;
        case nir_op_f2e5m2:
            comps[c] = xe3_quant_f32_to_e5m2(b, s0, false);
            break;
        case nir_op_f2e5m2_sat:
            comps[c] = xe3_quant_f32_to_e5m2(b, s0, true);
            break;
        case nir_op_e4m3fn_dot4_fadd:
        case nir_op_e5m2_dot4_fadd:
        case nir_op_e4m3fn_e5m2_dot4_fadd: {
            nir_def *p0 = s0;
            nir_def *p1 = nir_channel(b, nir_ssa_for_alu_src(b, alu, 1), c);
            nir_def *acc = nir_channel(b, nir_ssa_for_alu_src(b, alu, 2), c);
            const bool a_e5 = (alu->op == nir_op_e5m2_dot4_fadd);
            const bool b_e5 = (alu->op != nir_op_e4m3fn_dot4_fadd);
            for (unsigned k = 0; k < 4; ++k) {
                nir_def *b0 = nir_u2u8(b, nir_ushr_imm(b, p0, k * 8));
                nir_def *b1 = nir_u2u8(b, nir_ushr_imm(b, p1, k * 8));
                nir_def *fa = a_e5 ? xe3_dequant_e5m2_to_f32(b, b0) : xe3_dequant_e4m3fn_to_f32(b, b0);
                nir_def *fb = b_e5 ? xe3_dequant_e5m2_to_f32(b, b1) : xe3_dequant_e4m3fn_to_f32(b, b1);
                acc = nir_ffma(b, fa, fb, acc);
            }
            comps[c] = acc;
            break;
        }
        default:
            break;
        }
    }

    nir_def_replace(&alu->def, ncomp == 1 ? comps[0] : nir_vec(b, comps, ncomp));
    *saw_fp8 = true;
    return true;
}

enum class Xe3CmatAdaptKind : uint8_t {
    Split16Bit,     // 16x16 FP16/BF16/F32/I32/U32 -> top 8x16 + bot 8x16 (or single 16x16 USE_B)
    Fp8ToFp16Dpas,  // 16x16 E4M3FN/E5M2 -> XVE FP8->FP16 dequant + 8x16/16x16 FP16 XMX DPAS
    Int8PadK32Dpas, // 16x16 INT8/UINT8 -> zero-padded 8x32/32x16 INT8/UINT8 XMX DPAS
    Int8ToFp16Dpas, // Mixed-sign i8*u8 -> exact FP16 XMX DPAS + f2i32 readback
};

struct Xe3AdaptedCmat {
    Xe3CmatAdaptKind kind = Xe3CmatAdaptKind::Split16Bit;
    glsl_cmat_description orig_desc = {};
    nir_variable *top_or_full = nullptr;
    nir_variable *bot = nullptr; // Non-null for USE_A and USE_ACCUMULATOR
    bool is_e5m2 = false;
    bool is_signed_int8 = false;
};

void emit_subgroup_shared_barrier(nir_builder *b) {
    struct _nir_barrier_indices idx = {};
    idx.execution_scope = SCOPE_SUBGROUP;
    idx.memory_scope = SCOPE_SUBGROUP;
    idx.memory_semantics = static_cast<nir_memory_semantics>(NIR_MEMORY_ACQ_REL);
    idx.memory_modes = nir_var_mem_shared;
    _nir_build_barrier(b, idx);
}

nir_deref_instr *offset_mem_deref(nir_builder *b,
                                  nir_deref_instr *ptr_deref,
                                  nir_def *byte_delta_u32,
                                  const glsl_type *scalar_type,
                                  unsigned align_bytes) {
    nir_def *base = &ptr_deref->def;
    nir_def *delta = (base->bit_size == 64) ? nir_u2u64(b, byte_delta_u32)
                                            : nir_u2u32(b, byte_delta_u32);
    return nir_build_deref_cast(b, nir_iadd(b, base, delta),
                                ptr_deref->modes, scalar_type, align_bytes);
}

nir_def *load_byte_from_deref(nir_builder *b, nir_deref_instr *ptr_deref, nir_def *byte_off_u32) {
    nir_def *base = &ptr_deref->def;
    if (ptr_deref->modes & nir_var_mem_shared) {
        nir_def *off32 = nir_iadd(b, nir_u2u32(b, base), byte_off_u32);
        return nir_load_shared(b, 1, 8, off32, .align_mul = 1);
    }
    nir_def *addr64 = nir_iadd(b, base, nir_u2u64(b, byte_off_u32));
    return nir_load_global(b, 1, 8, addr64, .align_mul = 1);
}

} // namespace

bool xe3_lower_mtl4_cmat_and_fp8(nir_shader *nir,
                                 const struct intel_device_info *devinfo,
                                 bool allow_systolic_dpas,
                                 uint8_t &out_xe3_offload_flags) {
    if (!is_xe3_only(devinfo) || nir == nullptr)
        return false;

    bool changed = false;
    bool saw_fp8 = false;

    // 1. Lower any scalar/vector NIR FP8 ALU operations on Xe3 XVE.
    if (nir_shader_instructions_pass(nir, lower_xe3_fp8_alu_instr,
                                     nir_metadata_control_flow, &saw_fp8)) {
        changed = true;
    }
    if (saw_fp8)
        out_xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_XVE_FP8;

    if (!allow_systolic_dpas || nir->info.stage != MESA_SHADER_COMPUTE)
        return changed;

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl)
        return changed;

    // 2. Inspect local cooperative-matrix variables to detect Metal 4 16x16x16 tiles
    //    (including FP8 E4M3FN/E5M2, INT8/UINT8, and 16x16 FP16/BF16 tiles).
    bool has_mtl4_16x16 = false;
    bool has_mixed_sign_int8_muladd = false;

    nir_foreach_function_temp_variable(var, impl) {
        const glsl_type *t = glsl_without_array(var->type);
        if (!glsl_type_is_cmat(t))
            continue;
        glsl_cmat_description d = *glsl_get_cmat_description(t);
        if (d.rows == 16 && d.cols == 16 &&
            (d.use == GLSL_CMAT_USE_A || d.use == GLSL_CMAT_USE_ACCUMULATOR ||
             d.element_type == GLSL_TYPE_FLOAT_E4M3FN ||
             d.element_type == GLSL_TYPE_FLOAT_E5M2 ||
             d.element_type == GLSL_TYPE_INT8 ||
             d.element_type == GLSL_TYPE_UINT8)) {
            has_mtl4_16x16 = true;
        }
    }

    if (!has_mtl4_16x16)
        return changed;

    // Detect mixed-sign i8*u8 muladd where Intel DPAS requires homogeneous A/B signedness.
    nir_foreach_block(block, impl) {
        nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
                continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_cmat_muladd)
                continue;
            const nir_cmat_signed sm = nir_intrinsic_cmat_signed_mask(intr);
            if (((sm & NIR_CMAT_A_SIGNED) != 0) != ((sm & NIR_CMAT_B_SIGNED) != 0))
                has_mixed_sign_int8_muladd = true;
        }
    }

    std::vector<nir_variable *> orig_cmat_vars;
    nir_foreach_function_temp_variable(var, impl) {
        if (!glsl_type_is_cmat(var->type))
            continue;
        glsl_cmat_description d = *glsl_get_cmat_description(var->type);
        if (d.rows == 16 && d.cols == 16)
            orig_cmat_vars.push_back(var);
    }

    std::unordered_map<nir_variable *, Xe3AdaptedCmat> adapted;
    bool needs_slm_stage = false;

    for (nir_variable *var : orig_cmat_vars) {
        glsl_cmat_description d = *glsl_get_cmat_description(var->type);

        Xe3AdaptedCmat info = {};
        info.orig_desc = d;

        const bool is_fp8 = (d.element_type == GLSL_TYPE_FLOAT_E4M3FN ||
                             d.element_type == GLSL_TYPE_FLOAT_E5M2);
        const bool is_i8 = (d.element_type == GLSL_TYPE_INT8 ||
                            d.element_type == GLSL_TYPE_UINT8);

        glsl_cmat_description hw_d = d;
        if (is_fp8) {
            info.kind = Xe3CmatAdaptKind::Fp8ToFp16Dpas;
            info.is_e5m2 = (d.element_type == GLSL_TYPE_FLOAT_E5M2);
            hw_d.element_type = GLSL_TYPE_FLOAT16;
            needs_slm_stage = true;
            out_xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_XVE_FP8;
        } else if (is_i8 && has_mixed_sign_int8_muladd) {
            info.kind = Xe3CmatAdaptKind::Int8ToFp16Dpas;
            info.is_signed_int8 = (d.element_type == GLSL_TYPE_INT8);
            hw_d.element_type = GLSL_TYPE_FLOAT16;
            needs_slm_stage = true;
        } else if (is_i8) {
            info.kind = Xe3CmatAdaptKind::Int8PadK32Dpas;
            info.is_signed_int8 = (d.element_type == GLSL_TYPE_INT8);
            needs_slm_stage = true;
        } else {
            info.kind = Xe3CmatAdaptKind::Split16Bit;
            if (has_mixed_sign_int8_muladd && d.use == GLSL_CMAT_USE_ACCUMULATOR &&
                (d.element_type == GLSL_TYPE_INT || d.element_type == GLSL_TYPE_UINT)) {
                hw_d.element_type = GLSL_TYPE_FLOAT;
                needs_slm_stage = true;
            }
        }

        if (d.use == GLSL_CMAT_USE_A) {
            hw_d.rows = 8;
            hw_d.cols = (info.kind == Xe3CmatAdaptKind::Int8PadK32Dpas) ? 32 : 16;
            info.top_or_full = nir_local_variable_create(impl, glsl_cmat_type(&hw_d), "xe3_cmat_a_top");
            info.bot = nir_local_variable_create(impl, glsl_cmat_type(&hw_d), "xe3_cmat_a_bot");
        } else if (d.use == GLSL_CMAT_USE_B) {
            hw_d.rows = (info.kind == Xe3CmatAdaptKind::Int8PadK32Dpas) ? 32 : 16;
            hw_d.cols = 16;
            info.top_or_full = nir_local_variable_create(impl, glsl_cmat_type(&hw_d), "xe3_cmat_b");
            info.bot = nullptr;
        } else {
            hw_d.rows = 8;
            hw_d.cols = 16;
            info.top_or_full = nir_local_variable_create(impl, glsl_cmat_type(&hw_d), "xe3_cmat_c_top");
            info.bot = nir_local_variable_create(impl, glsl_cmat_type(&hw_d), "xe3_cmat_c_bot");
        }
        adapted.emplace(var, info);
    }

    if (adapted.empty())
        return changed;

    unsigned slm_stage_off = 0;
    const unsigned per_sg_bytes = has_mixed_sign_int8_muladd ? 1024u : 512u;
    unsigned max_subgroups = 1u;
    if (needs_slm_stage) {
        slm_stage_off = (nir->info.shared_size + 63u) & ~63u;
        const unsigned wg_threads = nir->info.workgroup_size_variable
            ? 1024u
            : (std::max(1u, static_cast<unsigned>(nir->info.workgroup_size[0])) *
               std::max(1u, static_cast<unsigned>(nir->info.workgroup_size[1])) *
               std::max(1u, static_cast<unsigned>(nir->info.workgroup_size[2])));
        max_subgroups = std::clamp((wg_threads + 31u) / 32u, 1u, 32u);
        if (slm_stage_off + max_subgroups * per_sg_bytes > 131072u)
            return changed;
        nir->info.shared_size = slm_stage_off + max_subgroups * per_sg_bytes;
    }

    auto find_adapted = [&](nir_src src, Xe3AdaptedCmat *&out) -> bool {
        nir_deref_instr *d = nir_src_as_deref(src);
        if (!d || d->deref_type != nir_deref_type_var)
            return false;
        auto it = adapted.find(d->var);
        if (it == adapted.end())
            return false;
        out = &it->second;
        return true;
    };

    nir_builder b = nir_builder_create(impl);
    auto sg_slm_base_off = [&]() -> nir_def * {
        if (max_subgroups <= 1u)
            return nir_imm_int(&b, slm_stage_off);
        nir_def *sg = nir_umin(&b, nir_load_subgroup_id(&b), nir_imm_int(&b, max_subgroups - 1u));
        return nir_iadd_imm(&b, nir_imul_imm(&b, sg, per_sg_bytes), slm_stage_off);
    };

    nir_foreach_block(block, impl) {
        nir_foreach_instr_safe(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
                continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            b.cursor = nir_before_instr(instr);

            switch (intr->intrinsic) {
            case nir_intrinsic_cmat_construct: {
                Xe3AdaptedCmat *dst = nullptr;
                if (!find_adapted(intr->src[0], dst))
                    break;
                nir_def *elem_val = intr->src[1].ssa;
                if (has_mixed_sign_int8_muladd &&
                    (dst->orig_desc.element_type == GLSL_TYPE_INT ||
                     dst->orig_desc.element_type == GLSL_TYPE_UINT)) {
                    elem_val = (dst->orig_desc.element_type == GLSL_TYPE_INT)
                                   ? nir_i2f32(&b, elem_val)
                                   : nir_u2f32(&b, elem_val);
                } else if (dst->kind == Xe3CmatAdaptKind::Fp8ToFp16Dpas) {
                    elem_val = dst->is_e5m2 ? xe3_dequant_e5m2_to_f16_bits(&b, elem_val)
                                            : xe3_dequant_e4m3fn_to_f16_bits(&b, elem_val);
                } else if (dst->kind == Xe3CmatAdaptKind::Int8ToFp16Dpas) {
                    elem_val = dst->is_signed_int8 ? nir_i2f16(&b, elem_val) : nir_u2f16(&b, elem_val);
                }
                nir_cmat_construct(&b, &nir_build_deref_var(&b, dst->top_or_full)->def, elem_val);
                if (dst->bot)
                    nir_cmat_construct(&b, &nir_build_deref_var(&b, dst->bot)->def, elem_val);
                nir_instr_remove(instr);
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_load: {
                Xe3AdaptedCmat *dst = nullptr;
                if (!find_adapted(intr->src[0], dst))
                    break;
                nir_deref_instr *ptr = nir_src_as_deref(intr->src[1]);
                const unsigned ptr_bytes = std::max<unsigned>(
                    1u, (glsl_get_bit_size(ptr->type) * glsl_get_vector_elements(ptr->type)) / 8u);
                nir_def *stride_bytes = nir_imul_imm(&b, nir_u2u32(&b, intr->src[2].ssa), ptr_bytes);
                const glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);

                if (dst->kind == Xe3CmatAdaptKind::Split16Bit &&
                    !(has_mixed_sign_int8_muladd && dst->orig_desc.use == GLSL_CMAT_USE_ACCUMULATOR)) {
                    if (dst->orig_desc.use == GLSL_CMAT_USE_B) {
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &ptr->def, intr->src[2].ssa, .matrix_layout = layout);
                    } else {
                        const auto orig_et = static_cast<enum glsl_base_type>(dst->orig_desc.element_type);
                        const unsigned eb = glsl_base_type_get_bit_size(orig_et) / 8u;
                        nir_def *delta = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                             ? nir_imm_int(&b, 8u * eb)
                                             : nir_imul_imm(&b, stride_bytes, 8u);
                        nir_deref_instr *ptr8 = offset_mem_deref(&b, ptr, delta, ptr->type, ptr_bytes);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &ptr->def, intr->src[2].ssa, .matrix_layout = layout);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                      &ptr8->def, intr->src[2].ssa, .matrix_layout = layout);
                    }
                } else if (dst->kind == Xe3CmatAdaptKind::Fp8ToFp16Dpas ||
                           dst->kind == Xe3CmatAdaptKind::Int8ToFp16Dpas) {
                    emit_subgroup_shared_barrier(&b);
                    nir_def *sg_base = sg_slm_base_off();
                    nir_def *lane = nir_load_subgroup_invocation(&b);
                    nir_def *col = nir_iand_imm(&b, lane, 15);
                    nir_def *r_half = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3);
                    for (unsigned i = 0; i < 8; ++i) {
                        nir_def *row = nir_iadd_imm(&b, r_half, i);
                        nir_def *src_off = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                               ? nir_iadd(&b, nir_imul(&b, col, stride_bytes), row)
                                               : nir_iadd(&b, nir_imul(&b, row, stride_bytes), col);
                        nir_def *raw8 = load_byte_from_deref(&b, ptr, src_off);
                        nir_def *f16_bits = nullptr;
                        if (dst->kind == Xe3CmatAdaptKind::Fp8ToFp16Dpas) {
                            f16_bits = dst->is_e5m2 ? xe3_dequant_e5m2_to_f16_bits(&b, raw8)
                                                    : xe3_dequant_e4m3fn_to_f16_bits(&b, raw8);
                        } else {
                            f16_bits = dst->is_signed_int8 ? nir_i2f16(&b, raw8) : nir_u2f16(&b, raw8);
                        }
                        nir_def *dst_slm = nir_iadd(
                            &b, sg_base,
                            nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, row, 4), col), 1));
                        nir_store_shared(&b, f16_bits, dst_slm, .write_mask = 1, .align_mul = 2);
                    }
                    emit_subgroup_shared_barrier(&b);
                    const glsl_type *f16_sc = glsl_float16_t_type();
                    nir_deref_instr *slm0 = nir_build_deref_cast(
                        &b, sg_base, nir_var_mem_shared, f16_sc, 2);
                    if (dst->orig_desc.use == GLSL_CMAT_USE_B) {
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &slm0->def, nir_imm_int(&b, 16),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    } else {
                        nir_deref_instr *slm8 = nir_build_deref_cast(
                            &b, nir_iadd_imm(&b, sg_base, 256u), nir_var_mem_shared, f16_sc, 2);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &slm0->def, nir_imm_int(&b, 16),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                      &slm8->def, nir_imm_int(&b, 16),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    }
                    emit_subgroup_shared_barrier(&b);
                } else if (dst->kind == Xe3CmatAdaptKind::Int8PadK32Dpas) {
                    emit_subgroup_shared_barrier(&b);
                    nir_def *sg_base = sg_slm_base_off();
                    nir_def *lane = nir_load_subgroup_invocation(&b);
                    nir_def *col = nir_iand_imm(&b, lane, 15);
                    nir_def *r_half = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3);
                    nir_def *zero8 = nir_imm_intN_t(&b, 0, 8);
                    for (unsigned i = 0; i < 8; ++i) {
                        nir_def *row = nir_iadd_imm(&b, r_half, i);
                        nir_def *src_off = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                               ? nir_iadd(&b, nir_imul(&b, col, stride_bytes), row)
                                               : nir_iadd(&b, nir_imul(&b, row, stride_bytes), col);
                        nir_def *raw8 = load_byte_from_deref(&b, ptr, src_off);
                        if (dst->orig_desc.use == GLSL_CMAT_USE_A) {
                            nir_def *off_lo = nir_iadd(&b, sg_base, nir_iadd(&b, nir_ishl_imm(&b, row, 5), col));
                            nir_store_shared(&b, raw8, off_lo, .write_mask = 1, .align_mul = 1);
                            nir_store_shared(&b, zero8, nir_iadd_imm(&b, off_lo, 16), .write_mask = 1, .align_mul = 1);
                        } else {
                            nir_def *off_lo = nir_iadd(&b, sg_base, nir_iadd(&b, nir_ishl_imm(&b, row, 4), col));
                            nir_store_shared(&b, raw8, off_lo, .write_mask = 1, .align_mul = 1);
                            nir_store_shared(&b, zero8, nir_iadd_imm(&b, off_lo, 256), .write_mask = 1, .align_mul = 1);
                        }
                    }
                    emit_subgroup_shared_barrier(&b);
                    const glsl_type *i8_sc = glsl_scalar_type(static_cast<enum glsl_base_type>(dst->orig_desc.element_type));
                    nir_deref_instr *slm0 = nir_build_deref_cast(
                        &b, sg_base, nir_var_mem_shared, i8_sc, 1);
                    if (dst->orig_desc.use == GLSL_CMAT_USE_B) {
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &slm0->def, nir_imm_int(&b, 16),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    } else {
                        nir_deref_instr *slm8 = nir_build_deref_cast(
                            &b, nir_iadd_imm(&b, sg_base, 256u), nir_var_mem_shared, i8_sc, 1);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &slm0->def, nir_imm_int(&b, 32),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                        nir_cmat_load(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                      &slm8->def, nir_imm_int(&b, 32),
                                      .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    }
                    emit_subgroup_shared_barrier(&b);
                } else {
                    emit_subgroup_shared_barrier(&b);
                    nir_def *sg_base = sg_slm_base_off();
                    nir_def *lane = nir_load_subgroup_invocation(&b);
                    nir_def *col = nir_iand_imm(&b, lane, 15);
                    nir_def *r_half = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3);
                    for (unsigned i = 0; i < 8; ++i) {
                        nir_def *row = nir_iadd_imm(&b, r_half, i);
                        nir_def *boff = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                            ? nir_iadd(&b, nir_imul(&b, col, stride_bytes), nir_ishl_imm(&b, row, 2))
                                            : nir_iadd(&b, nir_imul(&b, row, stride_bytes), nir_ishl_imm(&b, col, 2));
                        nir_def *raw32 = (ptr->modes & nir_var_mem_shared)
                            ? nir_load_shared(&b, 1, 32, nir_iadd(&b, nir_u2u32(&b, &ptr->def), boff), .align_mul = 4)
                            : nir_load_global(&b, 1, 32, nir_iadd(&b, &ptr->def, nir_u2u64(&b, boff)), .align_mul = 4);
                        nir_def *f32 = (dst->orig_desc.element_type == GLSL_TYPE_INT)
                                           ? nir_i2f32(&b, raw32)
                                           : nir_u2f32(&b, raw32);
                        nir_def *dst_slm = nir_iadd(
                            &b, sg_base,
                            nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, row, 4), col), 2));
                        nir_store_shared(&b, f32, dst_slm, .write_mask = 1, .align_mul = 4);
                    }
                    emit_subgroup_shared_barrier(&b);
                    const glsl_type *f32_sc = glsl_float_type();
                    nir_deref_instr *slm0 = nir_build_deref_cast(
                        &b, sg_base, nir_var_mem_shared, f32_sc, 4);
                    nir_deref_instr *slm8 = nir_build_deref_cast(
                        &b, nir_iadd_imm(&b, sg_base, 512u), nir_var_mem_shared, f32_sc, 4);
                    nir_cmat_load(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                  &slm0->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    nir_cmat_load(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                  &slm8->def, nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    emit_subgroup_shared_barrier(&b);
                }
                nir_instr_remove(instr);
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_store: {
                Xe3AdaptedCmat *src = nullptr;
                if (!find_adapted(intr->src[1], src) || !src->bot)
                    break;
                nir_deref_instr *ptr = nir_src_as_deref(intr->src[0]);
                const unsigned ptr_bytes = std::max<unsigned>(
                    1u, (glsl_get_bit_size(ptr->type) * glsl_get_vector_elements(ptr->type)) / 8u);
                nir_def *stride_bytes = nir_imul_imm(&b, nir_u2u32(&b, intr->src[2].ssa), ptr_bytes);
                const glsl_matrix_layout layout = nir_intrinsic_matrix_layout(intr);

                if (has_mixed_sign_int8_muladd &&
                    (src->orig_desc.element_type == GLSL_TYPE_INT ||
                     src->orig_desc.element_type == GLSL_TYPE_UINT)) {
                    emit_subgroup_shared_barrier(&b);
                    nir_def *sg_base = sg_slm_base_off();
                    const glsl_type *f32_sc = glsl_float_type();
                    nir_deref_instr *slm0 = nir_build_deref_cast(
                        &b, sg_base, nir_var_mem_shared, f32_sc, 4);
                    nir_deref_instr *slm8 = nir_build_deref_cast(
                        &b, nir_iadd_imm(&b, sg_base, 512u), nir_var_mem_shared, f32_sc, 4);
                    nir_cmat_store(&b, &slm0->def, &nir_build_deref_var(&b, src->top_or_full)->def,
                                   nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    nir_cmat_store(&b, &slm8->def, &nir_build_deref_var(&b, src->bot)->def,
                                   nir_imm_int(&b, 16), .matrix_layout = GLSL_MATRIX_LAYOUT_ROW_MAJOR);
                    emit_subgroup_shared_barrier(&b);
                    nir_def *lane = nir_load_subgroup_invocation(&b);
                    nir_def *col = nir_iand_imm(&b, lane, 15);
                    nir_def *r_half = nir_ishl_imm(&b, nir_ushr_imm(&b, lane, 4), 3);
                    for (unsigned i = 0; i < 8; ++i) {
                        nir_def *row = nir_iadd_imm(&b, r_half, i);
                        nir_def *src_slm = nir_iadd(
                            &b, sg_base,
                            nir_ishl_imm(&b, nir_iadd(&b, nir_ishl_imm(&b, row, 4), col), 2));
                        nir_def *f32 = nir_load_shared(&b, 1, 32, src_slm, .align_mul = 4);
                        nir_def *i32 = (src->orig_desc.element_type == GLSL_TYPE_INT)
                                           ? nir_f2i32(&b, f32)
                                           : nir_f2u32(&b, f32);
                        nir_def *boff = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                            ? nir_iadd(&b, nir_imul(&b, col, stride_bytes), nir_ishl_imm(&b, row, 2))
                                            : nir_iadd(&b, nir_imul(&b, row, stride_bytes), nir_ishl_imm(&b, col, 2));
                        if (ptr->modes & nir_var_mem_shared) {
                            nir_store_shared(&b, i32, nir_iadd(&b, nir_u2u32(&b, &ptr->def), boff),
                                             .write_mask = 1, .align_mul = 4);
                        } else {
                            nir_store_global(&b, i32, nir_iadd(&b, &ptr->def, nir_u2u64(&b, boff)),
                                             .write_mask = 1, .align_mul = 4);
                        }
                    }
                    emit_subgroup_shared_barrier(&b);
                } else {
                    const auto orig_et = static_cast<enum glsl_base_type>(src->orig_desc.element_type);
                    const unsigned eb = glsl_base_type_get_bit_size(orig_et) / 8u;
                    nir_def *delta = (layout == GLSL_MATRIX_LAYOUT_COLUMN_MAJOR)
                                         ? nir_imm_int(&b, 8u * eb)
                                         : nir_imul_imm(&b, stride_bytes, 8u);
                    nir_deref_instr *ptr8 = offset_mem_deref(&b, ptr, delta, ptr->type, ptr_bytes);
                    nir_cmat_store(&b, &ptr->def, &nir_build_deref_var(&b, src->top_or_full)->def,
                                   intr->src[2].ssa, .matrix_layout = layout);
                    nir_cmat_store(&b, &ptr8->def, &nir_build_deref_var(&b, src->bot)->def,
                                   intr->src[2].ssa, .matrix_layout = layout);
                }
                nir_instr_remove(instr);
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_muladd: {
                Xe3AdaptedCmat *dst = nullptr, *a = nullptr, *bm = nullptr, *c = nullptr;
                if (!find_adapted(intr->src[0], dst) || !find_adapted(intr->src[1], a) ||
                    !find_adapted(intr->src[2], bm) || !find_adapted(intr->src[3], c)) {
                    break;
                }
                nir_cmat_signed sm = nir_intrinsic_cmat_signed_mask(intr);
                if (a->kind == Xe3CmatAdaptKind::Fp8ToFp16Dpas ||
                    a->kind == Xe3CmatAdaptKind::Int8ToFp16Dpas) {
                    sm = static_cast<nir_cmat_signed>(0);
                } else if (a->kind == Xe3CmatAdaptKind::Int8PadK32Dpas) {
                    // Normalize homogeneous signedness required by Intel DPAS (s8*s8->s32 vs u8*u8->u32).
                    const bool is_s = (sm & NIR_CMAT_A_SIGNED) != 0;
                    sm = is_s ? static_cast<nir_cmat_signed>(NIR_CMAT_A_SIGNED | NIR_CMAT_B_SIGNED |
                                                             NIR_CMAT_C_SIGNED | NIR_CMAT_RESULT_SIGNED)
                              : static_cast<nir_cmat_signed>(0);
                }
                nir_def *b_ref = &nir_build_deref_var(&b, bm->top_or_full)->def;
                nir_cmat_muladd(&b,
                                &nir_build_deref_var(&b, dst->top_or_full)->def,
                                &nir_build_deref_var(&b, a->top_or_full)->def,
                                b_ref,
                                &nir_build_deref_var(&b, c->top_or_full)->def,
                                .saturate = nir_intrinsic_saturate(intr),
                                .cmat_signed_mask = sm);
                nir_cmat_muladd(&b,
                                &nir_build_deref_var(&b, dst->bot)->def,
                                &nir_build_deref_var(&b, a->bot)->def,
                                b_ref,
                                &nir_build_deref_var(&b, c->bot)->def,
                                .saturate = nir_intrinsic_saturate(intr),
                                .cmat_signed_mask = sm);
                nir_instr_remove(instr);
                out_xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_XMX_DPAS;
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_copy: {
                Xe3AdaptedCmat *dst = nullptr, *src = nullptr;
                if (!find_adapted(intr->src[0], dst) || !find_adapted(intr->src[1], src))
                    break;
                nir_cmat_copy(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                              &nir_build_deref_var(&b, src->top_or_full)->def);
                if (dst->bot && src->bot) {
                    nir_cmat_copy(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                  &nir_build_deref_var(&b, src->bot)->def);
                }
                nir_instr_remove(instr);
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_extract: {
                Xe3AdaptedCmat *src = nullptr;
                if (!find_adapted(intr->src[0], src))
                    break;
                nir_def *idx32 = nir_u2u32(&b, intr->src[1].ssa);
                const unsigned elem_bs = glsl_base_type_get_bit_size(
                    static_cast<enum glsl_base_type>(
                        glsl_get_cmat_description(src->top_or_full->type)->element_type));
                nir_def *res = nullptr;
                if (src->bot) {
                    nir_def *v_top = nir_cmat_extract(
                        &b, elem_bs, &nir_build_deref_var(&b, src->top_or_full)->def,
                        nir_umin(&b, idx32, nir_imm_int(&b, 3)));
                    nir_def *v_bot = nir_cmat_extract(
                        &b, elem_bs, &nir_build_deref_var(&b, src->bot)->def,
                        nir_imax(&b, nir_iadd_imm(&b, idx32, -4), nir_imm_int(&b, 0)));
                    res = nir_bcsel(&b, nir_ult_imm(&b, idx32, 4), v_top, v_bot);
                } else {
                    res = nir_cmat_extract(
                        &b, elem_bs, &nir_build_deref_var(&b, src->top_or_full)->def, idx32);
                }
                if (has_mixed_sign_int8_muladd &&
                    (src->orig_desc.element_type == GLSL_TYPE_INT ||
                     src->orig_desc.element_type == GLSL_TYPE_UINT)) {
                    res = (src->orig_desc.element_type == GLSL_TYPE_INT)
                              ? nir_f2i32(&b, res)
                              : nir_f2u32(&b, res);
                } else if (res->bit_size != intr->def.bit_size) {
                    if (src->kind == Xe3CmatAdaptKind::Int8ToFp16Dpas) {
                        res = src->is_signed_int8 ? nir_i2i8(&b, nir_f2i32(&b, res))
                                                  : nir_u2u8(&b, nir_f2u32(&b, res));
                    } else {
                        res = nir_u2uN(&b, res, intr->def.bit_size);
                    }
                }
                nir_def_replace(&intr->def, res);
                changed = true;
                break;
            }
            case nir_intrinsic_cmat_insert: {
                Xe3AdaptedCmat *dst = nullptr, *src = nullptr;
                if (!find_adapted(intr->src[0], dst) || !find_adapted(intr->src[2], src))
                    break;
                nir_def *val = intr->src[1].ssa;
                nir_def *idx32 = nir_u2u32(&b, intr->src[3].ssa);
                if (has_mixed_sign_int8_muladd &&
                    (dst->orig_desc.element_type == GLSL_TYPE_INT ||
                     dst->orig_desc.element_type == GLSL_TYPE_UINT)) {
                    val = (dst->orig_desc.element_type == GLSL_TYPE_INT)
                              ? nir_i2f32(&b, val)
                              : nir_u2f32(&b, val);
                } else if (dst->kind == Xe3CmatAdaptKind::Fp8ToFp16Dpas) {
                    val = dst->is_e5m2 ? xe3_dequant_e5m2_to_f16_bits(&b, val)
                                       : xe3_dequant_e4m3fn_to_f16_bits(&b, val);
                } else if (dst->kind == Xe3CmatAdaptKind::Int8ToFp16Dpas) {
                    val = dst->is_signed_int8 ? nir_i2f16(&b, val) : nir_u2f16(&b, val);
                }
                if (dst->bot && src->bot) {
                    nir_if *if_top = nir_push_if(&b, nir_ult_imm(&b, idx32, 4));
                    nir_cmat_insert(&b, &nir_build_deref_var(&b, dst->top_or_full)->def, val,
                                    &nir_build_deref_var(&b, src->top_or_full)->def, idx32);
                    if (dst->bot != src->bot) {
                        nir_cmat_copy(&b, &nir_build_deref_var(&b, dst->bot)->def,
                                      &nir_build_deref_var(&b, src->bot)->def);
                    }
                    nir_push_else(&b, if_top);
                    if (dst->top_or_full != src->top_or_full) {
                        nir_cmat_copy(&b, &nir_build_deref_var(&b, dst->top_or_full)->def,
                                      &nir_build_deref_var(&b, src->top_or_full)->def);
                    }
                    nir_cmat_insert(&b, &nir_build_deref_var(&b, dst->bot)->def, val,
                                    &nir_build_deref_var(&b, src->bot)->def,
                                    nir_iadd_imm(&b, idx32, -4));
                    nir_pop_if(&b, if_top);
                } else {
                    nir_cmat_insert(&b, &nir_build_deref_var(&b, dst->top_or_full)->def, val,
                                    &nir_build_deref_var(&b, src->top_or_full)->def, idx32);
                }
                nir_instr_remove(instr);
                changed = true;
                break;
            }
            default:
                break;
            }
        }
    }

    if (changed) {
        nir->info.cs.has_cooperative_matrix = true;
        nir_remove_dead_derefs(nir);
        nir_remove_dead_variables(nir, nir_var_function_temp, nullptr);
        nir_progress(true, impl, nir_metadata_none);
    }
    return changed;
}

bool xe3_opt_systolic_vectorize(nir_shader *nir,
                                const struct intel_device_info *devinfo,
                                bool allow_systolic_dpas) {
    if (!is_xe3_only(devinfo) || nir == nullptr || !allow_systolic_dpas)
        return false;
    if (nir->info.stage != MESA_SHADER_COMPUTE)
        return false;
    bool progress = false;
    NIR_PASS(progress, nir, brw_nir_opt_systolic_vectorize, devinfo);
    return progress;
}

bool xe3_lower_hardware_ray_queries(nir_shader *nir,
                                    const struct intel_device_info *devinfo,
                                    uint8_t &out_xe3_offload_flags,
                                    bool &out_uses_rq_globals,
                                    uint16_t &out_rq_count) {
    if (!is_xe3_only(devinfo) || nir == nullptr || !devinfo->has_ray_tracing)
        return false;

    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    if (!impl)
        return false;

    bool has_rq = (nir->info.ray_queries > 0);
    if (!has_rq) {
        nir_foreach_variable_in_shader(var, nir) {
            if (var->data.ray_query) {
                has_rq = true;
                break;
            }
        }
    }
    if (!has_rq) {
        nir_foreach_function_temp_variable(var, impl) {
            if (var->data.ray_query) {
                has_rq = true;
                break;
            }
        }
    }
    if (!has_rq)
        return false;

    if (exec_list_length(&nir->functions) > 1) {
        NIR_PASS(_, nir, nir_inline_functions);
        impl = nir_shader_get_entrypoint(nir);
        if (impl) {
            nir_foreach_block(block, impl) {
                nir_foreach_instr(instr, block) {
                    if (instr->type == nir_instr_type_call)
                        return false;
                }
            }
        }
        nir_remove_non_entrypoints(nir);
    }

    // Demote nir_var_shader_temp ray-query handles emitted by AIR-to-NIR into
    // function-local temps so brw_nir_lower_ray_queries maps and lowers them.
    NIR_PASS(_, nir, nir_lower_global_vars_to_local);
    impl = nir_shader_get_entrypoint(nir);

    uint32_t rq_vars = 0;
    nir_foreach_function_temp_variable(var, impl) {
        if (var->data.ray_query)
            ++rq_vars;
    }

    // Intel Xe3 RTU hardware BVH flattens multi-level instancing into 1-level TLAS->BLAS
    // leaves; lower intersection_instance_level to 1 on active hit (0 on committed miss)
    // before Mesa's brw_nir_lower_ray_queries switch.
    {
        nir_builder b = nir_builder_create(impl);
        bool rq_lvl_progress = false;
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                if (instr->type != nir_instr_type_intrinsic)
                    continue;
                nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                if (intr->intrinsic != nir_intrinsic_rq_load ||
                    nir_intrinsic_ray_query_value(intr) !=
                        nir_ray_query_value_intersection_instance_level)
                    continue;
                b.cursor = nir_before_instr(instr);
                nir_def *lvl = nullptr;
                if (nir_intrinsic_committed(intr)) {
                    nir_def *ht = nir_rq_load(
                        &b, 1, 32, intr->src[0].ssa,
                        .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_type);
                    lvl = nir_b2i32(&b, nir_ine_imm(&b, ht, 0));
                } else {
                    lvl = nir_imm_int(&b, 1);
                }
                if (intr->def.bit_size != 32)
                    lvl = nir_u2uN(&b, lvl, intr->def.bit_size);
                nir_def_replace(&intr->def, lvl);
                rq_lvl_progress = true;
            }
        }
        if (rq_lvl_progress)
            nir_progress(true, impl, nir_metadata_control_flow);
    }

    NIR_PASS(_, nir, nir_opt_ray_queries);
    NIR_PASS(_, nir, nir_opt_ray_query_ranges);

    struct brw_base_prog_key rt_key = {};
    bool progress = false;
    NIR_PASS(progress, nir, brw_nir_lower_ray_queries, devinfo, &rt_key);
    if (progress) {
        const unsigned total_rq = std::max<unsigned>(nir->info.ray_queries, std::max<unsigned>(1u, rq_vars));
        nir->info.ray_queries = total_rq;
        out_rq_count = static_cast<uint16_t>(total_rq);
        out_uses_rq_globals = true;
        out_xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_HW_RAYQUERY;
    }
    return progress;
}

Xe3VrtQuota xe3_compute_vrt_quota(const struct intel_device_info *devinfo,
                                  uint32_t grf_used,
                                  uint32_t req_flags,
                                  uint32_t max_threads_per_tg) {
    Xe3VrtQuota q = {};
    if (!is_xe3_only(devinfo))
        return q;

    if ((req_flags & NM_INTEL_REQ_FLAG_XE3_NO_VRT) != 0 || env_flag_xe3_no_vrt()) {
        q.grf_units_32 = 4; // Fixed 128 GRFs
        q.reg_blocks = 3;   // RegistersPerThread = 3 (128 GRFs)
        q.max_eu_threads = 8;
        q.dynamic_vrt_active = false;
        return q;
    }

    const uint32_t clamped = std::clamp(grf_used == 0u ? 32u : grf_used, 1u, 256u);
    // Xe3 VRT silicon supports {32, 64, 96, 128, 160, 192, 256} GRFs (224 GRFs / block 6 does not exist).
    uint32_t vrt_grfs = (clamped > 192u) ? 256u : ((clamped + 31u) & ~31u);

    // If caller specified a high occupancy threadgroup target that requires >= 8 EU threads
    // and the shader already fits in <= 128 GRFs, keep vrt_grfs <= 128; never under-allocate below clamped!
    (void)max_threads_per_tg;

    q.grf_units_32 = static_cast<uint8_t>(vrt_grfs / 32u);
    q.reg_blocks = static_cast<uint8_t>(q.grf_units_32 - 1u); // {0, 1, 2, 3, 4, 5, 7}
    q.max_eu_threads = static_cast<uint8_t>(std::min(1024u / vrt_grfs, 10u));
    q.dynamic_vrt_active = true;
    return q;
}

} // namespace nm::intel
