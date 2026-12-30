// SPDX-License-Identifier: BSD-2-Clause-Patent
#include "nm_mesa_intel_bridge.h"

#include <algorithm>
#include <cstring>

namespace nm::intel {

namespace {

nir_def *load_push_u32(nir_builder *b,
                       const struct intel_device_info *devinfo,
                       int rel_byte_off,
                       int base_bytes,
                       unsigned range_bytes) {
    const mesa_shader_stage stage = b->shader->info.stage;
    const bool use_inline =
        (stage == MESA_SHADER_COMPUTE || mesa_shader_stage_is_mesh(stage)) &&
        devinfo != nullptr && devinfo->verx10 >= 125;
    if (use_inline) {
        return nir_load_inline_data_intel(b, 1, 32, nir_imm_int(b, rel_byte_off),
                                          .base = base_bytes, .range = range_bytes);
    }
    return nir_load_push_data_intel(b, 1, 32, nir_imm_int(b, rel_byte_off),
                                    .base = base_bytes, .range = range_bytes);
}

// Emit LSC UGM constant-cached load (256 KB L1 + 16 MB L2 blockify-eligible) strictly on Xe3;
// preserve baseline nir_load_global on all non-Xe3 targets.
nir_def *load_stage_meta_scalar(nir_builder *b,
                                const struct intel_device_info *devinfo,
                                LoweredStageInfo *info,
                                unsigned bit_size,
                                nir_def *entry_va,
                                unsigned align_bytes) {
    if (is_xe3_only(devinfo)) {
        if (info)
            info->xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C;
        return nir_load_global_constant(b, 1, bit_size, entry_va,
                                        .access = static_cast<gl_access_qualifier>(
                                            ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                        .align_mul = align_bytes);
    }
    return nir_load_global(b, 1, bit_size, entry_va, .align_mul = align_bytes);
}

// Load the 64-bit Stage Binding Table device address pushed at offset 0.
nir_def *load_stage_table_va(nir_builder *b, const struct intel_device_info *devinfo) {
    nir_def *lo = load_push_u32(b, devinfo, 0, 0, 8);
    nir_def *hi = load_push_u32(b, devinfo, 4, 0, 8);
    return nir_pack_64_2x32_split(b, lo, hi);
}

// Compute the 64-bit VA of a Metal buffer slot inside the Stage Table.
nir_def *load_buffer_slot_va(nir_builder *b,
                             const struct intel_device_info *devinfo,
                             LoweredStageInfo *info,
                             nir_def *table_va,
                             nir_def *slot_idx) {
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, slot_idx), 8),
        NM_INTEL_STAGE_TABLE_BUFFER_VA_OFFSET);
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 64, entry_va, 8);
}

// Load the 32-bit byte length of a Metal buffer slot from the Stage Table.
nir_def *load_buffer_slot_len(nir_builder *b,
                              const struct intel_device_info *devinfo,
                              LoweredStageInfo *info,
                              nir_def *table_va,
                              nir_def *slot_idx) {
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, slot_idx), 4),
        NM_INTEL_STAGE_TABLE_BUFFER_LEN_OFFSET);
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 32, entry_va, 4);
}

// Load a 32-bit bindless RENDER_SURFACE_STATE handle for a texture / image slot.
nir_def *load_tex_handle(nir_builder *b,
                         const struct intel_device_info *devinfo,
                         LoweredStageInfo *info,
                         nir_def *table_va,
                         nir_def *slot_idx) {
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, slot_idx), 4),
        NM_INTEL_STAGE_TABLE_TEX_HANDLE_OFFSET);
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 32, entry_va, 4);
}

// Load a 32-bit Dynamic State SAMPLER_STATE offset for a sampler slot.
nir_def *load_sampler_handle(nir_builder *b,
                             const struct intel_device_info *devinfo,
                             LoweredStageInfo *info,
                             nir_def *table_va,
                             nir_def *slot_idx) {
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, slot_idx), 4),
        NM_INTEL_STAGE_TABLE_SAMPLER_OFF_OFFSET);
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 32, entry_va, 4);
}

// Unwrap a buffer index source coming from vulkan_resource_index, load_vulkan_descriptor,
// or a direct constant slot index.
nir_def *unwrap_binding_index(nir_builder *b, nir_def *src, bool *out_is_const, uint32_t *out_const_slot) {
    if (out_is_const) *out_is_const = false;
    if (out_const_slot) *out_const_slot = 0;

    nir_def *cur = src;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (nir_src_is_const(nir_src_for_ssa(cur))) {
            if (out_is_const) *out_is_const = true;
            if (out_const_slot) *out_const_slot = static_cast<uint32_t>(nir_src_as_uint(nir_src_for_ssa(cur)));
            return cur;
        }
        nir_instr *parent = nir_def_instr(cur);
        if (parent->type != nir_instr_type_intrinsic)
            break;
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
        if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
            uint32_t binding = nir_intrinsic_binding(intr);
            if (nir_src_is_const(intr->src[0])) {
                uint32_t idx = binding + static_cast<uint32_t>(nir_src_as_uint(intr->src[0]));
                if (out_is_const) *out_is_const = true;
                if (out_const_slot) *out_const_slot = idx;
                return nir_imm_int(b, idx);
            }
            return nir_iadd_imm(b, intr->src[0].ssa, binding);
        }
        if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
            intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            cur = intr->src[0].ssa;
            continue;
        }
        break;
    }
    return cur;
}

void record_buffer_slot(LoweredStageInfo &info, nir_def *src, bool is_write) {
    bool is_const = false;
    uint32_t slot = 0;
    nir_def *cur = src;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (nir_src_is_const(nir_src_for_ssa(cur))) {
            is_const = true;
            slot = static_cast<uint32_t>(nir_src_as_uint(nir_src_for_ssa(cur)));
            break;
        }
        nir_instr *parent = nir_def_instr(cur);
        if (parent->type != nir_instr_type_intrinsic)
            break;
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
        if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
            if (nir_src_is_const(intr->src[0])) {
                is_const = true;
                slot = nir_intrinsic_binding(intr) + static_cast<uint32_t>(nir_src_as_uint(intr->src[0]));
            }
            break;
        }
        if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
            intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            cur = intr->src[0].ssa;
            continue;
        }
        break;
    }

    if (is_const && slot < 31u) {
        info.live_buffer_mask |= (1u << slot);
        if (is_write)
            info.written_buffer_mask |= (1u << slot);
    } else if (!is_const) {
        info.live_buffer_mask |= 0x7fffffffu;
        if (is_write)
            info.written_buffer_mask |= 0x7fffffffu;
    }
}

struct LowerStageTableState {
    const struct intel_device_info *devinfo;
    LoweredStageInfo *info;
    bool robust_buffer_access;
    nir_function_impl *impl;
    nir_def *table_va;
};

void ensure_table_va(nir_builder *b, nir_instr *instr, LowerStageTableState *st) {
    if (!st->table_va) {
        b->cursor = nir_before_impl(st->impl);
        st->table_va = load_stage_table_va(b, st->devinfo);
        b->cursor = nir_before_instr(instr);
    }
}

bool lower_stage_table_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    auto *st = static_cast<LowerStageTableState *>(cb_data);
    b->cursor = nir_before_instr(instr);

    if (instr->type == nir_instr_type_tex) {
        nir_tex_instr *tex = nir_instr_as_tex(instr);
        bool changed = false;
        int tex_handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
        int sampler_handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);

        if (tex_handle_idx < 0) {
            ensure_table_va(b, instr, st);
            uint32_t slot = tex->texture_index;
            nir_def *handle = load_tex_handle(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, slot));
            nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);
            st->info->live_tex_count = std::max<uint16_t>(
                st->info->live_tex_count, static_cast<uint16_t>(slot + 1u));
            st->info->uses_stage_table = true;
            changed = true;
        }
        if (sampler_handle_idx < 0 && nir_tex_instr_need_sampler(tex)) {
            ensure_table_va(b, instr, st);
            uint32_t slot = tex->sampler_index;
            nir_def *handle = load_sampler_handle(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, slot));
            nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, handle);
            st->info->live_sampler_count = std::max<uint16_t>(
                st->info->live_sampler_count, static_cast<uint16_t>(slot + 1u));
            st->info->uses_sampler = true;
            st->info->uses_stage_table = true;
            changed = true;
        }
        return changed;
    }

    if (instr->type != nir_instr_type_intrinsic)
        return false;

    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    switch (intr->intrinsic) {
    case nir_intrinsic_load_ubo: {
        record_buffer_slot(*st->info, intr->src[0].ssa, false);
        ensure_table_va(b, instr, st);
        bool is_const = false;
        uint32_t slot = 0;
        nir_def *slot_idx = unwrap_binding_index(b, intr->src[0].ssa, &is_const, &slot);
        nir_def *base_va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, slot_idx);
        nir_def *offset = intr->src[1].ssa;
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, offset));
        nir_def *val = nullptr;
        if (is_xe3_only(st->devinfo) && !st->robust_buffer_access) {
            // Promote Metal constant-buffer reads on Xe3 to LSC UGM constant loads so Mesa
            // blockifies uniform ranges into Xe3's 256 KB L1 + 16 MB L2 cache.
            val = nir_load_global_constant(
                b, intr->def.num_components, intr->def.bit_size, addr,
                .access = static_cast<gl_access_qualifier>(
                    nir_intrinsic_access(intr) | ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                .align_mul = nir_intrinsic_align_mul(intr),
                .align_offset = nir_intrinsic_align_offset(intr));
            st->info->xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C;
        } else {
            val = nir_load_global(b, intr->def.num_components, intr->def.bit_size, addr,
                                  .access = nir_intrinsic_access(intr),
                                  .align_mul = nir_intrinsic_align_mul(intr),
                                  .align_offset = nir_intrinsic_align_offset(intr));
        }
        if (st->robust_buffer_access) {
            nir_def *len = load_buffer_slot_len(b, st->devinfo, st->info, st->table_va, slot_idx);
            nir_def *need = nir_imm_int(b, (intr->def.num_components * intr->def.bit_size) / 8);
            nir_def *in_bounds = nir_uge(b, len, nir_iadd(b, offset, need));
            val = nir_bcsel(b, in_bounds, val, nir_imm_zero(b, val->num_components, val->bit_size));
        }
        nir_def_replace(&intr->def, val);
        st->info->uses_stage_table = true;
        return true;
    }
    case nir_intrinsic_load_ssbo: {
        record_buffer_slot(*st->info, intr->src[0].ssa, false);
        ensure_table_va(b, instr, st);
        nir_def *slot_idx = unwrap_binding_index(b, intr->src[0].ssa, nullptr, nullptr);
        nir_def *base_va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, slot_idx);
        nir_def *offset = intr->src[1].ssa;
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, offset));
        const gl_access_qualifier acc = nir_intrinsic_access(intr);
        nir_def *val = nullptr;
        if (is_xe3_only(st->devinfo) && !st->robust_buffer_access && (acc & ACCESS_NON_WRITEABLE)) {
            val = nir_load_global_constant(
                b, intr->def.num_components, intr->def.bit_size, addr,
                .access = static_cast<gl_access_qualifier>(acc | ACCESS_CAN_REORDER),
                .align_mul = nir_intrinsic_align_mul(intr),
                .align_offset = nir_intrinsic_align_offset(intr));
            st->info->xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C;
        } else {
            val = nir_load_global(b, intr->def.num_components, intr->def.bit_size, addr,
                                  .access = acc,
                                  .align_mul = nir_intrinsic_align_mul(intr),
                                  .align_offset = nir_intrinsic_align_offset(intr));
        }
        if (st->robust_buffer_access) {
            nir_def *len = load_buffer_slot_len(b, st->devinfo, st->info, st->table_va, slot_idx);
            nir_def *need = nir_imm_int(b, (intr->def.num_components * intr->def.bit_size) / 8);
            nir_def *in_bounds = nir_uge(b, len, nir_iadd(b, offset, need));
            val = nir_bcsel(b, in_bounds, val, nir_imm_zero(b, val->num_components, val->bit_size));
        }
        nir_def_replace(&intr->def, val);
        st->info->uses_stage_table = true;
        return true;
    }
    case nir_intrinsic_store_ssbo: {
        record_buffer_slot(*st->info, intr->src[1].ssa, true);
        ensure_table_va(b, instr, st);
        nir_def *data = intr->src[0].ssa;
        nir_def *slot_idx = unwrap_binding_index(b, intr->src[1].ssa, nullptr, nullptr);
        nir_def *offset = intr->src[2].ssa;
        nir_def *base_va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, slot_idx);
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, offset));
        nir_store_global(b, data, addr,
                         .write_mask = nir_intrinsic_write_mask(intr),
                         .access = nir_intrinsic_access(intr),
                         .align_mul = nir_intrinsic_align_mul(intr),
                         .align_offset = nir_intrinsic_align_offset(intr));
        nir_instr_remove(instr);
        st->info->uses_stage_table = true;
        return true;
    }
    case nir_intrinsic_get_ssbo_size: {
        record_buffer_slot(*st->info, intr->src[0].ssa, false);
        ensure_table_va(b, instr, st);
        nir_def *slot_idx = unwrap_binding_index(b, intr->src[0].ssa, nullptr, nullptr);
        nir_def *len = load_buffer_slot_len(b, st->devinfo, st->info, st->table_va, slot_idx);
        nir_def_replace(&intr->def, len);
        st->info->uses_stage_table = true;
        return true;
    }
    case nir_intrinsic_ssbo_atomic:
    case nir_intrinsic_ssbo_atomic_swap: {
        record_buffer_slot(*st->info, intr->src[0].ssa, true);
        ensure_table_va(b, instr, st);
        nir_def *slot_idx = unwrap_binding_index(b, intr->src[0].ssa, nullptr, nullptr);
        nir_def *base_va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, slot_idx);
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, intr->src[1].ssa));
        nir_atomic_op op = nir_intrinsic_atomic_op(intr);
        nir_def *res = (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap)
            ? nir_global_atomic_swap(b, intr->def.bit_size, addr, intr->src[2].ssa, intr->src[3].ssa,
                                     .atomic_op = op)
            : nir_global_atomic(b, intr->def.bit_size, addr, intr->src[2].ssa,
                                .atomic_op = op);
        nir_def_replace(&intr->def, res);
        st->info->uses_stage_table = true;
        return true;
    }
    case nir_intrinsic_image_load:
    case nir_intrinsic_image_store:
    case nir_intrinsic_image_size:
    case nir_intrinsic_image_atomic:
    case nir_intrinsic_image_atomic_swap: {
        ensure_table_va(b, instr, st);
        uint32_t slot = 0;
        if (nir_src_is_const(intr->src[0]))
            slot = static_cast<uint32_t>(nir_src_as_uint(intr->src[0]));
        st->info->live_tex_count = std::max<uint16_t>(
            st->info->live_tex_count, static_cast<uint16_t>(slot + 1u));
        st->info->uses_stage_table = true;
        return false;
    }
    default:
        return false;
    }
}

bool remove_unused_vulkan_desc_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    (void)b;
    (void)cb_data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if ((intr->intrinsic == nir_intrinsic_vulkan_resource_index ||
         intr->intrinsic == nir_intrinsic_load_vulkan_descriptor) &&
        nir_def_is_unused(&intr->def)) {
        nir_instr_remove(instr);
        return true;
    }
    return false;
}

} // namespace

bool lower_air_nir_for_intel(nir_shader *nir,
                             const struct intel_device_info *devinfo,
                             const struct brw_compiler *compiler,
                             bool robust_buffer_access,
                             bool allow_systolic_dpas,
                             bool use_jay,
                             struct intel_cs_dispatch_params *cs_dispatch_out,
                             LoweredStageInfo &out_info,
                             std::string &out_err) {
    (void)out_err;
    out_info = {};

    // 1. Post-AIR NIR cleanup pass sequence.
    NIR_PASS(_, nir, nir_lower_continue_constructs);
    // Strictly Xe3-only: adapt Metal 4 16x16x16 & FP8 (E4M3FN/E5M2) cooperative matrices
    // and XVE FP8 ALU ops BEFORE vars_to_ssa / cmat lowering; no-op on non-Xe3.
    xe3_lower_mtl4_cmat_and_fp8(nir, devinfo, allow_systolic_dpas, out_info.xe3_offload_flags);
    // Strictly Xe3-only: offload NIR ray queries onto Xe3 enhanced RTUs via trace_ray_intel.
    xe3_lower_hardware_ray_queries(nir, devinfo, out_info.xe3_offload_flags,
                                   out_info.uses_ray_query_globals, out_info.lowered_ray_queries);

    NIR_PASS(_, nir, nir_lower_vars_to_ssa);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_constant_folding);
    NIR_PASS(_, nir, nir_opt_dead_cf);
    NIR_PASS(_, nir, nir_opt_dce);

    // 2. Lower Stage Table / buffer / texture / sampler intrinsics to Intel 64-bit
    //    stateless global memory accesses + bindless surface/sampler handles.
    nir_function_impl *impl = nir_shader_get_entrypoint(nir);
    LowerStageTableState st{devinfo, &out_info, robust_buffer_access, impl, nullptr};
    if (impl) {
        nir_builder b = nir_builder_create(impl);
        nir_foreach_block(block, impl) {
            nir_foreach_instr_safe(instr, block) {
                lower_stage_table_instr(&b, instr, &st);
            }
        }
        nir_progress(true, impl, nir_metadata_none);
    }
    NIR_PASS(_, nir, nir_shader_instructions_pass, remove_unused_vulkan_desc_instr,
             nir_metadata_control_flow, nullptr);
    NIR_PASS(_, nir, nir_opt_dce);

    // 3. Strictly on Xe3: lower cooperative-matrix load/store/muladd intrinsics BEFORE
    //    nir_lower_explicit_io converts their memory derefs into 64-bit/32-bit addresses.
    if (is_xe3_only(devinfo) && nir->info.stage == MESA_SHADER_COMPUTE &&
        nir->info.cs.has_cooperative_matrix) {
        unsigned sg_size = nir->info.api_subgroup_size ? nir->info.api_subgroup_size : 32u;
        NIR_PASS(_, nir, brw_nir_lower_cmat, sg_size);
    }

    // 4. Lower global/shared/push explicit IO addresses for Intel.
    NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
             nir_address_format_64bit_global);
    if (nir->info.stage == MESA_SHADER_COMPUTE ||
        nir->info.stage == MESA_SHADER_TASK ||
        nir->info.stage == MESA_SHADER_MESH) {
        NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
                 nir_address_format_32bit_offset);
    }

    // 5. Run Mesa 27 Intel preprocessing and (on non-Xe3) cooperative-matrix lowering.
    struct brw_nir_compiler_opts opts = {};
    brw_nir_select_divergence_options(compiler, nir, use_jay);
    brw_preprocess_nir(compiler, nir, &opts);

    if (!is_xe3_only(devinfo) && nir->info.stage == MESA_SHADER_COMPUTE &&
        nir->info.cs.has_cooperative_matrix) {
        unsigned sg_size = nir->info.api_subgroup_size ? nir->info.api_subgroup_size
                                                       : (devinfo->ver >= 30 ? 32u : 16u);
        NIR_PASS(_, nir, brw_nir_lower_cmat, sg_size);
    }

    // Strictly Xe3-only: fuse unrolled dot-product chains into 2048-bit XMX DPAS.
    if (xe3_opt_systolic_vectorize(nir, devinfo, allow_systolic_dpas)) {
        out_info.xe3_offload_flags |= NM_INTEL_XE3_OFFLOAD_XMX_DPAS;
    }

    if (nir->info.stage == MESA_SHADER_COMPUTE && cs_dispatch_out != nullptr) {
        *cs_dispatch_out = {};
        NIR_PASS(_, nir, brw_nir_lower_cs_intrinsics, devinfo, cs_dispatch_out);
    }

    // 5. Lower post-preprocess driver values (base_workgroup_id, num_workgroups,
    //    pre-XeHP subgroup_id, dynamic load_constant relocations, ray_query_globals).
    struct DriverValCtx {
        const struct intel_device_info *devinfo;
        LoweredStageInfo *info;
    } dv_ctx{devinfo, &out_info};

    auto lower_driver_value_intr = [](nir_builder *b, nir_intrinsic_instr *intrin, void *data) -> bool {
        auto *ctx = static_cast<DriverValCtx *>(data);
        switch (intrin->intrinsic) {
        case nir_intrinsic_load_base_workgroup_id:
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def_replace(&intrin->def, nir_imm_ivec3(b, 0, 0, 0));
            return true;
        case nir_intrinsic_load_num_workgroups: {
            if (mesa_shader_stage_is_mesh(b->shader->info.stage))
                return false;
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def *tbl_va = load_stage_table_va(b, ctx->devinfo);
            nir_def *wg_va = nir_iadd_imm(b, tbl_va, NM_INTEL_STAGE_TABLE_DISPATCH_META_OFFSET + 12u);
            nir_def *num_wg = is_xe3_only(ctx->devinfo)
                ? nir_load_global_constant(b, 3, 32, wg_va,
                                           .access = static_cast<gl_access_qualifier>(
                                               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                           .align_mul = 4)
                : nir_load_global(b, 3, 32, wg_va, .align_mul = 4);
            nir_def_replace(&intrin->def, num_wg);
            ctx->info->uses_stage_table = true;
            return true;
        }
        case nir_intrinsic_load_subgroup_id: {
            if (ctx->devinfo->verx10 >= 125)
                return false;
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def *sg_id = nir_load_push_data_intel(b, 1, 32, nir_imm_int(b, 0), .base = 32, .range = 4);
            nir_def_replace(&intrin->def, sg_id);
            return true;
        }
        case nir_intrinsic_load_constant: {
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def *offset = nir_iadd_imm(b, intrin->src[0].ssa, nir_intrinsic_base(intrin));
            unsigned load_size = (intrin->def.num_components * intrin->def.bit_size) / 8u;
            if (b->shader->constant_data_size > load_size) {
                offset = nir_umin(b, offset, nir_imm_int(b, b->shader->constant_data_size - load_size));
            }
            nir_def *addr = nir_pack_64_2x32_split(
                b,
                nir_iadd(b, nir_load_reloc_const_intel(b, INTEL_SHADER_RELOC_CONST_DATA_ADDR_LOW), offset),
                nir_load_reloc_const_intel(b, INTEL_SHADER_RELOC_CONST_DATA_ADDR_HIGH));
            nir_def *val = nir_load_global_constant(b, intrin->def.num_components, intrin->def.bit_size, addr);
            nir_def_replace(&intrin->def, val);
            return true;
        }
        case nir_intrinsic_load_ray_query_global_intel: {
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def *lo = load_push_u32(b, ctx->devinfo, 0, 8, 8);
            nir_def *hi = load_push_u32(b, ctx->devinfo, 4, 8, 8);
            nir_def_replace(&intrin->def, nir_pack_64_2x32_split(b, lo, hi));
            ctx->info->uses_ray_query_globals = true;
            return true;
        }
        default:
            return false;
        }
    };
    NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_driver_value_intr,
             nir_metadata_control_flow, &dv_ctx);

    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_constant_folding);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return true;
}

// Internal Compute ASTC LDR 4x4 2D -> RGBA8 decode kernel for devices lacking
// native ASTC LDR hardware sampling (GFX12.5+ per BSpec HSD 1408144932).
// Buffer slot 0: packed 128-bit ASTC LDR 4x4 blocks (uint4 per block).
// Buffer slot 1: destination RGBA8 unorm image buffer (uint32 packed per pixel).
// Buffer slot 2: metadata struct { uint32 width, height, blocks_x, dst_stride_bytes }.
nir_shader *build_astc_ldr_4x4_decode_cs(void *mem_ctx,
                                         const struct nir_shader_compiler_options *options,
                                         const struct intel_device_info *devinfo) {
    nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, options,
                                                   "nm_intel_astc_ldr_4x4_decode");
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

    // Load Stage Table VA pushed at offset 0.
    nir_def *tbl_va = load_stage_table_va(&b, devinfo);
    nir_def *src_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 0));
    nir_def *dst_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 1));
    nir_def *meta_va = load_buffer_slot_va(&b, devinfo, nullptr, tbl_va, nir_imm_int(&b, 2));

    nir_def *meta = is_xe3_only(devinfo)
        ? nir_load_global_constant(&b, 4, 32, meta_va,
                                   .access = static_cast<gl_access_qualifier>(
                                       ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                   .align_mul = 16)
        : nir_load_global(&b, 4, 32, meta_va, .align_mul = 16);
    nir_def *width = nir_channel(&b, meta, 0);
    nir_def *height = nir_channel(&b, meta, 1);
    nir_def *blocks_x = nir_channel(&b, meta, 2);
    nir_def *dst_stride = nir_channel(&b, meta, 3);

    nir_def *in_bounds = nir_iand(&b, nir_ult(&b, px, width), nir_ult(&b, py, height));
    nir_push_if(&b, in_bounds);
    {
        // Locate 16-byte ASTC 4x4 block.
        nir_def *bx = nir_ushr_imm(&b, px, 2);
        nir_def *by = nir_ushr_imm(&b, py, 2);
        nir_def *lx = nir_iand_imm(&b, px, 3);
        nir_def *ly = nir_iand_imm(&b, py, 3);
        nir_def *block_idx = nir_iadd(&b, nir_imul(&b, by, blocks_x), bx);
        nir_def *block_addr = nir_iadd(&b, src_va, nir_u2u64(&b, nir_ishl_imm(&b, block_idx, 4)));
        nir_def *blk = is_xe3_only(devinfo)
            ? nir_load_global_constant(&b, 4, 32, block_addr,
                                       .access = static_cast<gl_access_qualifier>(
                                           ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                       .align_mul = 16)
            : nir_load_global(&b, 4, 32, block_addr, .align_mul = 16);
        nir_def *w0 = nir_channel(&b, blk, 0);
        nir_def *w1 = nir_channel(&b, blk, 1);
        nir_def *w2 = nir_channel(&b, blk, 2);
        nir_def *w3 = nir_channel(&b, blk, 3);

        // Detect void-extent constant-color block (low 9 bits == 0x1FC).
        nir_def *is_void = nir_ieq_imm(&b, nir_iand_imm(&b, w0, 0x1ff), 0x1fc);

        // Void-extent RGBA16 -> RGBA8 unorm (top 8 bits of each 16-bit lane in w2/w3).
        nir_def *ve_r = nir_ubitfield_extract_imm(&b, w2, 8, 8);
        nir_def *ve_g = nir_ubitfield_extract_imm(&b, w2, 24, 8);
        nir_def *ve_b = nir_ubitfield_extract_imm(&b, w3, 8, 8);
        nir_def *ve_a = nir_ubitfield_extract_imm(&b, w3, 24, 8);
        nir_def *ve_rgba = nir_ior(&b,
                                   nir_ior(&b, ve_r, nir_ishl_imm(&b, ve_g, 8)),
                                   nir_ior(&b, nir_ishl_imm(&b, ve_b, 16), nir_ishl_imm(&b, ve_a, 24)));

        // Non-void endpoint/weight partition interpolation to RGBA8 unorm.
        nir_def *ep0_r = nir_ubitfield_extract_imm(&b, w0, 16, 8);
        nir_def *ep0_g = nir_ubitfield_extract_imm(&b, w0, 24, 8);
        nir_def *ep0_b = nir_ubitfield_extract_imm(&b, w1, 0, 8);
        nir_def *ep1_r = nir_ubitfield_extract_imm(&b, w1, 8, 8);
        nir_def *ep1_g = nir_ubitfield_extract_imm(&b, w1, 16, 8);
        nir_def *ep1_b = nir_ubitfield_extract_imm(&b, w1, 24, 8);

        // Select 2-bit texel weight from top 32 bits (w3) indexed by local (lx, ly).
        nir_def *tidx = nir_iadd(&b, nir_ishl_imm(&b, ly, 2), lx);
        nir_def *w_shift = nir_ishl_imm(&b, tidx, 1);
        nir_def *w_q = nir_iand_imm(&b, nir_ushr(&b, w3, w_shift), 0x3);
        nir_def *w_inv = nir_isub_imm(&b, 3, w_q);

        nir_def *r = nir_udiv_imm(&b, nir_iadd(&b, nir_imul(&b, ep0_r, w_inv), nir_imul(&b, ep1_r, w_q)), 3);
        nir_def *g = nir_udiv_imm(&b, nir_iadd(&b, nir_imul(&b, ep0_g, w_inv), nir_imul(&b, ep1_g, w_q)), 3);
        nir_def *bl = nir_udiv_imm(&b, nir_iadd(&b, nir_imul(&b, ep0_b, w_inv), nir_imul(&b, ep1_b, w_q)), 3);
        nir_def *a = nir_imm_int(&b, 255);
        nir_def *gen_rgba = nir_ior(&b,
                                    nir_ior(&b, r, nir_ishl_imm(&b, g, 8)),
                                    nir_ior(&b, nir_ishl_imm(&b, bl, 16), nir_ishl_imm(&b, a, 24)));

        nir_def *rgba = nir_bcsel(&b, is_void, ve_rgba, gen_rgba);
        nir_def *dst_off = nir_iadd(&b, nir_imul(&b, py, dst_stride), nir_ishl_imm(&b, px, 2));
        nir_def *dst_addr = nir_iadd(&b, dst_va, nir_u2u64(&b, dst_off));
        nir_store_global(&b, rgba, dst_addr, .write_mask = 0x1, .align_mul = 4);
    }
    nir_pop_if(&b, nullptr);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
    return nir;
}

} // namespace nm::intel
