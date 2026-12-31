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

} // namespace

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

namespace {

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

// Load a 32-bit bindless RENDER_SURFACE_STATE handle for a surface slot:
//   [0..127]  : direct Metal [[texture(0..127)]] at [1024..1535]
//   [128..135]: dedicated FB fetch [[color(0..7)]] at [1536..1567]
nir_def *load_tex_handle(nir_builder *b,
                         const struct intel_device_info *devinfo,
                         LoweredStageInfo *info,
                         nir_def *table_va,
                         nir_def *slot_idx) {
    nir_def *clamped = nir_umin(b, slot_idx, nir_imm_int(b, 135));
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, clamped), 4),
        NM_INTEL_STAGE_TABLE_TEX_HANDLE_OFFSET);
    if (info && info->stage_table_max_byte < NM_INTEL_STAGE_TABLE_FB_FETCH_HANDLE_OFFSET + 32u)
        info->stage_table_max_byte = NM_INTEL_STAGE_TABLE_FB_FETCH_HANDLE_OFFSET + 32u;
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 32, entry_va, 4);
}

// Load a 32-bit Dynamic State SAMPLER_STATE offset (32B-aligned in Dynamic State heap):
//   [0..15] : direct [[sampler(0..15)]] at [1568..1631]
//   [16..31]: inline constexpr samplers [0..15] at [1632..1695]
nir_def *load_sampler_handle(nir_builder *b,
                             const struct intel_device_info *devinfo,
                             LoweredStageInfo *info,
                             nir_def *table_va,
                             nir_def *slot_idx) {
    nir_def *clamped = nir_iand_imm(b, slot_idx, 31);
    nir_def *byte_off = nir_iadd_imm(
        b,
        nir_imul_imm(b, nir_u2u64(b, clamped), 4),
        NM_INTEL_STAGE_TABLE_SAMPLER_OFF_OFFSET);
    if (info && info->stage_table_max_byte < NM_INTEL_STAGE_TABLE_INLINE_SAMPLER_OFF_OFFSET + 64u)
        info->stage_table_max_byte = NM_INTEL_STAGE_TABLE_INLINE_SAMPLER_OFF_OFFSET + 64u;
    nir_def *entry_va = nir_iadd(b, table_va, byte_off);
    return load_stage_meta_scalar(b, devinfo, info, 32, entry_va, 4);
}

nir_def *wrap_bindless_resource_intel(nir_builder *b,
                                      const struct intel_device_info *devinfo,
                                      nir_def *raw_handle32,
                                      uint32_t binding_hint) {
    nir_def *z = nir_imm_int(b, 0);
    nir_def *h32 = (raw_handle32->bit_size == 32) ? raw_handle32 : nir_u2u32(b, raw_handle32);
    if (h32->num_components > 1)
        h32 = nir_channel(b, h32, 0);
    // Xe3P (verx10 >= 350) runs with key.base.use_efficient_64bit = true, where
    // intel_nir_lower_vec2_surface_sampler packs uvec2(low32, descriptors_high32) -> u64.
    if (devinfo != nullptr && devinfo->verx10 >= 350) {
        nir_def *hi32 = nir_load_reloc_const_intel(b, BRW_SHADER_RELOC_DESCRIPTORS_ADDR_HIGH);
        nir_def *vec2_h = nir_vec2(b, h32, hi32);
        return nir_resource_intel(b, 2, 32, z, vec2_h, z, z,
                                  .desc_set = 0,
                                  .binding = binding_hint,
                                  .resource_access_intel = nir_resource_intel_bindless,
                                  .resource_block_intel = 0);
    }
    return nir_resource_intel(b, 1, 32, z, h32, z, z,
                              .desc_set = 0,
                              .binding = binding_hint,
                              .resource_access_intel = nir_resource_intel_bindless,
                              .resource_block_intel = 0);
}

struct UnwrappedRes {
    uint32_t desc_set = 0;
    bool is_const = false;
    uint32_t const_slot = 0;
    nir_def *dyn_index = nullptr;
};

uint32_t infer_resource_desc_set(nir_def *cur, int depth = 0) {
    if (!cur || depth >= 6)
        return 0u;
    nir_instr *parent = nir_def_instr(cur);
    if (parent->type == nir_instr_type_intrinsic) {
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
        if (intr->intrinsic == nir_intrinsic_vulkan_resource_index)
            return nir_intrinsic_desc_set(intr);
        if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
            intr->intrinsic == nir_intrinsic_vulkan_resource_reindex)
            return infer_resource_desc_set(intr->src[0].ssa, depth + 1);
    } else if (parent->type == nir_instr_type_alu) {
        nir_alu_instr *alu = nir_instr_as_alu(parent);
        if (alu->op == nir_op_bcsel || alu->op == nir_op_mov)
            return infer_resource_desc_set(alu->src[alu->op == nir_op_bcsel ? 1 : 0].src.ssa, depth + 1);
    } else if (parent->type == nir_instr_type_phi) {
        nir_phi_instr *phi = nir_instr_as_phi(parent);
        nir_foreach_phi_src(psrc, phi) {
            return infer_resource_desc_set(psrc->src.ssa, depth + 1);
        }
    }
    return 0u;
}

UnwrappedRes unwrap_resource_src(nir_builder *b, nir_def *src) {
    UnwrappedRes r = {};
    r.dyn_index = src;
    nir_def *cur = src;
    for (int depth = 0; depth < 8 && cur != nullptr; ++depth) {
        if (nir_src_is_const(nir_src_for_ssa(cur))) {
            r.is_const = true;
            r.const_slot = static_cast<uint32_t>(nir_src_as_uint(nir_src_for_ssa(cur)));
            r.dyn_index = cur;
            return r;
        }
        nir_instr *parent = nir_def_instr(cur);
        if (parent->type != nir_instr_type_intrinsic) {
            r.desc_set = infer_resource_desc_set(cur);
            break;
        }
        nir_intrinsic_instr *intr = nir_instr_as_intrinsic(parent);
        if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
            r.desc_set = nir_intrinsic_desc_set(intr);
            uint32_t binding = nir_intrinsic_binding(intr);
            if (nir_src_is_const(intr->src[0])) {
                uint32_t idx = binding + static_cast<uint32_t>(nir_src_as_uint(intr->src[0]));
                r.is_const = true;
                r.const_slot = idx;
                r.dyn_index = nir_imm_int(b, idx);
            } else {
                r.dyn_index = binding ? nir_iadd_imm(b, intr->src[0].ssa, binding)
                                      : intr->src[0].ssa;
            }
            return r;
        }
        if (intr->intrinsic == nir_intrinsic_load_vulkan_descriptor ||
            intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
            cur = intr->src[0].ssa;
            r.dyn_index = cur;
            continue;
        }
        break;
    }
    return r;
}

constexpr uint32_t kAirStageTableSlot = 31u;
constexpr uint32_t kAirTexSlotBase = 32u;
constexpr uint32_t kAirSamplerSlotBase = 160u;
constexpr uint32_t kAirInlineSamplerSlotBase = 176u;
constexpr uint32_t kAirFbFetchSlotBase = 192u;
constexpr uint32_t kAirTier1ArgbufSlotBase = 256u;

struct LowerStageTableState {
    const struct intel_device_info *devinfo = nullptr;
    LoweredStageInfo *info = nullptr;
    bool robust_buffer_access = false;
    nir_function_impl *impl = nullptr;
    nir_def *table_va = nullptr;
    nir_instr *hoist_anchor = nullptr;
    nir_def *buf_va_cache[31] = {};
    nir_def *buf_len_cache[31] = {};
    nir_def *tex_raw_cache[136] = {};
    nir_def *smp_raw_cache[32] = {};
};

void ensure_table_va(nir_builder *b, nir_instr *instr, LowerStageTableState *st) {
    if (!st->table_va) {
        b->cursor = nir_before_impl(st->impl);
        st->table_va = load_stage_table_va(b, st->devinfo);
        st->hoist_anchor = nir_def_instr(st->table_va);
        b->cursor = nir_before_instr(instr);
    }
}

// Hoist constant-slot Stage Table loads to function entry so loops with global stores
// never re-fetch Stage Table pointers/handles per iteration, and contiguous slots on
// Xe3 coalesce into wide LSC UGM uniform block loads.
nir_def *get_hoisted_buffer_va(nir_builder *b, nir_instr *instr, LowerStageTableState *st, uint32_t slot) {
    ensure_table_va(b, instr, st);
    if (slot >= 31u)
        return st->table_va;
    if (!st->buf_va_cache[slot]) {
        b->cursor = nir_after_instr(st->hoist_anchor);
        nir_def *va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, slot));
        st->buf_va_cache[slot] = va;
        st->hoist_anchor = nir_def_instr(va);
        b->cursor = nir_before_instr(instr);
    }
    return st->buf_va_cache[slot];
}

nir_def *get_hoisted_buffer_len(nir_builder *b, nir_instr *instr, LowerStageTableState *st, uint32_t slot) {
    ensure_table_va(b, instr, st);
    if (slot >= 31u)
        return nir_imm_int(b, 8192);
    if (!st->buf_len_cache[slot]) {
        b->cursor = nir_after_instr(st->hoist_anchor);
        nir_def *len = load_buffer_slot_len(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, slot));
        st->buf_len_cache[slot] = len;
        st->hoist_anchor = nir_def_instr(len);
        b->cursor = nir_before_instr(instr);
    }
    return st->buf_len_cache[slot];
}

nir_def *get_hoisted_tex_raw(nir_builder *b, nir_instr *instr, LowerStageTableState *st, uint32_t tex_slot) {
    ensure_table_va(b, instr, st);
    const uint32_t clamped = std::min(tex_slot, 135u);
    if (!st->tex_raw_cache[clamped]) {
        b->cursor = nir_after_instr(st->hoist_anchor);
        nir_def *h = load_tex_handle(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, clamped));
        st->tex_raw_cache[clamped] = h;
        st->hoist_anchor = nir_def_instr(h);
        b->cursor = nir_before_instr(instr);
    }
    return st->tex_raw_cache[clamped];
}

nir_def *get_hoisted_smp_raw(nir_builder *b, nir_instr *instr, LowerStageTableState *st, uint32_t smp_slot) {
    ensure_table_va(b, instr, st);
    const uint32_t clamped = smp_slot & 31u;
    if (!st->smp_raw_cache[clamped]) {
        b->cursor = nir_after_instr(st->hoist_anchor);
        nir_def *h = load_sampler_handle(b, st->devinfo, st->info, st->table_va, nir_imm_int(b, clamped));
        st->smp_raw_cache[clamped] = h;
        st->hoist_anchor = nir_def_instr(h);
        b->cursor = nir_before_instr(instr);
    }
    return st->smp_raw_cache[clamped];
}

nir_def *resolve_buffer_base_va(nir_builder *b,
                                nir_instr *instr,
                                LowerStageTableState *st,
                                nir_def *res_src,
                                bool is_write,
                                UnwrappedRes *out_res = nullptr) {
    ensure_table_va(b, instr, st);
    UnwrappedRes r = unwrap_resource_src(b, res_src);
    if (out_res)
        *out_res = r;
    st->info->uses_stage_table = true;

    if (r.is_const) {
        if (r.const_slot == kAirStageTableSlot) {
            return st->table_va;
        }
        if (r.const_slot < kAirStageTableSlot) {
            st->info->live_buffer_mask |= (1u << r.const_slot);
            if (is_write)
                st->info->written_buffer_mask |= (1u << r.const_slot);
            return get_hoisted_buffer_va(b, instr, st, r.const_slot);
        }
        if (r.const_slot >= kAirTier1ArgbufSlotBase) {
            const uint32_t argbuf_slot = ((r.const_slot - kAirTier1ArgbufSlotBase) >> 5) & 31u;
            const uint32_t field_idx = (r.const_slot - kAirTier1ArgbufSlotBase) & 31u;
            if (argbuf_slot < kAirStageTableSlot)
                st->info->live_buffer_mask |= (1u << argbuf_slot);
            nir_def *ab_va = get_hoisted_buffer_va(b, instr, st, argbuf_slot);
            return load_stage_meta_scalar(b, st->devinfo, st->info, 64,
                                          nir_iadd_imm(b, ab_va, field_idx * 8u), 8);
        }
    }

    st->info->live_buffer_mask |= 0x7fffffffu;
    if (is_write)
        st->info->written_buffer_mask |= 0x7fffffffu;
    nir_def *dyn_va = load_buffer_slot_va(b, st->devinfo, st->info, st->table_va, r.dyn_index);
    return nir_bcsel(b, nir_ieq_imm(b, r.dyn_index, kAirStageTableSlot), st->table_va, dyn_va);
}

nir_def *resolve_buffer_byte_len(nir_builder *b,
                                 nir_instr *instr,
                                 LowerStageTableState *st,
                                 const UnwrappedRes &r) {
    ensure_table_va(b, instr, st);
    if (r.is_const) {
        if (r.const_slot == kAirStageTableSlot)
            return nir_imm_int(b, 8192);
        if (r.const_slot < kAirStageTableSlot)
            return get_hoisted_buffer_len(b, instr, st, r.const_slot);
        return nir_imm_int(b, 0x7fffffff);
    }
    return load_buffer_slot_len(b, st->devinfo, st->info, st->table_va, r.dyn_index);
}

nir_def *resolve_bindless_tex_handle(nir_builder *b,
                                     nir_instr *instr,
                                     LowerStageTableState *st,
                                     nir_def *src,
                                     uint32_t fallback_slot) {
    UnwrappedRes r = src ? unwrap_resource_src(b, src) : UnwrappedRes{0u, true, fallback_slot, nullptr};
    // Tier-2 Argument Buffer bindless texture heap: src[0] already holds the 32-bit surface handle.
    if (r.desc_set == 2u) {
        return wrap_bindless_resource_intel(b, st->devinfo, r.dyn_index, 0u);
    }

    ensure_table_va(b, instr, st);
    st->info->uses_stage_table = true;

    if (r.is_const) {
        if (r.const_slot >= kAirTier1ArgbufSlotBase) {
            const uint32_t argbuf_slot = ((r.const_slot - kAirTier1ArgbufSlotBase) >> 5) & 31u;
            const uint32_t field_idx = (r.const_slot - kAirTier1ArgbufSlotBase) & 31u;
            if (argbuf_slot < kAirStageTableSlot)
                st->info->live_buffer_mask |= (1u << argbuf_slot);
            nir_def *ab_va = get_hoisted_buffer_va(b, instr, st, argbuf_slot);
            nir_def *raw = load_stage_meta_scalar(b, st->devinfo, st->info, 32,
                                                  nir_iadd_imm(b, ab_va, field_idx * 8u), 4);
            return wrap_bindless_resource_intel(b, st->devinfo, raw, field_idx);
        }
        uint32_t tex_slot = r.const_slot;
        bool is_fb_fetch = false;
        if (r.const_slot >= kAirFbFetchSlotBase && r.const_slot < kAirTier1ArgbufSlotBase) {
            tex_slot = 128u + ((r.const_slot - kAirFbFetchSlotBase) & 7u);
            is_fb_fetch = true;
        } else if (r.const_slot >= kAirTexSlotBase && r.const_slot < kAirSamplerSlotBase) {
            tex_slot = r.const_slot - kAirTexSlotBase;
        }
        if (!is_fb_fetch) {
            st->info->live_tex_count = std::max<uint16_t>(
                st->info->live_tex_count, static_cast<uint16_t>(std::min(tex_slot + 1u, 128u)));
        }
        nir_def *raw = get_hoisted_tex_raw(b, instr, st, tex_slot);
        return wrap_bindless_resource_intel(b, st->devinfo, raw, tex_slot);
    }

    nir_def *adj = nir_bcsel(b, nir_uge_imm(b, r.dyn_index, kAirFbFetchSlotBase),
                             nir_iadd_imm(b, r.dyn_index, 128 - static_cast<int>(kAirFbFetchSlotBase)),
                             nir_bcsel(b, nir_uge_imm(b, r.dyn_index, kAirTexSlotBase),
                                       nir_iadd_imm(b, r.dyn_index, -static_cast<int>(kAirTexSlotBase)),
                                       r.dyn_index));
    st->info->live_tex_count = std::max<uint16_t>(st->info->live_tex_count, 32u);
    nir_def *raw = load_tex_handle(b, st->devinfo, st->info, st->table_va, adj);
    return wrap_bindless_resource_intel(b, st->devinfo, raw, 0u);
}

nir_def *resolve_bindless_sampler_handle(nir_builder *b,
                                         nir_instr *instr,
                                         LowerStageTableState *st,
                                         nir_def *src,
                                         uint32_t fallback_slot) {
    UnwrappedRes r = src ? unwrap_resource_src(b, src) : UnwrappedRes{0u, true, fallback_slot, nullptr};
    st->info->uses_sampler = true;
    // Tier-2 Argument Buffer bindless sampler heap: src[0] already holds the 32-bit sampler offset.
    if (r.desc_set == 3u) {
        return wrap_bindless_resource_intel(b, st->devinfo, r.dyn_index, 0u);
    }

    ensure_table_va(b, instr, st);
    st->info->uses_stage_table = true;

    if (r.is_const) {
        if (r.const_slot >= kAirTier1ArgbufSlotBase) {
            const uint32_t argbuf_slot = ((r.const_slot - kAirTier1ArgbufSlotBase) >> 5) & 31u;
            const uint32_t field_idx = (r.const_slot - kAirTier1ArgbufSlotBase) & 31u;
            if (argbuf_slot < kAirStageTableSlot)
                st->info->live_buffer_mask |= (1u << argbuf_slot);
            nir_def *ab_va = get_hoisted_buffer_va(b, instr, st, argbuf_slot);
            nir_def *raw = load_stage_meta_scalar(b, st->devinfo, st->info, 32,
                                                  nir_iadd_imm(b, ab_va, field_idx * 8u), 4);
            return wrap_bindless_resource_intel(b, st->devinfo, raw, field_idx);
        }
        uint32_t smp_slot = r.const_slot;
        if (r.const_slot >= kAirInlineSamplerSlotBase) {
            smp_slot = 16u + ((r.const_slot - kAirInlineSamplerSlotBase) & 15u);
            st->info->stage_feature_flags |= NM_INTEL_STAGE_FEAT_USES_INLINE_SAMPLER;
        } else if (r.const_slot >= kAirSamplerSlotBase) {
            smp_slot = (r.const_slot - kAirSamplerSlotBase) & 15u;
        } else {
            smp_slot &= 31u;
        }
        st->info->live_sampler_count = std::max<uint16_t>(
            st->info->live_sampler_count, static_cast<uint16_t>(smp_slot + 1u));
        nir_def *raw = get_hoisted_smp_raw(b, instr, st, smp_slot);
        return wrap_bindless_resource_intel(b, st->devinfo, raw, smp_slot);
    }

    nir_def *adj = nir_bcsel(b, nir_uge_imm(b, r.dyn_index, kAirInlineSamplerSlotBase),
                             nir_iadd_imm(b, r.dyn_index, 16 - static_cast<int>(kAirInlineSamplerSlotBase)),
                             nir_bcsel(b, nir_uge_imm(b, r.dyn_index, kAirSamplerSlotBase),
                                       nir_iadd_imm(b, r.dyn_index, -static_cast<int>(kAirSamplerSlotBase)),
                                       r.dyn_index));
    st->info->live_sampler_count = std::max<uint16_t>(st->info->live_sampler_count, 16u);
    nir_def *raw = load_sampler_handle(b, st->devinfo, st->info, st->table_va, adj);
    return wrap_bindless_resource_intel(b, st->devinfo, raw, 0u);
}

bool lower_stage_table_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    auto *st = static_cast<LowerStageTableState *>(cb_data);
    b->cursor = nir_before_instr(instr);

    if (instr->type == nir_instr_type_tex) {
        nir_tex_instr *tex = nir_instr_as_tex(instr);
        bool changed = false;
        int tex_handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_texture_handle);
        int sampler_handle_idx = nir_tex_instr_src_index(tex, nir_tex_src_sampler_handle);

        if (tex_handle_idx >= 0) {
            nir_def *cur_src = tex->src[tex_handle_idx].src.ssa;
            nir_instr *p = nir_def_instr(cur_src);
            if (p->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(p)->intrinsic != nir_intrinsic_resource_intel) {
                nir_def *h = resolve_bindless_tex_handle(b, instr, st, cur_src, tex->texture_index);
                nir_src_rewrite(&tex->src[tex_handle_idx].src, h);
                tex->texture_index = 0;
                changed = true;
            }
        } else {
            nir_def *h = resolve_bindless_tex_handle(b, instr, st, nullptr, tex->texture_index);
            nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, h);
            tex->texture_index = 0;
            changed = true;
        }

        if (sampler_handle_idx >= 0) {
            nir_def *cur_src = tex->src[sampler_handle_idx].src.ssa;
            nir_instr *p = nir_def_instr(cur_src);
            if (p->type != nir_instr_type_intrinsic ||
                nir_instr_as_intrinsic(p)->intrinsic != nir_intrinsic_resource_intel) {
                nir_def *h = resolve_bindless_sampler_handle(b, instr, st, cur_src, tex->sampler_index);
                nir_src_rewrite(&tex->src[sampler_handle_idx].src, h);
                tex->sampler_index = 0;
                changed = true;
            }
        } else if (nir_tex_instr_need_sampler(tex)) {
            nir_def *h = resolve_bindless_sampler_handle(b, instr, st, nullptr, tex->sampler_index);
            nir_tex_instr_add_src(tex, nir_tex_src_sampler_handle, h);
            tex->sampler_index = 0;
            changed = true;
        }
        return changed;
    }

    if (instr->type != nir_instr_type_intrinsic)
        return false;

    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    switch (intr->intrinsic) {
    case nir_intrinsic_load_ubo: {
        UnwrappedRes res = {};
        nir_def *base_va = resolve_buffer_base_va(b, instr, st, intr->src[0].ssa, false, &res);
        nir_def *offset = intr->src[1].ssa;
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, offset));
        nir_def *val = nullptr;
        if (is_xe3_only(st->devinfo) && !st->robust_buffer_access) {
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
            nir_def *len = resolve_buffer_byte_len(b, instr, st, res);
            nir_def *need = nir_imm_int(b, (intr->def.num_components * intr->def.bit_size) / 8);
            nir_def *in_bounds = nir_uge(b, len, nir_iadd(b, offset, need));
            val = nir_bcsel(b, in_bounds, val, nir_imm_zero(b, val->num_components, val->bit_size));
        }
        nir_def_replace(&intr->def, val);
        return true;
    }
    case nir_intrinsic_load_ssbo: {
        UnwrappedRes res = {};
        nir_def *base_va = resolve_buffer_base_va(b, instr, st, intr->src[0].ssa, false, &res);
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
            nir_def *len = resolve_buffer_byte_len(b, instr, st, res);
            nir_def *need = nir_imm_int(b, (intr->def.num_components * intr->def.bit_size) / 8);
            nir_def *in_bounds = nir_uge(b, len, nir_iadd(b, offset, need));
            val = nir_bcsel(b, in_bounds, val, nir_imm_zero(b, val->num_components, val->bit_size));
        }
        nir_def_replace(&intr->def, val);
        return true;
    }
    case nir_intrinsic_store_ssbo: {
        nir_def *data = intr->src[0].ssa;
        nir_def *base_va = resolve_buffer_base_va(b, instr, st, intr->src[1].ssa, true);
        nir_def *offset = intr->src[2].ssa;
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, offset));
        nir_store_global(b, data, addr,
                         .write_mask = nir_intrinsic_write_mask(intr),
                         .access = nir_intrinsic_access(intr),
                         .align_mul = nir_intrinsic_align_mul(intr),
                         .align_offset = nir_intrinsic_align_offset(intr));
        nir_instr_remove(instr);
        return true;
    }
    case nir_intrinsic_get_ssbo_size: {
        UnwrappedRes res = {};
        (void)resolve_buffer_base_va(b, instr, st, intr->src[0].ssa, false, &res);
        nir_def *len = resolve_buffer_byte_len(b, instr, st, res);
        nir_def_replace(&intr->def, len);
        return true;
    }
    case nir_intrinsic_ssbo_atomic:
    case nir_intrinsic_ssbo_atomic_swap: {
        nir_def *base_va = resolve_buffer_base_va(b, instr, st, intr->src[0].ssa, true);
        nir_def *addr = nir_iadd(b, base_va, nir_u2u64(b, intr->src[1].ssa));
        nir_atomic_op op = nir_intrinsic_atomic_op(intr);
        nir_def *res = (intr->intrinsic == nir_intrinsic_ssbo_atomic_swap)
            ? nir_global_atomic_swap(b, intr->def.bit_size, addr, intr->src[2].ssa, intr->src[3].ssa,
                                     .atomic_op = op)
            : nir_global_atomic(b, intr->def.bit_size, addr, intr->src[2].ssa,
                                .atomic_op = op);
        nir_def_replace(&intr->def, res);
        return true;
    }
    case nir_intrinsic_bindless_image_load:
    case nir_intrinsic_bindless_image_sparse_load:
    case nir_intrinsic_bindless_image_store:
    case nir_intrinsic_bindless_image_atomic:
    case nir_intrinsic_bindless_image_atomic_swap: {
        nir_def *cur_src = intr->src[0].ssa;
        nir_instr *p = nir_def_instr(cur_src);
        if (p->type == nir_instr_type_intrinsic &&
            nir_instr_as_intrinsic(p)->intrinsic == nir_intrinsic_resource_intel) {
            return false;
        }
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, cur_src, 0u);
        nir_src_rewrite(&intr->src[0], h);
        return true;
    }
    case nir_intrinsic_image_load:
    case nir_intrinsic_image_sparse_load: {
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        nir_def *val = (intr->intrinsic == nir_intrinsic_image_sparse_load)
            ? nir_bindless_image_sparse_load(
                  b, intr->def.num_components, intr->def.bit_size,
                  h, intr->src[1].ssa, intr->src[2].ssa, intr->src[3].ssa,
                  .image_dim = nir_intrinsic_image_dim(intr),
                  .image_array = nir_intrinsic_image_array(intr),
                  .format = nir_intrinsic_format(intr),
                  .access = nir_intrinsic_access(intr),
                  .dest_type = nir_intrinsic_dest_type(intr))
            : nir_bindless_image_load(
                  b, intr->def.num_components, intr->def.bit_size,
                  h, intr->src[1].ssa, intr->src[2].ssa, intr->src[3].ssa,
                  .image_dim = nir_intrinsic_image_dim(intr),
                  .image_array = nir_intrinsic_image_array(intr),
                  .format = nir_intrinsic_format(intr),
                  .access = nir_intrinsic_access(intr),
                  .dest_type = nir_intrinsic_dest_type(intr));
        nir_def_replace(&intr->def, val);
        return true;
    }
    case nir_intrinsic_image_store: {
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        nir_bindless_image_store(
            b, h, intr->src[1].ssa, intr->src[2].ssa, intr->src[3].ssa, intr->src[4].ssa,
            .image_dim = nir_intrinsic_image_dim(intr),
            .image_array = nir_intrinsic_image_array(intr),
            .format = nir_intrinsic_format(intr),
            .access = nir_intrinsic_access(intr),
            .src_type = nir_intrinsic_src_type(intr));
        nir_instr_remove(instr);
        return true;
    }
    case nir_intrinsic_image_atomic:
    case nir_intrinsic_image_atomic_swap: {
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        nir_def *val = (intr->intrinsic == nir_intrinsic_image_atomic_swap)
            ? nir_bindless_image_atomic_swap(
                  b, intr->def.bit_size,
                  h, intr->src[1].ssa, intr->src[2].ssa, intr->src[3].ssa, intr->src[4].ssa,
                  .atomic_op = nir_intrinsic_atomic_op(intr),
                  .image_dim = nir_intrinsic_image_dim(intr),
                  .image_array = nir_intrinsic_image_array(intr),
                  .format = nir_intrinsic_format(intr),
                  .access = nir_intrinsic_access(intr))
            : nir_bindless_image_atomic(
                  b, intr->def.bit_size,
                  h, intr->src[1].ssa, intr->src[2].ssa, intr->src[3].ssa,
                  .atomic_op = nir_intrinsic_atomic_op(intr),
                  .image_dim = nir_intrinsic_image_dim(intr),
                  .image_array = nir_intrinsic_image_array(intr),
                  .format = nir_intrinsic_format(intr),
                  .access = nir_intrinsic_access(intr));
        nir_def_replace(&intr->def, val);
        return true;
    }
    case nir_intrinsic_bindless_image_size:
    case nir_intrinsic_image_size: {
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        const enum glsl_sampler_dim dim = nir_intrinsic_image_dim(intr);
        const bool has_lod = (dim != GLSL_SAMPLER_DIM_BUF &&
                              dim != GLSL_SAMPLER_DIM_MS &&
                              dim != GLSL_SAMPLER_DIM_RECT);
        nir_tex_instr *txs = nir_tex_instr_create(b->shader, has_lod ? 2u : 1u);
        txs->op = nir_texop_txs;
        txs->sampler_dim = dim;
        txs->is_array = nir_intrinsic_image_array(intr);
        txs->dest_type = nir_type_int32;
        txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, h);
        if (has_lod)
            txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, intr->src[1].ssa);
        nir_def_init(&txs->instr, &txs->def, intr->def.num_components, intr->def.bit_size);
        nir_builder_instr_insert(b, &txs->instr);
        nir_def_replace(&intr->def, &txs->def);
        return true;
    }
    case nir_intrinsic_bindless_image_levels:
    case nir_intrinsic_image_levels: {
        nir_def *h = resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        nir_tex_instr *ql = nir_tex_instr_create(b->shader, 2u);
        ql->op = nir_texop_query_levels;
        ql->sampler_dim = nir_intrinsic_image_dim(intr);
        ql->is_array = nir_intrinsic_image_array(intr);
        ql->dest_type = nir_type_int32;
        ql->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, h);
        ql->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
        nir_def_init(&ql->instr, &ql->def, intr->def.num_components, intr->def.bit_size);
        nir_builder_instr_insert(b, &ql->instr);
        nir_def_replace(&intr->def, &ql->def);
        return true;
    }
    case nir_intrinsic_bindless_image_samples:
    case nir_intrinsic_image_samples: {
        (void)resolve_bindless_tex_handle(b, instr, st, intr->src[0].ssa, 0u);
        nir_def_replace(&intr->def, nir_imm_intN_t(b, 1, intr->def.bit_size));
        return true;
    }
    case nir_intrinsic_load_input:
    case nir_intrinsic_load_interpolated_input:
    case nir_intrinsic_load_per_vertex_input:
    case nir_intrinsic_load_per_primitive_input: {
        // Mesa Intel's BRW backend indexes fs.urb_setup[] and VS input masks by
        // nir_intrinsic_base(), expecting driver_location == io_semantics.location.
        const nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
        if (static_cast<int>(sem.location) != nir_intrinsic_base(intr)) {
            nir_intrinsic_set_base(intr, static_cast<int>(sem.location));
            return true;
        }
        return false;
    }
    case nir_intrinsic_barrier: {
        // Mesa 27 jay_from_nir translate_flush_type() accepts strictly
        // NIR_MEMORY_{ACQUIRE,RELEASE,ACQ_REL}; fold Vulkan MAKE_AVAILABLE/MAKE_VISIBLE.
        unsigned sem = static_cast<unsigned>(nir_intrinsic_memory_semantics(intr));
        unsigned modes = static_cast<unsigned>(nir_intrinsic_memory_modes(intr));
        unsigned norm = sem & static_cast<unsigned>(NIR_MEMORY_ACQ_REL);
        if (sem & static_cast<unsigned>(NIR_MEMORY_MAKE_AVAILABLE))
            norm |= static_cast<unsigned>(NIR_MEMORY_RELEASE);
        if (sem & static_cast<unsigned>(NIR_MEMORY_MAKE_VISIBLE))
            norm |= static_cast<unsigned>(NIR_MEMORY_ACQUIRE);
        unsigned norm_modes = modes;
        if (norm == 0u)
            norm_modes &= static_cast<unsigned>(nir_var_mem_shared);
        if (norm != sem || norm_modes != modes) {
            nir_intrinsic_set_memory_semantics(intr, static_cast<nir_memory_semantics>(norm));
            nir_intrinsic_set_memory_modes(intr, static_cast<nir_variable_mode>(norm_modes));
            return true;
        }
        return false;
    }
    default:
        return false;
    }
}

bool remove_unused_vulkan_desc_instr(nir_builder *b, nir_instr *instr, void *cb_data) {
    (void)cb_data;
    if (instr->type != nir_instr_type_intrinsic)
        return false;
    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
    if (intr->intrinsic != nir_intrinsic_vulkan_resource_index &&
        intr->intrinsic != nir_intrinsic_load_vulkan_descriptor &&
        intr->intrinsic != nir_intrinsic_vulkan_resource_reindex) {
        return false;
    }
    if (nir_def_is_unused(&intr->def)) {
        nir_instr_remove(instr);
        return true;
    }
    // Any remaining live descriptor index feeds a bcsel/phi/ALU chain consumed as a
    // dynamic Stage Table or Tier-2 slot integer; replace with its 32-bit slot value.
    b->cursor = nir_before_instr(instr);
    nir_def *repl = intr->src[0].ssa;
    if (intr->intrinsic == nir_intrinsic_vulkan_resource_index) {
        uint32_t binding = nir_intrinsic_binding(intr);
        if (binding != 0u)
            repl = nir_iadd_imm(b, repl, binding);
    } else if (intr->intrinsic == nir_intrinsic_vulkan_resource_reindex) {
        repl = nir_iadd(b, intr->src[0].ssa, intr->src[1].ssa);
    }
    if (repl->num_components != intr->def.num_components) {
        nir_def *chans[4] = {repl, nir_imm_int(b, 0), nir_imm_int(b, 0), nir_imm_int(b, 0)};
        repl = nir_vec(b, chans, intr->def.num_components);
    }
    nir_def_replace(&intr->def, repl);
    return true;
}

} // namespace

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
                             std::string &out_err) {
    (void)out_err;
    out_info = {};

    // 1. Post-AIR NIR cleanup pass sequence.
    NIR_PASS(_, nir, nir_lower_continue_constructs);
    if (nir->info.stage == MESA_SHADER_COMPUTE ||
        nir->info.stage == MESA_SHADER_TASK ||
        nir->info.stage == MESA_SHADER_MESH) {
        NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
                 glsl_get_natural_size_align_bytes);
    }
    // Strictly Xe3-only: adapt Metal 4 16x16x16 & FP8 (E4M3FN/E5M2) cooperative matrices
    // and XVE FP8 ALU ops BEFORE vars_to_ssa / cmat lowering; no-op on non-Xe3.
    xe3_lower_mtl4_cmat_and_fp8(nir, devinfo, allow_systolic_dpas, out_info.xe3_offload_flags);
    // Strictly Xe3-only: offload NIR ray queries onto Xe3 enhanced RTUs via trace_ray_intel.
    // On non-Xe3 targets, hardware RTU ray-query offload is disabled; fail closed cleanly if
    // unlowered ray-query intrinsics remain rather than reaching backend instruction selection.
    xe3_lower_hardware_ray_queries(nir, devinfo, out_info.xe3_offload_flags,
                                   out_info.uses_ray_query_globals, out_info.lowered_ray_queries);
    if (!is_xe3_only(devinfo)) {
        bool has_unlowered_rq = (nir->info.ray_queries > 0);
        if (!has_unlowered_rq) {
            if (nir_function_impl *rq_impl = nir_shader_get_entrypoint(nir)) {
                nir_foreach_block(block, rq_impl) {
                    nir_foreach_instr(instr, block) {
                        if (instr->type != nir_instr_type_intrinsic)
                            continue;
                        switch (nir_instr_as_intrinsic(instr)->intrinsic) {
                        case nir_intrinsic_rq_initialize:
                        case nir_intrinsic_rq_terminate:
                        case nir_intrinsic_rq_proceed:
                        case nir_intrinsic_rq_generate_intersection:
                        case nir_intrinsic_rq_confirm_intersection:
                        case nir_intrinsic_rq_load:
                            has_unlowered_rq = true;
                            break;
                        default:
                            break;
                        }
                        if (has_unlowered_rq)
                            break;
                    }
                    if (has_unlowered_rq)
                        break;
                }
            }
        }
        if (has_unlowered_rq)
            return false;
    }

    NIR_PASS(_, nir, nir_lower_vars_to_ssa);

    // Lower bfloat16 and float64 conversions on targets lacking native HW support.
    if (devinfo != nullptr && (!devinfo->has_bfloat16 || !devinfo->has_64bit_float)) {
        auto lower_nonnative_fp_alu = [](nir_builder *b, nir_instr *instr, void *data) -> bool {
            const auto *di = static_cast<const struct intel_device_info *>(data);
            if (instr->type != nir_instr_type_alu)
                return false;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            if (!di->has_bfloat16 && (alu->op == nir_op_bf2f || alu->op == nir_op_f2bf)) {
                b->cursor = nir_before_instr(instr);
                nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
                nir_def *repl = nullptr;
                if (alu->op == nir_op_bf2f) {
                    repl = nir_ishl_imm(b, nir_u2u32(b, src), 16);
                } else {
                    nir_def *is_nan = nir_fneu(b, src, src);
                    nir_def *lsb = nir_iand_imm(b, nir_ushr_imm(b, src, 16), 1);
                    nir_def *rounded = nir_ushr_imm(b, nir_iadd(b, src, nir_iadd_imm(b, lsb, 0x7fff)), 16);
                    repl = nir_u2u16(b, nir_bcsel(b, is_nan, nir_imm_int(b, 0x7fc0), rounded));
                }
                nir_def_replace(&alu->def, repl);
                return true;
            }
            if (!di->has_64bit_float && alu->op == nir_op_f2f64) {
                b->cursor = nir_before_instr(instr);
                nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
                if (src->bit_size == 16)
                    src = nir_f2f32(b, src);
                const unsigned comps = alu->def.num_components;
                nir_def *chans[NIR_MAX_VEC_COMPONENTS] = {};
                for (unsigned c = 0; c < comps; ++c) {
                    nir_def *u = nir_channel(b, src, c);
                    nir_def *sign = nir_iand_imm(b, u, 0x80000000u);
                    nir_def *exp = nir_iand_imm(b, nir_ushr_imm(b, u, 23), 0xff);
                    nir_def *mant = nir_iand_imm(b, u, 0x7fffff);
                    nir_def *is_zero = nir_ieq_imm(b, nir_iand_imm(b, u, 0x7fffffff), 0);
                    nir_def *is_inf_nan = nir_ieq_imm(b, exp, 0xff);
                    nir_def *is_sub = nir_iand(b, nir_ieq_imm(b, exp, 0), nir_ine_imm(b, mant, 0));

                    nir_def *lz = nir_iadd_imm(b, nir_uclz(b, nir_ior_imm(b, mant, 1)), -8);
                    nir_def *sub_m = nir_iand_imm(b, nir_ishl(b, mant, lz), 0x7fffff);
                    nir_def *sub_e = nir_isub(b, nir_imm_int(b, 897), lz);

                    nir_def *eff_m = nir_bcsel(b, is_sub, sub_m, mant);
                    nir_def *eff_e = nir_bcsel(b, is_inf_nan, nir_imm_int(b, 0x7ff),
                                               nir_bcsel(b, is_sub, sub_e, nir_iadd_imm(b, exp, 896)));
                    nir_def *qnan_bit = nir_bcsel(b, nir_iand(b, is_inf_nan, nir_ine_imm(b, mant, 0)),
                                                  nir_imm_int(b, 0x80000), nir_imm_int(b, 0));
                    nir_def *hi = nir_bcsel(
                        b, is_zero, sign,
                        nir_ior(b, sign, nir_ior(b, nir_ishl_imm(b, eff_e, 20),
                                                 nir_ior(b, nir_ushr_imm(b, eff_m, 3), qnan_bit))));
                    nir_def *lo = nir_bcsel(b, is_zero, nir_imm_int(b, 0), nir_ishl_imm(b, eff_m, 29));
                    chans[c] = nir_pack_64_2x32_split(b, lo, hi);
                }
                nir_def_replace(&alu->def, nir_vec(b, chans, comps));
                return true;
            }
            return false;
        };
        NIR_PASS(_, nir, nir_shader_instructions_pass, lower_nonnative_fp_alu,
                 nir_metadata_control_flow, const_cast<struct intel_device_info *>(devinfo));
    }

    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_constant_folding);
    NIR_PASS(_, nir, nir_opt_dead_cf);
    NIR_PASS(_, nir, nir_opt_dce);

    // 1b. Lower Fragment-stage Imageblock to L3 Tile Backing Buffer and Fragment
    //     ROG / same-draw FB fetch / NIR Shader-Side Blend epilogue before Stage Table lowering.
    if (nir->info.stage == MESA_SHADER_FRAGMENT) {
        intel_lower_fragment_imageblock_to_l3(nir, devinfo, out_info);
        intel_lower_fs_rog_and_shader_side_blend(nir, devinfo, req, fb_fetch_mask, out_info);
    }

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

    // 3. Lower cooperative-matrix load/store/muladd intrinsics BEFORE nir_lower_explicit_io
    //    converts their memory derefs into 64-bit/32-bit addresses.
    //    Metal 4 16x16x16 & FP8 (E4M3FN/E5M2) cmat offload is strictly Xe3-only (verx10 == 300);
    //    on non-Xe3 targets, fail closed cleanly on non-Sx8 or FP8 cooperative matrices.
    if (nir->info.stage == MESA_SHADER_COMPUTE && nir->info.cs.has_cooperative_matrix) {
        if (!is_xe3_only(devinfo)) {
            if (!devinfo->has_systolic)
                return false;
            if (impl) {
                auto is_unsupported_non_xe3_cmat = [&](const glsl_type *t) -> bool {
                    const glsl_type *unwrapped = glsl_without_array(t);
                    if (!glsl_type_is_cmat(unwrapped))
                        return false;
                    const glsl_cmat_description desc = *glsl_get_cmat_description(unwrapped);
                    const unsigned exec_n = (devinfo->ver >= 20) ? 16u : 8u;
                    if (desc.use == GLSL_CMAT_USE_B) {
                        if (desc.cols != exec_n ||
                            (desc.rows != 8u && desc.rows != 16u && desc.rows != 32u))
                            return true;
                    } else if (desc.use == GLSL_CMAT_USE_ACCUMULATOR) {
                        if (desc.rows > 8u || desc.cols != exec_n)
                            return true;
                    } else {
                        if (desc.rows > 8u ||
                            (desc.cols != 8u && desc.cols != 16u && desc.cols != 32u))
                            return true;
                    }
                    if (desc.element_type == GLSL_TYPE_FLOAT_E4M3FN ||
                        desc.element_type == GLSL_TYPE_FLOAT_E5M2)
                        return true;
                    if (desc.element_type == GLSL_TYPE_BFLOAT16 && !devinfo->has_bfloat16)
                        return true;
                    return false;
                };
                nir_foreach_function_temp_variable(var, impl) {
                    if (is_unsupported_non_xe3_cmat(var->type))
                        return false;
                }
                nir_foreach_block(block, impl) {
                    nir_foreach_instr(instr, block) {
                        if (instr->type == nir_instr_type_deref &&
                            is_unsupported_non_xe3_cmat(nir_instr_as_deref(instr)->type))
                            return false;
                    }
                }
            }
        }
        unsigned sg_size = nir->info.api_subgroup_size
                               ? nir->info.api_subgroup_size
                               : (devinfo->ver >= 30 ? 32u : 16u);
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

    // 4b. Lower AIR sparse texture/image residency status component to Intel
    // nir_is_sparse_texels_resident with AIR polarity (0 = resident, 1 = non-resident),
    // then run Mesa's intel_nir_lower_sparse_intrinsics before brw_preprocess_nir.
    {
        struct SparseFixCtx {
            LoweredStageInfo *info;
        } sf_ctx{&out_info};
        auto lower_air_sparse_residency_for_intel = [](nir_builder *b, nir_instr *instr, void *data) -> bool {
            auto *ctx = static_cast<SparseFixCtx *>(data);
            nir_def *raw = nullptr;
            if (instr->type == nir_instr_type_tex) {
                nir_tex_instr *tex = nir_instr_as_tex(instr);
                if (!tex->is_sparse || tex->def.num_components < 2)
                    return false;
                raw = &tex->def;
            } else if (instr->type == nir_instr_type_intrinsic) {
                nir_intrinsic_instr *intrin = nir_instr_as_intrinsic(instr);
                if ((intrin->intrinsic != nir_intrinsic_image_sparse_load &&
                     intrin->intrinsic != nir_intrinsic_bindless_image_sparse_load) ||
                    intrin->def.num_components < 2)
                    return false;
                raw = &intrin->def;
            } else {
                return false;
            }
            b->cursor = nir_after_instr(instr);
            const unsigned last_comp = raw->num_components - 1;
            nir_def *hw_status = nir_channel(b, raw, last_comp);
            nir_def *is_res = nir_is_sparse_texels_resident(b, 1, hw_status);
            nir_def *air_status = nir_bcsel(b, is_res, nir_imm_int(b, 0), nir_imm_int(b, 1));
            nir_def *comps[NIR_MAX_VEC_COMPONENTS];
            for (unsigned i = 0; i < last_comp; ++i)
                comps[i] = nir_channel(b, raw, i);
            comps[last_comp] = air_status;
            nir_def *new_vec = nir_vec(b, comps, raw->num_components);
            nir_def_rewrite_uses_after(raw, new_vec);
            if (ctx && ctx->info)
                ctx->info->stage_feature_flags |= NM_INTEL_STAGE_FEAT_USES_SPARSE_RESIDENCY;
            return true;
        };
        bool has_sparse = false;
        NIR_PASS(has_sparse, nir, nir_shader_instructions_pass, lower_air_sparse_residency_for_intel,
                 nir_metadata_control_flow, &sf_ctx);
        if (has_sparse) {
            NIR_PASS(_, nir, intel_nir_lower_sparse_intrinsics, use_jay);
        }
    }

    // 5. Run Mesa 27 Intel preprocessing.
    struct brw_nir_compiler_opts opts = {};
    brw_nir_select_divergence_options(compiler, nir, use_jay);
    brw_preprocess_nir(compiler, nir, &opts);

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
            nir_def *wg_va = nir_iadd_imm(b, tbl_va, NM_INTEL_STAGE_TABLE_NUM_WORKGROUPS_OFFSET);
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
        case nir_intrinsic_load_workgroup_size: {
            if (mesa_shader_stage_is_mesh(b->shader->info.stage))
                return false;
            b->cursor = nir_before_instr(&intrin->instr);
            nir_def *tbl_va = load_stage_table_va(b, ctx->devinfo);
            nir_def *ls_va = nir_iadd_imm(b, tbl_va, NM_INTEL_STAGE_TABLE_LOCAL_SIZE_OFFSET);
            nir_def *wg_sz = is_xe3_only(ctx->devinfo)
                ? nir_load_global_constant(b, 3, 32, ls_va,
                                           .access = static_cast<gl_access_qualifier>(
                                               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                           .align_mul = 4)
                : nir_load_global(b, 3, 32, ls_va, .align_mul = 4);
            nir_def_replace(&intrin->def, wg_sz);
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
            nir_def *tbl_va = load_stage_table_va(b, ctx->devinfo);
            nir_def *rtg_va_ptr = nir_iadd_imm(b, tbl_va, NM_INTEL_STAGE_TABLE_RT_DISPATCH_GLOBALS_OFF);
            nir_def *rtg_va = load_stage_meta_scalar(b, ctx->devinfo, ctx->info, 64, rtg_va_ptr, 8);
            nir_def_replace(&intrin->def, rtg_va);
            ctx->info->uses_stage_table = true;
            ctx->info->uses_ray_query_globals = true;
            ctx->info->stage_feature_flags |= NM_INTEL_STAGE_FEAT_USES_RAY_QUERY_GLOBALS;
            return true;
        }
        case nir_intrinsic_load_instance_id:
        case nir_intrinsic_load_base_instance:
        case nir_intrinsic_load_first_vertex: {
            // Intel hardware VF only injects InstanceID/BaseInstance/FirstVertex into VS payloads;
            // Metal post-tessellation vertex shaders (TES) read draw instance metadata from Stage Table.
            if (b->shader->info.stage == MESA_SHADER_VERTEX)
                return false;
            b->cursor = nir_before_instr(&intrin->instr);
            const uint32_t meta_off =
                (intrin->intrinsic == nir_intrinsic_load_instance_id)
                    ? (NM_INTEL_STAGE_TABLE_TES_META_OFFSET + 0u)
                    : (intrin->intrinsic == nir_intrinsic_load_base_instance)
                          ? (NM_INTEL_STAGE_TABLE_TES_META_OFFSET + 4u)
                          : (NM_INTEL_STAGE_TABLE_TES_META_OFFSET + 8u);
            nir_def *tbl_va = load_stage_table_va(b, ctx->devinfo);
            nir_def *fld_va = nir_iadd_imm(b, tbl_va, meta_off);
            nir_def *val = is_xe3_only(ctx->devinfo)
                ? nir_load_global_constant(b, 1, 32, fld_va,
                                           .access = static_cast<gl_access_qualifier>(
                                               ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER),
                                           .align_mul = 4)
                : nir_load_global(b, 1, 32, fld_va, .align_mul = 4);
            nir_def_replace(&intrin->def, val);
            ctx->info->uses_stage_table = true;
            return true;
        }
        default:
            return false;
        }
    };
    NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_driver_value_intr,
             nir_metadata_control_flow, &dv_ctx);

    if (nir->info.stage == MESA_SHADER_COMPUTE && nir->info.workgroup_size_variable) {
        nir_lower_idiv_options idiv_opts = {};
        idiv_opts.allow_fp16 = false;
        NIR_PASS(_, nir, nir_lower_idiv, &idiv_opts);
        NIR_PASS(_, nir, nir_opt_algebraic);
        NIR_PASS(_, nir, nir_opt_dead_cf);
        NIR_PASS(_, nir, nir_opt_dce);
        nir_divergence_analysis(nir);
    }

    NIR_PASS(_, nir, nir_opt_dce);
    NIR_PASS(_, nir, nir_opt_copy_prop);
    NIR_PASS(_, nir, nir_opt_constant_folding);

    nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

    // On GFX12.5 (DG2), Mesa's Wa_18019110168 pass transforms nir_var_shader_out derefs
    // when a Mesh shader writes both ClipDistance and per-primitive outputs. Lift pre-lowered
    // Mesh output intrinsics back to nir_var_shader_out derefs when that erratum triggers.
    if (nir->info.stage == MESA_SHADER_MESH &&
        brw_nir_mesh_shader_needs_wa_18019110168(devinfo, nir)) {
        nir_function_impl *m_impl = nir_shader_get_entrypoint(nir);
        if (m_impl) {
            const unsigned max_v = std::max<unsigned>(1u, nir->info.mesh.max_vertices_out);
            const unsigned max_p = std::max<unsigned>(1u, nir->info.mesh.max_primitives_out);
            const unsigned vpp = std::max<unsigned>(1u, mesa_vertices_per_prim(nir->info.mesh.primitive_type));
            nir_variable *out_vars[VARYING_SLOT_MAX] = {};

            u_foreach_bit64(loc, nir->info.outputs_written) {
                if (loc == VARYING_SLOT_PRIMITIVE_COUNT || loc >= VARYING_SLOT_MAX)
                    continue;
                const bool is_prim = (nir->info.per_primitive_outputs & BITFIELD64_BIT(loc)) != 0;
                const glsl_type *elem_t =
                    (loc == VARYING_SLOT_PRIMITIVE_INDICES)
                        ? glsl_vector_type(GLSL_TYPE_UINT, vpp)
                        : glsl_vec4_type();
                const glsl_type *arr_t = glsl_array_type(elem_t, is_prim ? max_p : max_v, 0);
                nir_variable *v = nir_variable_create(nir, nir_var_shader_out, arr_t, "mesh_wa_out");
                v->data.location = static_cast<int>(loc);
                v->data.per_primitive = is_prim;
                out_vars[loc] = v;
            }

            nir_builder mb = nir_builder_create(m_impl);
            nir_foreach_block(block, m_impl) {
                nir_foreach_instr_safe(instr, block) {
                    if (instr->type != nir_instr_type_intrinsic)
                        continue;
                    nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                    if (intr->intrinsic != nir_intrinsic_store_per_vertex_output &&
                        intr->intrinsic != nir_intrinsic_store_per_primitive_output)
                        continue;
                    const unsigned loc = nir_intrinsic_io_semantics(intr).location;
                    if (loc >= VARYING_SLOT_MAX || !out_vars[loc])
                        continue;

                    mb.cursor = nir_before_instr(instr);
                    nir_variable *var = out_vars[loc];
                    const unsigned target_comps =
                        glsl_get_vector_elements(glsl_get_array_element(var->type));
                    const unsigned comp = nir_intrinsic_component(intr);
                    const unsigned wmask = nir_intrinsic_write_mask(intr);
                    nir_def *val = intr->src[0].ssa;
                    nir_def *idx = intr->src[1].ssa;

                    nir_def *undef_s = nir_undef(&mb, 1, 32);
                    nir_def *chans[4] = {undef_s, undef_s, undef_s, undef_s};
                    for (unsigned c = 0; c < val->num_components && (comp + c) < target_comps; ++c) {
                        nir_def *sc = nir_channel(&mb, val, c);
                        if (sc->bit_size != 32)
                            sc = nir_u2u32(&mb, sc);
                        chans[comp + c] = sc;
                    }
                    nir_def *vec_val = nir_vec(&mb, chans, target_comps);
                    nir_deref_instr *d_arr =
                        nir_build_deref_array(&mb, nir_build_deref_var(&mb, var), idx);
                    nir_store_deref(&mb, d_arr, vec_val,
                                    (wmask << comp) & nir_component_mask(target_comps));
                    nir_instr_remove(instr);
                }
            }
            nir_progress(true, m_impl, nir_metadata_control_flow);
            nir_shader_gather_info(nir, m_impl);
        }
    }

    return true;
}

} // namespace nm::intel
