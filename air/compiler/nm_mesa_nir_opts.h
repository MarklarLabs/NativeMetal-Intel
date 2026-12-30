/*
 * SPDX-License-Identifier: MIT
 * Copyright (c) 2026 NativeMetal Contributors.
 *
 * nm_mesa_nir_opts.h - Shared NIR cleanup passes for GFX12 compute and
 * graphics lowering pipelines.
 */
#ifndef NM_MESA_NIR_OPTS_H
#define NM_MESA_NIR_OPTS_H

#include "nir.h"
#include "nir_builder.h"

#include <cstdint>
#include <vector>

namespace {

inline bool nm_mesa_is_undef_forwarding_alu(nir_op op) {
   if (nir_op_is_selection(op) || nir_op_is_vec_or_mov(op))
      return true;
   switch (op) {
   case nir_op_pack_32_2x16:
   case nir_op_pack_32_2x16_split:
   case nir_op_pack_32_4x8:
   case nir_op_pack_32_4x8_split:
   case nir_op_pack_64_2x32:
   case nir_op_pack_64_2x32_split:
   case nir_op_pack_64_4x16:
   case nir_op_unpack_32_2x16:
   case nir_op_unpack_32_2x16_split_x:
   case nir_op_unpack_32_2x16_split_y:
   case nir_op_unpack_32_4x8:
   case nir_op_unpack_64_2x32:
   case nir_op_unpack_64_2x32_split_x:
   case nir_op_unpack_64_2x32_split_y:
   case nir_op_unpack_64_4x16:
      return true;
   default:
      return false;
   }
}

/* Greatest-fixed-point pass collapsing closed SSA cycles of phi/csel/mov/vec
 * and pack/unpack instructions whose only external inputs are nir_undef.
 * Running before nir_opt_undef lets dead undef loop-carried state fold away
 * instead of surviving as uninitialized VGPR reads. */
inline bool nm_mesa_opt_undef_phi_cycles(nir_shader *nir) {
   bool any_progress = false;
   nir_foreach_function_impl (impl, nir) {
      nir_index_ssa_defs(impl);
      const uint32_t num_defs = impl->ssa_alloc;
      if (num_defs == 0u)
         continue;

      std::vector<uint8_t> is_undef(num_defs, 0u);
      std::vector<nir_instr *> candidates;
      candidates.reserve(64u);

      nir_foreach_block (block, impl) {
         nir_foreach_instr (instr, block) {
            if (instr->type == nir_instr_type_undef) {
               nir_undef_instr *u = nir_instr_as_undef(instr);
               if (u->def.index < num_defs)
                  is_undef[u->def.index] = 1u;
            } else if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               if (phi->def.index < num_defs && !exec_list_is_empty(&phi->srcs)) {
                  is_undef[phi->def.index] = 1u;
                  candidates.push_back(instr);
               }
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.index < num_defs && nm_mesa_is_undef_forwarding_alu(alu->op)) {
                  is_undef[alu->def.index] = 1u;
                  candidates.push_back(instr);
               }
            }
         }
      }

      if (candidates.empty())
         continue;

      bool changed = true;
      while (changed) {
         changed = false;
         for (nir_instr *instr : candidates) {
            if (instr->type == nir_instr_type_phi) {
               nir_phi_instr *phi = nir_instr_as_phi(instr);
               if (!is_undef[phi->def.index])
                  continue;
               nir_foreach_phi_src (src, phi) {
                  if (!src->src.ssa || src->src.ssa->index >= num_defs ||
                      !is_undef[src->src.ssa->index]) {
                     is_undef[phi->def.index] = 0u;
                     changed = true;
                     break;
                  }
               }
            } else {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (!is_undef[alu->def.index])
                  continue;
               const unsigned n = nir_op_infos[alu->op].num_inputs;
               const unsigned start = nir_op_is_selection(alu->op) ? 1u : 0u;
               for (unsigned i = start; i < n; ++i) {
                  nir_def *s = alu->src[i].src.ssa;
                  if (!s || s->index >= num_defs || !is_undef[s->index]) {
                     is_undef[alu->def.index] = 0u;
                     changed = true;
                     break;
                  }
               }
            }
         }
      }

      bool impl_progress = false;
      nir_builder b = nir_builder_at(nir_before_impl(impl));
      for (nir_instr *instr : candidates) {
         nir_def *def = (instr->type == nir_instr_type_phi)
                            ? &nir_instr_as_phi(instr)->def
                            : &nir_instr_as_alu(instr)->def;
         if (!is_undef[def->index])
            continue;
         b.cursor = nir_before_impl(impl);
         nir_def *u = nir_undef(&b, def->num_components, def->bit_size);
         nir_def_rewrite_uses(def, u);
         nir_instr_remove(instr);
         impl_progress = true;
      }
      if (impl_progress) {
         nir_progress(true, impl, nir_metadata_control_flow);
         any_progress = true;
      }
   }
   return any_progress;
}

} // namespace

#endif // NM_MESA_NIR_OPTS_H
