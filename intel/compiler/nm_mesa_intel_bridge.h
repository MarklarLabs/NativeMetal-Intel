// SPDX-License-Identifier: BSD-2-Clause-Patent
#pragma once

#include <cstdint>
#include <string>

#include "nativemetal_intel_abi_v1.h"

#if !defined(GARNET_MESA_ABI_FLAGS_H)
#include "garnet_mesa_abi_flags.h"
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
extern "C" {
#include "intel/compiler/jay/jay.h"
}

static_assert(sizeof(nir_instr_type) == 1,
              "Mesa NIR ABI mismatch: nir_instr_type must be 1 byte (check garnet_mesa_abi_flags.h)");

namespace nm::intel {

struct LoweredStageInfo {
    uint32_t live_buffer_mask = 0;
    uint32_t written_buffer_mask = 0;
    uint16_t live_tex_count = 0;
    uint16_t live_sampler_count = 0;
    bool uses_sampler = false;
    bool uses_stage_table = false;
};

// Runs post-AIR NIR cleanup and lowers Stage Binding Table / resource intrinsics
// into Intel 64-bit stateless global memory accesses (and bindless tex/sampler handles)
// backed by the 64-bit Stage Table VA pushed at offset 0.
bool lower_air_nir_for_intel(nir_shader *nir,
                             const struct intel_device_info *devinfo,
                             const struct brw_compiler *compiler,
                             bool robust_buffer_access,
                             bool use_jay,
                             struct intel_cs_dispatch_params *cs_dispatch_out,
                             LoweredStageInfo &out_info,
                             std::string &out_err);

// Builds an internal Compute ASTC LDR 4x4 2D -> RGBA8 decode kernel reading
// 128-bit blocks from Stage Table buffer slot 0, metadata {width, height, blocks_x, dst_stride}
// from slot 2, and writing RGBA8 unorm texels to slot 1 (local_size = {8, 8, 1}).
nir_shader *build_astc_ldr_4x4_decode_cs(void *mem_ctx,
                                         const struct nir_shader_compiler_options *options,
                                         const struct intel_device_info *devinfo);

} // namespace nm::intel
