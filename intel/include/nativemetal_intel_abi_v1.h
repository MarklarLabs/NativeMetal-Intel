/* SPDX-License-Identifier: MIT */
/*
 * Pure POD C ABI between Galaxite DarwinIOP (libgalaxite_gpu_intel.so) and the
 * out-of-tree NativeMetal-Intel AIR-to-NIR-to-brw/jay shader compiler
 * (libnativemetal_intel.so).
 *
 * Strict boundary invariants (ADR 0009):
 *   - Zero Mesa headers, zero SPIR-V headers, zero LLVM headers, and zero
 *     Linux DRM headers cross this boundary.
 *   - Supports all seven Mesa ANV hardware generations:
 *     GFX_VERx10 in {90, 110, 120, 125, 200, 300, 350} (Skylake GFX9 through
 *     Panther Lake Xe3 and Nova Lake Xe3P).
 *   - Dispatches jay_compile by default on Xe2 (200) and Xe3 (300) with
 *     NATIVEMETAL_INTEL_NO_JAY=1 fallback to brw, and brw_compile_* on
 *     GFX9..GFX125 and Xe3P (350).
 *   - Xe3-dedicated optimizations and hardware offloads (VRT register quota,
 *     2048-bit XMX DPAS + XVE FP8 dequantization, enhanced RTU hardware ray
 *     queries, 256 KB L1/SLM LSC constant-cache blockify, and Jay Task/Mesh
 *     URB offload) activate strictly when gfx_verx10 == 300.
 */

#ifndef GALAXITE_NATIVEMETAL_INTEL_ABI_V1_H
#define GALAXITE_NATIVEMETAL_INTEL_ABI_V1_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NM_INTEL_ABI_VERSION    1U
#define NM_INTEL_COMPILE_SYM_V1 "nm_intel_compile_shader_v1"
#define NM_INTEL_FREE_SYM_V1    "nm_intel_free_shader_v1"

/* Status codes returned by nm_intel_compile_shader_v1 */
#define NM_INTEL_OK                   0
#define NM_INTEL_ERR_INVALID_ARG     (-1)
#define NM_INTEL_ERR_UNSUPPORTED_DEV (-2)
#define NM_INTEL_ERR_AIR_PARSE       (-3)
#define NM_INTEL_ERR_NIR_LOWER       (-4)
#define NM_INTEL_ERR_BACKEND_COMPILE (-5)
#define NM_INTEL_ERR_OUT_OF_MEMORY   (-6)

/* Metal / graphics / compute pipeline stages */
#define NM_INTEL_STAGE_COMPUTE  0U
#define NM_INTEL_STAGE_VERTEX   1U
#define NM_INTEL_STAGE_FRAGMENT 2U
#define NM_INTEL_STAGE_TASK     3U
#define NM_INTEL_STAGE_MESH     4U
#define NM_INTEL_STAGE_TILE     5U

/* Compile request flags (nm_intel_compile_req_v1.flags) */
#define NM_INTEL_REQ_FLAG_FORCE_BRW            (1U << 0) /* Bypass Jay on Xe2/Xe3 */
#define NM_INTEL_REQ_FLAG_FORCE_SIMD32         (1U << 1) /* Lock SIMD32 subgroup width */
#define NM_INTEL_REQ_FLAG_FORCE_FMA_MATRIX     (1U << 2) /* Lower simdgroup_matrix to FMA */
#define NM_INTEL_REQ_FLAG_ROBUST_BUFFER_ACCESS (1U << 3) /* Bounds-check push/SSBO ranges */
#define NM_INTEL_REQ_FLAG_INTERNAL_ASTC_DECODE (1U << 4) /* Emit ASTC LDR 2D->RGBA8 CS */
#define NM_INTEL_REQ_FLAG_CAPTURE_DISASM       (1U << 5) /* Populate disasm_ptr text */
#define NM_INTEL_REQ_FLAG_XE3_NO_VRT           (1U << 6) /* Pin Xe3 VRT to fixed 128 GRFs */
#define NM_INTEL_REQ_FLAG_NON_UNIFORM_TG       (1U << 7) /* Emit partial-threadgroup bounds guard */
#define NM_INTEL_REQ_FLAG_SHADER_SIDE_BLEND    (1U << 8) /* Lower PSO blend in fragment shader */
#define NM_INTEL_REQ_FLAG_INTERNAL_ETC2_DECODE (1U << 9) /* Emit ETC2/EAC decode CS */
#define NM_INTEL_REQ_FLAG_INTERNAL_RCS_BLIT    (1U << 10) /* Emit internal RCS clear/blit/resolve CS */
#define NM_INTEL_REQ_FLAG_MESH_PRIM_SPLIT_PASS1 (1U << 11) /* Compile pass 1 ([256..511]) of split mesh shader */
#define NM_INTEL_REQ_FLAG_INTERNAL_ASTC_HDR_DECODE (1U << 12) /* Emit multi-partition 16-CEM ASTC HDR->RGBA16F CS */
#define NM_INTEL_REQ_FLAG_INTERNAL_BVH_BUILD   (1U << 13) /* Emit Xe3 64-bit BTD hardware BVH builder CS */
#define NM_INTEL_REQ_FLAG_INTERNAL_ML_GEMM     (1U << 14) /* Emit Xe3 ML Tensor GEMM compute shader */

/* Auxiliary pass metadata flags (nm_intel_compiled_shader_v1.aux_pass_flags) */
#define NM_INTEL_AUX_FLAG_NEEDS_MESH_PRIM_SPLIT (1U << 0) /* Mesh shader exceeds 256 primitives; requires pass 0 + pass 1 */
#define NM_INTEL_AUX_FLAG_MESH_PRIM_SPLIT_PASS1 (1U << 1) /* Binary compiled for mesh split pass 1 ([256..511]) */
#define NM_INTEL_AUX_FLAG_USES_AMPLIFICATION_ID (1U << 2) /* Shader reads [[amplification_id]] at Stage Table @464 */
#define NM_INTEL_AUX_FLAG_USES_SAMPLE_POSITIONS (1U << 3) /* Shader reads programmable sample positions at @7168 */

/* Active Xe3-only (gfx_verx10 == 300) hardware offload bitmask (xe3_offload_flags) */
#define NM_INTEL_XE3_OFFLOAD_VRT            (1U << 0) /* Dynamic 32..256 GRF VRT quota */
#define NM_INTEL_XE3_OFFLOAD_XMX_DPAS       (1U << 1) /* 2048-bit XMX systolic DPAS */
#define NM_INTEL_XE3_OFFLOAD_XVE_FP8        (1U << 2) /* XVE FP8 (E4M3/E5M2) dequantize */
#define NM_INTEL_XE3_OFFLOAD_HW_RAYQUERY    (1U << 3) /* Enhanced RTU trace_ray_intel */
#define NM_INTEL_XE3_OFFLOAD_LSC_CONST_L1C  (1U << 4) /* 256 KB L1/L2 LSC constant load */
#define NM_INTEL_XE3_OFFLOAD_TASK_MESH_URB  (1U << 5) /* Jay LSC URB Task/Mesh pipeline */

/* Compiler backend that produced the binary */
#define NM_INTEL_BACKEND_BRW 1U
#define NM_INTEL_BACKEND_JAY 2U

/* Hardware compute walker packet family (nm_intel_compiled_shader_v1.walker_kind) */
#define NM_INTEL_WALKER_NONE      0U /* Graphics stage */
#define NM_INTEL_WALKER_GPGPU     1U /* GFX_VERx10 < 125  (GFX9, GFX11, GFX12) */
#define NM_INTEL_WALKER_COMPUTE   2U /* 125 <= GFX_VERx10 <= 300 (GFX125, XE2, XE3) */
#define NM_INTEL_WALKER_COMPUTE_2 3U /* GFX_VERx10 >= 350 (XE3P) */

/* SIMD variant bitmask flags (nm_intel_compiled_shader_v1.simd_mask / spilled_mask) */
#define NM_INTEL_SIMD_8  (1U << 0)
#define NM_INTEL_SIMD_16 (1U << 1)
#define NM_INTEL_SIMD_32 (1U << 2)

/* Relocation patch mechanics matching Mesa 27 enum intel_shader_reloc_type */
#define NM_INTEL_RELOC_TYPE_U32     0U
#define NM_INTEL_RELOC_TYPE_MOV_IMM 1U

/*
 * Relocation constant IDs matching Mesa 27 enum intel_shader_reloc_id
 * (src/intel/compiler/intel_shader.h) 1:1 in numerical value.
 */
#define NM_INTEL_RELOC_CONST_DATA_ADDR_LOW               0U
#define NM_INTEL_RELOC_CONST_DATA_ADDR_HIGH              1U
#define NM_INTEL_RELOC_SHADER_START_OFFSET               2U
#define NM_INTEL_RELOC_RESUME_SBT_ADDR_LOW               3U
#define NM_INTEL_RELOC_RESUME_SBT_ADDR_HIGH              4U
#define NM_INTEL_RELOC_DESCRIPTORS_ADDR_HIGH             5U
#define NM_INTEL_RELOC_DESCRIPTORS_BUFFER_ADDR_HIGH      6U
#define NM_INTEL_RELOC_PUSH_DESCRIPTORS_BUFFER_ADDR_HIGH 7U
#define NM_INTEL_RELOC_DESCRIPTORS_VIEW_HANDLE           8U
#define NM_INTEL_RELOC_DESCRIPTORS_BUFFERS_VIEW_HANDLE   9U
#define NM_INTEL_RELOC_INSTRUCTION_BASE_ADDR_HIGH        10U
#define NM_INTEL_RELOC_PRINTF_BUFFER_ADDR_LOW            11U
#define NM_INTEL_RELOC_PRINTF_BUFFER_ADDR_HIGH           12U
#define NM_INTEL_RELOC_PRINTF_BUFFER_SIZE                13U
#define NM_INTEL_RELOC_NULL_CACHELINE_ADDR_LOW           14U
#define NM_INTEL_RELOC_NULL_CACHELINE_ADDR_HIGH          15U
#define NM_INTEL_RELOC_SCRATCH64_SURFACE_HIGH            16U
#define NM_INTEL_RELOC_SCRATCH64_SURFACE_LOW             17U
#define NM_INTEL_RELOC_DESCRIPTORS_APP_HIGH              18U
#define NM_INTEL_RELOC_DESCRIPTORS_INTERNAL_HIGH         19U
#define NM_INTEL_RELOC_EMBEDDED_SAMPLER_HANDLE_BASE      20U
#define NM_INTEL_MAX_EMBEDDED_SAMPLERS                   4096U
#define NM_INTEL_RELOC_EMBEDDED_SAMPLER_HANDLE_LAST \
	(NM_INTEL_RELOC_EMBEDDED_SAMPLER_HANDLE_BASE + NM_INTEL_MAX_EMBEDDED_SAMPLERS - 1U)

/*
 * Collision-free 8192-byte Stage Binding Table ABI offsets consumed by lowered
 * Intel NIR shaders (64-byte cacheline aligned inside the 47-bit AppleDART window):
 *   [0 .. 247]     : 31 x 64-bit Metal buffer device addresses
 *   [248 .. 255]   : 64-bit L3 Tile Backing Buffer VA (slot 31 meta)
 *   [256 .. 383]   : 32 x 32-bit Dynamic Threadgroup Memory offsets
 *   [384 .. 399]   : Imageblock metadata
 *   [400 .. 447]   : Grid size [3]@400, Tier-2 heap count@412, NumWorkgroups[3]@416, LocalSize[3]@432
 *   [448 .. 463]   : FS Shader-Side Blend constant color (4 x float32)
 *   [464 .. 471]   : AmplificationID@464, AmplificationCount@468
 *   [472 .. 479]   : 64-bit shader log/printf buffer VA
 *   [480 .. 487]   : 64-bit RT_DISPATCH_GLOBALS[2] base canonical VA
 *   [488 .. 511]   : TES instance metadata (instance_id@488, base_instance@492, first_vertex@496)
 *   [512 .. 639]   : 32 x 32-bit Metal buffer byte lengths
 *   [640 .. 791]   : Stage input origin[3]@640, size[3]@652, stride[32]@664
 *   [792 .. 831]   : Bindless Texture/Sampler global heap base handles & counts
 *   [1024 .. 1535] : 128 x 32-bit bindless RENDER_SURFACE_STATE handles (tex[0..127])
 *   [1536 .. 1567] : 8 x 32-bit dedicated FB fetch RENDER_SURFACE_STATE handles (color[0..7])
 *   [1568 .. 1631] : 16 x 32-bit Dynamic State SAMPLER_STATE offsets (direct sampler[0..15], 32B aligned)
 *   [1632 .. 1695] : 16 x 32-bit Dynamic State SAMPLER_STATE offsets (inline constexpr[0..15], 32B aligned)
 *   [1728 .. 7167] : Tier-2 Argument Buffer / MTL4ArgumentTable & 20x 272B MTLTensor descriptors
 *   [7168 .. 7231] : Programmable Sample Positions (8 x float2 = 64B, max 8x MSAA)
 *   [7424 .. 7679] : Fragment Color Fetch descriptors (8 x 32B)
 *   [7680 .. 8191] : 64-bit RT Curve/Motion sidecar directory VA@7680 & reserved tail
 */
#define NM_INTEL_STAGE_TABLE_BUFFER_VA_OFFSET          0U
#define NM_INTEL_STAGE_TABLE_TILE_BACKING_VA_OFFSET    248U
#define NM_INTEL_STAGE_TABLE_DYN_TG_OFF_OFFSET         256U
#define NM_INTEL_STAGE_TABLE_IMAGEBLOCK_OFFSET         384U
#define NM_INTEL_STAGE_TABLE_DISPATCH_META_OFFSET      400U
#define NM_INTEL_STAGE_TABLE_NUM_WORKGROUPS_OFFSET     416U
#define NM_INTEL_STAGE_TABLE_LOCAL_SIZE_OFFSET         432U
#define NM_INTEL_STAGE_TABLE_BLEND_COLOR_OFFSET        448U
#define NM_INTEL_STAGE_TABLE_AMPLIFICATION_ID_OFFSET   464U
#define NM_INTEL_STAGE_TABLE_AMPLIFICATION_CNT_OFFSET  468U
#define NM_INTEL_STAGE_TABLE_LOG_VA_OFFSET             472U
#define NM_INTEL_STAGE_TABLE_RT_DISPATCH_GLOBALS_OFF   480U
#define NM_INTEL_STAGE_TABLE_TES_META_OFFSET           488U
#define NM_INTEL_STAGE_TABLE_BUFFER_LEN_OFFSET         512U
#define NM_INTEL_STAGE_TABLE_STAGE_INPUT_OFFSET        640U
#define NM_INTEL_STAGE_TABLE_BINDLESS_BASE_OFFSET      792U
#define NM_INTEL_STAGE_TABLE_TEX_HANDLE_OFFSET         1024U
#define NM_INTEL_STAGE_TABLE_FB_FETCH_HANDLE_OFFSET    1536U
#define NM_INTEL_STAGE_TABLE_SAMPLER_OFF_OFFSET        1568U
#define NM_INTEL_STAGE_TABLE_INLINE_SAMPLER_OFF_OFFSET 1632U
#define NM_INTEL_STAGE_TABLE_TENSOR_DESC_OFFSET        1728U
#define NM_INTEL_STAGE_TABLE_SAMPLE_POSITIONS_OFFSET   7168U
#define NM_INTEL_STAGE_TABLE_COLOR_FETCH_OFFSET        7424U
#define NM_INTEL_STAGE_TABLE_RT_SIDECAR_OFFSET         7680U
#define NM_INTEL_STAGE_TABLE_TOTAL_BYTES               8192U

/* Stage feature flags packed in nm_intel_compiled_shader_v1.stage_feature_flags */
#define NM_INTEL_STAGE_FEAT_USES_RAY_QUERY_GLOBALS (1U << 0)
#define NM_INTEL_STAGE_FEAT_USES_AMPLIFICATION_ID  (1U << 1)
#define NM_INTEL_STAGE_FEAT_USES_SPARSE_RESIDENCY  (1U << 2)
#define NM_INTEL_STAGE_FEAT_USES_INLINE_SAMPLER    (1U << 3)
#define NM_INTEL_STAGE_FEAT_USES_RT_SIDECAR        (1U << 4)

struct nm_intel_shader_reloc_v1 {
	uint32_t id;       /* NM_INTEL_RELOC_* */
	uint16_t type;     /* NM_INTEL_RELOC_TYPE_* */
	uint16_t reserved; /* Must be 0 */
	uint32_t offset;   /* Byte offset in ISA (for MOV_IMM, offset of instruction) */
	uint32_t delta;    /* Constant addend added to target value before patching */
};

struct nm_intel_func_const_v1 {
	const char    *name;      /* Optional UTF-8 constant name (NULL => match by index) */
	uint32_t       index;     /* Function constant index when name == NULL */
	uint32_t       data_type; /* Metal MTLDataType (0 => infer from AIR metadata) */
	const uint8_t *data;      /* Raw constant value bytes (<= 32 bytes) */
	uint32_t       data_size; /* Byte length of data */
	uint32_t       reserved;  /* Must be 0 */
};

#define NM_INTEL_MAX_COLOR_ATTACHMENTS 8U

#define NM_INTEL_FB_FETCH_NONE          0U
#define NM_INTEL_FB_FETCH_CROSS_DRAW    1U
#define NM_INTEL_FB_FETCH_SAME_DRAW_PSO 2U

#define NM_INTEL_TILE_EXEC_NONE         0U
#define NM_INTEL_TILE_EXEC_3D_FAST      1U
#define NM_INTEL_TILE_EXEC_GPGPU_SLM    2U

struct nm_intel_rt_blend_state_v1 {
	uint8_t blend_enabled;
	uint8_t color_write_mask;
	uint8_t src_rgb_blend;
	uint8_t dst_rgb_blend;
	uint8_t rgb_blend_op;
	uint8_t src_alpha_blend;
	uint8_t dst_alpha_blend;
	uint8_t alpha_blend_op;
}; /* 8 bytes */

struct nm_intel_pso_spec_v1 {
	uint32_t rt_pixel_format[NM_INTEL_MAX_COLOR_ATTACHMENTS];
	uint8_t  rt_srgb_mask;
	uint8_t  fb_fetch_mode;
	uint8_t  tile_exec_mode_hint;
	uint8_t  sample_count;
	uint32_t depth_pixel_format;
	uint32_t imageblock_size_bytes;
	uint32_t reserved0;
	struct nm_intel_rt_blend_state_v1 rt_blend[NM_INTEL_MAX_COLOR_ATTACHMENTS];
}; /* 112 bytes */

struct nm_intel_compile_req_v1 {
	uint32_t       abi_version;            /* NM_INTEL_ABI_VERSION */
	uint32_t       struct_size;            /* sizeof(struct nm_intel_compile_req_v1) */
	uint32_t       pci_device_id;
	uint32_t       stage;                  /* NM_INTEL_STAGE_* */
	uint32_t       flags;                  /* NM_INTEL_REQ_FLAG_* */
	uint32_t       max_threads_per_tg;
	const uint8_t *air_data;
	uint64_t       air_size;
	const char    *entry_name;
	uint64_t       stage_table_gpu_va;
	uint32_t       override_local_size[3];
	uint32_t       num_color_attachments;
	uint32_t       func_const_count;
	uint32_t       reserved0;
	const struct nm_intel_func_const_v1 *func_consts;
	struct nm_intel_pso_spec_v1 pso;
};

struct nm_intel_compiled_shader_v1 {
	uint32_t abi_version;                  /* NM_INTEL_ABI_VERSION */
	uint32_t struct_size;                  /* sizeof(struct nm_intel_compiled_shader_v1) */
	uint32_t gfx_verx10;                   /* 90, 110, 120, 125, 200, 300, 350 */
	uint32_t stage;                        /* NM_INTEL_STAGE_* */
	uint32_t compiler_backend;             /* NM_INTEL_BACKEND_BRW or NM_INTEL_BACKEND_JAY */
	uint32_t walker_kind;                  /* NM_INTEL_WALKER_* */

	const uint8_t *isa_ptr;                /* Gen EU / Xe machine code bytes */
	uint32_t       isa_size;               /* Machine code byte length */
	uint32_t       prog_offset_16;         /* SIMD16 entry byte offset within isa_ptr */
	uint32_t       prog_offset_32;         /* SIMD32 entry byte offset within isa_ptr */
	uint32_t       const_data_offset;      /* Constant data offset inside shader bin */

	const uint8_t *const_data_ptr;         /* Optional read-only constant pool bytes */
	uint32_t       const_data_size;        /* Constant pool byte length */
	uint32_t       num_relocs;             /* Count of entries in relocs[] */

	const struct nm_intel_shader_reloc_v1 *relocs;
	const char                            *disasm_ptr; /* Optional NUL-terminated ISA text */

	uint8_t  simd_mask;                    /* Built variants: NM_INTEL_SIMD_{8,16,32} */
	uint8_t  spilled_mask;                 /* Variants with scratch spill */
	uint8_t  default_simd_width;           /* Selected dispatch width: 8, 16, or 32 */
	uint8_t  has_barrier;                  /* Uses threadgroup / workgroup barrier */
	uint8_t  uses_systolic;                /* Emits hardware DPAS systolic instructions */
	uint8_t  uses_btd_stack_ids;           /* Bindless thread dispatch RT stack IDs */
	uint8_t  uses_sampler;                 /* Samples textures / requires sampler table */
	uint8_t  force_simd32;                 /* Compiled under mandatory Metal simdgroup=32 */

	uint16_t grf_used[3];                  /* GRF register count per SIMD8/16/32 variant */
	uint16_t push_sizes[4];                /* Four 32B-aligned push constant range sizes */
	uint16_t ray_query_count;              /* Hardware ray query objects in shader */

	uint32_t slm_size;                     /* Shared local memory (threadgroup) bytes */
	uint32_t scratch_size_per_thread;      /* Per-thread scratch memory bytes */
	uint32_t live_buffer_mask;             /* Post-DCE Metal buffer slots [0..30] read/written */
	uint32_t written_buffer_mask;          /* Post-DCE Metal buffer slots [0..30] written */
	uint16_t live_tex_count;               /* Active texture / storage image slots */
	uint16_t live_sampler_count;           /* Active sampler slots */

	uint32_t local_size[3];                /* Lowered workgroup dimensions [X, Y, Z] */
	uint32_t right_execution_mask;         /* Walker RightExecutionMask for partial row */
	uint32_t cross_thread_push_regs;       /* Cross-thread push constant GRF count */
	uint32_t per_thread_push_regs;         /* Per-thread local-ID payload GRF count */
	uint8_t  generate_local_id;            /* Hardware local-ID generation mask */
	uint8_t  walk_order;                   /* Compute walk order hint */
	uint8_t  uses_efficient_64bit;         /* Xe3P efficient 64-bit state mode */
	uint8_t  requires_astc_ldr_emu;        /* Device lacks native ASTC LDR sampling (>=125) */

	/* Graphics (VS / FS) & Mesh (TASK / MESH) pipeline state fields */
	uint32_t vue_urb_entry_read_length;    /* 256-bit URB read length */
	uint32_t urb_read_offset;              /* URB read start offset */
	uint32_t urb_entry_size;               /* Total URB allocation size in 64B blocks */
	uint32_t clip_distance_mask;
	uint32_t cull_distance_mask;
	uint8_t  dispatch_grf_start_reg[3];    /* Payload start GRF for SIMD8/16/32 */
	uint8_t  vs_dispatch_mode;

	uint32_t barycentric_interp_modes;     /* 3DSTATE_WM / SBE barycentric mask */
	uint32_t flat_inputs;                  /* Flat-shaded FS attribute bitmask */
	uint32_t num_varying_inputs;           /* 16B varying payload slot count */
	uint32_t num_per_primitive_inputs;     /* 16B per-primitive payload slot count */

	uint8_t  early_depth_stencil;
	uint8_t  computed_depth_mode;
	uint8_t  computed_stencil;
	uint8_t  post_depth_coverage;
	uint8_t  uses_sample_mask;
	uint8_t  uses_kill;
	uint8_t  has_side_effects;
	uint8_t  persample_dispatch;
	uint8_t  dual_src_blend;
	uint8_t  uses_src_depth;
	uint8_t  uses_src_w;
	uint8_t  uses_pos_offset;

	uint32_t color_outputs_written;        /* Render target write mask */
	uint64_t vs_inputs_read;               /* Vertex attribute slot mask */
	uint8_t  uses_vertexid;
	uint8_t  uses_instanceid;
	uint8_t  uses_firstvertex;
	uint8_t  uses_baseinstance;

	uint32_t mue_size_bytes;               /* Mesh URB Entry total size (32B aligned) */
	uint32_t mue_max_primitives;
	uint32_t mue_max_vertices;
	uint32_t tue_size_dw;                  /* Task URB Entry size in dwords */

	/* Xe3-only (gfx_verx10 == 300) VRT & hardware offload metadata (0 on non-Xe3) */
	uint8_t  xe3_vrt_reg_blocks;           /* Hardware RegistersPerThread in {0..5, 7} */
	uint8_t  xe3_vrt_grf_units_32;         /* Allocated VRT GRFs / 32 in {1..6, 8} */
	uint8_t  xe3_max_eu_threads;           /* Concurrent EU threads per Xe3 XVE (4..10) */
	uint8_t  xe3_offload_flags;            /* NM_INTEL_XE3_OFFLOAD_* bitmask */

	uint32_t fb_fetch_mask;
	uint32_t imageblock_stride;
	uint32_t fb_fetch_slot_base;
	uint8_t  uses_pixel_interlock;
	uint8_t  tile_exec_mode;
	uint8_t  uses_shader_side_blend;
	uint8_t  uses_non_uniform_tg_guard;
	uint16_t stage_table_used_bytes;       /* Active 64B-aligned upload prefix (640..8192) */
	uint16_t aux_pass_flags;               /* Auxiliary pass metadata (mesh split, etc.) */
	uint32_t tensor_desc272_slot_mask;     /* Buffer slots [0..30] requiring 272B MTLTensor desc */
	uint32_t stage_feature_flags;          /* NM_INTEL_STAGE_FEAT_* bitmask */
	uint32_t rt_or_icb_meta;               /* Packed RT/ICB auxiliary metadata */
};

typedef int (*nm_intel_compile_shader_v1_fn)(
	const struct nm_intel_compile_req_v1 *req,
	struct nm_intel_compiled_shader_v1 **out_shader);

typedef void (*nm_intel_free_shader_v1_fn)(
	struct nm_intel_compiled_shader_v1 *shader);

int nm_intel_compile_shader_v1(
	const struct nm_intel_compile_req_v1 *req,
	struct nm_intel_compiled_shader_v1 **out_shader);

void nm_intel_free_shader_v1(
	struct nm_intel_compiled_shader_v1 *shader);

#if defined(__cplusplus)
#define NM_INTEL_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
#define NM_INTEL_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#else
#define NM_INTEL_STATIC_ASSERT(cond, msg)
#endif

NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_shader_reloc_v1) == 16U,
                       "nm_intel_shader_reloc_v1 size must be 16 bytes");
NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_func_const_v1) == 32U,
                       "nm_intel_func_const_v1 size must be 32 bytes");
NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_rt_blend_state_v1) == 8U,
                       "nm_intel_rt_blend_state_v1 size must be 8 bytes");
NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_pso_spec_v1) == 112U,
                       "nm_intel_pso_spec_v1 size must be 112 bytes");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_pso_spec_v1, rt_blend) == 48U,
                       "nm_intel_pso_spec_v1::rt_blend offset");
NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_compile_req_v1) == 200U,
                       "nm_intel_compile_req_v1 size must be 200 bytes");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compile_req_v1, func_consts) == 80U,
                       "nm_intel_compile_req_v1::func_consts offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compile_req_v1, pso) == 88U,
                       "nm_intel_compile_req_v1::pso offset");
NM_INTEL_STATIC_ASSERT(sizeof(struct nm_intel_compiled_shader_v1) == 272U,
                       "nm_intel_compiled_shader_v1 size must be 272 bytes");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, isa_ptr) == 24U,
                       "nm_intel_compiled_shader_v1::isa_ptr offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, relocs) == 64U,
                       "nm_intel_compiled_shader_v1::relocs offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, slm_size) == 104U,
                       "nm_intel_compiled_shader_v1::slm_size offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, vue_urb_entry_read_length) == 152U,
                       "nm_intel_compiled_shader_v1::vue_urb_entry_read_length offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, color_outputs_written) == 204U,
                       "nm_intel_compiled_shader_v1::color_outputs_written offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, xe3_vrt_reg_blocks) == 236U,
                       "nm_intel_compiled_shader_v1::xe3_vrt_reg_blocks offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, fb_fetch_mask) == 240U,
                       "nm_intel_compiled_shader_v1::fb_fetch_mask offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, uses_pixel_interlock) == 252U,
                       "nm_intel_compiled_shader_v1::uses_pixel_interlock offset");
NM_INTEL_STATIC_ASSERT(offsetof(struct nm_intel_compiled_shader_v1, stage_table_used_bytes) == 256U,
                       "nm_intel_compiled_shader_v1::stage_table_used_bytes offset");

#undef NM_INTEL_STATIC_ASSERT

#ifdef __cplusplus
}
#endif

#endif /* GALAXITE_NATIVEMETAL_INTEL_ABI_V1_H */
