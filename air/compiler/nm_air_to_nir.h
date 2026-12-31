// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
#pragma once

#include "nm_air_module.h"
#include "nm_vertex_format.h"

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef NM_AIR_HAS_MESA
struct nir_shader;
struct nir_shader_compiler_options;
#else
struct nir_shader;
struct nir_shader_compiler_options;
#endif

namespace nm::air {

enum NmAirStatus : int32_t {
    NM_AIR_OK = 0,
    NM_AIR_ERR_INVALID_ARGUMENT = -1,
    NM_AIR_ERR_MTLB_PARSE = -2,
    NM_AIR_ERR_BITCODE_PARSE = -3,
    NM_AIR_ERR_METADATA_PARSE = -4,
    NM_AIR_ERR_FUNCTION_NOT_FOUND = -5,
    NM_AIR_ERR_UNSUPPORTED_STAGE = -6,
    NM_AIR_ERR_UNSUPPORTED_OPCODE = -7,
    NM_AIR_ERR_UNSUPPORTED_INTRINSIC = -8,
    NM_AIR_ERR_MISSING_REQUIRED_FC = -9,
    NM_AIR_ERR_MISSING_LINKED_FUNCTION = -10,
    NM_AIR_ERR_BUDGET_EXCEEDED = -11,
    NM_AIR_ERR_NIR_LOWERING_FAILED = -12,
    NM_AIR_ERR_BACKEND_UNAVAILABLE = -13,
};

enum NmAirAccess : uint32_t {
    NM_AIR_ACCESS_NONE = 0,
    NM_AIR_ACCESS_READ = 1u << 0,
    NM_AIR_ACCESS_WRITE = 1u << 1,
    NM_AIR_ACCESS_READ_WRITE = NM_AIR_ACCESS_READ | NM_AIR_ACCESS_WRITE,
};

enum NmAirBindKind : uint32_t {
    NM_AIR_BIND_BUFFER_DEVICE = 0,
    NM_AIR_BIND_BUFFER_CONSTANT = 1,
    NM_AIR_BIND_BUFFER_THREADGROUP = 2,
    NM_AIR_BIND_TEXTURE = 3,
    NM_AIR_BIND_SAMPLER = 4,
    NM_AIR_BIND_INLINE_SAMPLER = 5,
    NM_AIR_BIND_FRAMEBUFFER_FETCH = 6,
    NM_AIR_BIND_ARGUMENT_BUFFER = 7,
    NM_AIR_BIND_VISIBLE_FN_TABLE = 8,
    NM_AIR_BIND_STAGE_TABLE = 9,
    NM_AIR_BIND_TIER2_HEAP = 10,
    NM_AIR_BIND_ACCEL_STRUCT = 11,
    NM_AIR_BIND_INTERSECTION_FN_TABLE = 12,
};

// How an entry-point tensor parameter is actually used by the AIR body.
// Do not infer this from `air.tensor` alone: MPP wrappers pass data VAs while
// air.tensor.* / get_data_pointer_typed_global_tensor read 272-byte descriptors.
// LOCAL_WRAPPER is reserved for local alloca tensor views; those are never
// entry-point bindings and descriptor intrinsics reject them.
enum NmAirTensorSlotKind : uint32_t {
    NM_AIR_TENSOR_SLOT_UNKNOWN = 0,
    NM_AIR_TENSOR_SLOT_DATA_VA = 1,
    NM_AIR_TENSOR_SLOT_GPU_DESCRIPTOR_272 = 2,
    NM_AIR_TENSOR_SLOT_LOCAL_WRAPPER = 3,
};

// Native 272-byte GPU tensor descriptor ABI (NativeMetal 272-byte tensor descriptor ABI).
// Axes are reversed relative to Metal coordinates: native axis 0 is outermost.
inline constexpr uint32_t kNmAirTensorDescBytes = 272u;
inline constexpr uint32_t kNmAirTensorDescAddressOffset = 0u;
inline constexpr uint32_t kNmAirTensorDescExtentsOffset = 8u;
inline constexpr uint32_t kNmAirTensorDescByteStridesOffset = 136u;
inline constexpr uint32_t kNmAirTensorDescRankOffset = 264u;
inline constexpr uint32_t kNmAirTensorDescElementBytesOffset = 268u;
inline constexpr uint32_t kNmAirTensorDescMaxRank = 16u;

enum NmAirFcBaseType : uint32_t {
    NM_AIR_FC_BOOL = 1,
    NM_AIR_FC_INT8 = 2,
    NM_AIR_FC_UINT8 = 3,
    NM_AIR_FC_INT16 = 4,
    NM_AIR_FC_UINT16 = 5,
    NM_AIR_FC_INT32 = 6,
    NM_AIR_FC_UINT32 = 7,
    NM_AIR_FC_INT64 = 8,
    NM_AIR_FC_UINT64 = 9,
    NM_AIR_FC_HALF = 10,
    NM_AIR_FC_FLOAT = 11,
    NM_AIR_FC_BFLOAT = 12,
};

inline constexpr uint32_t nm_air_fc_make_type(uint32_t base, uint32_t comps) noexcept {
    return (base & 0xFFu) | ((comps & 0xFFu) << 8u);
}

// Logical descriptor set IDs for backend-neutral NIR resource handles:
//   0: Primary Stage Binding Table (VS / CS / unified)
//   1: Optional split FS Stage Binding Table (when fs_desc_set_1 = true)
//   2: Global Tier-2 Bindless Texture Descriptor Heap
//   3: Global Tier-2 Bindless Sampler Descriptor Heap
inline constexpr uint32_t kNmDescSetStagePrimary = 0u;
inline constexpr uint32_t kNmDescSetStageFragment = 1u;
inline constexpr uint32_t kNmDescSetTier2Textures = 2u;
inline constexpr uint32_t kNmDescSetTier2Samplers = 3u;

// Logical Stage Binding Table slot layout (lowered to GFX12 User SGPRs + s[0:1] Stage Table):
//   0..30   : direct [[buffer(0..30)]]
//   31      : internal Stage Binding Table UBO (buffer VAs [0..247], dyn TG offsets [256..383],
//             imageblock params [384..399], dispatchThreads grid_size [400..411])
//   32..159 : direct [[texture(0..127)]]
//   160..175: direct [[sampler(0..15)]]
//   176..191: inline constexpr samplers
//   192..199: framebuffer fetch [[color(0..7)]]
//   256 + B*32 + F : Tier-1 argument buffer [[buffer(B)]] field [[id(F)]]
inline constexpr uint32_t kNmStageTableSlot = 31u;
inline constexpr uint32_t kNmStageTableBufVaBase = 0u;
inline constexpr uint32_t kNmStageTableDynTgOffBase = 256u;
inline constexpr uint32_t kNmStageTableImageblockBase = 384u;
inline constexpr uint32_t kNmStageTableGridSizeBase = 400u;
inline constexpr uint32_t kNmStageTableTier2HeapCountBase = 412u;
inline constexpr uint32_t kNmStageTableNumWorkgroupsBase = 416u;
inline constexpr uint32_t kNmStageTableLocalSizeBase = 432u; /* runtime [tx,ty,tz] for ICB dynamic-WG */
inline constexpr uint32_t kNmStageTableTotalBytes = 8192u;
/* Byte length of each bound buffer, one uint per slot. */
inline constexpr uint32_t kNmStageTableBufferLengthBase = 512u;
/* Kernels with stage input: region origin [x,y,z] and size [x,y,z], then the stride of each buffer. */
inline constexpr uint32_t kNmStageTableStageInputOriginBase = 640u;
inline constexpr uint32_t kNmStageTableStageInputSizeBase = 652u;
inline constexpr uint32_t kNmStageTableStageInputStrideBase = 664u;
/* Graphics-only slots for vertex amplification [[amplification_id]] / [[amplification_count]] (after FS blend color [448..463], before log VA [472]). */
inline constexpr uint32_t kNmStageTableAmplificationIdBase = 464u;
inline constexpr uint32_t kNmStageTableAmplificationCountBase = 468u;
/* Address of the log buffer of the command buffer, 0 when it has none. All stages. */
inline constexpr uint32_t kNmStageTableLogBase = 472u;
/* Fragment stage: eight float2 sample positions of the render pass, in pixels from the top left. */
inline constexpr uint32_t kNmStageTableSamplePositionsBase = 7168u;
/* Fragment stage: eight 32-byte image descriptors, the color targets that [[color(n)]] inputs read. */
inline constexpr uint32_t kNmStageTableColorFetchBase = 7424u;
/* Dedicated 64-bit RT Curve/Motion sidecar directory VA. */
inline constexpr uint32_t kNmStageTableRtSidecarBase = 7680u;
/* What the driver allocates for the table of a graphics stage. */
inline constexpr uint32_t kNmStageTableAllocBytes = 8192u;
static_assert(kNmStageTableColorFetchBase >= kNmStageTableSamplePositionsBase + 64u &&
              kNmStageTableColorFetchBase + 8u * 32u <= kNmStageTableAllocBytes &&
              kNmStageTableRtSidecarBase + 8u <= kNmStageTableAllocBytes);
inline constexpr uint32_t kNmTexSlotBase = 32u;
inline constexpr uint32_t kNmSamplerSlotBase = 160u;
inline constexpr uint32_t kNmInlineSamplerSlotBase = 176u;
inline constexpr uint32_t kNmFbFetchSlotBase = 192u;
inline constexpr uint32_t kNmTier1ArgbufSlotBase = 256u;

// Hardware GFX12 NGG mesh limits vs Metal 3 mesh limits:
// Metal permits up to 512 primitives per mesh threadgroup; GFX12 NGG hardware
// caps each workgroup at 256 vertices and 256 primitives. Shaders exceeding 256
// primitives either split across two 256-primitive passes (mesh_prim_pass_index
// 0 and 1) or fail closed when splitting is disabled.
inline constexpr uint32_t kNmHwMaxMeshVertices = 256u;
inline constexpr uint32_t kNmHwMaxMeshPrimitives = 256u;
inline constexpr uint32_t kNmMetalMaxMeshPrimitives = 512u;
inline constexpr uint32_t kNmHwMaxObjectPayloadBytes = 16384u;

// Hardware Ray Tracing (GFX12 BVH8 / MLAS / IFT / VFT) constants matching
// NativeMetal's native RT ABI.
#ifndef NM_NATIVE_RT_IFT_INLINE_MAX
#define NM_NATIVE_RT_IFT_INLINE_MAX 4u
#endif
inline constexpr uint32_t kNmNativeRtIftInlineMax = NM_NATIVE_RT_IFT_INLINE_MAX;
inline constexpr uint32_t kNmNativeRtIftMaxInlineThreshold = 8u;
inline constexpr uint32_t kNmNativeRtFnTableEntryBytes = 64u;
inline constexpr uint32_t kNmNativeRtFnMaxTableSlots = 65536u;
inline constexpr uint32_t kNmNativeRtMaxMlasDepth = 4u;
inline constexpr uint32_t kNmNativeVftRemapMagic = 0x54465647u; /* VFT v2 remap magic LE */
inline constexpr uint32_t kNmNativeVftEmptySlot = 0xFFFFFFFFu;
inline constexpr uint32_t kNmNativeIftOpaqueTriSlot = 0xFFFFFFFEu; /* Opaque triangle override sentinel */
inline constexpr uint32_t kNmNativeVftRemapV1HeaderBytes = 8u;
inline constexpr uint32_t kNmNativeVftRemapHeaderBytes = 16u; /* v2: +0 entry_count, +4 magic, +8 buf_table_offset, +12 buf_slot_count */
inline constexpr uint32_t kNmNativeVftBufTableOffsetField = 8u;
inline constexpr uint32_t kNmNativeVftBufSlotCountField = 12u;
inline constexpr uint32_t kNmNativeVftMaxBufferSlots = 31u;
/* RT04 sidecar ABI constants (exact match to NativeMetal RT curve ABI / NativeMetal RT motion ABI). */
inline constexpr uint32_t kNmNativeRtCurveMetaMagic = 0x52544356u;  /* 'RTCV' */
inline constexpr uint32_t kNmNativeRtCurveMetaHeaderBytes = 48u;
inline constexpr uint32_t kNmNativeRtCurveSegGpuBytes = 80u;      /* b[4][4]@0, t0@64, t1@68, seg_id@72, geom_idx@76 */
inline constexpr uint32_t kNmNativeRtMotionGeomMagic = 0x52544D47u; /* 'RTMG' */
inline constexpr uint32_t kNmNativeRtMotionGeomHeaderBytes = 48u;
inline constexpr uint32_t kNmNativeRtMotionTriStrideBytes = 36u;
inline constexpr uint32_t kNmNativeRtMotionAabbStrideBytes = 24u;
inline constexpr uint32_t kNmNativeRtMotionTlasMagic = 0x52544D54u; /* 'RTMT' */
inline constexpr uint32_t kNmNativeRtMotionTlasHeaderBytes = 32u;
inline constexpr uint32_t kNmNativeRtSidecarDirMagic = 0x54445452u; /* 'RTDT' v1 multi-geom directory LE */
inline constexpr uint32_t kNmNativeRtSidecarDirHeaderBytes = 16u; /* { magic, version==1, geom_count, reserved } + geom_count * u64 */
inline constexpr uint32_t kNmNativeRtTlasSidecarMagic = 0x53545452u; /* 'RTTS' v1 TLAS instance sidecar table LE */
inline constexpr uint32_t kNmNativeRtTlasSidecarHeaderBytes = 16u; /* { magic, instance_count, reserved0, reserved1 } + instance_count * u64 */
inline constexpr uint32_t kNmNativeRtMotionTlasInstBytes = 64u;

struct NmAirBinding {
    uint32_t kind = NM_AIR_BIND_BUFFER_DEVICE;
    uint32_t metal_index = 0;
    uint32_t desc_set = 0;
    uint32_t desc_slot = 0;
    uint32_t array_length = 1;
    uint32_t address_space = 0;
    uint32_t access = NM_AIR_ACCESS_READ;
    uint32_t type_size = 0;
    uint32_t buffer_size = 0;
    uint32_t tex_dim = 0;
    uint32_t tex_array = 0;
    uint32_t tex_depth = 0;
    char name[96] = {};
    uint32_t tensor_kind = NM_AIR_TENSOR_SLOT_UNKNOWN;
    uint32_t tensor_rank = 0;
    uint32_t tensor_element_bytes = 0;
    uint32_t tensor_element_type = 0;
};

// element_type of packed 4-bit tensors, beside the NmAirFcBaseType values.
inline constexpr uint32_t kNmAirTensorInt4 = 0x40u;
inline constexpr uint32_t kNmAirTensorUint4 = 0x41u;
inline constexpr uint32_t kNmAirTensorFp8E4M3 = 0x42u; // 8-bit floats
inline constexpr uint32_t kNmAirTensorFp8E5M2 = 0x43u;

struct NmAirTensorSlotInfo {
    uint32_t metal_index = 0;
    uint32_t kind = NM_AIR_TENSOR_SLOT_UNKNOWN;
    uint32_t rank = 0;
    uint32_t element_bytes = 0;
    uint32_t arg_index = 0;
    uint32_t arg_value_id = 0;
    uint32_t element_type = 0; // NmAirFcBaseType or kNmAirTensor*, zero when unspecified
    bool rank_known = false; // false when the argument carries no type name
};

struct NmAirIoSlot {
    uint32_t slot = 0;
    uint32_t component_mask = 0;
    uint32_t interp_mode = 0;
    char name[96] = {};
};

struct NmAirFuncConstInfo {
    uint32_t index = 0;
    uint32_t type = 0;
    uint32_t required = 0;
    uint32_t specialized = 0;
    char name[256] = {};
};

struct NmAirInlineSamplerInfo {
    uint32_t desc_set = 0;
    uint32_t desc_slot = 0;
    uint32_t address_s = 0;
    uint32_t address_t = 0;
    uint32_t address_r = 0;
    uint32_t mag_filter = 0;
    uint32_t min_filter = 0;
    uint32_t mip_filter = 0;
    uint32_t unnormalized_coords = 0;
    uint32_t compare_func = 0; /* 1 less, 2 less-equal, 3 greater, 4 greater-equal, 5 equal, 6 not-equal, 7 always, 8 never */
    uint32_t reduction_mode = 0;
    float lod_bias = 0.0f;
    uint32_t max_anisotropy = 1;
    uint32_t border_color = 0;
    float lod_min = 0.0f;
    float lod_max = 1000.0f;
    uint64_t raw_state[2] = {0, 0};
    char global_name[96] = {};
};

// Decodes the two constant words AIR stores for a constexpr sampler. Backends cache the raw words.
void decode_air_sampler_state(uint64_t raw0, uint64_t raw1, NmAirInlineSamplerInfo &out);

struct NmAirFuncConstBinding {
    uint32_t index = 0;
    uint32_t type = 0;
    uint32_t size = 0;
    uint8_t data[32] = {};
};

struct NmAirLinkedFunctionTarget {
    std::shared_ptr<AirModule> module;
    std::string entry_name;
    std::unordered_map<uint32_t, NmAirFuncConstBinding> func_constants;
    std::string stitched_symbol;
    bool is_empty_slot = false;
};

struct NmAirStitchArgDef {
    bool is_input = false;
    uint32_t index = 0;
};

struct NmAirStitchNodeDef {
    std::string callee_name;
    std::vector<NmAirStitchArgDef> args;
};

struct NmAirStitchGraphDef {
    std::string symbol_name;
    std::vector<NmAirStitchNodeDef> nodes;
    uint32_t output_node_index = 0;
    std::unordered_map<std::string, NmAirLinkedFunctionTarget> functions;
};

// Backend-neutral ray-tracing indirect-call ABI constants (numerically 1:1 with
// Mesa aco_nir_call_attribs.h so AMD callers remain bit-identical without
// leaking backend headers into air/).
enum NmAirRtCallAbi : uint32_t {
    NM_RT_CALL_ABI_RECURSIVE = 0u,
    NM_RT_CALL_ABI_TRAVERSAL = 1u,
    NM_RT_CALL_ABI_AHIT_ISEC = 2u,
};
inline constexpr uint32_t kNmRtCallFuncAttribAbiMask = 0x7Fu;
inline constexpr uint32_t kNmRtCallFuncAttribDivergent = (1u << 7);
inline constexpr uint32_t kNmRtCallFuncAttribNoReturn = (2u << 7);
inline constexpr uint32_t kNmRtCallParamAttribDiscardable = 0x1u;
inline constexpr uint32_t kNmRtCallSysArgDivergentPc = 0u;
inline constexpr uint32_t kNmRtCallSysArgUniformPc = 1u;
inline constexpr uint32_t kNmRtCallSysArgCount = 2u;

// Target cooperative-matrix lowering policy for simdgroup_matrix_8x8 and tensor products.
enum NmAirMatrixTargetPolicy : uint8_t {
    NM_MATRIX_AMD_WMMA_16X16_W32 = 0u, // AMD GFX12 Wave32 16x16 nir_cmat + lane_permute_16
    NM_MATRIX_FMA_SCALAR = 1u,         // Cross-vendor SIMD32 nir_shuffle + FMA / int32 dot
    NM_MATRIX_INTEL_DPAS_SX8 = 2u,     // Intel systolic DPAS Sx8 (N=8 on GFX125, N=16 on Xe2+)
};

// Backend-neutral compiler options populated by each backend bridge (AMD ACO or Intel brw/jay).
struct NmAirCompilerOptions {
    const struct nir_shader_compiler_options *nir_options = nullptr;
    uint32_t max_shared_memory_bytes = 65536u; // Max threadgroup / SLM bytes per workgroup
    uint32_t default_wave_size = 32u;          // Default compute subgroup width when unconstrained
    uint32_t simdgroup_wave_size = 32u;        // Metal simdgroup contract (32 lanes)
    uint32_t tier2_desc_heap_count = 0u;       // Non-zero clamps Tier-2 gpuResourceID
    bool widen_io_to_32 = true;                // Safe 32-bit VS/FS I/O lowering
    bool widen_f16_derivs = true;              // Safe FP32 derivative evaluation
    uint64_t max_block_def_budget = 256000000ull;
    NmAirMatrixTargetPolicy matrix_policy = NM_MATRIX_FMA_SCALAR;
    uint32_t intel_dpas_exec_size = 16u;       // 8 on GFX125 (DG2/ARL-H), 16 on Xe2/Xe3
    bool intel_dpas_has_bf16 = true;           // devinfo.has_bfloat16
    bool use_amd_rt_intrinsics = false;         // false on Intel GFX125+ (emits standard nir_rq_*)
    bool partial_tg_force_1d_tiles = false;     // true forces [256,1,1] 1D grid tiles on ragged dispatches
};

/* MTLStepFunction of a kernel's stage input; the values are Metal's. */
enum NmAirStageInputStep : uint8_t {
    NM_AIR_STAGE_INPUT_CONSTANT = 0,
    NM_AIR_STAGE_INPUT_GRID_X = 5,
    NM_AIR_STAGE_INPUT_GRID_Y = 6,
    NM_AIR_STAGE_INPUT_GRID_X_INDEXED = 7,
    NM_AIR_STAGE_INPUT_GRID_Y_INDEXED = 8,
};

/* What MTLStageInputOutputDescriptor says about the [[stage_in]] argument of a kernel. */
struct NmAirStageInput {
    struct Attribute {
        uint32_t index = 0;
        uint32_t buffer_index = 0;
        uint32_t offset = 0;
        NmVertexFormat format = NM_VTX_FMT_INVALID;
    };
    struct Layout {
        uint32_t buffer_index = 0;
        uint32_t stride = 0;
        uint32_t step_rate = 1;
        NmAirStageInputStep step = NM_AIR_STAGE_INPUT_GRID_X;
        bool dynamic_stride = false;
    };
    std::vector<Attribute> attributes;
    std::vector<Layout> layouts;
    uint32_t index_buffer_index = 0;
    bool index_u32 = false;
};

struct NmAirLoweringOptions {
    bool allow_fp16 = true;
    bool bindless = true;
    bool fs_desc_set_1 = false;
    bool single_sample = false;
    bool tier2_argbuf = false;
    bool partial_threadgroups = false;
    bool dynamic_workgroup_size = false; /* ICB: runtime tg size + stage-table tail guard */
    uint32_t raster_sample_count = 1u;
    uint32_t local_size_override[3] = {0, 0, 0};
    /* Byte length of each [[threadgroup(N)]] argument when the caller knows it at compile time;
     * zero leaves the argument sized at dispatch. */
    uint32_t threadgroup_bytes[31] = {};
    // Metal 512-primitive -> GFX12 256-primitive mesh split contract:
    // When allow_mesh_prim_split is true and mesh_max_primitives in (256, 512],
    // mesh_prim_pass_index selects pass 0 ([0..255]) or pass 1 ([256..511]).
    // When allow_mesh_prim_split is false, max_primitives > 256 fails closed.
    bool allow_mesh_prim_split = true;
    uint32_t mesh_prim_pass_index = 0u;
    std::unordered_map<uint32_t, NmAirFuncConstBinding> func_constants;
    std::unordered_map<std::string, NmAirLinkedFunctionTarget> linked_functions;
    std::unordered_map<std::string, std::vector<std::string>> linked_function_groups;
    std::unordered_map<uint32_t, std::vector<NmAirLinkedFunctionTarget>> visible_function_tables;
    std::unordered_map<uint32_t, std::vector<NmAirLinkedFunctionTarget>> intersection_function_tables;
    // Runtime IFT/VFT slot counts for large tables lowered via ACO native indirect call.
    std::unordered_map<uint32_t, uint32_t> ift_slot_counts;
    std::unordered_map<uint32_t, uint32_t> vft_slot_counts;
    // Hardware Ray Tracing lowering configuration (single-level HW stack vs MLAS SW stack, dual IFT/VFT).
    bool rt_allow_multi_level = false;
    uint32_t rt_max_instancing_levels = 1u;
    uint32_t rt_ift_inline_max = kNmNativeRtIftInlineMax;
    bool rt_force_indirect_ift = false;
    bool rt_force_indirect_vft = false;
    bool rt_vft_use_remap_table = false;
    bool rt_ift_use_remap_table = false;
    // RT04 GPU-side sidecar analytic curves & motion-blur intersection (default off).
    bool rt_enable_sidecar_curves_motion = false;
    uint32_t rt_sidecar_slot = UINT32_MAX;
    std::unordered_map<std::string, NmAirStitchGraphDef> stitched_functions;
    std::string standalone_stitch_symbol;
    uint32_t mtlb_function_count = 0;
    NmAirStageInput stage_input;
};

using NmAirCompileOptions = NmAirLoweringOptions;

// Structural proof for Apple MPSGraph / MPSNDArrayConvolution FP32 NHWC Conv2D
// (`AMDConvolution::ndArrayConvolution2DAMD_NHWC`), derived directly from AIR/NIR
// with zero SPIR-V. Defaults to ineligible (fail-closed).
struct NmAirMpsConv2dProof {
    uint8_t  eligible = 0u;
    uint8_t  conv_kind = 0u;         // 0=invalid, 1=1x1, 2=KxK_stride1, 3=KxK_strided
    uint8_t  epilogue = 0u;          // 0..6 (none, bias, relu, relu6, res, relu+res, tanh-sigmoid)
    uint8_t  has_buf23 = 0u;         // 1 for stitched variants using [[buffer(23)]]
    uint8_t  uses_2d_tiles = 0u;     // 1 if buf26[+160] (tilesY) is read
    uint8_t  reads_fastdiv_hw = 0u;  // 1 if buf26[+96] (outH*outW) is read
    uint8_t  reads_in_dims = 0u;     // 1 if buf26[+24] (inW,inH) is read
    uint8_t  tile_n_shift = 0u;      // log2(orig tileN) from wg.y << shift, 0 if unknown
    int8_t   src_slot = -1;          // 29 when eligible
    int8_t   wt_slot = -1;           // 28 when eligible
    int8_t   out_slot = -1;          // 27, 3, or 4
    int8_t   bias_slot = -1;         // 2 or -1
    int8_t   res_slot = -1;          // 0, 3, or -1
    uint32_t buf23_min_bytes = 0u;   // minimum required byte length of buf23
};

struct NmAirReflectionMeta {
    std::vector<NmAirBinding> bindings;
    std::vector<NmAirIoSlot> inputs;
    std::vector<NmAirIoSlot> outputs;
    std::vector<NmAirFuncConstInfo> func_constants;
    std::vector<NmAirInlineSamplerInfo> inline_samplers;
    std::unordered_map<uint32_t, uint32_t> output_compmask_by_slot;
    std::unordered_map<uint32_t, std::string> input_name_by_slot;
    std::unordered_map<uint32_t, std::string> output_name_by_slot;
    std::unordered_map<uint32_t, uint32_t> input_interp_by_slot;
    uint32_t local_size[3] = {0, 0, 0};
    uint32_t max_total_threads_per_threadgroup = 0;
    uint32_t fb_fetch_mask = 0;
    bool uses_bindless = false;
    bool uses_discard = false;
    bool uses_subgroups = false;
    bool requires_simdgroup_32 = false; // Explicit Metal simdgroup=32 contract flag
    bool uses_shared_mem = false;
    bool uses_stage_table = false;
    bool uses_log = false; /* writes to the buffer at kNmStageTableLogBase */
    bool uses_grid_size = false;
    bool uses_tier2_heap = false;
    bool uses_grid_tiles = false;
    bool has_partial_tg_guard = false;
    // Mesh / Object / Post-Tessellation Vertex / Tile reflection metadata
    uint32_t mesh_max_vertices = 0;
    uint32_t mesh_max_primitives = 0;
    uint32_t mesh_topology = 0; // 1=point, 2=line, 3=triangle
    uint32_t object_payload_size = 0;
    bool mesh_has_object_stage = false;
    bool mesh_requires_prim_split = false;
    uint32_t mesh_prim_split_passes = 1;
    bool is_post_tess_vertex = false;
    uint32_t patch_type = 0; // 1=triangle, 2=quad
    uint32_t patch_control_points = 0;
    bool is_tile_shader = false;
    uint32_t imageblock_stride = 0;
    /* The stage table holds, per [[threadgroup(N)]], the bytes the lower indices take. */
    bool dynamic_threadgroup_table = false;
    bool uses_stage_input = false; /* reads buffer lengths, the region origin and strides from the table */
    // Hardware Ray Tracing reflection metadata
    bool uses_rt = false;
    uint32_t ray_query_count = 0;
    bool rt_uses_triangle = false;
    bool rt_uses_bounding_box = false;
    bool rt_uses_curve = false;
    bool rt_uses_motion = false;
    bool rt_uses_multi_level = false;
    uint32_t rt_mlas_levels = 1;
    bool rt_uses_ift = false;
    bool rt_uses_vft = false;
    bool rt_uses_indirect_ift = false;
    bool rt_uses_indirect_vft = false;
    // Zero-SPIR-V structural proof for MPSGraph NHWC FP32 Conv2D WMMA routing
    NmAirMpsConv2dProof mps_conv2d = {};
};

struct NmAirNirOutput {
    NmAirStatus status = NM_AIR_OK;
    std::string error_detail;
    struct nir_shader *nir = nullptr;
    NmAirReflectionMeta meta;
};

// Extracts the unmangled identifier from an Itanium C++ mangled symbol name.
inline std::string extract_itanium_base_name(const std::string &sym) {
    if (sym.size() < 4 || sym[0] != '_' || sym[1] != 'Z') return {};
    size_t pos = 2;
    auto read_len_ident = [&](std::string &out) -> bool {
        if (pos >= sym.size() || sym[pos] < '1' || sym[pos] > '9') return false;
        size_t len = 0;
        while (pos < sym.size() && sym[pos] >= '0' && sym[pos] <= '9') {
            len = len * 10u + static_cast<size_t>(sym[pos] - '0');
            if (len > 4096u) return false;
            ++pos;
        }
        if (len == 0 || pos + len > sym.size()) return false;
        out.assign(sym, pos, len);
        pos += len;
        return true;
    };
    if (sym[pos] == 'N') {
        ++pos;
        while (pos < sym.size() && (sym[pos] == 'r' || sym[pos] == 'V' || sym[pos] == 'K' ||
                                    sym[pos] == 'R' || sym[pos] == 'O')) {
            ++pos;
        }
        std::string last;
        for (int seg = 0; seg < 16 && pos < sym.size(); ++seg) {
            if (sym[pos] == 'E') return last;
            if (!read_len_ident(last)) return {};
        }
        return {};
    }
    std::string base;
    return read_len_ident(base) ? base : std::string{};
}

// Encodes Apple AIR !air.function_constants type strings into nm_air_fc_make_type(base, comps).
inline uint32_t encode_air_fc_type_str(const std::string &raw) {
    std::string s = raw;
    if (s.rfind("packed_", 0) == 0) s.erase(0, 7);
    uint32_t comps = 1u;
    if (!s.empty() && s.back() >= '2' && s.back() <= '4') {
        comps = static_cast<uint32_t>(s.back() - '0');
        s.pop_back();
    }
    uint32_t base = NM_AIR_FC_FLOAT;
    if (s == "bool") base = NM_AIR_FC_BOOL;
    else if (s == "char" || s == "int8_t") base = NM_AIR_FC_INT8;
    else if (s == "uchar" || s == "uint8_t") base = NM_AIR_FC_UINT8;
    else if (s == "short" || s == "int16_t") base = NM_AIR_FC_INT16;
    else if (s == "ushort" || s == "uint16_t") base = NM_AIR_FC_UINT16;
    else if (s == "int" || s == "int32_t") base = NM_AIR_FC_INT32;
    else if (s == "uint" || s == "uint32_t") base = NM_AIR_FC_UINT32;
    else if (s == "long" || s == "int64_t") base = NM_AIR_FC_INT64;
    else if (s == "ulong" || s == "uint64_t") base = NM_AIR_FC_UINT64;
    else if (s == "bfloat") base = NM_AIR_FC_BFLOAT;
    else if (s == "half") base = NM_AIR_FC_HALF;
    else if (s == "float") base = NM_AIR_FC_FLOAT;
    return nm_air_fc_make_type(base, comps);
}

// Lowers a parsed AirModule entry function into a backend-neutral Mesa NIR shader
// using `compiler_opts` (populated from Mesa `ac_nir_set_options()` for GFX12).
// Returns NM_AIR_ERR_BACKEND_UNAVAILABLE if built without NM_AIR_HAS_MESA.
NmAirNirOutput lower_air_to_nir(const NmAirCompilerOptions &compiler_opts,
                                const AirModule &mod,
                                const AirEntryPointMeta &entry,
                                const NmAirLoweringOptions &opts);

// Metal matches fragment stage_in members to pre-raster outputs by name, not by position. Moves the
// fragment shader's inputs to the locations `producer` assigned to the same names; inputs it does not
// write move to unused locations. Call before compiling the pair.
// Returns false if more than 32 locations are needed.
bool link_fragment_inputs_by_name(const NmAirReflectionMeta &producer, NmAirNirOutput &fragment);

// Classifies every !air.tensor entry parameter by its actual body uses:
// DATA_VA (stored into a local MPP wrapper, backing VA binding),
// GPU_DESCRIPTOR_272 (read by air.tensor.* / matmul2d / get_data_pointer), or
// UNKNOWN (unused or not provable). LOCAL_WRAPPER denotes local alloca views,
// which are never entry bindings.
// Conflicting or escaping tensor parameters fail closed with `out_error`.
bool classify_entry_tensor_slots(const AirModule &mod,
                                 const AirEntryPointMeta &entry,
                                 std::vector<NmAirTensorSlotInfo> &out,
                                 std::string *out_error = nullptr);

inline uint32_t nm_air_tensor_native_axis(uint32_t rank, uint32_t metal_dim) {
    return rank - 1u - metal_dim;
}

// Maps Metal innermost-first coordinates onto the native row-major (reversed-axis)
// 272-byte tensor descriptor. Returns false for a negative/out-of-bounds coordinate
// or a 64-bit byte-offset overflow.
bool nm_air_tensor_element_byte_offset(uint32_t rank,
                                       const uint64_t *native_extents,
                                       const uint64_t *native_byte_strides,
                                       const int32_t *metal_coords,
                                       uint64_t &out_byte_offset);

} // namespace nm::air
