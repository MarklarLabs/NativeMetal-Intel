# SPDX-License-Identifier: BSD-2-Clause-Patent
# Backend-neutral NativeMetal AIR -> NIR frontend source lists (air/compiler).
# Set AIR_COMPILER_DIR before including (defaults to the directory containing this file).

AIR_COMPILER_DIR ?= $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))

BITCODE_SRCS := \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_stream.cpp \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_tables.cpp \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_func.cpp

AIR_TO_NIR_SRCS := \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_driver.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_stitch.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_types_args.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_constants.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_mem_cast.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_tex_img.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_intrinsics.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_icb_render.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_wmma_tensor.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_simd_matrix.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_tensor_ops.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_tensor_matmul.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_tensor_products.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_tensor_conv.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_mesh_tess_tile.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_log.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_rt.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_rt_cm.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_insts.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_ptr_prepass.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_sccp.cpp \
	$(AIR_COMPILER_DIR)/air_to_nir/nm_air_to_nir_cfg.cpp

AIR_FRONTEND_SRCS := \
	$(AIR_COMPILER_DIR)/nm_mtlb_parser.cpp \
	$(BITCODE_SRCS) \
	$(AIR_COMPILER_DIR)/nm_air_metadata.cpp \
	$(AIR_COMPILER_DIR)/nm_air_mpp.cpp \
	$(AIR_COMPILER_DIR)/nm_air_log.cpp \
	$(AIR_TO_NIR_SRCS)
