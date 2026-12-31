# SPDX-License-Identifier: BSD-2-Clause-Patent
# Modular Intel AIR -> NIR -> brw/jay compiler bridge sources.

INTEL_COMPILER_DIR ?= $(patsubst %/,%,$(dir $(lastword $(MAKEFILE_LIST))))

INTEL_COMPILER_SRCS := \
	$(INTEL_COMPILER_DIR)/nm_intel_mesa_stubs.cpp \
	$(INTEL_COMPILER_DIR)/nm_intel_xe3_offload.cpp \
	$(INTEL_COMPILER_DIR)/nm_intel_tbdr_lower.cpp \
	$(INTEL_COMPILER_DIR)/nm_intel_nir_lower.cpp \
	$(INTEL_COMPILER_DIR)/nm_intel_internal_shaders.cpp \
	$(INTEL_COMPILER_DIR)/nm_mesa_intel_bridge.cpp
