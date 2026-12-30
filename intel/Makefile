# SPDX-License-Identifier: BSD-2-Clause-Patent
# Build standalone zero-SPIR-V, zero-libLLVM, zero-DRM libnativemetal_intel.so

CXX ?= clang++
PKG_CONFIG ?= pkg-config

MESA_SRC ?=
MESA_BUILD_DIR ?=
MODE ?= release

ifeq ($(strip $(MESA_BUILD_DIR)),)
$(error Set MESA_BUILD_DIR=/path/to/nm-intel-mesa-build/$(MODE))
endif

ifeq ($(strip $(MESA_SRC)),)
MESA_SRC := $(abspath $(MESA_BUILD_DIR)/../.mesa-src-stripped)
endif

OUT_DIR ?= $(CURDIR)/build-$(MODE)
TARGET := $(OUT_DIR)/libnativemetal_intel.so

AIR_COMPILER_DIR := $(abspath ../air/compiler)
INTEL_COMPILER_DIR := $(CURDIR)/compiler

include $(AIR_COMPILER_DIR)/sources.mk
include $(INTEL_COMPILER_DIR)/sources.mk

ALL_SRCS := $(AIR_FRONTEND_SRCS) $(INTEL_COMPILER_SRCS)
ALL_OBJS := $(patsubst %.cpp,$(OUT_DIR)/obj/%.o,$(subst /,__,$(patsubst ../%,dotdot/%,$(ALL_SRCS))))

# Simpler deterministic object naming inside OUT_DIR/obj.
OBJ_DIR := $(OUT_DIR)/obj
SRCS_TO_OBJ = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(notdir $(1))))

MESA_LIBS := $(shell cat $(MESA_BUILD_DIR)/nm_intel_mesa_compiler_libs.txt)
SYS_LIBS := $(shell $(PKG_CONFIG) --libs zlib libzstd) -lpthread -ldl -lm

MESA_INCS := \
	-I$(MESA_BUILD_DIR) \
	-I$(MESA_BUILD_DIR)/src \
	-I$(MESA_SRC)/include \
	-I$(MESA_SRC)/src \
	-I$(MESA_SRC)/src/compiler \
	-I$(MESA_SRC)/src/compiler/nir \
	-I$(MESA_BUILD_DIR)/src/compiler \
	-I$(MESA_BUILD_DIR)/src/compiler/nir \
	-I$(MESA_SRC)/src/intel \
	-I$(MESA_SRC)/src/intel/compiler \
	-I$(MESA_SRC)/src/intel/compiler/brw \
	-I$(MESA_SRC)/src/intel/compiler/jay \
	-I$(MESA_BUILD_DIR)/src/intel \
	-I$(MESA_BUILD_DIR)/src/intel/compiler \
	-I$(MESA_BUILD_DIR)/src/intel/compiler/gen \
	-I$(MESA_BUILD_DIR)/src/intel/compiler/jay \
	-I$(MESA_BUILD_DIR)/src/intel/dev \
	-I$(MESA_BUILD_DIR)/src/intel/genxml \
	-I$(MESA_BUILD_DIR)/src/intel/isl \
	-I$(MESA_SRC)/src/util \
	-I$(MESA_BUILD_DIR)/src/util \
	-I$(MESA_BUILD_DIR)/src/util/format

COMMON_FLAGS := -std=c++20 -fPIC -fvisibility=hidden -ffunction-sections -fdata-sections \
	-DGM_AIR_HAS_MESA=1 -DGM_AIR_USE_MESA_ABI_FLAGS=1 \
	-I$(CURDIR)/include -I$(INTEL_COMPILER_DIR) -I$(AIR_COMPILER_DIR) $(MESA_INCS) \
	-include $(MESA_BUILD_DIR)/garnet_mesa_abi_flags.h \
	-Wno-deprecated-declarations -Wno-missing-field-initializers -Wno-unused-parameter -Wno-c99-designator

ifeq ($(MODE),debug)
	OPT_FLAGS := -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined
	LDFLAGS_MODE := -fsanitize=address,undefined
else
	OPT_FLAGS := -O2 -DNDEBUG
	LDFLAGS_MODE :=
endif

CXXFLAGS_ALL := $(COMMON_FLAGS) $(OPT_FLAGS)
LDFLAGS_ALL := -shared -Wl,--gc-sections -Wl,--version-script=$(CURDIR)/nativemetal_intel.map \
	-Wl,--exclude-libs,ALL $(LDFLAGS_MODE)

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(ALL_SRCS) $(MESA_LIBS) $(CURDIR)/nativemetal_intel.map
	@mkdir -p $(OBJ_DIR)
	@echo "=== Compiling $(words $(ALL_SRCS)) C++20 units ($(MODE)) ==="
	@objs=""; \
	for src in $(ALL_SRCS); do \
		obj="$(OBJ_DIR)/$$(basename "$$src" .cpp).o"; \
		if [ ! -f "$$obj" ] || [ "$$src" -nt "$$obj" ]; then \
			$(CXX) $(CXXFLAGS_ALL) -c "$$src" -o "$$obj" || exit 1; \
		fi; \
		objs="$$objs $$obj"; \
	done; \
	echo "=== Linking $(TARGET) ==="; \
	$(CXX) $(LDFLAGS_ALL) -o "$(TARGET)" $$objs -Wl,--start-group $(MESA_LIBS) -Wl,--end-group $(SYS_LIBS)
	@echo "=== Built $(TARGET) OK ==="

clean:
	rm -rf $(OUT_DIR)
