# SPDX-License-Identifier: BSD-2-Clause-Patent
# Dual-Mesa E2E & full Metal 2/3/4 feature + performance verification suite for libnativemetal_intel.so

CXX ?= clang++
LLVM_AS ?= llvm-as

TEST_BIN_DIR ?= /tmp/nm-intel-tests
BC_DIR := $(TEST_BIN_DIR)/bc
FIXTURES_DIR := $(abspath ../../air/tests/fixtures)
AIR_COMPILER_DIR := $(abspath ../../air/compiler)

TEST_SRC := $(CURDIR)/test_air_to_intel_e2e.cpp
TEST_BIN := $(TEST_BIN_DIR)/test_air_to_intel_e2e
TEST_BIN_DBG := $(TEST_BIN_DIR)/test_air_to_intel_e2e_asan

PERF_SRC := $(CURDIR)/test_metal_features_and_perf.cpp
PERF_BIN := $(TEST_BIN_DIR)/test_metal_features_and_perf
PERF_BIN_DBG := $(TEST_BIN_DIR)/test_metal_features_and_perf_asan

AIR_PARSER_SRCS := \
	$(AIR_COMPILER_DIR)/nm_mtlb_parser.cpp \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_stream.cpp \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_tables.cpp \
	$(AIR_COMPILER_DIR)/bitcode/nm_bitcode_func.cpp \
	$(AIR_COMPILER_DIR)/nm_air_metadata.cpp

REL_SO ?= $(abspath ../build-release/libnativemetal_intel.so)
DBG_SO ?= $(abspath ../build-debug/libnativemetal_intel.so)

ALL_FIXTURE_LLS := $(wildcard $(FIXTURES_DIR)/*.ll)
BC_TARGETS := $(patsubst $(FIXTURES_DIR)/%.ll,$(BC_DIR)/%.bc,$(ALL_FIXTURE_LLS))

.PHONY: all bc test-release test-debug test-perf-release test-perf-debug clean

all: bc $(TEST_BIN) $(PERF_BIN) test-release test-perf-release

bc: $(BC_TARGETS)

$(BC_DIR)/%.bc: $(FIXTURES_DIR)/%.ll
	@mkdir -p $(BC_DIR)
	$(LLVM_AS) -o $@ $<

$(TEST_BIN): $(TEST_SRC) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O2 -I$(CURDIR)/../include -o $@ $(TEST_SRC) -ldl

$(TEST_BIN_DBG): $(TEST_SRC) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -I$(CURDIR)/../include -o $@ $(TEST_SRC) -ldl

$(PERF_BIN): $(PERF_SRC) $(AIR_PARSER_SRCS) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O2 -I$(CURDIR)/../include -I$(AIR_COMPILER_DIR) -o $@ $(PERF_SRC) $(AIR_PARSER_SRCS) -ldl

$(PERF_BIN_DBG): $(PERF_SRC) $(AIR_PARSER_SRCS) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -I$(CURDIR)/../include -I$(AIR_COMPILER_DIR) -o $@ $(PERF_SRC) $(AIR_PARSER_SRCS) -ldl

test-release: bc $(TEST_BIN)
	$(TEST_BIN) $(REL_SO) $(BC_DIR)

test-debug: bc $(TEST_BIN_DBG)
	$(TEST_BIN_DBG) $(DBG_SO) $(BC_DIR)

test-perf-release: bc $(PERF_BIN)
	$(PERF_BIN) $(REL_SO) $(BC_DIR)

test-perf-debug: bc $(PERF_BIN_DBG)
	$(PERF_BIN_DBG) $(DBG_SO) $(BC_DIR)

clean:
	rm -rf $(TEST_BIN_DIR)
