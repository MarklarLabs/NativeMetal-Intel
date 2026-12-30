# SPDX-License-Identifier: BSD-2-Clause-Patent
# Dual-Mesa E2E test suite for libnativemetal_intel.so

CXX ?= clang++
LLVM_AS ?= llvm-as

TEST_BIN_DIR ?= /tmp/nm-intel-tests
BC_DIR := $(TEST_BIN_DIR)/bc
FIXTURES_DIR := $(abspath ../../air/tests/fixtures)
TEST_SRC := $(CURDIR)/test_air_to_intel_e2e.cpp
TEST_BIN := $(TEST_BIN_DIR)/test_air_to_intel_e2e
TEST_BIN_DBG := $(TEST_BIN_DIR)/test_air_to_intel_e2e_asan

REL_SO ?= $(abspath ../build-release/libnativemetal_intel.so)
DBG_SO ?= $(abspath ../build-debug/libnativemetal_intel.so)

.PHONY: all bc test-release test-debug clean

all: bc $(TEST_BIN) test-release

bc: $(BC_DIR)/air_e2e_kernels.bc $(BC_DIR)/air_simd_matrix.bc

$(BC_DIR)/air_e2e_kernels.bc: $(FIXTURES_DIR)/air_e2e_kernels.ll
	@mkdir -p $(BC_DIR)
	$(LLVM_AS) -o $@ $<

$(BC_DIR)/air_simd_matrix.bc: $(FIXTURES_DIR)/air_simd_matrix.ll
	@mkdir -p $(BC_DIR)
	$(LLVM_AS) -o $@ $<

$(TEST_BIN): $(TEST_SRC) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O2 -I$(CURDIR)/../include -o $@ $(TEST_SRC) -ldl

$(TEST_BIN_DBG): $(TEST_SRC) $(CURDIR)/../include/nativemetal_intel_abi_v1.h
	@mkdir -p $(TEST_BIN_DIR)
	$(CXX) -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -I$(CURDIR)/../include -o $@ $(TEST_SRC) -ldl

test-release: bc $(TEST_BIN)
	$(TEST_BIN) $(REL_SO) $(BC_DIR)

test-debug: bc $(TEST_BIN_DBG)
	$(TEST_BIN_DBG) $(DBG_SO) $(BC_DIR)

clean:
	rm -rf $(TEST_BIN_DIR)
