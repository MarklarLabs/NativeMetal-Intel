# SPDX-License-Identifier: BSD-2-Clause-Patent
# Standalone build & ASan/UBSan test harness for NativeMetal backend-neutral AIR frontend (air/).

CXX ?= clang++
LLVM_AS ?= llvm-as
CXXFLAGS ?= -std=gnu++20 -O2 -g -Wall -Wextra -Werror
SAN_FLAGS ?= -fsanitize=address,undefined -fno-omit-frame-pointer

AIR_COMPILER_DIR := ../compiler
include $(AIR_COMPILER_DIR)/sources.mk

OBJ_DIR := .build
LL_FIXTURES := $(wildcard fixtures/*.ll)
BC_FIXTURES := $(patsubst %.ll,%.bc,$(LL_FIXTURES))

FRONTEND_OBJS := $(patsubst $(AIR_COMPILER_DIR)/%.cpp,$(OBJ_DIR)/air/%.o,$(AIR_FRONTEND_SRCS))
FUZZ_CORE_SRCS := $(AIR_COMPILER_DIR)/nm_mtlb_parser.cpp $(BITCODE_SRCS) $(AIR_COMPILER_DIR)/nm_air_metadata.cpp
FUZZ_CORE_OBJS := $(patsubst $(AIR_COMPILER_DIR)/%.cpp,$(OBJ_DIR)/air/%.o,$(FUZZ_CORE_SRCS))

.PHONY: all test fuzz fuzz-libfuzzer fixtures clean

all: test fuzz

fixtures/%.bc: fixtures/%.ll
	$(LLVM_AS) $< -o $@

fixtures: $(BC_FIXTURES)

$(OBJ_DIR)/air/%.o: $(AIR_COMPILER_DIR)/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -I$(AIR_COMPILER_DIR) -c $< -o $@

$(OBJ_DIR)/test_air_parser.o: test_air_parser.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -I$(AIR_COMPILER_DIR) -c $< -o $@

$(OBJ_DIR)/fuzz_standalone.o: fuzz_bitcode_reader.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -DNM_FUZZ_STANDALONE -I$(AIR_COMPILER_DIR) -c $< -o $@

test_air_parser: $(OBJ_DIR)/test_air_parser.o $(FRONTEND_OBJS)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -o $@ $^

test: fixtures test_air_parser
	./test_air_parser

fuzz_bitcode_reader_standalone: $(OBJ_DIR)/fuzz_standalone.o $(FUZZ_CORE_OBJS)
	$(CXX) $(CXXFLAGS) $(SAN_FLAGS) -o $@ $^

fuzz: fuzz_bitcode_reader_standalone
	./fuzz_bitcode_reader_standalone 25000

fuzz_bitcode_reader_libfuzzer: fuzz_bitcode_reader.cpp $(FUZZ_CORE_SRCS)
	$(CXX) $(CXXFLAGS) -fsanitize=fuzzer,address,undefined -fno-omit-frame-pointer -I$(AIR_COMPILER_DIR) -o $@ $^

fuzz-libfuzzer: fuzz_bitcode_reader_libfuzzer
	./fuzz_bitcode_reader_libfuzzer -runs=25000 -max_len=1024

clean:
	rm -rf $(OBJ_DIR) test_air_parser fuzz_bitcode_reader_standalone fuzz_bitcode_reader_libfuzzer $(BC_FIXTURES)
