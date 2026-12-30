// SPDX-License-Identifier: BSD-2-Clause-Patent
// Minimal standalone C-linkage runtime stubs for zero-libmda, zero-xmlconfig
// Mesa 27 Intel compiler builds, plus intel_register_blocks matching Mesa 27.

#include "nm_mesa_intel_bridge.h"

#include <cstdio>

extern "C" {

// Exact Mesa 27 VRT register block calculation (src/intel/common/intel_common.c).
static unsigned nm_intel_register_blocks_bits(const struct intel_device_info *devinfo) {
#define NM_BIT_FOR_NUM_GRF(GRFS) (1u << (((GRFS) / 32) - 1))
    if (INTEL_DEBUG(DEBUG_NO_VRT) || devinfo->ver < 30)
        return NM_BIT_FOR_NUM_GRF(128);
    return NM_BIT_FOR_NUM_GRF(32) |
           NM_BIT_FOR_NUM_GRF(64) |
           NM_BIT_FOR_NUM_GRF(96) |
           NM_BIT_FOR_NUM_GRF(128) |
           NM_BIT_FOR_NUM_GRF(160) |
           NM_BIT_FOR_NUM_GRF(192) |
           NM_BIT_FOR_NUM_GRF(256);
#undef NM_BIT_FOR_NUM_GRF
}

unsigned intel_register_blocks(const struct intel_device_info *devinfo, unsigned grf_used) {
    if (INTEL_DEBUG(DEBUG_NO_VRT))
        return (128 / 32) - 1;
    const unsigned hw_blocks = nm_intel_register_blocks_bits(devinfo);
    const unsigned shift = grf_used > 0 ? (DIV_ROUND_UP(grf_used, 32) - 1) : 0;
    if (shift >= 32)
        return util_last_bit(hw_blocks) - 1;
    const unsigned n_bit = 1u << shift;
    const unsigned usable = hw_blocks & ~(n_bit - 1);
    return (usable ? ffs(usable) : util_last_bit(hw_blocks)) - 1;
}

// No-op stubs for stripped libmda (Mesa Debug Archiver) when not linked.
FILE *debug_archiver_start_file(debug_archiver *archiver, const char *name) {
    (void)archiver;
    (void)name;
    return nullptr;
}

void debug_archiver_finish_file(debug_archiver *archiver) {
    (void)archiver;
}

// No-op stubs for -Dxmlconfig=disabled.
unsigned char driCheckOption(const void *info, const char *name, int type) {
    (void)info; (void)name; (void)type;
    return 0;
}

void driDestroyOptionCache(void *cache) {
    (void)cache;
}

void driDestroyOptionInfo(void *info) {
    (void)info;
}

void driParseConfigFiles(void *cache, const void *info, int screenNum,
                         const char *driverName, const char *kernelDriverName,
                         const char *deviceName, const char *applicationName,
                         uint32_t applicationVersion, const char *engineName,
                         uint32_t engineVersion) {
    (void)cache; (void)info; (void)screenNum; (void)driverName;
    (void)kernelDriverName; (void)deviceName; (void)applicationName;
    (void)applicationVersion; (void)engineName; (void)engineVersion;
}

void driParseOptionInfo(void *info, const void *configOptions, unsigned numOptions) {
    (void)info; (void)configOptions; (void)numOptions;
}

const char *driQueryOptionstr(const void *cache, const char *name) {
    (void)cache; (void)name;
    return "";
}

} // extern "C"
