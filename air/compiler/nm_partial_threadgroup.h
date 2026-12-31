// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
//
// nm_partial_threadgroup.h - threadgroup size policy for ragged dispatches,
// shared by the AIR frontend and backend bridges so both report the same size.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

// Whether a partition-oblivious kernel keeps this threadgroup size for ragged
// dispatches. Sizes that leave a wave half empty are packed into [256,1,1]
// grid tiles instead.
inline bool nm_partial_tg_keeps_shape(const uint16_t wg[3],
                                      bool force_1d_tiles = false,
                                      uint32_t wave_size = 64u) noexcept
{
    if (force_1d_tiles)
        return false;
    const char *env = std::getenv("NM_PARTIAL_TG_1D_TILES");
    if (env && std::strcmp(env, "1") == 0)
        return false;
    const uint64_t total = uint64_t{wg[0]} * wg[1] * wg[2];
    const uint32_t align = wave_size ? wave_size : 64u;
    return total >= 32u && (wg[1] > 1u || wg[2] > 1u || total % align == 0u);
}
