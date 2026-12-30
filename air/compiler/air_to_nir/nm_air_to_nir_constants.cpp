// SPDX-License-Identifier: BSD-2-Clause-Patent
// Copyright (c) 2026, UniXNU contributors
#include "nm_air_to_nir_internal.h"
#include "../nm_air_log.h"

#include <cstring>
#include <cstdint>
#include <cmath>
#include <limits>

namespace nm::air {

#ifdef NM_AIR_HAS_MESA
void decode_air_sampler_state(uint64_t raw0, uint64_t raw1, NmAirInlineSamplerInfo &out) {
    out.address_s = static_cast<uint32_t>(raw0 & 0x7u);
    out.address_t = static_cast<uint32_t>((raw0 >> 3) & 0x7u);
    out.address_r = static_cast<uint32_t>((raw0 >> 6) & 0x7u);
    out.mag_filter = static_cast<uint32_t>((raw0 >> 9) & 0x3u);
    out.min_filter = static_cast<uint32_t>((raw0 >> 11) & 0x3u);
    out.mip_filter = static_cast<uint32_t>((raw0 >> 13) & 0x3u);
    out.unnormalized_coords = static_cast<uint32_t>((raw0 >> 15) & 0x1u);
    out.compare_func = static_cast<uint32_t>((raw0 >> 16) & 0xFu);
    out.max_anisotropy = static_cast<uint32_t>(((raw0 >> 20) & 0xFu) + 1u);
    out.lod_min = detail::fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 24) & 0xFFFFu));
    out.lod_max = detail::fp16_bits_to_float32(static_cast<uint16_t>((raw0 >> 40) & 0xFFFFu));
    out.border_color = static_cast<uint32_t>((raw0 >> 56) & 0x3u);
    out.reduction_mode = static_cast<uint32_t>((raw0 >> 58) & 0x3u); /* average, minimum, maximum */
    out.lod_bias = detail::fp16_bits_to_float32(static_cast<uint16_t>(raw1 & 0xFFFFu));
    out.raw_state[0] = raw0;
    out.raw_state[1] = raw1;
}

namespace detail {

namespace {

struct ConstScalarValue {
    uint64_t bits = 0;
    std::vector<uint64_t> lanes;
};

bool const_value_from_constant(const AirModule &mod, const AirFunction *fn,
                               const AirConstant &c, ConstScalarValue &out,
                               uint32_t depth = 0);

bool const_scalar_from_id(const AirModule &mod, const AirFunction *fn,
                          uint32_t vid, uint64_t &out, uint32_t depth) {
    const AirConstant *c = mod.lookup_constant(fn, vid);
    if (!c) return false;
    ConstScalarValue v;
    if (!const_value_from_constant(mod, fn, *c, v, depth)) return false;
    if (!v.lanes.empty()) {
        if (v.lanes.size() != 1u) return false;
        out = v.lanes[0];
    } else {
        out = v.bits;
    }
    return true;
}

bool const_cast_scalar(uint32_t opcode, uint32_t dst_tid, const AirModule &mod,
                       uint64_t src_bits, uint64_t &out) {
    if (opcode == 11u || opcode == 12u) {
        out = src_bits;
        return true;
    }
    uint32_t dst_bits = 0u;
    if (dst_tid < mod.types.size()) {
        const AirType &dt = mod.types[dst_tid];
        if (dt.kind == TypeKind::Integer) dst_bits = dt.bit_width;
        else if (dt.kind == TypeKind::Half || dt.kind == TypeKind::BFloat16) dst_bits = 16u;
        else if (dt.kind == TypeKind::Float) dst_bits = 32u;
        else if (dt.kind == TypeKind::Double) dst_bits = 64u;
    }
    auto trunc_int = [&](uint32_t bits) -> uint64_t {
        if (bits == 0u || bits >= 64u) return src_bits;
        return src_bits & ((uint64_t{1} << bits) - 1u);
    };
    auto sext_int = [&](uint32_t bits) -> uint64_t {
        if (bits == 0u || bits >= 64u) return src_bits;
        const uint64_t mask = (uint64_t{1} << bits) - 1u;
        const uint64_t v = src_bits & mask;
        if ((v & (uint64_t{1} << (bits - 1u))) != 0u)
            return v | ~mask;
        return v;
    };
    switch (opcode) {
        case 0: // Trunc
            out = trunc_int(dst_bits);
            return true;
        case 1: // ZExt
            out = trunc_int(dst_bits);
            return true;
        case 2: // SExt
            out = sext_int(dst_bits);
            return true;
        default:
            break;
    }
    if (dst_tid < mod.types.size()) {
        const AirType &dt = mod.types[dst_tid];
        const bool dst_fp = dt.kind == TypeKind::Float || dt.kind == TypeKind::Double ||
                            dt.kind == TypeKind::Half || dt.kind == TypeKind::BFloat16;
        if (dst_fp && opcode >= 3u && opcode <= 6u) {
            if (dst_bits == 32u) {
                const float f = (opcode == 5u || opcode == 6u)
                                    ? static_cast<float>(static_cast<int64_t>(src_bits))
                                    : static_cast<float>(src_bits);
                uint32_t bits = 0u;
                std::memcpy(&bits, &f, sizeof(bits));
                out = bits;
                return true;
            }
            if (dst_bits == 64u) {
                const double d = (opcode == 5u || opcode == 6u)
                                     ? static_cast<double>(static_cast<int64_t>(src_bits))
                                     : static_cast<double>(src_bits);
                std::memcpy(&out, &d, sizeof(out));
                return true;
            }
        }
    }
    return false;
}

bool const_value_from_constant(const AirModule &mod, const AirFunction *fn,
                               const AirConstant &c, ConstScalarValue &out,
                               uint32_t depth) {
    if (depth > 64u || c.type_id >= mod.types.size()) return false;
    const AirType &t = mod.types[c.type_id];
    switch (c.kind) {
        case ValueKind::ConstNull:
        case ValueKind::ConstUndef:
        case ValueKind::ConstPoison:
            out = ConstScalarValue{};
            return true;
        case ValueKind::ConstInt:
        case ValueKind::ConstFloat:
            out = ConstScalarValue{};
            out.bits = c.int_val;
            return true;
        case ValueKind::ConstAggregate:
        case ValueKind::ConstDataSeq: {
            out = ConstScalarValue{};
            if (t.kind != TypeKind::Vector || c.type_id == 0u) return false;
            const uint32_t count = static_cast<uint32_t>(t.count);
            if (c.kind == ValueKind::ConstAggregate) {
                if (c.elems.size() != count) return false;
                out.lanes.reserve(count);
                for (uint32_t eid : c.elems) {
                    uint64_t lane = 0u;
                    const AirConstant *ec = mod.lookup_constant(fn, eid);
                    if (ec && (ec->kind == ValueKind::ConstAggregate ||
                               ec->kind == ValueKind::ConstDataSeq)) {
                        ConstScalarValue nested;
                        if (!const_value_from_constant(mod, fn, *ec, nested, depth + 1u) ||
                            nested.lanes.size() != 1u) return false;
                        lane = nested.lanes[0];
                    } else if (!const_scalar_from_id(mod, fn, eid, lane, depth + 1u)) {
                        return false;
                    }
                    out.lanes.push_back(lane);
                }
            } else {
                if (c.data.size() != count) return false;
                out.lanes = c.data;
            }
            return true;
        }
        case ValueKind::ConstExprCast: {
            if (c.elems.size() != 1u) return false;
            uint64_t src_bits = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[0], src_bits, depth + 1u)) return false;
            if (t.kind == TypeKind::Vector) {
                out = ConstScalarValue{};
                if (t.elem_type >= mod.types.size()) return false;
                const uint32_t esz = mod.type_size_bytes(t.elem_type);
                const uint32_t lanes = static_cast<uint32_t>(t.count);
                if (lanes == 0u || lanes > 64u || esz == 0u || esz > 8u) return false;
                const uint64_t mask = (esz == 8u) ? ~uint64_t{0}
                                                  : ((uint64_t{1} << (esz * 8u)) - 1u);
                out.lanes.reserve(lanes);
                for (uint32_t i = 0u; i < lanes; ++i) {
                    uint64_t lane = (src_bits >> (i * esz * 8u)) & mask;
                    if (c.opcode == 2u) {
                        const uint32_t bits = esz * 8u;
                        if ((lane & (uint64_t{1} << (bits - 1u))) != 0u) {
                            lane |= ~mask;
                        }
                    }
                    out.lanes.push_back(lane);
                }
                return true;
            }
            return const_cast_scalar(c.opcode, c.type_id, mod, src_bits, out.bits);
        }
        case ValueKind::ConstExprBinOp: {
            if ((c.gep_src_type & 0x100u) != 0u) return false;
            if (c.elems.size() < 2u) return false;
            const uint32_t subop = c.opcode;
            if (subop >= 32u) return false;
            uint64_t l = 0u, r = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[0], l, depth + 1u) ||
                !const_scalar_from_id(mod, fn, c.elems[1], r, depth + 1u)) return false;
            const bool fp = t.kind == TypeKind::Float || t.kind == TypeKind::Double ||
                            t.kind == TypeKind::Half || t.kind == TypeKind::BFloat16 ||
                            (t.kind == TypeKind::Vector && t.elem_type < mod.types.size() &&
                             (mod.types[t.elem_type].kind == TypeKind::Float ||
                              mod.types[t.elem_type].kind == TypeKind::Double));
            const uint32_t elem_tid =
                (t.kind == TypeKind::Vector) ? t.elem_type : c.type_id;
            const uint32_t width =
                (elem_tid < mod.types.size() && mod.types[elem_tid].kind == TypeKind::Integer)
                    ? mod.types[elem_tid].bit_width
                    : (elem_tid < mod.types.size() &&
                               (mod.types[elem_tid].kind == TypeKind::Half ||
                                mod.types[elem_tid].kind == TypeKind::BFloat16)
                           ? 16u
                           : (elem_tid < mod.types.size() &&
                                      mod.types[elem_tid].kind == TypeKind::Float
                                  ? 32u
                                  : (elem_tid < mod.types.size() &&
                                             mod.types[elem_tid].kind == TypeKind::Double
                                         ? 64u
                                         : 0u)));
            if (width == 0u) return false;
            const uint64_t mask = (width >= 64u) ? ~uint64_t{0}
                                                 : ((uint64_t{1} << width) - 1u);
            auto normalize = [&](uint64_t v) -> uint64_t {
                return (width >= 64u) ? v : (v & mask);
            };
            ConstScalarValue result{};
            auto fold_fp_binop = [&](uint32_t op) -> bool {
                if (width == 32u) {
                    float a = 0.0f, b = 0.0f;
                    const uint32_t abits = static_cast<uint32_t>(l);
                    const uint32_t bbits = static_cast<uint32_t>(r);
                    std::memcpy(&a, &abits, sizeof(a));
                    std::memcpy(&b, &bbits, sizeof(b));
                    const float value = op == 0u ? a + b : op == 1u ? a - b
                        : op == 2u ? a * b : op == 4u ? a / b : std::fmod(a, b);
                    std::memcpy(&result.bits, &value, sizeof(value));
                    return true;
                }
                if (width == 64u) {
                    double a = 0.0, b = 0.0;
                    std::memcpy(&a, &l, sizeof(a));
                    std::memcpy(&b, &r, sizeof(b));
                    const double value = op == 0u ? a + b : op == 1u ? a - b
                        : op == 2u ? a * b : op == 4u ? a / b : std::fmod(a, b);
                    std::memcpy(&result.bits, &value, sizeof(value));
                    return true;
                }
                return false;
            };
            switch (subop) {
                case 0:
                    if (fp) { if (!fold_fp_binop(0u)) return false; }
                    else result.bits = normalize(l + r);
                    break;
                case 1:
                    if (fp) { if (!fold_fp_binop(1u)) return false; }
                    else result.bits = normalize(l - r);
                    break;
                case 2:
                    if (fp) { if (!fold_fp_binop(2u)) return false; }
                    else result.bits = normalize(l * r);
                    break;
                case 3:
                    if (fp || r == 0u) return false;
                    result.bits = normalize(l / r);
                    break;
                case 4: {
                    if (fp) { if (!fold_fp_binop(4u)) return false; break; }
                    if (r == 0u) return false;
                    const int64_t sl = static_cast<int64_t>(l);
                    const int64_t sr = static_cast<int64_t>(r);
                    if (sl == std::numeric_limits<int64_t>::min() && sr == -1) return false;
                    result.bits = normalize(static_cast<uint64_t>(sl / sr));
                    break;
                }
                case 5:
                    if (fp || r == 0u) return false;
                    result.bits = normalize(l % r);
                    break;
                case 6: {
                    if (fp) { if (!fold_fp_binop(6u)) return false; break; }
                    if (r == 0u) return false;
                    const int64_t sl = static_cast<int64_t>(l);
                    const int64_t sr = static_cast<int64_t>(r);
                    if (sl == std::numeric_limits<int64_t>::min() && sr == -1) return false;
                    result.bits = normalize(static_cast<uint64_t>(sl % sr));
                    break;
                }
                case 7:
                    if (fp || r >= width) return false;
                    result.bits = normalize(l << r);
                    break;
                case 8:
                    if (fp || r >= width) return false;
                    result.bits = normalize(l >> r);
                    break;
                case 9:
                    if (fp || r >= width) return false;
                    result.bits = normalize(static_cast<uint64_t>(static_cast<int64_t>(l) >> r));
                    break;
                case 10:
                    if (fp) return false;
                    result.bits = normalize(l & r);
                    break;
                case 11:
                    if (fp) return false;
                    result.bits = normalize(l | r);
                    break;
                case 12:
                    if (fp) return false;
                    result.bits = normalize(l ^ r);
                    break;
                default: return false;
            }
            out = result;
            return true;
        }
        default:
            return false;
    }
}

bool const_vector_from_constant(const AirModule &mod, const AirFunction *fn,
                                const AirConstant &c, std::vector<uint64_t> &out,
                                uint32_t depth = 0) {
    if (depth > 64u || c.type_id >= mod.types.size()) return false;
    const AirType &t = mod.types[c.type_id];
    if (t.kind != TypeKind::Vector || t.elem_type >= mod.types.size()) return false;
    const uint32_t lanes = static_cast<uint32_t>(t.count);
    if (lanes == 0u || lanes > NIR_MAX_VEC_COMPONENTS) return false;
    if (c.kind == ValueKind::ConstAggregate) {
        if (c.elems.size() != lanes) return false;
        out.clear();
        out.reserve(lanes);
        for (uint32_t eid : c.elems) {
            const AirConstant *ec = mod.lookup_constant(fn, eid);
            if (!ec) {
                uint64_t lane = 0u;
                if (!const_scalar_from_id(mod, fn, eid, lane, depth + 1u)) return false;
                out.push_back(lane);
                continue;
            }
            if (t.elem_type < mod.types.size() &&
                mod.types[t.elem_type].kind == TypeKind::Vector) {
                std::vector<uint64_t> nested;
                if (!const_vector_from_constant(mod, fn, *ec, nested, depth + 1u) ||
                    nested.size() != 1u) return false;
                out.push_back(nested[0]);
                continue;
            }
            uint64_t lane = 0u;
            if (ec->kind == ValueKind::ConstFloat && t.elem_type < mod.types.size() &&
                (mod.types[t.elem_type].kind == TypeKind::Float ||
                 mod.types[t.elem_type].kind == TypeKind::Half ||
                 mod.types[t.elem_type].kind == TypeKind::BFloat16)) {
                out.push_back(ec->int_val);
                continue;
            }
            if (!const_scalar_from_id(mod, fn, eid, lane, depth + 1u)) return false;
            out.push_back(lane);
        }
        return true;
    }
    if (c.kind == ValueKind::ConstDataSeq) {
        if (c.data.size() != lanes) return false;
        out = c.data;
        return true;
    }
    if (c.kind == ValueKind::ConstInt || c.kind == ValueKind::ConstFloat) {
        const uint32_t esz = mod.type_size_bytes(t.elem_type);
        if (esz == 0u || esz > 8u || lanes * esz > 8u) return false;
        const uint64_t mask = (esz == 8u) ? ~uint64_t{0}
                                          : ((uint64_t{1} << (esz * 8u)) - 1u);
        out.clear();
        for (uint32_t i = 0u; i < lanes; ++i)
            out.push_back((c.int_val >> (i * esz * 8u)) & mask);
        return true;
    }
    if (c.kind == ValueKind::ConstNull || c.kind == ValueKind::ConstUndef ||
        c.kind == ValueKind::ConstPoison) {
        out.assign(lanes, 0u);
        return true;
    }
    if (c.kind == ValueKind::ConstExprCast) {
        if (c.opcode == 9u) return false;
        if (c.elems.size() != 1u || c.opcode != 11u) return false;
        const AirConstant *src = mod.lookup_constant(fn, c.elems[0]);
        if (!src) return false;
        uint64_t bits = 0u;
        if (src->kind == ValueKind::ConstAggregate || src->kind == ValueKind::ConstDataSeq ||
            (src->kind == ValueKind::ConstExprCast &&
             src->type_id < mod.types.size() &&
             mod.types[src->type_id].kind == TypeKind::Vector)) {
            return false;
        }
        if (!const_scalar_from_id(mod, fn, c.elems[0], bits, depth + 1u)) return false;
        const uint32_t esz = mod.type_size_bytes(t.elem_type);
        if (esz == 0u || esz > 8u || lanes * esz > 8u) return false;
        const uint64_t mask = (esz == 8u) ? ~uint64_t{0}
                                          : ((uint64_t{1} << (esz * 8u)) - 1u);
        out.clear();
        for (uint32_t i = 0u; i < lanes; ++i)
            out.push_back((bits >> (i * esz * 8u)) & mask);
        return true;
    }
    if (c.kind == ValueKind::ConstExprBinOp && (c.gep_src_type & 0x100u) == 0u) {
        if (c.elems.size() < 2u || c.opcode >= 32u) return false;
        std::vector<uint64_t> lhs, rhs, res;
        const AirConstant *lc = mod.lookup_constant(fn, c.elems[0]);
        const AirConstant *rc = mod.lookup_constant(fn, c.elems[1]);
        if (!lc || !rc || lc->type_id != rc->type_id ||
            lc->type_id >= mod.types.size() ||
            mod.types[lc->type_id].kind != TypeKind::Vector) return false;
        if (!const_vector_from_constant(mod, fn, *lc, lhs, depth + 1u) ||
            !const_vector_from_constant(mod, fn, *rc, rhs, depth + 1u) ||
            lhs.size() != rhs.size()) return false;
        const uint32_t ebits = mod.type_size_bytes(t.elem_type) * 8u;
        if (ebits == 0u || ebits > 64u) return false;
        const uint64_t mask = (ebits == 64u) ? ~uint64_t{0}
                                             : ((uint64_t{1} << ebits) - 1u);
        const bool fp = t.elem_type < mod.types.size() &&
                        (mod.types[t.elem_type].kind == TypeKind::Float ||
                         mod.types[t.elem_type].kind == TypeKind::Double ||
                         mod.types[t.elem_type].kind == TypeKind::Half ||
                         mod.types[t.elem_type].kind == TypeKind::BFloat16);
        for (size_t i = 0u; i < lhs.size(); ++i) {
            uint64_t v = 0u;
            switch (c.opcode) {
                case 0: case 1: case 2: case 6:
                    if (fp) {
                        if (ebits == 32u) {
                            float a = 0.0f, b = 0.0f;
                            const uint32_t abits = static_cast<uint32_t>(lhs[i]);
                            const uint32_t bbits = static_cast<uint32_t>(rhs[i]);
                            std::memcpy(&a, &abits, sizeof(a));
                            std::memcpy(&b, &bbits, sizeof(b));
                            const float value = c.opcode == 0u ? a + b
                                : c.opcode == 1u ? a - b
                                : c.opcode == 2u ? a * b
                                : std::fmod(a, b);
                            std::memcpy(&v, &value, sizeof(value));
                        } else if (ebits == 64u) {
                            double a = 0.0, b = 0.0;
                            std::memcpy(&a, &lhs[i], sizeof(a));
                            std::memcpy(&b, &rhs[i], sizeof(b));
                            const double value = c.opcode == 0u ? a + b
                                : c.opcode == 1u ? a - b
                                : c.opcode == 2u ? a * b
                                : std::fmod(a, b);
                            std::memcpy(&v, &value, sizeof(value));
                        } else {
                            return false;
                        }
                    } else if (c.opcode == 3u) {
                        if (rhs[i] == 0u) return false;
                        v = lhs[i] / rhs[i];
                    } else if (c.opcode == 6u) {
                        if (rhs[i] == 0u) return false;
                        v = static_cast<uint64_t>(static_cast<int64_t>(lhs[i]) %
                                                  static_cast<int64_t>(rhs[i]));
                    } else if (c.opcode == 0u) {
                        v = lhs[i] + rhs[i];
                    } else if (c.opcode == 1u) {
                        v = lhs[i] - rhs[i];
                    } else {
                        v = lhs[i] * rhs[i];
                    }
                    break;
                case 3:
                    if (fp || rhs[i] == 0u) return false;
                    v = lhs[i] / rhs[i];
                    break;
                case 4:
                    if (fp) {
                        if (ebits == 32u) {
                            float a = 0.0f, b = 0.0f;
                            const uint32_t abits = static_cast<uint32_t>(lhs[i]);
                            const uint32_t bbits = static_cast<uint32_t>(rhs[i]);
                            std::memcpy(&a, &abits, sizeof(a));
                            std::memcpy(&b, &bbits, sizeof(b));
                            const float value = a / b;
                            std::memcpy(&v, &value, sizeof(value));
                        } else if (ebits == 64u) {
                            double a = 0.0, b = 0.0;
                            std::memcpy(&a, &lhs[i], sizeof(a));
                            std::memcpy(&b, &rhs[i], sizeof(b));
                            const double value = a / b;
                            std::memcpy(&v, &value, sizeof(value));
                        } else return false;
                    } else {
                        if (rhs[i] == 0u) return false;
                        v = static_cast<uint64_t>(static_cast<int64_t>(lhs[i]) /
                                                  static_cast<int64_t>(rhs[i]));
                    }
                    break;
                case 7: if (fp || rhs[i] >= ebits) return false; v = lhs[i] << rhs[i]; break;
                case 8: if (fp || rhs[i] >= ebits) return false; v = lhs[i] >> rhs[i]; break;
                case 9: if (fp || rhs[i] >= ebits) return false; v = static_cast<uint64_t>(static_cast<int64_t>(lhs[i]) >> rhs[i]); break;
                case 10: if (fp) return false; v = lhs[i] & rhs[i]; break;
                case 11: if (fp) return false; v = lhs[i] | rhs[i]; break;
                case 12: if (fp) return false; v = lhs[i] ^ rhs[i]; break;
                default: return false;
            }
            res.push_back((ebits == 64u) ? v : (v & mask));
        }
        out = std::move(res);
        return true;
    }
    return false;
}

bool const_shuffle_mask(const AirModule &mod, const AirFunction *fn,
                        const AirConstant &mask_c, std::vector<uint64_t> &mask,
                        uint32_t depth = 0) {
    if (mask_c.kind == ValueKind::ConstAggregate) {
        mask.clear();
        for (uint32_t eid : mask_c.elems) {
            uint64_t lane = 0u;
            if (!const_scalar_from_id(mod, fn, eid, lane, depth + 1u)) return false;
            mask.push_back(lane);
        }
        return true;
    }
    if (mask_c.kind == ValueKind::ConstDataSeq) {
        mask = mask_c.data;
        return true;
    }
    return false;
}

bool flatten_const_value(const AirModule &mod, const AirConstant &c,
                         const ConstScalarValue &v, uint32_t byte_off,
                         std::vector<uint32_t> &words) {
    if (v.lanes.empty()) {
        const uint32_t sz = mod.type_size_bytes(c.type_id);
        const uint8_t *src = reinterpret_cast<const uint8_t *>(&v.bits);
        for (uint32_t i = 0u; i < std::min<uint32_t>(sz, 8u); ++i) {
            const uint32_t bidx = byte_off + i;
            if (bidx / 4u < words.size())
                words[bidx / 4u] |= static_cast<uint32_t>(src[i]) << ((bidx % 4u) * 8u);
        }
        return true;
    }
    if (c.type_id >= mod.types.size() || mod.types[c.type_id].kind != TypeKind::Vector ||
        mod.types[c.type_id].elem_type >= mod.types.size()) {
        return false;
    }
    const uint32_t esz = mod.type_size_bytes(mod.types[c.type_id].elem_type);
    for (size_t lane = 0u; lane < v.lanes.size(); ++lane) {
        const uint64_t bits = v.lanes[lane];
        const uint8_t *src = reinterpret_cast<const uint8_t *>(&bits);
        for (uint32_t i = 0u; i < std::min<uint32_t>(esz, 8u); ++i) {
            const uint32_t bidx = byte_off + static_cast<uint32_t>(lane) * esz + i;
            if (bidx / 4u < words.size())
                words[bidx / 4u] |= static_cast<uint32_t>(src[i]) << ((bidx % 4u) * 8u);
        }
    }
    return true;
}

bool flatten_const_expr(const AirModule &mod, const AirFunction *fn,
                        const AirConstant &c, uint32_t byte_off,
                        std::vector<uint32_t> &words, uint32_t depth = 0) {
    if (depth > 64u) return false;
    const AirType *t = c.type_id < mod.types.size() ? &mod.types[c.type_id] : nullptr;
    if (!t) return false;
    if (c.kind == ValueKind::ConstNull || c.kind == ValueKind::ConstUndef ||
        c.kind == ValueKind::ConstPoison) {
        return true;
    }
    if (c.kind == ValueKind::ConstInt || c.kind == ValueKind::ConstFloat) {
        return flatten_const_value(mod, c, ConstScalarValue{c.int_val, {}}, byte_off, words);
    }
    if (c.kind == ValueKind::ConstDataSeq) {
        if (t->kind == TypeKind::Vector) {
            ConstScalarValue vector_v{};
            vector_v.lanes = c.data;
            return flatten_const_value(mod, c, vector_v, byte_off, words);
        } else if (t->kind == TypeKind::Array) {
            const uint32_t esz = mod.type_size_bytes(t->elem_type);
            const AirType &et = mod.types[t->elem_type];
            if (et.kind == TypeKind::Integer || et.kind == TypeKind::Float ||
                et.kind == TypeKind::Half || et.kind == TypeKind::BFloat16 ||
                et.kind == TypeKind::Double) {
                for (size_t i = 0u; i < c.data.size(); ++i) {
                    ConstScalarValue lane{};
                    lane.bits = c.data[i];
                    const AirConstant lane_c{.kind = ValueKind::ConstInt,
                                             .type_id = t->elem_type,
                                             .int_val = c.data[i]};
                    if (!flatten_const_value(mod, lane_c, lane,
                                             byte_off + static_cast<uint32_t>(i) * esz, words)) {
                        return false;
                    }
                }
                return true;
            }
            if (et.kind == TypeKind::Vector) {
                ConstScalarValue vector_v{};
                vector_v.lanes = c.data;
                const AirConstant array_c{.kind = ValueKind::ConstDataSeq,
                                          .type_id = t->elem_type,
                                          .data = c.data};
                return flatten_const_value(mod, array_c, vector_v, byte_off, words);
            }
            return false;
        }
        return false;
    }
    if (c.kind == ValueKind::ConstAggregate) {
        if (t->kind == TypeKind::Struct) {
            for (size_t i = 0u; i < c.elems.size() && i < t->fields.size(); ++i) {
                const AirConstant *ec = mod.lookup_constant(fn, c.elems[i]);
                if (!ec ||
                    !flatten_const_expr(mod, fn, *ec,
                                        byte_off + mod.struct_field_offset(c.type_id,
                                                                            static_cast<uint32_t>(i)),
                                        words, depth + 1u)) {
                    return false;
                }
            }
            return true;
        }
        const uint32_t esz = mod.type_size_bytes(t->elem_type);
        for (size_t i = 0u; i < c.elems.size(); ++i) {
            const AirConstant *ec = mod.lookup_constant(fn, c.elems[i]);
            if (!ec || !flatten_const_expr(mod, fn, *ec,
                                           byte_off + static_cast<uint32_t>(i) * esz,
                                           words, depth + 1u)) {
                return false;
            }
        }
        return true;
    }
    if (c.kind == ValueKind::ConstExprCast) {
        /* inttoptr constants are serialized as their raw 64-bit address in
         * aggregate initializers (not as a NIR pointer value). */
        if (c.opcode == 10u && c.elems.size() == 1u) {
            uint64_t bits = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[0], bits, depth + 1u)) return false;
            return flatten_const_value(mod, c, ConstScalarValue{bits, {}}, byte_off, words);
        }
        ConstScalarValue v;
        const bool scalar_ok = const_value_from_constant(mod, fn, c, v, depth + 1u);
        if (scalar_ok) return flatten_const_value(mod, c, v, byte_off, words);
        if (t->kind == TypeKind::Vector) {
            std::vector<uint64_t> lanes;
            if (!const_vector_from_constant(mod, fn, c, lanes, depth + 1u)) return false;
            ConstScalarValue vector_v{};
            vector_v.lanes = std::move(lanes);
            return flatten_const_value(mod, c, vector_v, byte_off, words);
        }
        return false;
    }
    if (c.kind == ValueKind::ConstExprBinOp) {
        const bool special = (c.gep_src_type & 0x100u) != 0u;
        if (t->kind == TypeKind::Vector) {
            const uint32_t subop = special ? (c.gep_src_type & 0xFFu) : c.opcode;
            if (subop == 13u) {
                if (c.elems.size() != 3u) return false;
                uint64_t cond = 0u;
                const AirConstant *cc = mod.lookup_constant(fn, c.elems[0]);
                if (!cc || !const_scalar_from_id(mod, fn, c.elems[0], cond, depth + 1u)) {
                    return false;
                }
                const uint32_t chosen = cond ? c.elems[1] : c.elems[2];
                const AirConstant *ec = mod.lookup_constant(fn, chosen);
                return ec && flatten_const_expr(mod, fn, *ec, byte_off, words, depth + 1u);
            }
            if (subop == 14u) {
                if (c.elems.size() != 2u) return false;
                uint64_t idx = 0u;
                if (!const_scalar_from_id(mod, fn, c.elems[1], idx, depth + 1u)) return false;
                std::vector<uint64_t> lanes;
                const AirConstant *vc = mod.lookup_constant(fn, c.elems[0]);
                if (!vc || !const_vector_from_constant(mod, fn, *vc, lanes, depth + 1u) ||
                    idx >= lanes.size()) return false;
                ConstScalarValue lane{};
                lane.bits = lanes[idx];
                const AirConstant lane_c{.kind = ValueKind::ConstInt,
                                         .type_id = c.type_id,
                                         .int_val = lanes[idx]};
                return flatten_const_value(mod, lane_c, lane, byte_off, words);
            }
            if (subop == 15u) {
                if (c.elems.size() != 3u) return false;
                uint64_t idx = 0u;
                if (!const_scalar_from_id(mod, fn, c.elems[2], idx, depth + 1u)) return false;
                std::vector<uint64_t> lanes, out_lanes;
                const AirConstant *bc = mod.lookup_constant(fn, c.elems[0]);
                const AirConstant *ec = mod.lookup_constant(fn, c.elems[1]);
                if (!bc || !ec || !const_vector_from_constant(mod, fn, *bc, lanes, depth + 1u) ||
                    idx >= lanes.size()) return false;
                uint64_t elt = 0u;
                if (!const_scalar_from_id(mod, fn, c.elems[1], elt, depth + 1u)) return false;
                out_lanes = lanes;
                out_lanes[idx] = elt;
                ConstScalarValue v{};
                v.lanes = std::move(out_lanes);
                const AirConstant out_c{.kind = ValueKind::ConstAggregate,
                                        .type_id = c.type_id};
                return flatten_const_value(mod, out_c, v, byte_off, words);
            }
            if (subop == 16u || subop == 19u) {
                if (c.elems.size() != 3u) return false;
                std::vector<uint64_t> v1_lanes, v2_lanes, mask;
                const AirConstant *v1c = mod.lookup_constant(fn, c.elems[0]);
                const AirConstant *v2c = mod.lookup_constant(fn, c.elems[1]);
                const AirConstant *mc = mod.lookup_constant(fn, c.elems[2]);
                if (!v1c || !v2c || !mc ||
                    !const_vector_from_constant(mod, fn, *v1c, v1_lanes, depth + 1u) ||
                    !const_shuffle_mask(mod, fn, *mc, mask, depth + 1u)) {
                    return false;
                }
                if (v2c->kind != ValueKind::ConstNull && v2c->kind != ValueKind::ConstUndef &&
                    v2c->kind != ValueKind::ConstPoison &&
                    !const_vector_from_constant(mod, fn, *v2c, v2_lanes, depth + 1u)) {
                    return false;
                }
                if (v2_lanes.empty()) v2_lanes.assign(v1_lanes.size(), 0u);
                if (mask.empty() || mask.size() != static_cast<size_t>(t->count)) return false;
                std::vector<uint64_t> out_lanes;
                out_lanes.reserve(mask.size());
                for (uint64_t m : mask) {
                    if (m < v1_lanes.size()) out_lanes.push_back(v1_lanes[m]);
                    else if (m < v1_lanes.size() + v2_lanes.size())
                        out_lanes.push_back(v2_lanes[m - v1_lanes.size()]);
                    else return false;
                }
                ConstScalarValue v{};
                v.lanes = std::move(out_lanes);
                const AirConstant out_c{.kind = ValueKind::ConstAggregate,
                                        .type_id = c.type_id};
                return flatten_const_value(mod, out_c, v, byte_off, words);
            }
            const uint32_t subop_cmp = special ? (c.gep_src_type & 0xFFu) : c.opcode;
            if (subop_cmp == 17u) {
                return false;
            }
            std::vector<uint64_t> lanes;
            if (!const_vector_from_constant(mod, fn, c, lanes, depth + 1u)) return false;
            ConstScalarValue vector_v{};
            vector_v.lanes = std::move(lanes);
            return flatten_const_value(mod, c, vector_v, byte_off, words);
        }
        const uint32_t subop = special ? (c.gep_src_type & 0xFFu) : c.opcode;
        if (subop == 13u) {
            if (c.elems.size() != 3u) return false;
            uint64_t cond = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[0], cond, depth + 1u)) return false;
            const AirConstant *ec = mod.lookup_constant(fn, cond ? c.elems[1] : c.elems[2]);
            return ec && flatten_const_expr(mod, fn, *ec, byte_off, words, depth + 1u);
        }
        if (subop == 14u) {
            if (c.elems.size() != 2u) return false;
            uint64_t idx = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[1], idx, depth + 1u)) return false;
            const AirConstant *vc = mod.lookup_constant(fn, c.elems[0]);
            std::vector<uint64_t> lanes;
            if (!vc || !const_vector_from_constant(mod, fn, *vc, lanes, depth + 1u) ||
                idx >= lanes.size()) return false;
            ConstScalarValue lane{};
            lane.bits = lanes[idx];
            return flatten_const_value(mod, c, lane, byte_off, words);
        }
        if (subop == 15u) {
            if (c.elems.size() != 3u) return false;
            uint64_t idx = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[2], idx, depth + 1u)) return false;
            const AirConstant *bc = mod.lookup_constant(fn, c.elems[0]);
            std::vector<uint64_t> lanes;
            if (!bc || !const_vector_from_constant(mod, fn, *bc, lanes, depth + 1u) ||
                idx >= lanes.size()) return false;
            uint64_t elt = 0u;
            if (!const_scalar_from_id(mod, fn, c.elems[1], elt, depth + 1u)) return false;
            lanes[idx] = elt;
            ConstScalarValue v{};
            v.lanes = std::move(lanes);
            const AirConstant out_c{.kind = ValueKind::ConstAggregate,
                                    .type_id = c.type_id};
            return flatten_const_value(mod, out_c, v, byte_off, words);
        }
        if (subop == 16u || subop == 19u) {
            if (c.elems.size() != 3u) return false;
            const AirConstant *v1c = mod.lookup_constant(fn, c.elems[0]);
            const AirConstant *v2c = mod.lookup_constant(fn, c.elems[1]);
            const AirConstant *mc = mod.lookup_constant(fn, c.elems[2]);
            std::vector<uint64_t> v1_lanes, v2_lanes, mask;
            if (!v1c || !v2c || !mc ||
                !const_vector_from_constant(mod, fn, *v1c, v1_lanes, depth + 1u) ||
                !const_shuffle_mask(mod, fn, *mc, mask, depth + 1u)) {
                return false;
            }
            if (v2c->kind != ValueKind::ConstNull && v2c->kind != ValueKind::ConstUndef &&
                v2c->kind != ValueKind::ConstPoison &&
                !const_vector_from_constant(mod, fn, *v2c, v2_lanes, depth + 1u)) {
                return false;
            }
            if (v2_lanes.empty()) v2_lanes.assign(v1_lanes.size(), 0u);
            if (mask.size() != 1u) return false;
            if (mask[0] < v1_lanes.size()) {
                v1_lanes[0] = v1_lanes[mask[0]];
            } else if (mask[0] < v1_lanes.size() + v2_lanes.size()) {
                v1_lanes[0] = v2_lanes[mask[0] - v1_lanes.size()];
            }
            ConstScalarValue v{};
            v.bits = v1_lanes[0];
            return flatten_const_value(mod, c, v, byte_off, words);
        }
        if (subop == 17u) {
            if (c.elems.size() != 2u) return false;
            ConstScalarValue lv, rv;
            const AirConstant *lc = mod.lookup_constant(fn, c.elems[0]);
            const AirConstant *rc = mod.lookup_constant(fn, c.elems[1]);
            if (!lc || !rc ||
                !const_value_from_constant(mod, fn, *lc, lv, depth + 1u) ||
                !const_value_from_constant(mod, fn, *rc, rv, depth + 1u) ||
                !lv.lanes.empty() || !rv.lanes.empty()) {
                return false;
            }
            uint64_t result = 0u;
            if (c.opcode >= 1u && c.opcode <= 15u) {
                const AirType &et = mod.types[lc->type_id];
                const uint32_t width = et.kind == TypeKind::Double ? 64u
                                      : et.kind == TypeKind::Float ? 32u
                                      : (et.kind == TypeKind::Half || et.kind == TypeKind::BFloat16)
                                            ? 16u
                                            : 0u;
                if (width == 0u) return false;
                auto float_value = [&](uint64_t bits) -> double {
                    if (width == 64u) {
                        double d = 0.0;
                        std::memcpy(&d, &bits, sizeof(d));
                        return d;
                    }
                    if (width == 32u) {
                        float f = 0.0f;
                        const uint32_t b32 = static_cast<uint32_t>(bits);
                        std::memcpy(&f, &b32, sizeof(f));
                        return f;
                    }
                    return detail::fp16_bits_to_float32(static_cast<uint16_t>(bits));
                };
                const double a = float_value(lv.bits);
                const double b = float_value(rv.bits);
                const bool unordered = std::isnan(a) || std::isnan(b);
                bool pred = false;
                switch (c.opcode) {
                    case 0: pred = false; break;
                    case 1: pred = a == b; break;
                    case 2: pred = a > b; break;
                    case 3: pred = a >= b; break;
                    case 4: pred = a < b; break;
                    case 5: pred = a <= b; break;
                    case 6: pred = !unordered && a != b; break;
                    case 7: pred = !unordered && a == b; break;
                    case 8: pred = unordered; break;
                    case 9: pred = unordered || a != b; break;
                    case 10: pred = unordered || a >= b; break;
                    case 11: pred = unordered || a < b; break;
                    case 12: pred = unordered || a <= b; break;
                    case 13: pred = unordered || a > b; break;
                    case 14: pred = a != b; break;
                    case 15: pred = true; break;
                    default: return false;
                }
                result = pred ? 1u : 0u;
            } else {
                switch (c.opcode) {
                    case 32: result = lv.bits == rv.bits; break;
                    case 33: result = lv.bits != rv.bits; break;
                    case 34: result = lv.bits > rv.bits; break;
                    case 35: result = lv.bits >= rv.bits; break;
                    case 36: result = lv.bits < rv.bits; break;
                    case 37: result = lv.bits <= rv.bits; break;
                    case 38: result = static_cast<int64_t>(lv.bits) > static_cast<int64_t>(rv.bits); break;
                    case 39: result = static_cast<int64_t>(lv.bits) >= static_cast<int64_t>(rv.bits); break;
                    case 40: result = static_cast<int64_t>(lv.bits) < static_cast<int64_t>(rv.bits); break;
                    case 41: result = static_cast<int64_t>(lv.bits) <= static_cast<int64_t>(rv.bits); break;
                    default: return false;
                }
            }
            ConstScalarValue cmp{};
            cmp.bits = result;
            return flatten_const_value(mod, c, cmp, byte_off, words);
        }
        if (subop == 25u) {
            if (c.elems.size() != 1u || c.opcode != 0u) return false;
            ConstScalarValue v;
            const AirConstant *sc = mod.lookup_constant(fn, c.elems[0]);
            if (!sc || !const_value_from_constant(mod, fn, *sc, v, depth + 1u) ||
                !v.lanes.empty()) return false;
            v.bits ^= (mod.type_size_bytes(c.type_id) == 8u)
                          ? (uint64_t{1} << 63)
                          : (mod.type_size_bytes(c.type_id) == 4u
                                 ? (uint64_t{1} << 31)
                                 : (uint64_t{1} << 15));
            return flatten_const_value(mod, c, v, byte_off, words);
        }
        ConstScalarValue v;
        if (!const_value_from_constant(mod, fn, c, v, depth + 1u)) return false;
        return flatten_const_value(mod, c, v, byte_off, words);
    }
    return false;
}

} // namespace

bool air_test_fold_constant(const AirModule &mod, const AirConstant &c,
                            uint64_t &scalar_bits, std::vector<uint64_t> &lanes) {
    ConstScalarValue value{};
    if (!const_value_from_constant(mod, nullptr, c, value)) return false;
    scalar_bits = value.bits;
    lanes = std::move(value.lanes);
    return true;
}

bool air_test_fold_vector_constant(const AirModule &mod, const AirConstant &c,
                                   std::vector<uint64_t> &lanes) {
    return const_vector_from_constant(mod, nullptr, c, lanes);
}

bool air_test_flatten_constant(const AirModule &mod, const AirConstant &c,
                               std::vector<uint32_t> &words) {
    return flatten_const_expr(mod, nullptr, c, 0u, words);
}

AirVal AirToNirLowerer::make_zero_val(uint32_t tid) {
        AirVal av;
        av.type_id = tid;
        if (tid >= cur_mod_->types.size()) {
            av.ssa = nir_imm_int(&b_, 0);
            return av;
        }
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::Struct) {
            av.is_agg = true;
            av.agg.reserve(t.fields.size());
            for (uint32_t f : t.fields) av.agg.push_back(make_zero_val(f));
            return av;
        }
        if (t.kind == TypeKind::Array || is_wide_vector_type(tid)) {
            av.is_agg = true;
            const size_t n = std::min<size_t>(static_cast<size_t>(t.count), 256);
            av.agg.reserve(n);
            for (size_t i = 0; i < n; ++i) av.agg.push_back(make_zero_val(t.elem_type));
            return av;
        }
        if (t.kind == TypeKind::Pointer) {
            av.is_ptr = true;
            av.ptr.kind = PtrKind::Invalid;
            av.ptr.is_null_or_dead_const = true;
            av.ptr.pointee_tid = t.elem_type;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(tid, nc, bs, fp);
        av.ssa = nir_imm_zero(&b_, nc, bs);
        return av;
    }

nir_def * AirToNirLowerer::make_scalar_const_float(uint32_t tid, uint64_t raw_bits) {
        const AirType &t = cur_mod_->types[tid];
        if (t.kind == TypeKind::BFloat16) {
            return nir_imm_intN_t(&b_, static_cast<uint16_t>(raw_bits & 0xFFFFu), 16);
        }
        if (t.kind == TypeKind::Half) {
            const uint16_t h = static_cast<uint16_t>(raw_bits & 0xFFFFu);
            if (opts_.allow_fp16) return nir_imm_intN_t(&b_, h, 16);
            float f = fp16_bits_to_float32(h);
            return nir_imm_float(&b_, f);
        }
        if (t.kind == TypeKind::Double) {
            double d = 0.0;
            std::memcpy(&d, &raw_bits, 8);
            return nir_imm_double(&b_, d);
        }
        const uint32_t u = static_cast<uint32_t>(raw_bits & 0xFFFFFFFFu);
        return nir_imm_int(&b_, static_cast<int>(u));
    }

AirVal AirToNirLowerer::materialize_constant(const AirFunction &fn, const AirConstant &c) {
        AirVal av;
        av.type_id = c.type_id;
        if (c.kind == ValueKind::ConstNull) {
            AirVal zv = make_zero_val(c.type_id);
            if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
            return zv;
        }
        if (c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Struct || t.kind == TypeKind::Array || t.kind == TypeKind::Pointer) {
                AirVal zv = make_zero_val(c.type_id);
                if (zv.is_ptr) zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            auto make_safe_undef = [&](uint32_t unc, uint32_t ubs) -> nir_def * {
                if (ubs == 1u && unc > 1u && unc <= NIR_MAX_VEC_COMPONENTS) {
                    nir_def *cs[NIR_MAX_VEC_COMPONENTS];
                    for (uint32_t ci = 0; ci < unc; ++ci) cs[ci] = nir_undef(&b_, 1, 1);
                    return nir_vec(&b_, cs, unc);
                }
                return nir_undef(&b_, unc, ubs);
            };
            if (is_wide_vector_type(c.type_id)) {
                const AirType &wt = cur_mod_->types[c.type_id];
                uint32_t enc = 1, ebs = 32;
                bool efp = false;
                get_vec_info(wt.elem_type, enc, ebs, efp);
                av.is_agg = true;
                av.agg.reserve(static_cast<size_t>(wt.count));
                for (size_t i = 0; i < static_cast<size_t>(wt.count); ++i) {
                    AirVal ev;
                    ev.type_id = wt.elem_type;
                    ev.ssa = make_safe_undef(enc, ebs);
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
            uint32_t nc = 1, bs = 32;
            bool fp = false;
            get_vec_info(c.type_id, nc, bs, fp);
            av.ssa = make_safe_undef(nc, bs);
            return av;
        }
        if (c.kind == ValueKind::ConstInt) {
            const AirType &t = cur_mod_->types[c.type_id];
            auto make_int_scalar = [&](uint32_t stid) -> nir_def * {
                const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[stid]);
                return (bs == 1) ? nir_imm_bool(&b_, (c.int_val & 1u) != 0)
                                 : nir_imm_intN_t(&b_, c.int_val, bs);
            };
            if (t.kind == TypeKind::Vector && t.count > 0) {
                if (is_wide_vector_type(c.type_id)) {
                    av.is_agg = true;
                    av.agg.reserve(static_cast<size_t>(t.count));
                    for (size_t i = 0; i < static_cast<size_t>(t.count); ++i) {
                        AirVal ev;
                        ev.type_id = t.elem_type;
                        ev.ssa = make_int_scalar(t.elem_type);
                        av.agg.push_back(std::move(ev));
                    }
                    return av;
                }
                av.ssa = nir_replicate(&b_, make_int_scalar(t.elem_type), static_cast<unsigned>(t.count));
                return av;
            }
            av.ssa = make_int_scalar(c.type_id);
            return av;
        }
        if (c.kind == ValueKind::ConstFloat) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && t.count > 0) {
                if (is_wide_vector_type(c.type_id)) {
                    av.is_agg = true;
                    av.agg.reserve(static_cast<size_t>(t.count));
                    for (size_t i = 0; i < static_cast<size_t>(t.count); ++i) {
                        AirVal ev;
                        ev.type_id = t.elem_type;
                        ev.ssa = make_scalar_const_float(t.elem_type, c.int_val);
                        av.agg.push_back(std::move(ev));
                    }
                    return av;
                }
                av.ssa = nir_replicate(&b_, make_scalar_const_float(t.elem_type, c.int_val),
                                       static_cast<unsigned>(t.count));
                return av;
            }
            av.ssa = make_scalar_const_float(c.type_id, c.int_val);
            return av;
        }
        if (c.kind == ValueKind::ConstDataSeq) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && !is_wide_vector_type(c.type_id) && t.count > 0 && t.count <= 16) {
                const AirType &et = cur_mod_->types[t.elem_type];
                nir_def *lanes[16];
                for (size_t i = 0; i < t.count; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    if (is_fp_type(t.elem_type)) {
                        lanes[i] = make_scalar_const_float(t.elem_type, dv);
                    } else {
                        const uint32_t bs = nir_bit_size_for_scalar(et);
                        lanes[i] = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                             : nir_imm_intN_t(&b_, dv, bs);
                    }
                }
                av.ssa = nir_vec(&b_, lanes, static_cast<unsigned>(t.count));
                return av;
            }
            if (t.kind == TypeKind::Array || is_wide_vector_type(c.type_id)) {
                av.is_agg = true;
                const size_t n = static_cast<size_t>(t.count);
                av.agg.reserve(n);
                for (size_t i = 0; i < n; ++i) {
                    const uint64_t dv = i < c.data.size() ? c.data[i] : 0;
                    AirVal ev;
                    ev.type_id = t.elem_type;
                    if (is_fp_type(t.elem_type)) {
                        ev.ssa = make_scalar_const_float(t.elem_type, dv);
                    } else {
                        const uint32_t bs = nir_bit_size_for_scalar(cur_mod_->types[t.elem_type]);
                        ev.ssa = (bs == 1) ? nir_imm_bool(&b_, (dv & 1u) != 0)
                                           : nir_imm_intN_t(&b_, dv, bs);
                    }
                    av.agg.push_back(std::move(ev));
                }
                return av;
            }
        }
        if (c.kind == ValueKind::ConstAggregate) {
            const AirType &t = cur_mod_->types[c.type_id];
            if (t.kind == TypeKind::Vector && !is_wide_vector_type(c.type_id) && t.count > 0 && t.count <= 16) {
                nir_def *lanes[16];
                for (size_t i = 0; i < t.count; ++i) {
                    AirVal ev = get_val(fn, empty_map_, i < c.elems.size() ? c.elems[i] : 0);
                    if (!ev.ssa) {
                        fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                             "constant aggregate element did not materialize");
                        return AirVal{};
                    }
                    lanes[i] = nir_channel(&b_, ev.ssa, 0);
                }
                av.ssa = nir_vec(&b_, lanes, static_cast<unsigned>(t.count));
                return av;
            }
            av.is_agg = true;
            for (uint32_t eid : c.elems) {
                av.agg.push_back(get_val(fn, empty_map_, eid));
            }
            return av;
        }
        auto eval_entry = [&](uint32_t vid) -> AirVal {
            const AirConstant *ec = cur_mod_->lookup_constant(&fn, vid);
            if (ec) return materialize_constant(fn, *ec);
            return get_val(fn, empty_map_, vid);
        };
        auto eval_int = [&](uint32_t vid, uint64_t &out_v) -> bool {
            const AirConstant *vc = cur_mod_->lookup_constant(&fn, vid);
            if (!vc) return false;
            switch (vc->kind) {
                case ValueKind::ConstNull: out_v = 0u; return true;
                case ValueKind::ConstInt: out_v = vc->int_val; return true;
                default: break;
            }
            if (vc->kind == ValueKind::ConstExprCast || vc->kind == ValueKind::ConstExprBinOp ||
                vc->kind == ValueKind::ConstExprGep) {
                AirVal v = eval_entry(vid);
                return v.ssa && eval_const_u64(v.ssa, out_v);
            }
            return false;
        };
        auto const_fail = [&](const std::string &msg) -> AirVal {
            fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, msg);
            return AirVal{};
        };
        auto eval_int_elem = [&](const AirConstant *vc, uint64_t &out_v) -> bool {
            if (!vc) return false;
            if (vc->kind == ValueKind::ConstNull) {
                out_v = 0u;
                return true;
            }
            if (vc->kind == ValueKind::ConstInt) {
                out_v = vc->int_val;
                return true;
            }
            return false;
        };
        auto lookup_vector_mask = [&](const AirConstant *mc,
                                      std::vector<uint64_t> &out) -> bool {
            if (!mc || mc->kind == ValueKind::ConstNull) {
                out.clear();
                return true;
            }
            if (mc->kind == ValueKind::ConstAggregate) {
                out.clear();
                out.reserve(mc->elems.size());
                for (uint32_t eid : mc->elems) {
                    uint64_t lane = 0u;
                    if (!eval_int_elem(cur_mod_->lookup_constant(&fn, eid), lane)) return false;
                    out.push_back(lane);
                }
                return true;
            }
            if (mc->kind != ValueKind::ConstDataSeq) return false;
            out = mc->data;
            return true;
        };
        auto const_fcmp = [&](nir_def *l, nir_def *r, uint32_t pred) -> nir_def * {
            switch (pred) {
                case 1: return nir_feq(&b_, l, r);
                case 2: return nir_flt(&b_, r, l);
                case 3: return nir_fge(&b_, l, r);
                case 4: return nir_flt(&b_, l, r);
                case 5: return nir_fge(&b_, r, l);
                case 6: return nir_iand(&b_, nir_fneu(&b_, l, r),
                                        nir_iand(&b_, nir_feq(&b_, l, l),
                                                 nir_feq(&b_, r, r)));
                case 7: return nir_iand(&b_, nir_feq(&b_, l, l),
                                        nir_feq(&b_, r, r));
                case 8: return nir_funord(&b_, l, r);
                case 9: return nir_ior(&b_, nir_feq(&b_, l, r), nir_funord(&b_, l, r));
                case 10: return nir_fgeu(&b_, l, r);
                case 11: return nir_fltu(&b_, l, r);
                case 12: return nir_fgeu(&b_, r, l);
                case 13: return nir_fltu(&b_, r, l);
                case 14: return nir_fneu(&b_, l, r);
                case 15: return nir_imm_true(&b_);
                default: return nullptr;
            }
        };
        if (c.kind == ValueKind::ConstExprCast && !c.elems.empty()) {
            // Apple AIR folds GEP off a null constant/device pointer in dead/FC-guarded branches
            // (e.g. VideoToolbox VTMTSComputeFunction) into `inttoptr (i64 offset to ptr addrspace(2))`.
            if (c.opcode == 10u && c.type_id < cur_mod_->types.size() &&
                cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                AirVal zv = make_zero_val(c.type_id);
                zv.ptr.is_null_or_dead_const = true;
                return zv;
            }
            AirVal src = get_val(fn, empty_map_, c.elems[0]);
            if (!src.is_ptr && !src.ssa) {
                return const_fail("constant cast operand did not materialize");
            }
            if (src.is_ptr) {
                src.type_id = c.type_id;
                if (c.type_id < cur_mod_->types.size() && cur_mod_->types[c.type_id].kind == TypeKind::Pointer) {
                    src.ptr.pointee_tid = cur_mod_->types[c.type_id].elem_type;
                }
                return src;
            }
            AirVal dst;
            if (lower_cast_val(src, c.type_id, c.opcode, dst)) return dst;
            // Unsupported constant cast: fail closed below.
        }
        if (c.kind == ValueKind::ConstExprGep && !c.elems.empty()) {
            AirVal base = get_val(fn, empty_map_, c.elems[0]);
            if (base.is_ptr) {
                uint32_t src_t = c.gep_src_type ? c.gep_src_type : base.ptr.pointee_tid;
                std::vector<uint32_t> idx_ids(c.elems.begin() + 1, c.elems.end());
                AirVal out_v;
                if (compute_gep(fn, empty_map_, base.ptr, src_t, idx_ids, c.type_id, out_v)) {
                    return out_v;
                }
            }
        }
        if (c.kind == ValueKind::ConstExprBinOp && (c.gep_src_type & 0x100u) != 0u) {
            const uint32_t subop = c.gep_src_type & 0xFFu;
            if (subop == 13u) { /* select */
                if (c.elems.size() != 3u) return const_fail("malformed select constant expression");
                uint64_t cond = 0u;
                if (!eval_int(c.elems[0], cond))
                    return const_fail("select constant expression has non-constant condition");
                return eval_entry(cond ? c.elems[1] : c.elems[2]);
            }
            if (subop == 14u) { /* extractelement */
                if (c.elems.size() != 2u) {
                    return const_fail("malformed extractelement constant expression");
                }
                uint64_t idx = 0u;
                if (!eval_int(c.elems[1], idx)) {
                    return const_fail("extractelement constant expression has non-constant index");
                }
                const AirConstant *vec = cur_mod_->lookup_constant(&fn, c.elems[0]);
                if (vec && (vec->kind == ValueKind::ConstAggregate || vec->kind == ValueKind::ConstDataSeq)) {
                    const size_t n = vec->kind == ValueKind::ConstAggregate ? vec->elems.size() : vec->data.size();
                    if (idx < n) {
                        if (vec->kind == ValueKind::ConstAggregate)
                            return eval_entry(vec->elems[idx]);
                        if (c.type_id < cur_mod_->types.size() && is_fp_type(c.type_id)) {
                            AirVal ev;
                            ev.type_id = c.type_id;
                            ev.ssa = make_scalar_const_float(c.type_id, vec->data[idx]);
                            return ev;
                        }
                        AirVal ev;
                        ev.type_id = c.type_id;
                        ev.ssa = nir_imm_intN_t(&b_, vec->data[idx],
                                               nir_bit_size_for_scalar(cur_mod_->types[c.type_id]));
                        return ev;
                    }
                }
                AirVal vv = eval_entry(c.elems[0]);
                if (!vv.ssa) return const_fail("extractelement base did not materialize");
                if (idx >= vv.ssa->num_components) {
                    return const_fail("extractelement constant index out of range");
                }
                av.ssa = nir_channel(&b_, vv.ssa, static_cast<unsigned>(idx));
                return av;
            }
            if (subop == 15u) { /* insertelement */
                if (c.elems.size() != 3u) {
                    return const_fail("malformed insertelement constant expression");
                }
                uint64_t idx = 0u;
                if (!eval_int(c.elems[2], idx)) {
                    return const_fail("insertelement constant expression has non-constant index");
                }
                AirVal base = eval_entry(c.elems[0]);
                AirVal elt = eval_entry(c.elems[1]);
                if (!base.ssa || !elt.ssa) {
                    return const_fail("insertelement constant operands did not materialize");
                }
                const uint32_t n = base.ssa->num_components;
                if (idx >= n || n > NIR_MAX_VEC_COMPONENTS) {
                    return const_fail("insertelement constant index or width out of range");
                }
                nir_def *lanes[NIR_MAX_VEC_COMPONENTS];
                for (uint32_t i = 0; i < n; ++i)
                    lanes[i] = (i == idx) ? nir_channel(&b_, elt.ssa, 0) : nir_channel(&b_, base.ssa, i);
                av.ssa = nir_vec(&b_, lanes, n);
                return av;
            }
            if (subop == 16u || subop == 19u) { /* shufflevector */
                if (c.elems.size() != 3u) {
                    return const_fail("malformed shufflevector constant expression");
                }
                AirVal v1 = eval_entry(c.elems[0]);
                AirVal v2 = eval_entry(c.elems[1]);
                const AirConstant *mask_c = cur_mod_->lookup_constant(&fn, c.elems[2]);
                if (!v1.ssa || !mask_c) {
                    return const_fail("shufflevector constant operands did not materialize");
                }
                const uint32_t n1 = v1.ssa->num_components;
                const uint32_t n2 = v2.ssa ? v2.ssa->num_components : n1;
                std::vector<uint64_t> mask;
                if (mask_c->kind == ValueKind::ConstUndef || mask_c->kind == ValueKind::ConstPoison) {
                    if (c.type_id >= cur_mod_->types.size() ||
                        cur_mod_->types[c.type_id].kind != TypeKind::Vector) {
                        return const_fail("shufflevector undef mask requires a vector result");
                    }
                    const size_t count = static_cast<size_t>(cur_mod_->types[c.type_id].count);
                    if (count == 0u || count > NIR_MAX_VEC_COMPONENTS) {
                        return const_fail("shufflevector output width out of range");
                    }
                    nir_def *lanes[NIR_MAX_VEC_COMPONENTS];
                    for (size_t i = 0; i < count; ++i)
                        lanes[i] = nir_undef(&b_, 1, v1.ssa->bit_size);
                    av.ssa = (count == 1u) ? lanes[0] : nir_vec(&b_, lanes, static_cast<unsigned>(count));
                    return av;
                }
                if (!lookup_vector_mask(mask_c, mask) || mask.empty()) {
                    return const_fail("shufflevector mask is not constant");
                }
                const uint32_t nout = static_cast<uint32_t>(mask.size());
                if (nout == 0u || nout > NIR_MAX_VEC_COMPONENTS) {
                    return const_fail("shufflevector output width out of range");
                }
                nir_def *lanes[NIR_MAX_VEC_COMPONENTS];
                for (uint32_t i = 0; i < nout; ++i) {
                    const uint64_t m = mask[i];
                    if (m < n1) lanes[i] = nir_channel(&b_, v1.ssa, static_cast<unsigned>(m));
                    else if (v2.ssa && m < n1 + n2)
                        lanes[i] = nir_channel(&b_, v2.ssa, static_cast<unsigned>(m - n1));
                    else if (m < n1 + n2)
                        lanes[i] = nir_imm_zero(&b_, 1, v1.ssa->bit_size);
                    else return const_fail("shufflevector mask index out of range");
                }
                av.ssa = (nout == 1u) ? lanes[0] : nir_vec(&b_, lanes, nout);
                return av;
            }
            if (subop == 17u) { /* cmp */
                if (c.elems.size() != 2u) return const_fail("malformed compare constant expression");
                AirVal l = eval_entry(c.elems[0]);
                AirVal r = eval_entry(c.elems[1]);
                if (!l.ssa || !r.ssa) return const_fail("compare constant operands did not materialize");
                nir_def *res = nullptr;
                if (is_fp_type(l.type_id)) {
                    res = const_fcmp(l.ssa, r.ssa, c.opcode);
                } else {
                    switch (c.opcode) {
                        case 32: res = nir_ieq(&b_, l.ssa, r.ssa); break;
                        case 33: res = nir_ine(&b_, l.ssa, r.ssa); break;
                        case 34: res = nir_ult(&b_, r.ssa, l.ssa); break;
                        case 35: res = nir_uge(&b_, l.ssa, r.ssa); break;
                        case 36: res = nir_ult(&b_, l.ssa, r.ssa); break;
                        case 37: res = nir_uge(&b_, r.ssa, l.ssa); break;
                        case 38: res = nir_ilt(&b_, r.ssa, l.ssa); break;
                        case 39: res = nir_ige(&b_, l.ssa, r.ssa); break;
                        case 40: res = nir_ilt(&b_, l.ssa, r.ssa); break;
                        case 41: res = nir_ige(&b_, r.ssa, l.ssa); break;
                        default: break;
                    }
                }
                if (!res) return const_fail("unsupported compare constant-expression predicate");
                av.ssa = res;
                return av;
            }
            if (subop == 25u) { /* unary fneg */
                if (c.elems.size() != 1u || c.opcode != 0u) {
                    return const_fail("unsupported unary constant expression");
                }
                AirVal src = eval_entry(c.elems[0]);
                if (!src.ssa) return const_fail("unary constant operand did not materialize");
                av.ssa = nir_fneg(&b_, src.ssa);
                return av;
            }
            return const_fail("unsupported constant-expression subopcode " + std::to_string(subop));
        }
        if (c.kind == ValueKind::ConstExprBinOp && c.elems.size() >= 2u) {
            if (c.elems.size() != 2u) {
                return const_fail("malformed binary constant expression");
            }
            AirVal l = eval_entry(c.elems[0]);
            AirVal r = eval_entry(c.elems[1]);
            if (!l.ssa || !r.ssa) return const_fail("binary constant operands did not materialize");
            const bool fp = is_fp_type(c.type_id);
            switch (c.opcode) {
                case 0: av.ssa = fp ? nir_fadd(&b_, l.ssa, r.ssa) : nir_iadd(&b_, l.ssa, r.ssa); return av;
                case 1: av.ssa = fp ? nir_fsub(&b_, l.ssa, r.ssa) : nir_isub(&b_, l.ssa, r.ssa); return av;
                case 2: av.ssa = fp ? nir_fmul(&b_, l.ssa, r.ssa) : nir_imul(&b_, l.ssa, r.ssa); return av;
                case 3: if (fp) break; av.ssa = nir_udiv(&b_, l.ssa, r.ssa); return av;
                case 4: av.ssa = fp ? nir_fdiv(&b_, l.ssa, r.ssa) : nir_idiv(&b_, l.ssa, r.ssa); return av;
                case 5: if (fp) break; av.ssa = nir_umod(&b_, l.ssa, r.ssa); return av;
                case 6: av.ssa = fp ? nir_frem(&b_, l.ssa, r.ssa) : nir_irem(&b_, l.ssa, r.ssa); return av;
                case 7: if (fp) break; av.ssa = nir_ishl(&b_, l.ssa, as_u32(r.ssa)); return av;
                case 8: if (fp) break; av.ssa = nir_ushr(&b_, l.ssa, as_u32(r.ssa)); return av;
                case 9: if (fp) break; av.ssa = nir_ishr(&b_, l.ssa, as_u32(r.ssa)); return av;
                case 10: if (fp) break; av.ssa = nir_iand(&b_, l.ssa, r.ssa); return av;
                case 11: if (fp) break; av.ssa = nir_ior(&b_, l.ssa, r.ssa); return av;
                case 12: if (fp) break; av.ssa = nir_ixor(&b_, l.ssa, r.ssa); return av;
                default: break;
            }
            return const_fail("unsupported binary constant-expression opcode " + std::to_string(c.opcode));
        }
        if (c.kind == ValueKind::ConstExprBinOp) {
            return const_fail("malformed binary constant expression");
        }
        if (c.kind == ValueKind::ConstExprCast ||
            c.kind == ValueKind::ConstExprGep || c.kind == ValueKind::Invalid) {
            fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                 "unsupported constant expression kind " + std::to_string(static_cast<unsigned>(c.kind)) +
                     " opcode " + std::to_string(c.opcode));
            return AirVal{};
        }
        return make_zero_val(c.type_id);
    }

PointerRef AirToNirLowerer::materialize_global_ptr(uint32_t val_id, const AirGlobalVar &gv) {
        auto fc_it = cur_mod_->global_to_fc_index.find(val_id);
        if (fc_it != cur_mod_->global_to_fc_index.end()) {
            PointerRef pr;
            pr.kind = PtrKind::FuncConstGlobal;
            pr.fc_index = fc_it->second;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        const std::pair<const AirModule *, uint32_t> gkey{cur_mod_, val_id};
        if (auto it = const_global_ptrs_.find(gkey); it != const_global_ptrs_.end()) {
            PointerRef pr = it->second;
            pr.byte_offset = nir_imm_int(&b_, 0);
            return pr;
        }
        // Inline constexpr sampler global (@__air_sampler_state* from !air.sampler_states)
        auto sit = cur_mod_->inline_sampler_global_idx.find(val_id);
        const bool is_inline_smp = (sit != cur_mod_->inline_sampler_global_idx.end()) ||
                                   starts_with(gv.name, "__air_sampler_state");
        if (is_inline_smp) {
            // Decode Apple AIR [2 x i64] constexpr sampler bitfield first, then deduplicate and
            // allocate dense stage-wide bindless slots [176..191] across main + linked/stitched modules
            // so separate AIR modules never collide on slot 176 or wrap modulo 16!
            uint64_t raw0 = 0x007bff0000080049ull, raw1 = 0;
            if (gv.init_val_id > 0) {
                const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
                if (ic) {
                    std::vector<uint32_t> words(4, 0);
                    flatten_const_to_words(*ic, words, 0);
                    raw0 = static_cast<uint64_t>(words[0]) | (static_cast<uint64_t>(words[1]) << 32);
                    raw1 = static_cast<uint64_t>(words[2]) | (static_cast<uint64_t>(words[3]) << 32);
                }
            }
            const std::pair<uint64_t, uint64_t> raw_key{raw0, raw1};
            uint32_t slot = 0;
            uint32_t stage_idx = 0;
            if (auto rkit = inline_sampler_slot_by_raw_.find(raw_key); rkit != inline_sampler_slot_by_raw_.end()) {
                slot = rkit->second;
            } else {
                stage_idx = static_cast<uint32_t>(meta_.inline_samplers.size());
                if (stage_idx >= 16u) {
                    fail(NM_AIR_ERR_UNSUPPORTED_INTRINSIC,
                         "shader exceeds 16 distinct inline constexpr sampler slots (176..191)");
                    return PointerRef{};
                }
                slot = 176u + stage_idx;
                if (compact_slots_enabled_) {
                    const uint32_t cs = alloc_compact_cat5_slot(2);
                    if (cs != UINT32_MAX) slot = cs;
                }
                mark_compact_slot_used(slot);
                inline_sampler_slot_by_raw_[raw_key] = slot;

                NmAirInlineSamplerInfo si{};
                si.desc_slot = slot;
                si.desc_set = stage_desc_set();
                decode_air_sampler_state(raw0, raw1, si);
                std::snprintf(si.global_name, sizeof(si.global_name), "%s", gv.name.c_str());
                meta_.inline_samplers.push_back(si);

                AirArgMeta fake_arg{};
                fake_arg.location_index = stage_idx;
                fake_arg.address_space = 2;
                fake_arg.arg_name = gv.name;
                record_binding(NM_AIR_BIND_INLINE_SAMPLER, fake_arg, slot);
            }

            PointerRef pr;
            pr.kind = PtrKind::InlineSampler;
            pr.metal_index = stage_idx;
            pr.desc_slot = slot;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);

            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        if (gv.addr_space == 3) {
            PointerRef pr;
            pr.kind = PtrKind::ThreadgroupBuffer;
            meta_.uses_shared_mem = true;
            pr.pointee_tid = gv.value_type_id;
            pr.byte_offset = nir_imm_int(&b_, 0);

            /* Promote pure static 1D/multi-D threadgroup arrays (strictly GEP + typed Load/Store
             * of matching element size, no escapes/atomics/casts) to a typed 1D nir_var_mem_shared
             * variable so Mesa's nir_opt_shared_vars_to_subgroup can fold them into DPP row_share. */
            uint32_t elem_tid = gv.value_type_id;
            uint64_t total_elems = 1ull;
            bool is_array_shape = false;
            while (elem_tid < cur_mod_->types.size() &&
                   cur_mod_->types[elem_tid].kind == TypeKind::Array &&
                   cur_mod_->types[elem_tid].count > 0u) {
                is_array_shape = true;
                total_elems *= cur_mod_->types[elem_tid].count;
                if (total_elems > 16384ull) break;
                elem_tid = cur_mod_->types[elem_tid].elem_type;
            }
            uint32_t nc = 1u, bs = 32u;
            bool fp = false;
            const uint32_t elem_bytes =
                (is_array_shape && total_elems >= 2ull && total_elems <= 16384ull &&
                 get_vec_info(elem_tid, nc, bs, fp) && bs >= 8u && nc <= 4u)
                    ? ((bs / 8u) * nc)
                    : 0u;
            const bool pow2_elem =
                (elem_bytes == 1u || elem_bytes == 2u || elem_bytes == 4u ||
                 elem_bytes == 8u || elem_bytes == 16u);
            bool pure_typed_uses =
                (pow2_elem && cur_fn_ != nullptr && dyn_tg_base_lcs_.empty() && inline_depth_ == 0u);
            if (pure_typed_uses) {
                /* Reject if any other function in the module references this TG global
                 * (e.g. an inlined callee or helper that could escape/alias it). */
                for (const auto &other_fn : cur_mod_->functions) {
                    if (&other_fn == cur_fn_) continue;
                    for (const auto &bb : other_fn.blocks) {
                        for (const auto &inst : bb.insts) {
                            for (uint32_t op : inst.operands) {
                                if (op == val_id) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            }
                            if (!pure_typed_uses) break;
                        }
                        if (!pure_typed_uses) break;
                    }
                    if (!pure_typed_uses) break;
                }
            }
            if (pure_typed_uses) {
                auto check_elem_shape = [&](uint32_t tid) -> bool {
                    uint32_t unc = 0u, ubs = 0u;
                    bool ufp = false;
                    return get_vec_info(tid, unc, ubs, ufp) &&
                           unc == nc && ubs == bs &&
                           cur_mod_->type_size_bytes(tid) == elem_bytes;
                };
                auto check_gep_strides = [&](const AirInst &gep) -> bool {
                    if (gep.operands.size() < 2u || gep.aux_type_id >= cur_mod_->types.size())
                        return false;
                    uint32_t cur_tid = gep.aux_type_id;
                    const uint32_t base_stride = cur_mod_->type_size_bytes(cur_tid);
                    if (base_stride == 0u || (base_stride % elem_bytes) != 0u)
                        return false;
                    for (size_t i = 2u; i < gep.operands.size(); ++i) {
                        if (cur_tid >= cur_mod_->types.size())
                            return false;
                        const AirType &ct = cur_mod_->types[cur_tid];
                        if (ct.kind == TypeKind::Array || ct.kind == TypeKind::Vector) {
                            cur_tid = ct.elem_type;
                            const uint32_t st = cur_mod_->type_size_bytes(cur_tid);
                            if (st == 0u || (st % elem_bytes) != 0u)
                                return false;
                        } else if (ct.kind == TypeKind::Struct) {
                            const AirConstant *fc =
                                cur_mod_->lookup_constant(cur_fn_, gep.operands[i]);
                            if (!fc || fc->kind != ValueKind::ConstInt ||
                                fc->int_val >= ct.fields.size())
                                return false;
                            const uint32_t foff =
                                cur_mod_->struct_field_offset(cur_tid, static_cast<size_t>(fc->int_val));
                            if ((foff % elem_bytes) != 0u)
                                return false;
                            cur_tid = ct.fields[static_cast<size_t>(fc->int_val)];
                        } else {
                            return false;
                        }
                    }
                    return true;
                };
                std::unordered_set<uint32_t> tracked_ptrs;
                tracked_ptrs.insert(val_id);
                bool grown = true;
                while (grown && pure_typed_uses) {
                    grown = false;
                    for (const auto &bb : cur_fn_->blocks) {
                        for (const auto &inst : bb.insts) {
                            bool uses_tracked = false;
                            for (uint32_t op : inst.operands) {
                                if (tracked_ptrs.count(op)) {
                                    uses_tracked = true;
                                    break;
                                }
                            }
                            if (!uses_tracked) continue;
                            if (inst.kind == InstKind::Gep) {
                                if (inst.operands.empty() || !tracked_ptrs.count(inst.operands[0]) ||
                                    !check_gep_strides(inst)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                                if (inst.value_id != 0u && tracked_ptrs.insert(inst.value_id).second) {
                                    grown = true;
                                }
                            } else if (inst.kind == InstKind::Load) {
                                if (!check_elem_shape(inst.type_id)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            } else if (inst.kind == InstKind::Store) {
                                /* AirInst::Store operand order is [ptr, val]. */
                                if (inst.operands.size() < 2u ||
                                    !tracked_ptrs.count(inst.operands[0]) ||
                                    tracked_ptrs.count(inst.operands[1])) {
                                    pure_typed_uses = false;
                                    break;
                                }
                                uint32_t vtid = 0u;
                                bool found_vtid = false;
                                if (const AirInst *vi = cur_fn_->get_inst(inst.operands[1])) {
                                    vtid = vi->type_id;
                                    found_vtid = true;
                                } else if (const AirConstant *vc = cur_mod_->lookup_constant(cur_fn_, inst.operands[1])) {
                                    vtid = vc->type_id;
                                    found_vtid = true;
                                } else {
                                    for (size_t ai = 0; ai < cur_fn_->arg_value_ids.size(); ++ai) {
                                        if (cur_fn_->arg_value_ids[ai] == inst.operands[1] &&
                                            ai < cur_fn_->arg_type_ids.size()) {
                                            vtid = cur_fn_->arg_type_ids[ai];
                                            found_vtid = true;
                                            break;
                                        }
                                    }
                                }
                                if (!found_vtid || !check_elem_shape(vtid)) {
                                    pure_typed_uses = false;
                                    break;
                                }
                            } else {
                                pure_typed_uses = false;
                                break;
                            }
                        }
                        if (!pure_typed_uses) break;
                    }
                }
                /* Reject if any ConstExprGep/ConstExprCast in module or function references a tracked ptr. */
                auto has_const_expr_ref = [&](const std::vector<AirConstant> &consts) -> bool {
                    for (const auto &c : consts) {
                        if (c.kind != ValueKind::ConstExprGep && c.kind != ValueKind::ConstExprCast)
                            continue;
                        for (uint32_t e : c.elems) {
                            if (tracked_ptrs.count(e))
                                return true;
                        }
                    }
                    return false;
                };
                if (pure_typed_uses &&
                    (has_const_expr_ref(cur_mod_->constants) ||
                     has_const_expr_ref(cur_fn_->local_constants))) {
                    pure_typed_uses = false;
                }
            }

            if (pure_typed_uses) {
                const glsl_type *arr_ty =
                    glsl_array_type(glsl_type_for(elem_tid), static_cast<unsigned>(total_elems), 0);
                nir_variable *svar = nir_variable_create(
                    b_.shader, nir_var_mem_shared, arr_ty,
                    gv.name.empty() ? "tg_arr" : gv.name.c_str());
                pr.shared_var = svar;
                pr.shared_elem_bytes = elem_bytes;
            } else {
                pr.shared_base = b_.shader->info.shared_size;
                const uint32_t sz = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
                b_.shader->info.shared_size = (b_.shader->info.shared_size + sz + 15u) & ~15u;
            }
            const_global_ptrs_[gkey] = pr;
            return pr;
        }
        // Materialize constant global initializer into local temp array so nir_opt_large_constants lifts it!
        PointerRef pr;
        pr.kind = PtrKind::ConstGlobalData;
        pr.pointee_tid = gv.value_type_id;
        pr.byte_offset = nir_imm_int(&b_, 0);
        const uint32_t total_bytes = std::max(4u, cur_mod_->type_size_bytes(gv.value_type_id));
        const uint32_t nwords = (total_bytes + 3u) / 4u;
        nir_variable *var = create_temp_var(glsl_array_type(glsl_uint_type(), nwords, 0), "cglob");
        pr.local_var = var;
        pr.local_elem_stride = 4;
        std::vector<uint32_t> words(nwords, 0);
        if (gv.init_val_id > 0) {
            const AirConstant *ic = cur_mod_->lookup_constant(nullptr, gv.init_val_id - 1u);
            if (!ic) {
                fail(NM_AIR_ERR_UNSUPPORTED_OPCODE, "global initializer value is missing");
                return pr;
            }
            flatten_const_to_words(*ic, words, 0);
            if (status_ != NM_AIR_OK) return pr;
            nir_cursor saved = b_.cursor;
            b_.cursor = nir_before_impl(b_.impl);
            for (uint32_t wi = 0; wi < nwords; ++wi) {
                nir_deref_instr *d = nir_build_deref_array_imm(&b_, nir_build_deref_var(&b_, var), wi);
                nir_store_deref(&b_, d, nir_imm_int(&b_, static_cast<int>(words[wi])), 1);
            }
            b_.cursor = saved;
        }
        const_global_shadow_[var] = std::move(words);
        const_global_ptrs_[gkey] = pr;
        return pr;
    }

void AirToNirLowerer::flatten_const_to_words(const AirConstant &c, std::vector<uint32_t> &words, uint32_t byte_off) const {
        if (c.kind == ValueKind::ConstNull || c.kind == ValueKind::ConstUndef || c.kind == ValueKind::ConstPoison) {
            return;
        }
        AirToNirLowerer *self = const_cast<AirToNirLowerer *>(this);
        auto report_failure = [&](const std::string &reason) {
            self->fail(NM_AIR_ERR_UNSUPPORTED_OPCODE,
                       "unsupported constant initializer expression: " + reason);
        };
        auto clear_range = [&](uint32_t off, uint32_t size) {
            for (uint32_t i = 0u; i < size; ++i) {
                const uint32_t bidx = off + i;
                if (bidx / 4u < words.size())
                    words[bidx / 4u] &= ~(0xFFu << ((bidx % 4u) * 8u));
            }
        };
        auto write_bytes = [&](uint32_t off, const void *src, size_t n) {
            clear_range(off, static_cast<uint32_t>(n));
            const uint8_t *bytes = static_cast<const uint8_t *>(src);
            for (size_t i = 0u; i < n; ++i) {
                const uint32_t bidx = off + static_cast<uint32_t>(i);
                words[bidx / 4u] |= static_cast<uint32_t>(bytes[i])
                                    << ((bidx % 4u) * 8u);
            }
        };
        const AirType &t = cur_mod_->types[c.type_id];
        if (c.kind == ValueKind::ConstInt || c.kind == ValueKind::ConstFloat) {
            const uint32_t sz = cur_mod_->type_size_bytes(c.type_id);
            clear_range(byte_off, sz);
            if (!flatten_const_expr(*cur_mod_, nullptr, c, byte_off, words, 0)) {
                clear_range(byte_off, sz);
                report_failure("scalar value could not be flattened");
            }
        } else if (c.kind == ValueKind::ConstDataSeq) {
            if (!flatten_const_expr(*cur_mod_, nullptr, c, byte_off, words, 0)) {
                report_failure("data sequence could not be flattened");
            }
        } else if (c.kind == ValueKind::ConstAggregate) {
            if (t.kind == TypeKind::Struct) {
                for (size_t i = 0; i < c.elems.size() && i < t.fields.size(); ++i) {
                    const uint32_t at = byte_off + cur_mod_->struct_field_offset(c.type_id, static_cast<uint32_t>(i));
                    /* The strings of an os_log object. */
                    std::string text;
                    if (const AirGlobalVar *gv = air_constant_base(*cur_mod_, c.elems[i]);
                        gv && module_logs() && air_string_constant(*cur_mod_, *gv, text)) {
                        const uint64_t key = air_log_key(text.data(), text.size());
                        write_bytes(at, &key, sizeof(key));
                        continue;
                    }
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    if (!ec || !flatten_const_expr(*cur_mod_, nullptr, *ec, at, words, 0)) {
                        const uint32_t fsz = cur_mod_->type_size_bytes(t.fields[i]);
                        clear_range(at, fsz);
                        report_failure("struct member could not be flattened");
                        return;
                    }
                }
            } else {
                const uint32_t esz = cur_mod_->type_size_bytes(t.elem_type);
                for (size_t i = 0; i < c.elems.size(); ++i) {
                    const AirConstant *ec = cur_mod_->lookup_constant(nullptr, c.elems[i]);
                    const uint32_t at = byte_off + static_cast<uint32_t>(i) * esz;
                    if (!ec || !flatten_const_expr(*cur_mod_, nullptr, *ec, at, words, 0)) {
                        clear_range(at, esz);
                        report_failure("aggregate member could not be flattened");
                        return;
                    }
                }
            }
        } else if (c.kind == ValueKind::ConstExprCast ||
                   c.kind == ValueKind::ConstExprBinOp) {
            const uint32_t sz = cur_mod_->type_size_bytes(c.type_id);
            clear_range(byte_off, sz);
            if (!flatten_const_expr(*cur_mod_, nullptr, c, byte_off, words, 0)) {
                clear_range(byte_off, sz);
                report_failure("constant expression could not be flattened");
            }
        } else {
            report_failure("unsupported constant value kind " +
                           std::to_string(static_cast<unsigned>(c.kind)));
        }
    }

AirVal AirToNirLowerer::get_val(const AirFunction &fn, const std::unordered_map<uint32_t, AirVal> &vals, uint32_t val_id) {
        if (auto it = vals.find(val_id); it != vals.end()) {
            return it->second;
        }
        if (const AirConstant *c = cur_mod_->lookup_constant(&fn, val_id)) {
            return materialize_constant(fn, *c);
        }
        if (const AirGlobalVar *gv = cur_mod_->lookup_global(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = gv->ptr_type_id;
            av.ptr = materialize_global_ptr(val_id, *gv);
            return av;
        }
        if (const AirFunction *f = cur_mod_->lookup_function(val_id)) {
            AirVal av;
            av.is_ptr = true;
            av.type_id = f->ptr_type_id;
            av.ptr.kind = PtrKind::FunctionRef;
            av.ptr.fn_ref_mod = cur_mod_;
            av.ptr.fn_ref = f;
            av.ptr.byte_offset = nir_imm_int(&b_, 0);
            return av;
        }
        return AirVal{};
    }

nir_def * AirToNirLowerer::load_func_constant(uint32_t fc_index, uint32_t dst_tid, nir_def *byte_offset) {
        auto it = cur_func_constants_->find(fc_index);
        uint32_t nc = 1, bs = 32;
        bool fp = false;
        get_vec_info(dst_tid, nc, bs, fp);
        const uint32_t cnt = std::min<uint32_t>(nc, 4u);
        if (it == cur_func_constants_->end()) {
            return nir_imm_zero(&b_, cnt, bs);
        }
        const NmAirFuncConstBinding &fb = it->second;
        const uint32_t elem_tid =
            (dst_tid < cur_mod_->types.size() && cur_mod_->types[dst_tid].kind == TypeKind::Vector)
                ? cur_mod_->types[dst_tid].elem_type
                : dst_tid;
        const bool is_half_elem =
            (elem_tid < cur_mod_->types.size() && cur_mod_->types[elem_tid].kind == TypeKind::Half);
        const uint32_t src_elem_sz = (bs == 1u) ? 1u : (is_half_elem ? 2u : std::max<uint32_t>(1u, bs / 8u));
        const size_t valid_bytes =
            (fb.size > 0 && fb.size <= sizeof(fb.data)) ? static_cast<size_t>(fb.size) : sizeof(fb.data);

        auto load_lane_at = [&](size_t off) -> nir_def * {
            if (bs == 1u) {
                const bool bv = (off < valid_bytes) && (fb.data[off] != 0);
                return nir_imm_bool(&b_, bv);
            }
            uint64_t raw = 0;
            if (off + src_elem_sz <= valid_bytes) {
                std::memcpy(&raw, fb.data + off, std::min<size_t>(src_elem_sz, 8u));
            }
            if (fp && is_half_elem) {
                return make_scalar_const_float(elem_tid, raw);
            }
            return nir_imm_intN_t(&b_, raw, bs);
        };

        if (!byte_offset || nir_src_is_const(nir_src_for_ssa(byte_offset))) {
            const size_t base_off =
                byte_offset ? static_cast<size_t>(nir_src_as_uint(nir_src_for_ssa(byte_offset))) : 0u;
            nir_def *lanes[4];
            for (uint32_t i = 0; i < cnt; ++i) {
                lanes[i] = load_lane_at(base_off + static_cast<size_t>(i) * src_elem_sz);
            }
            return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
        }

        nir_def *off32 = as_u32(byte_offset);
        auto load_dyn_lane = [&](nir_def *lane_off) -> nir_def * {
            nir_def *acc = load_lane_at(0u);
            for (size_t off = src_elem_sz; off + src_elem_sz <= valid_bytes; off += src_elem_sz) {
                nir_def *eq = nir_ieq_imm(&b_, lane_off, static_cast<int>(off));
                acc = nir_bcsel(&b_, eq, load_lane_at(off), acc);
            }
            return acc;
        };
        nir_def *lanes[4];
        for (uint32_t i = 0; i < cnt; ++i) {
            nir_def *lo = (i == 0u) ? off32 : nir_iadd_imm(&b_, off32, static_cast<int>(i * src_elem_sz));
            lanes[i] = load_dyn_lane(lo);
        }
        return (cnt == 1u) ? lanes[0] : nir_vec(&b_, lanes, cnt);
    }

} // namespace detail
#endif // NM_AIR_HAS_MESA
} // namespace nm::air
