// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace cpplink {

// The one instruction, asked for by name. `std::bitset<64>::count()` does not
// lower to it here -- it leaves a call to the generic bit-iterator count in the
// binary, which a profile of the scoring loop finds among the hot leaves. MSVC's
// `__popcnt64` emits the instruction with no fallback, so an x64 build assumes
// POPCNT, which every processor Windows 11 runs on has; gcc and clang substitute
// a bit-trick sequence where the target lacks it.
inline int PopCount(uint64_t value) {
#if defined(_MSC_VER) && defined(_M_ARM64)
    return static_cast<int>(_CountOneBits64(value));
#elif defined(_MSC_VER)
    return static_cast<int>(__popcnt64(value));
#else
    return __builtin_popcountll(value);
#endif
}

}  // namespace cpplink
