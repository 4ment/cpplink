// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

// The pair ceiling and the earlier-source predicate as one function, read by three
// compilers: the host's, which is how the tests run it anywhere, Metal's and CUDA's.
// It keeps to the subset they share: no standard library, no double, no virtual call,
// and every pointer naming the memory it points into.
//
// It is `PairCeiling::AddBest` for one pair at a time out of a row's packed record,
// and is held to the same contract: it may admit a pair the exact bound refuses and
// never the reverse.
//
// A GPU never reads the model out of tables. `GpuProgram` writes the model as
// constants ahead of this text and the two are compiled together when a run starts,
// so every loop over levels unrolls and every switch over shapes is settled. That is
// worth eight times the speed, and is why the loops carry GPU_UNROLL.

#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define GPU_FN inline
#define GPU_MEM device
#define GPU_ARG constant
#define GPU_OWN thread
#define GPU_COUNTER device metal::atomic_uint
#define GPU_UNROLL _Pragma("clang loop unroll(full)")
#define GPU_POPCOUNT(x) metal::popcount(x)
#define GPU_FLOAT(x) as_type<float>(x)
#define GPU_FAR __attribute__((noinline))
#define GPU_BITS(x) static_cast<uint32_t>(metal::popcount(x))
#define GPU_SIN(x) metal::precise::sin(x)
#define GPU_COS(x) metal::precise::cos(x)
#define GPU_SQRT(x) metal::precise::sqrt(x)
#define GPU_ADD(to, by) \
    metal::atomic_fetch_add_explicit(to, by, metal::memory_order_relaxed)
#elif defined(__CUDACC_RTC__)
#define GPU_FN __device__ __forceinline__
#define GPU_MEM
#define GPU_ARG
#define GPU_OWN
#define GPU_COUNTER unsigned int
#define GPU_UNROLL _Pragma("unroll")
#define GPU_POPCOUNT(x) static_cast<uint32_t>(__popc(x))
#define GPU_FLOAT(x) __uint_as_float(x)
#define GPU_FAR __device__ __noinline__
#define GPU_BITS(x) static_cast<uint32_t>(__popcll(x))
#define GPU_SIN(x) sinf(x)
#define GPU_COS(x) cosf(x)
#define GPU_SQRT(x) sqrtf(x)
#define GPU_ADD(to, by) atomicAdd(to, by)
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;  // NOLINT(runtime/int)
#else
#include <cmath>
#include <cstdint>
#include <cstring>

#include "cpplink/popcount.hpp"
#define GPU_FN inline
#define GPU_MEM
#define GPU_ARG
#define GPU_OWN
#define GPU_COUNTER uint32_t
#define GPU_UNROLL
#define GPU_POPCOUNT(x) static_cast<uint32_t>(::cpplink::PopCount(x))
#define GPU_FLOAT(x) ::cpplink::GpuFloat(x)
#define GPU_FAR inline
#define GPU_BITS(x) static_cast<uint32_t>(::cpplink::PopCount(x))
#define GPU_SIN(x) std::sin(x)
#define GPU_COS(x) std::cos(x)
#define GPU_SQRT(x) std::sqrt(x)
#define GPU_ADD(to, by) ::cpplink::GpuAdd(to, by)
#endif

namespace cpplink {

#if !defined(__METAL_VERSION__) && !defined(__CUDACC_RTC__)
inline float GpuFloat(uint32_t bits) {
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
// The host device runs one lane after another, so this needs no atomic.
inline uint32_t GpuAdd(uint32_t* to, uint32_t by) {
    const uint32_t before = *to;
    *to += by;
    return before;
}
#endif

// A missing value id, blocking key or rank.
#define GPU_NONE 0xFFFFFFFFu
// The rows on the left of one job, one per lane, and the most on its right.
#define GPU_LANES 32u
#define GPU_PARTNERS 256u

// What a comparison reads of a row, as words at `GpuComparison::offset`.
#define GPU_SHAPE_ANYTHING 0u      // no probe: worth its best to every pair
#define GPU_SHAPE_STRING 1u        // id, mask low, mask high, length
#define GPU_SHAPE_MEMBERS 2u       // the same, then alias id, first element, elements
#define GPU_SHAPE_STRINGS 3u       // the four words for every column the levels name
#define GPU_SHAPE_PARTIAL_DATE 4u  // date, digits, first further date, further dates
#define GPU_SHAPE_DATE 5u          // days
#define GPU_SHAPE_SAME 6u          // one id or truth value, equal or not
#define GPU_SHAPE_COORDINATES 7u   // latitude as a float, 1 where missing
#define GPU_SHAPE_SET 8u           // size, hash low, hash high

#define GPU_STEP_EXACT 1u
#define GPU_STEP_JARO 2u
#define GPU_STEP_EDITS 3u
#define GPU_STEP_MEMBER_JARO 4u
#define GPU_STEP_MEMBER_EDITS 5u
#define GPU_STEP_WITHIN 6u  // days apart, or degrees
#define GPU_STEP_OVERLAP 7u
#define GPU_STEP_JACCARD 8u

#define GPU_SOURCE_KEYED 0u
#define GPU_SOURCE_RANKED 1u

// One level of a comparison that a cheap test can admit.
struct GpuStep {
    uint32_t kind;
    uint32_t column;  // the word its string starts at, from the comparison's offset
    uint32_t whole;   // the most edits, or days
    float limit;      // the Jaro cut, degrees, or the set threshold
    float value;
};

struct GpuComparison {
    uint32_t shape;
    uint32_t offset;
    uint32_t elements;  // where its lists start in the element pool, in elements
    uint32_t columns;   // string columns, for GPU_SHAPE_STRINGS
    uint32_t steps;     // the scalar levels: first and one past the last
    uint32_t steps_end;
    uint32_t members;  // the fuzzy membership levels
    uint32_t members_end;
    float missing;
    float equal;
    float otherwise;
    float member;
    float widest;
    float bar;  // what the total must reach after this comparison
    float full;
    float typo;
    float month;
    float year;
};

struct GpuSource {
    uint32_t kind;
    uint32_t window;
};

// The record ends with the input it came from, where that matters, and then a word for
// every source but the last.
struct GpuParams {
    uint32_t stride;       // words a row
    uint32_t comparisons;  // in the order they are asked
    uint32_t keys;         // the word the sources' keys and ranks start at
    uint32_t earlier;      // sources ahead of the one being walked
    uint32_t dataset;      // the word the input is named in
    uint32_t cross;        // 1 where a pair must cross the inputs
    uint32_t window;       // partners a row has in a sorted order, or 0 for a group
    uint32_t capacity;     // pairs the output holds
    float base;
};

// Up to GPU_LANES rows against up to GPU_PARTNERS later ones, as positions in the
// order being walked.
struct GpuJob {
    uint32_t left;
    uint32_t lefts;
    uint32_t right;
    uint32_t rights;
};

struct GpuPair {
    uint32_t a;
    uint32_t b;
};

// The model's constants go here: see `GpuProgram`.
// GPU_MODEL

GPU_FN uint32_t GpuMax(uint32_t x, uint32_t y) { return x > y ? x : y; }
GPU_FN uint32_t GpuMin(uint32_t x, uint32_t y) { return x < y ? x : y; }
GPU_FN float GpuRaise(float x, float y) { return x > y ? x : y; }
GPU_FN uint32_t GpuApart(uint32_t x, uint32_t y) { return x > y ? x - y : y - x; }

// The most characters two values could match and the fewest edits between them.
struct GpuReach {
    float matches;
    float lengths;  // |a| + |b|
    float area;     // |a| |b|
    uint32_t edits;
};

// Both read a value as its mask and length, at words 1 to 3 of a string.
template <typename A, typename B>
GPU_FN GpuReach GpuReachOf(A a, B b) {
    const uint32_t here = GPU_POPCOUNT(a[1] & ~b[1]) + GPU_POPCOUNT(a[2] & ~b[2]);
    const uint32_t there = GPU_POPCOUNT(b[1] & ~a[1]) + GPU_POPCOUNT(b[2] & ~a[2]);
    GpuReach reach;
    // A mask holds no more characters than its value does.
    reach.matches = static_cast<float>(GpuMin(a[3] - here, b[3] - there));
    reach.lengths = static_cast<float>(a[3]) + static_cast<float>(b[3]);
    reach.area = static_cast<float>(a[3]) * static_cast<float>(b[3]);
    reach.edits = GpuMax(GpuApart(a[3], b[3]), GpuMax(here, there));
    return reach;
}

GPU_FN bool GpuAdmits(GPU_ARG const GpuStep* step, GpuReach reach) {
    if (step->kind == GPU_STEP_JARO || step->kind == GPU_STEP_MEMBER_JARO) {
        // Strictly, so that an empty value, which matches nothing, is not admitted by
        // both sides being zero; the limit's slack is far wider than the difference.
        return step->limit <= 0.0F ||
               reach.matches * reach.lengths > step->limit * reach.area;
    }
    return reach.edits <= step->whole;
}

// The levels that look a value up in the other row's list.
template <typename A, typename B>
GPU_FN float GpuMembers(GPU_ARG const GpuComparison* c, GPU_ARG const GpuStep* steps,
                        GPU_MEM const uint32_t* elements, A value, B list, float best) {
    if (value[0] == GPU_NONE) return best;
    for (uint32_t e = 0; e < list[6]; ++e) {
        GPU_MEM const uint32_t* element =
            elements + 4 * (static_cast<uint64_t>(c->elements) + list[5] + e);
        if (element[0] == value[4]) best = GpuRaise(best, c->member);
        if (c->members == c->members_end) continue;
        const GpuReach reach = GpuReachOf(value, element);
        GPU_UNROLL
        for (uint32_t s = c->members; s < c->members_end; ++s) {
            if (GpuAdmits(steps + s, reach)) best = GpuRaise(best, steps[s].value);
        }
    }
    return best;
}

// What two dates answer, as the bits of `PartialDateMatches`. Each comes with its digits,
// four bits apiece.
#define GPU_DATE_FULL 1u
#define GPU_DATE_TYPO 2u
#define GPU_DATE_MONTH 4u
#define GPU_DATE_YEAR 8u
GPU_FN uint32_t GpuDateMatch(uint32_t x, uint32_t x_digits, uint32_t y,
                             uint32_t y_digits) {
    if (x == 0 || y == 0) return 0;
    const uint32_t x_day = x & 31u;
    const uint32_t y_day = y & 31u;
    const uint32_t x_month = (x >> 5u) & 15u;
    const uint32_t y_month = (y >> 5u) & 15u;
    const bool same_year = (x >> 9u) == (y >> 9u);
    if (x_day != 0 && y_day != 0 && x_month != 0 && y_month != 0) {
        if (x == y) return GPU_DATE_FULL;
        const uint32_t differ = x_digits ^ y_digits;
        const uint32_t wrong =
            (differ | (differ >> 1u) | (differ >> 2u) | (differ >> 3u)) & 0x11111111u;
        const uint32_t pair = wrong & (wrong >> 4u);
        const bool one = (wrong & (wrong - 1u)) == 0;
        // One pair of neighbours, each where the other was.
        const uint32_t moved =
            (x_digits ^ (y_digits >> 4u)) | ((x_digits >> 4u) ^ y_digits);
        const bool swapped = pair != 0 && (pair & (pair - 1u)) == 0 &&
                             wrong == pair * 17u && (moved & (pair * 15u)) == 0;
        const bool turned = same_year && x_day == y_month && x_month == y_day;
        return one || swapped || turned ? GPU_DATE_TYPO : 0u;
    }
    if (!same_year || (x_month != y_month && x_month != 0 && y_month != 0) ||
        (x_day != y_day && x_day != 0 && y_day != 0)) {
        return 0;
    }
    return x_month != 0 && y_month != 0 ? GPU_DATE_MONTH | GPU_DATE_YEAR : GPU_DATE_YEAR;
}

// What that is worth: `WorthOf` in pair_ceiling_batch.cpp.
GPU_FN float GpuDates(GPU_ARG const GpuComparison* c, uint32_t x, uint32_t x_digits,
                      uint32_t y, uint32_t y_digits) {
    const uint32_t match = GpuDateMatch(x, x_digits, y, y_digits);
    if (match == GPU_DATE_FULL) return c->full;
    if (match == GPU_DATE_TYPO) return c->typo;
    if (match == GPU_DATE_YEAR) return c->year;
    return match == 0 ? c->otherwise : c->month;
}

template <typename A, typename B>
GPU_FN float GpuPartialDates(GPU_ARG const GpuComparison* c,
                             GPU_MEM const uint32_t* elements, A a, B b) {
    // A row with no date at all is missing; one whose value is no date is not.
    if (a[3] == GPU_NONE || b[3] == GPU_NONE) return c->missing;
    float best = GpuDates(c, a[0], a[1], b[0], b[1]);
    if ((a[3] | b[3]) == 0) return best;
    GPU_MEM const uint32_t* more = elements + 4 * static_cast<uint64_t>(c->elements);
    for (uint32_t i = 0; i <= a[3]; ++i) {
        uint32_t x = a[0];
        uint32_t x_digits = a[1];
        if (i != 0) {
            x = more[4 * (static_cast<uint64_t>(a[2]) + i)];
            x_digits = more[4 * (static_cast<uint64_t>(a[2]) + i) + 1];
        }
        for (uint32_t j = i == 0 ? 1 : 0; j <= b[3]; ++j) {
            uint32_t y = b[0];
            uint32_t y_digits = b[1];
            if (j != 0) {
                y = more[4 * (static_cast<uint64_t>(b[2]) + j)];
                y_digits = more[4 * (static_cast<uint64_t>(b[2]) + j) + 1];
            }
            best = GpuRaise(best, GpuDates(c, x, x_digits, y, y_digits));
        }
    }
    return best;
}

// The most one comparison could be worth to a pair.
template <typename A, typename B>
GPU_FN float GpuBest(GPU_ARG const GpuComparison* c, GPU_ARG const GpuStep* steps,
                     GPU_MEM const uint32_t* elements, A a, B b) {
    switch (c->shape) {
        case GPU_SHAPE_STRING:
        case GPU_SHAPE_MEMBERS: {
            const bool lists = c->shape == GPU_SHAPE_MEMBERS;
            float best = c->otherwise;
            if (a[0] == GPU_NONE || b[0] == GPU_NONE) {
                if (!lists || (a[0] == GPU_NONE && a[6] == 0) ||
                    (b[0] == GPU_NONE && b[6] == 0)) {
                    return c->missing;
                }
            } else if (a[0] == b[0]) {
                best = c->equal;
            } else if (c->steps != c->steps_end) {
                const GpuReach reach = GpuReachOf(a, b);
                GPU_UNROLL
                for (uint32_t s = c->steps; s < c->steps_end; ++s) {
                    if (GpuAdmits(steps + s, reach)) {
                        best = steps[s].value;
                        break;
                    }
                }
            }
            if (!lists) return best;
            best = GpuMembers(c, steps, elements, a, b, best);
            return GpuMembers(c, steps, elements, b, a, best);
        }
        case GPU_SHAPE_STRINGS: {
            for (uint32_t s = 0; s < c->columns; ++s) {
                if (a[4 * s] == GPU_NONE || b[4 * s] == GPU_NONE) return c->missing;
            }
            float best = -3.4e38F;
            GPU_UNROLL
            for (uint32_t s = c->steps; s < c->steps_end; ++s) {
                const A x = a + steps[s].column;
                const B y = b + steps[s].column;
                // A level certain to fire ends the walk; only those above it, which
                // might have fired first, can be worth more.
                if (x[0] == y[0]) return GpuRaise(best, steps[s].value);
                if (steps[s].kind != GPU_STEP_EXACT &&
                    GpuAdmits(steps + s, GpuReachOf(x, y))) {
                    best = GpuRaise(best, steps[s].value);
                }
            }
            return GpuRaise(best, c->otherwise);
        }
        case GPU_SHAPE_PARTIAL_DATE:
            return GpuPartialDates(c, elements, a, b);
        case GPU_SHAPE_DATE: {
            if (a[0] == GPU_NONE || b[0] == GPU_NONE) return c->missing;
            const uint32_t apart = GpuApart(a[0], b[0]);
            GPU_UNROLL
            for (uint32_t s = c->steps; s < c->steps_end; ++s) {
                if (apart <= steps[s].whole) return steps[s].value;
            }
            return c->otherwise;
        }
        case GPU_SHAPE_SAME:
            if (a[0] == GPU_NONE || b[0] == GPU_NONE) return c->missing;
            return a[0] == b[0] ? c->equal : c->otherwise;
        case GPU_SHAPE_COORDINATES: {
            if ((a[1] | b[1]) != 0) return c->missing;
            const float gap = GPU_FLOAT(a[0]) - GPU_FLOAT(b[0]);
            const float apart = gap < 0.0F ? -gap : gap;
            GPU_UNROLL
            for (uint32_t s = c->steps; s < c->steps_end; ++s) {
                if (apart <= steps[s].limit) return steps[s].value;
            }
            return c->otherwise;
        }
        case GPU_SHAPE_SET: {
            if (a[0] == 0 || b[0] == 0) return c->missing;
            const auto few = static_cast<float>(GpuMin(a[0], b[0]));
            const auto many = static_cast<float>(GpuMax(a[0], b[0]));
            float best = c->otherwise;
            GPU_UNROLL
            for (uint32_t s = c->steps; s < c->steps_end; ++s) {
                const uint32_t kind = steps[s].kind;
                const float limit = steps[s].limit;
                bool admits = a[1] == b[1] && a[2] == b[2];
                if (kind == GPU_STEP_OVERLAP) admits = few >= limit;
                if (kind == GPU_STEP_JACCARD) admits = few >= limit * many * 0.99999F;
                if (admits) best = GpuRaise(best, steps[s].value);
            }
            return best;
        }
        default:
            return c->widest;
    }
}

// Whether this source is the one to produce the pair.
template <typename A, typename B>
GPU_FN bool GpuWanted(GPU_ARG const GpuParams* params, GPU_ARG const GpuSource* sources,
                      A a, B b) {
#ifdef GPU_KEYS
    const uint32_t dataset = GPU_STRIDE - GPU_KEYS - 1u;
#else
    const uint32_t dataset = params->dataset;
#endif
    if (params->cross != 0 && a[dataset] == b[dataset]) return false;
#ifdef GPU_KEYS
    // A constant count and constant places, so that the record stays in registers.
    GPU_UNROLL
    for (uint32_t s = 0; s < GPU_KEYS; ++s) {
        if (s >= params->earlier) break;
        const uint32_t x = a[GPU_STRIDE - GPU_KEYS + s];
        const uint32_t y = b[GPU_STRIDE - GPU_KEYS + s];
#else
    for (uint32_t s = 0; s < params->earlier; ++s) {
        const uint32_t x = a[params->keys + s];
        const uint32_t y = b[params->keys + s];
#endif
        if (x == GPU_NONE || y == GPU_NONE) continue;
        if (sources[s].kind == GPU_SOURCE_KEYED ? x == y
                                                : GpuApart(x, y) <= sources[s].window) {
            return false;
        }
    }
    return true;
}

// Whether the pair's ceiling reaches the bar.
template <typename A, typename B>
GPU_FN bool GpuReaches(GPU_ARG const GpuParams* params,
                       GPU_ARG const GpuComparison* comparisons,
                       GPU_ARG const GpuStep* steps, GPU_MEM const uint32_t* elements,
                       A a, B b) {
    float total = params->base;
#ifdef GPU_ASK
    GPU_ASK
#else
    for (uint32_t c = 0; c < params->comparisons; ++c) {
        GPU_ARG const GpuComparison* comparison = comparisons + c;
        total += GpuBest(comparison, steps, elements, a + comparison->offset,
                         b + comparison->offset);
        if (total < comparison->bar) return false;
    }
#endif
    return true;
}

// One lane of one job: a row against a run of later ones. `counters` is the pairs
// looked at and the pairs kept; past `capacity` a pair is counted and not written,
// and the caller asks again for less at a time.
GPU_FN void GpuLane(GPU_ARG const GpuParams* params, GPU_ARG const GpuSource* sources,
                    GPU_ARG const GpuComparison* comparisons,
                    GPU_ARG const GpuStep* steps, GPU_MEM const uint32_t* records,
                    GPU_MEM const uint32_t* elements, GPU_MEM const uint32_t* order,
                    GPU_MEM const GpuJob* job, uint32_t lane, GPU_COUNTER* counters,
                    GPU_MEM GpuPair* pairs) {
    if (lane >= job->lefts) return;
    const uint32_t i = job->left + lane;
    const uint32_t row = order[i];
    GPU_MEM const uint32_t* mine = records + static_cast<uint64_t>(row) * params->stride;
#ifdef GPU_STRIDE
    // Into registers: the lanes' own records are as many places in memory, and reading
    // them again for every partner costs more than everything else here.
    uint32_t own[GPU_STRIDE];
    GPU_UNROLL
    for (uint32_t w = 0; w < GPU_STRIDE; ++w) own[w] = mine[w];
    GPU_OWN const uint32_t* a = own;
#else
    GPU_MEM const uint32_t* a = mine;
#endif
    uint32_t wanted = 0;
    for (uint32_t n = 0; n < job->rights; ++n) {
        // Every lane takes the same partner at the same time, so its record is read
        // from memory once for all of them.
        const uint32_t j = job->right + n;
        if (j <= i || (params->window != 0 && j - i > params->window)) continue;
        const uint32_t partner = order[j];
        GPU_MEM const uint32_t* b =
            records + static_cast<uint64_t>(partner) * params->stride;
        if (!GpuWanted(params, sources, a, b)) continue;
        ++wanted;
        if (!GpuReaches(params, comparisons, steps, elements, a, b)) continue;
        const uint32_t at = GPU_ADD(counters + 1, 1u);
        if (at < params->capacity) {
            pairs[at].a = row;
            pairs[at].b = partner;
        }
    }
    if (wanted != 0) GPU_ADD(counters, wanted);
}

}  // namespace cpplink
