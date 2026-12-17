// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

// The match weight of a pair the bound let through, read by the same three compilers as
// gpu_kernel.hpp and held to the same subset. A device is handed the two texts joined.
//
// It is `ComparisonSet::Evaluate` and `Scorer::Weight` for one pair: the strings are
// compared, the first level that fires is the one the pair gets, and the weights and
// the term-frequency moves are added up. It decides in single precision, which is all
// every device has, so it decides only what single precision can settle: a similarity
// or a weight too close to a threshold to call comes back marked unsure, and the host
// works that pair out from the start. Nothing is ever decided here that the host would
// have decided otherwise.

#if !defined(__METAL_VERSION__) && !defined(__CUDACC_RTC__)
#include "cpplink/gpu_kernel.hpp"
#endif

namespace cpplink {

// What a level asks, in the schema's order.
#define GPU_LEVEL_ELSE 0u
#define GPU_LEVEL_NULL 1u
#define GPU_LEVEL_SAME 2u          // one value id, day or truth value, equal
#define GPU_LEVEL_EDITS 3u         // at most `whole` edits apart
#define GPU_LEVEL_JARO 4u          // at least `limit` alike
#define GPU_LEVEL_MEMBER 5u        // either row's value is in the other's list
#define GPU_LEVEL_MEMBER_EDITS 6u  // or is that close to an element of it
#define GPU_LEVEL_MEMBER_JARO 7u
#define GPU_LEVEL_LIST_EDITS 8u  // some element of each list is that close
#define GPU_LEVEL_LIST_JARO 9u
#define GPU_LEVEL_LIST_SAME 10u
#define GPU_LEVEL_LIST_OVERLAP 11u  // at least `whole` elements shared
#define GPU_LEVEL_LIST_JACCARD 12u  // at least as many as a table says
#define GPU_LEVEL_PARTIAL_DATE 13u  // the bit `whole` of `GpuDateMatch`
#define GPU_LEVEL_DAYS 14u          // at most `whole` days apart
#define GPU_LEVEL_DAYS_FORWARD 15u  // and the later input's no earlier
#define GPU_LEVEL_NUMBER_SAME 16u
#define GPU_LEVEL_NUMBER_WITHIN 17u
#define GPU_LEVEL_PERCENT_WITHIN 18u
#define GPU_LEVEL_DISTANCE 19u  // `limit` is the haversine of the distance
#define GPU_LEVEL_HOST 20u      // not asked here: the pair goes back

// When a comparison has nothing to compare.
#define GPU_NULL_STRINGS 0u  // any of its strings is missing
#define GPU_NULL_MEMBERS 1u  // neither a value nor a list
#define GPU_NULL_LIST 2u
#define GPU_NULL_WORD 3u  // its first word is missing
#define GPU_NULL_DATES 4u

#define GPU_MOVE_NONE 0u
#define GPU_MOVE_VALUE 1u  // the value both rows hold
#define GPU_MOVE_BOTH 2u   // half from each row's value

// The longest string compared here, in characters and in words.
#define GPU_TEXT 64u
#define GPU_TEXT_WORDS 16u
// The largest union of two lists a Jaccard table covers.
#define GPU_JACCARD 255u

// Places are in words from the start of the pool.
struct GpuLevel {
    uint32_t kind;
    uint32_t column;  // the word its value is at, from the comparison's offset
    uint32_t whole;
    float limit;
    float cut;    // a Jaro limit as the bound reads it
    float value;  // bits
    float high;   // and the most its term-frequency move could add
    uint32_t move;
    uint32_t origin;       // the value the moves start from
    uint64_t moves;        // by value, as floats
    uint64_t starts;       // by value id, where its text is
    uint64_t list_starts;  // the same of the list's values
    uint64_t table;        // elements to share, by size of the union
};

struct GpuQuestion {
    uint32_t record;  // 1 where its words are in the record the bound reads
    uint32_t offset;
    uint32_t nulls;
    uint32_t strings;  // how many it reads, and the words from one to the next
    uint32_t stride;
    uint32_t screened;  // 1 where a string's id is followed by its mask and length
    uint32_t alias;     // the value's id among the list's
    uint32_t cell;      // the list's first element and how many there are
    uint32_t dates;     // date, digits, first further date, further dates
    uint32_t elements;  // where its lists start in the element pool, where screened
    uint32_t shift;
    uint32_t levels;
    uint32_t levels_end;
    uint64_t ids;  // the lists' value ids, where not screened
    float bar;     // under this after the comparison and no weight can be reached
};

// A two-way correction, by the levels two comparisons land on.
struct GpuTerm {
    uint32_t left_shift;
    uint32_t left_mask;
    uint32_t right_shift;
    uint32_t right_mask;
    uint32_t right_levels;
    uint64_t bits;
};

struct GpuScoring {
    uint32_t stride;  // words a row has in the pool
    uint32_t terms;
    uint64_t texts;
    float base;
    float drop;    // a pattern whose best is under this is dropped
    float settle;  // and one whose best is under this is too close to call
    float under;   // a weight under this is under the threshold
};

// What a pair the host has to see came to. Without `sure` the pattern is not known.
struct GpuScored {
    uint32_t a;
    uint32_t b;
    uint32_t gamma;
    uint32_t sure;
};

// GPU_SCORING

struct GpuText {
    uint32_t length;
    uint32_t words[GPU_TEXT_WORDS];  // past the end of the value, zero
};

GPU_FN uint32_t GpuLetter(GPU_OWN const GpuText* text, uint32_t at) {
    return (text->words[at >> 2u] >> (8u * (at & 3u))) & 255u;
}

// A text too long to compare here comes with its length alone.
GPU_FN void GpuRead(GPU_MEM const uint32_t* pool, uint64_t texts, uint64_t starts,
                    uint32_t id, GPU_OWN GpuText* text) {
    GPU_MEM const uint32_t* from = pool + texts + pool[starts + id];
    text->length = from[0];
    const uint32_t words = from[0] > GPU_TEXT ? 0u : (from[0] + 3u) / 4u;
    for (uint32_t w = 0; w < words; ++w) text->words[w] = from[w + 1];
    for (uint32_t w = words; w < GPU_TEXT_WORDS; ++w) text->words[w] = 0;
}

// Where in `text` the letter is, four positions at a time.
GPU_FN uint64_t GpuPlaces(GPU_OWN const GpuText* text, uint32_t words, uint32_t letter) {
    const uint32_t splat = letter * 0x01010101u;
    uint64_t places = 0;
    for (uint32_t w = 0; w < words; ++w) {
        const uint32_t differ = text->words[w] ^ splat;
        const uint32_t equal =
            ~(((differ & 0x7f7f7f7fu) + 0x7f7f7f7fu) | differ | 0x7f7f7f7fu);
        const uint32_t four = (((equal >> 7u) * 0x01020408u) >> 24u) & 15u;
        places |= static_cast<uint64_t>(four) << (4u * w);
    }
    return places;
}

// The place of the lowest bit set, of which there must be one.
GPU_FN uint32_t GpuLowest(uint64_t x) { return GPU_BITS((x & (~x + 1u)) - 1u); }

// `JaroWinkler`, for two values that fit; below zero where it cannot say.
GPU_FAR float GpuJaro(GPU_OWN const GpuText* a, GPU_OWN const GpuText* b) {
    const uint32_t n = a->length;
    const uint32_t m = b->length;
    if (n == 0 || m == 0) return n == m ? 1.0F : 0.0F;
    const uint32_t middle = GpuMax(n, m) / 2u;
    const uint32_t reach = middle > 0 ? middle - 1u : 0u;
    const uint32_t words = (m + 3u) / 4u;
    const uint64_t one = 1u;
    uint64_t taken = 0;
    uint64_t claimed = 0;
    uint32_t matches = 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t lo = i > reach ? i - reach : 0u;
        if (lo >= m) break;
        const uint32_t span = GpuMin(i + reach + 1u, m) - lo;
        const uint64_t window = ((one << span) - 1u) << lo;  // 63 wide at the most
        const uint64_t open = GpuPlaces(b, words, GpuLetter(a, i)) & window & ~taken;
        if (open == 0) continue;
        taken |= open & (~open + 1u);
        claimed |= one << i;
        ++matches;
    }
    if (matches == 0) return 0.0F;
    uint32_t moved = 0;
    for (uint32_t k = 0; k < matches; ++k) {
        if (GpuLetter(a, GpuLowest(claimed)) != GpuLetter(b, GpuLowest(taken))) ++moved;
        claimed &= claimed - 1u;
        taken &= taken - 1u;
    }
    const uint32_t turned = moved / 2u;
    const auto matched = static_cast<float>(matches);
    const float jaro =
        (matched / static_cast<float>(n) + matched / static_cast<float>(m) +
         (matched - static_cast<float>(turned)) / matched) /
        3.0F;
    // The prefix starts to count at 0.7, and the two sides of that are not near.
    if (jaro > 0.69999F && jaro < 0.70001F) return -1.0F;
    if (jaro < 0.7F) return jaro;
    uint32_t prefix = 0;
    const uint32_t most = GpuMin(GpuMin(n, m), 4u);
    while (prefix < most && GpuLetter(a, prefix) == GpuLetter(b, prefix)) ++prefix;
    return jaro + static_cast<float>(prefix) * 0.1F * (1.0F - jaro);
}

// `MyersDistance`, for two values that fit.
GPU_FAR uint32_t GpuEdits(GPU_OWN const GpuText* a, GPU_OWN const GpuText* b) {
    const bool turned = a->length > b->length;
    GPU_OWN const GpuText* pattern = turned ? b : a;
    GPU_OWN const GpuText* text = turned ? a : b;
    const uint32_t m = pattern->length;
    if (m == 0) return text->length;
    const uint32_t words = (m + 3u) / 4u;
    const uint64_t one = 1u;
    const uint64_t top = one << (m - 1u);
    uint64_t vp = ~(one - one);
    uint64_t vn = 0;
    uint32_t score = m;
    for (uint32_t i = 0; i < text->length; ++i) {
        const uint64_t eq = GpuPlaces(pattern, words, GpuLetter(text, i));
        const uint64_t xv = eq | vn;
        const uint64_t xh = (((eq & vp) + vp) ^ vp) | eq;
        uint64_t ph = vn | ~(xh | vp);
        uint64_t mh = vp & xh;
        if ((ph & top) != 0) ++score;
        if ((mh & top) != 0) --score;
        ph = (ph << 1u) | 1u;
        mh <<= 1u;
        vp = mh | ~(xv | ph);
        vn = ph & xv;
    }
    return score;
}

// What a level says of a pair.
#define GPU_NO 0u
#define GPU_YES 1u
#define GPU_UNSURE 2u

// `x` against a limit, where the two are known to within `margin`. Not a number is
// neither over nor under.
GPU_FN uint32_t GpuAtMost(float x, float limit, float margin) {
    if (x > limit + margin) return GPU_NO;
    return x < limit - margin ? GPU_YES : GPU_UNSURE;
}

GPU_FN uint32_t GpuAlike(float similarity, float limit) {
    if (similarity < 0.0F) return GPU_UNSURE;
    return GpuAtMost(-similarity, -limit, 1.0e-5F);
}

// Whether two different texts are as close as an edits or a Jaro level asks.
GPU_FN uint32_t GpuClose(bool jaro, GPU_ARG const GpuLevel* level,
                         GPU_OWN const GpuText* x, GPU_OWN const GpuText* y) {
    if (!jaro && GpuApart(x->length, y->length) > level->whole) return GPU_NO;
    if (x->length > GPU_TEXT || y->length > GPU_TEXT) return GPU_UNSURE;
    if (jaro) return GpuAlike(GpuJaro(x, y), level->limit);
    return GpuEdits(x, y) <= level->whole ? GPU_YES : GPU_NO;
}

// Whether the signatures of two strings leave the level possible.
GPU_FN bool GpuMaybe(bool jaro, GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* x,
                     GPU_MEM const uint32_t* y) {
    const GpuReach reach = GpuReachOf(x, y);
    if (!jaro) return reach.edits <= level->whole;
    return level->cut <= 0.0F || reach.matches * reach.lengths > level->cut * reach.area;
}

// One row's value against the other's list: in it, or with `fuzzy` close to an element.
GPU_FN uint32_t GpuInList(GPU_ARG const GpuScoring* g, GPU_ARG const GpuQuestion* q,
                          GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* pool,
                          GPU_MEM const uint32_t* elements, GPU_MEM const uint32_t* value,
                          GPU_MEM const uint32_t* list, bool fuzzy, bool jaro) {
    if (value[0] == GPU_NONE) return GPU_NO;
    const uint32_t step = q->screened != 0 ? 4u : 1u;
    GPU_MEM const uint32_t* first =
        q->screened != 0
            ? elements + 4u * (static_cast<uint64_t>(q->elements) + list[q->cell])
            : pool + q->ids + list[q->cell];
    const uint32_t count = list[q->cell + 1u];
    for (uint32_t e = 0; e < count; ++e) {
        if (first[static_cast<uint64_t>(e) * step] == value[q->alias]) return GPU_YES;
    }
    if (!fuzzy || count == 0) return GPU_NO;
    uint32_t found = GPU_NO;
    bool read = false;
    GpuText x;
    for (uint32_t e = 0; e < count; ++e) {
        GPU_MEM const uint32_t* element = first + static_cast<uint64_t>(e) * step;
        if (q->screened != 0 && !GpuMaybe(jaro, level, value, element)) continue;
        if (!read) GpuRead(pool, g->texts, level->starts, value[0], &x);
        read = true;
        GpuText y;
        GpuRead(pool, g->texts, level->list_starts, element[0], &y);
        const uint32_t close = GpuClose(jaro, level, &x, &y);
        if (close == GPU_YES) return GPU_YES;
        found |= close;
    }
    return found;
}

// Whether either of two says yes, and failing that whether either might have.
GPU_FN uint32_t GpuEither(uint32_t x, uint32_t y) {
    return x == GPU_YES || y == GPU_YES ? GPU_YES : x | y;
}

GPU_FN uint32_t GpuShared(GPU_MEM const uint32_t* x, uint32_t x_count,
                          GPU_MEM const uint32_t* y, uint32_t y_count) {
    uint32_t shared = 0;
    uint32_t i = 0;
    uint32_t j = 0;
    while (i < x_count && j < y_count) {
        const uint32_t left = x[i];
        const uint32_t right = y[j];
        shared += left == right ? 1u : 0u;
        i += left <= right ? 1u : 0u;
        j += right <= left ? 1u : 0u;
    }
    return shared;
}

// The levels over a whole list, whose elements are sorted.
GPU_FN uint32_t GpuLists(GPU_ARG const GpuScoring* g, GPU_ARG const GpuQuestion* q,
                         GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* pool,
                         GPU_MEM const uint32_t* a, GPU_MEM const uint32_t* b) {
    GPU_MEM const uint32_t* x = pool + q->ids + a[q->cell];
    GPU_MEM const uint32_t* y = pool + q->ids + b[q->cell];
    const uint32_t x_count = a[q->cell + 1u];
    const uint32_t y_count = b[q->cell + 1u];
    const uint32_t shared = GpuShared(x, x_count, y, y_count);
    if (level->kind == GPU_LEVEL_LIST_SAME) {
        return x_count == y_count && shared == x_count ? GPU_YES : GPU_NO;
    }
    if (level->kind == GPU_LEVEL_LIST_OVERLAP) {
        return shared >= level->whole ? GPU_YES : GPU_NO;
    }
    if (level->kind == GPU_LEVEL_LIST_JACCARD) {
        const uint32_t together = x_count + y_count - shared;
        if (together == 0) return GPU_NO;
        if (together > GPU_JACCARD) return GPU_UNSURE;
        return shared >= pool[level->table + together] ? GPU_YES : GPU_NO;
    }
    // An element in both is a pair no other can beat.
    if (shared != 0) return GPU_YES;
    uint32_t found = GPU_NO;
    for (uint32_t i = 0; i < x_count; ++i) {
        GpuText left;
        GpuRead(pool, g->texts, level->list_starts, x[i], &left);
        for (uint32_t j = 0; j < y_count; ++j) {
            GpuText right;
            GpuRead(pool, g->texts, level->list_starts, y[j], &right);
            const uint32_t close =
                GpuClose(level->kind == GPU_LEVEL_LIST_JARO, level, &left, &right);
            if (close == GPU_YES) return GPU_YES;
            found |= close;
        }
    }
    return found;
}

// Everything the dates of two rows answer between them.
GPU_FN uint32_t GpuDateMatches(GPU_ARG const GpuQuestion* q,
                               GPU_MEM const uint32_t* elements,
                               GPU_MEM const uint32_t* a, GPU_MEM const uint32_t* b) {
    if (a[3] == GPU_NONE || b[3] == GPU_NONE) return 0;
    uint32_t found = GpuDateMatch(a[0], a[1], b[0], b[1]);
    if ((a[3] | b[3]) == 0) return found;
    GPU_MEM const uint32_t* more = elements + 4u * static_cast<uint64_t>(q->elements);
    for (uint32_t i = 0; i <= a[3]; ++i) {
        GPU_MEM const uint32_t* x =
            i == 0 ? a : more + 4u * (static_cast<uint64_t>(a[2]) + i);
        for (uint32_t j = i == 0 ? 1u : 0u; j <= b[3]; ++j) {
            GPU_MEM const uint32_t* y =
                j == 0 ? b : more + 4u * (static_cast<uint64_t>(b[2]) + j);
            found |= GpuDateMatch(x[0], x[1], y[0], y[1]);
        }
    }
    return found;
}

// The levels over a number, which is held as the nearest float, what is left over, and
// the bits of the double. One no float holds is not a number here.
GPU_FN uint32_t GpuNumbers(GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* a,
                           GPU_MEM const uint32_t* b) {
    if (a[0] == GPU_NONE || b[0] == GPU_NONE) return GPU_NO;
    const bool same = a[2] == b[2] && a[3] == b[3];
    if (level->kind == GPU_LEVEL_NUMBER_SAME) return same ? GPU_YES : GPU_NO;
    const float x = GPU_FLOAT(a[0]);
    const float y = GPU_FLOAT(b[0]);
    const float apart = (x - y) + (GPU_FLOAT(a[1]) - GPU_FLOAT(b[1]));
    const float gap = apart < 0.0F ? -apart : apart;
    const float size = (x < 0.0F ? -x : x) + (y < 0.0F ? -y : y);
    const float limit = level->limit;
    if (level->kind == GPU_LEVEL_NUMBER_WITHIN) {
        if (same) return limit >= 0.0F ? GPU_YES : GPU_NO;
        return GpuAtMost(gap, limit,
                         1.0e-6F * (gap + (limit < 0.0F ? -limit : limit)) +
                             1.0e-13F * size + 1.0e-37F);
    }
    if (same) return GPU_YES;
    const bool first = x > y;
    GPU_MEM const uint32_t* larger = first ? a : b;
    if ((larger[2] | larger[3]) == 0) return GPU_NO;
    const float under = first ? x : y;
    if (under == 0.0F) return GPU_UNSURE;
    const float ratio = gap / under;
    const float spread = size / (under < 0.0F ? -under : under);
    return GpuAtMost(
        ratio, limit,
        1.0e-5F * ((ratio < 0.0F ? -ratio : ratio) + (limit < 0.0F ? -limit : limit)) +
            1.0e-13F * spread + 1.0e-37F);
}

GPU_FN uint32_t GpuDistance(GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* a,
                            GPU_MEM const uint32_t* b) {
    if (a[0] == GPU_NONE || b[0] == GPU_NONE) return GPU_NO;
    const float radian = 0.017453292519943295F;
    const float north = GPU_FLOAT(a[0]);
    const float south = GPU_FLOAT(b[0]);
    const float up = GPU_SIN((south - north) * radian * 0.5F);
    const float along = GPU_SIN((GPU_FLOAT(b[1]) - GPU_FLOAT(a[1])) * radian * 0.5F);
    const float h =
        up * up + GPU_COS(north * radian) * GPU_COS(south * radian) * along * along;
    return GpuAtMost(h, level->limit, 4.0e-6F * GPU_SQRT(h) + 1.0e-12F);
}

GPU_FN bool GpuMissing(GPU_ARG const GpuQuestion* q, GPU_MEM const uint32_t* row) {
    if (q->nulls == GPU_NULL_MEMBERS) {
        return row[0] == GPU_NONE && row[q->cell + 1u] == 0;
    }
    if (q->nulls == GPU_NULL_LIST) return row[q->cell + 1u] == 0;
    if (q->nulls == GPU_NULL_DATES) return row[q->dates + 3u] == GPU_NONE;
    if (q->nulls == GPU_NULL_WORD) return row[0] == GPU_NONE;
    bool missing = false;
    GPU_UNROLL
    for (uint32_t s = 0; s < q->strings; ++s) {
        missing = missing || row[static_cast<uint64_t>(s) * q->stride] == GPU_NONE;
    }
    return missing;
}

GPU_FN float GpuMove(GPU_ARG const GpuLevel* level, GPU_MEM const uint32_t* pool,
                     GPU_MEM const uint32_t* a, GPU_MEM const uint32_t* b) {
    if (level->move == GPU_MOVE_NONE) return 0.0F;
    const float x = GPU_FLOAT(pool[level->moves + (a[level->column] - level->origin)]);
    if (level->move == GPU_MOVE_VALUE) return x;
    const float y = GPU_FLOAT(pool[level->moves + (b[level->column] - level->origin)]);
    return x + y;
}

// The sums of a pair so far.
struct GpuTally {
    uint32_t gamma;
    float weight;
    float best;  // with every move at its most
};

// Adds the level one comparison lands on. False where it cannot say which.
GPU_FN bool GpuLand(GPU_ARG const GpuScoring* g, GPU_ARG const GpuQuestion* q,
                    GPU_ARG const GpuLevel* levels, GPU_MEM const uint32_t* pool,
                    GPU_MEM const uint32_t* elements, GPU_MEM const uint32_t* record_a,
                    GPU_MEM const uint32_t* record_b, GPU_MEM const uint32_t* facts_a,
                    GPU_MEM const uint32_t* facts_b, GPU_OWN GpuTally* tally) {
    GPU_MEM const uint32_t* a = (q->record != 0 ? record_a : facts_a) + q->offset;
    GPU_MEM const uint32_t* b = (q->record != 0 ? record_b : facts_b) + q->offset;
    // A metric over two columns' values is run once, whatever the levels that ask.
    uint32_t alike_of = GPU_NONE;
    float alike = 0.0F;
    uint32_t edits_of = GPU_NONE;
    uint32_t edits = 0;
    GPU_UNROLL
    for (uint32_t l = q->levels; l < q->levels_end; ++l) {
        GPU_ARG const GpuLevel* level = levels + l;
        const uint32_t kind = level->kind;
        uint32_t fires = GPU_NO;
        if (kind == GPU_LEVEL_ELSE) {
            fires = GPU_YES;
        } else if (kind == GPU_LEVEL_NULL) {
            fires = GpuMissing(q, a) || GpuMissing(q, b) ? GPU_YES : GPU_NO;
        } else if (kind == GPU_LEVEL_SAME) {
            const uint32_t x = a[level->column];
            fires = x != GPU_NONE && x == b[level->column] ? GPU_YES : GPU_NO;
        } else if (kind == GPU_LEVEL_EDITS || kind == GPU_LEVEL_JARO) {
            const bool jaro = kind == GPU_LEVEL_JARO;
            GPU_MEM const uint32_t* x = a + level->column;
            GPU_MEM const uint32_t* y = b + level->column;
            if (x[0] == GPU_NONE || y[0] == GPU_NONE) {
                fires = GPU_NO;
            } else if (x[0] == y[0]) {
                fires = GPU_YES;
            } else if (q->screened == 0 || GpuMaybe(jaro, level, x, y)) {
                if ((jaro ? alike_of : edits_of) != level->column) {
                    GpuText left;
                    GpuText right;
                    GpuRead(pool, g->texts, level->starts, x[0], &left);
                    GpuRead(pool, g->texts, level->starts, y[0], &right);
                    const bool fits = left.length <= GPU_TEXT && right.length <= GPU_TEXT;
                    if (jaro) {
                        alike = fits ? GpuJaro(&left, &right) : -1.0F;
                        alike_of = level->column;
                    } else {
                        // Under the truth, so that one too long to compare can still be
                        // ruled out by its length.
                        edits = fits ? GpuEdits(&left, &right)
                                     : GpuApart(left.length, right.length) | 0x80000000u;
                        edits_of = level->column;
                    }
                }
                if (jaro) {
                    fires = GpuAlike(alike, level->limit);
                } else if ((edits & 0x7fffffffu) <= level->whole) {
                    fires = edits >> 31u != 0 ? GPU_UNSURE : GPU_YES;
                }
            }
        } else if (kind == GPU_LEVEL_MEMBER || kind == GPU_LEVEL_MEMBER_EDITS ||
                   kind == GPU_LEVEL_MEMBER_JARO) {
            const bool fuzzy = kind != GPU_LEVEL_MEMBER;
            const bool jaro = kind == GPU_LEVEL_MEMBER_JARO;
            fires = GpuInList(g, q, level, pool, elements, a, b, fuzzy, jaro);
            if (fires != GPU_YES) {
                fires = GpuEither(
                    fires, GpuInList(g, q, level, pool, elements, b, a, fuzzy, jaro));
            }
        } else if (kind >= GPU_LEVEL_LIST_EDITS && kind <= GPU_LEVEL_LIST_JACCARD) {
            fires = GpuLists(g, q, level, pool, a, b);
        } else if (kind == GPU_LEVEL_PARTIAL_DATE) {
            const uint32_t found =
                GpuDateMatches(q, elements, a + q->dates, b + q->dates);
            fires = (found & level->whole) != 0 ? GPU_YES : GPU_NO;
        } else if (kind == GPU_LEVEL_DAYS || kind == GPU_LEVEL_DAYS_FORWARD) {
            const uint32_t x = a[0];
            const uint32_t y = b[0];
            // Inputs follow one another in the store, so the later row's is the later.
            const bool crosses =
                kind == GPU_LEVEL_DAYS_FORWARD && facts_a[0] != facts_b[0];
            const bool backward = facts_a[0] < facts_b[0] ? y < x : x < y;
            if (x != GPU_NONE && y != GPU_NONE && GpuApart(x, y) <= level->whole) {
                fires = crosses && backward ? GPU_NO : GPU_YES;
            }
        } else if (kind == GPU_LEVEL_NUMBER_SAME || kind == GPU_LEVEL_NUMBER_WITHIN ||
                   kind == GPU_LEVEL_PERCENT_WITHIN) {
            fires = GpuNumbers(level, a, b);
        } else if (kind == GPU_LEVEL_DISTANCE) {
            fires = GpuDistance(level, a, b);
        } else {
            fires = GPU_UNSURE;
        }
        if (fires == GPU_UNSURE) return false;
        if (fires == GPU_YES) {
            tally->gamma |= (l - q->levels) << q->shift;
            tally->weight += level->value + GpuMove(level, pool, a, b);
            tally->best += level->value + level->high;
            return true;
        }
    }
    return false;
}

#define GPU_DROPPED 0u  // whatever its values' frequencies
#define GPU_CHECKED 1u  // by them
#define GPU_KEPT 2u
#define GPU_ASK_HOST 3u

GPU_FN uint32_t GpuWeigh(GPU_ARG const GpuScoring* g,
                         GPU_ARG const GpuQuestion* questions, uint32_t count,
                         GPU_ARG const GpuLevel* levels, GPU_ARG const GpuTerm* terms,
                         GPU_MEM const uint32_t* pool, GPU_MEM const uint32_t* elements,
                         GPU_MEM const uint32_t* record_a,
                         GPU_MEM const uint32_t* record_b, GPU_OWN GpuTally* tally,
                         uint32_t row_a, uint32_t row_b) {
    GPU_MEM const uint32_t* facts_a = pool + static_cast<uint64_t>(row_a) * g->stride;
    GPU_MEM const uint32_t* facts_b = pool + static_cast<uint64_t>(row_b) * g->stride;
#ifdef GPU_LAND
    GPU_LAND
#else
    for (uint32_t n = 0; n < count; ++n) {
        if (!GpuLand(g, questions + n, levels, pool, elements, record_a, record_b,
                     facts_a, facts_b, tally)) {
            return GPU_ASK_HOST;
        }
        if (tally->best < questions[n].bar) return GPU_DROPPED;
    }
#endif
    GPU_UNROLL
    for (uint32_t t = 0; t < g->terms; ++t) {
        const uint32_t left = (tally->gamma >> terms[t].left_shift) & terms[t].left_mask;
        const uint32_t right =
            (tally->gamma >> terms[t].right_shift) & terms[t].right_mask;
        const float bits =
            GPU_FLOAT(pool[terms[t].bits +
                           static_cast<uint64_t>(left) * terms[t].right_levels + right]);
        tally->weight += bits;
        tally->best += bits;
    }
    if (tally->best < g->drop) return GPU_DROPPED;
    if (tally->best < g->settle) return GPU_ASK_HOST;
    return tally->weight < g->under ? GPU_CHECKED : GPU_KEPT;
}

// One pair of the bound's output. `counters` goes on from the bound's two: pairs
// written, pairs dropped and pairs checked. Where the bound ran out of room nothing is
// done, since the jobs will be asked again.
GPU_FN void GpuScore(GPU_ARG const GpuScoring* g, GPU_ARG const GpuQuestion* questions,
                     uint32_t count, GPU_ARG const GpuLevel* levels,
                     GPU_ARG const GpuTerm* terms, uint32_t stride, uint32_t capacity,
                     GPU_MEM const uint32_t* records, GPU_MEM const uint32_t* elements,
                     GPU_MEM const uint32_t* pool, GPU_MEM const GpuPair* pairs,
                     uint32_t at, uint32_t kept, GPU_COUNTER* counters,
                     GPU_MEM GpuScored* scored) {
    if (at >= kept || kept > capacity) return;
    const uint32_t a = pairs[at].a;
    const uint32_t b = pairs[at].b;
    GpuTally tally;
    tally.gamma = 0;
    tally.weight = g->base;
    tally.best = g->base;
    const uint32_t fate =
        GpuWeigh(g, questions, count, levels, terms, pool, elements,
                 records + static_cast<uint64_t>(a) * stride,
                 records + static_cast<uint64_t>(b) * stride, &tally, a, b);
    if (fate == GPU_DROPPED || fate == GPU_CHECKED) {
        GPU_ADD(counters + (fate == GPU_DROPPED ? 3 : 4), 1u);
        return;
    }
    const uint32_t to = GPU_ADD(counters + 2, 1u);
    scored[to].a = a;
    scored[to].b = b;
    scored[to].gamma = tally.gamma;
    scored[to].sure = fate == GPU_KEPT ? 1u : 0u;
}

}  // namespace cpplink
