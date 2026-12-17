// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// The pair ceiling for one row against a run of partners.
//
// Every loop here is over a run of rows with one row held fixed, reads contiguous
// arrays, and chooses with a conditional expression rather than a branch, which is the
// shape a compiler turns into vector instructions on its own. Keep them that way: the
// speed of the whole file is in that, and none of it is visible in the results.

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

#include "cpplink/pair_ceiling.hpp"
#include "cpplink/partial_date.hpp"
#include "cpplink/popcount.hpp"
#include "cpplink/string_metrics.hpp"

namespace cpplink {
namespace {

constexpr float kNever = -std::numeric_limits<float>::infinity();
constexpr size_t kRun = PairCeiling::kMaxRun;

// The Jaro-Winkler bound is 0.4 + 0.6 (m/|a| + m/|b| + 1) / 3 for m characters that
// could match, so it reaches a threshold where m (1/|a| + 1/|b|) reaches this. The
// slack covers single precision; a threshold the prefix bonus alone can meet admits
// everything.
float JaroCut(double threshold) {
    const double cut = ((threshold - 0.4) / 0.6 * 3.0) - 1.0;
    return cut <= 0.0 ? kNever : static_cast<float>(cut - 1e-4);
}

// The characters one value could still match in each of a run, and the fewest edits
// between them: both signature bounds from the same two counts.
void Reach(uint64_t mask, int32_t length, const uint64_t* __restrict masks,
           const int32_t* __restrict lengths, size_t count, float* __restrict matches,
           float* __restrict edits) {
    int32_t here[kRun];
    int32_t there[kRun];
    for (size_t j = 0; j < count; ++j) {
        here[j] = static_cast<int32_t>(PopCount(mask & ~masks[j]));
    }
    for (size_t j = 0; j < count; ++j) {
        there[j] = static_cast<int32_t>(PopCount(masks[j] & ~mask));
    }
    for (size_t j = 0; j < count; ++j) {
        const int32_t reach_a = length - here[j];
        const int32_t reach_b = lengths[j] - there[j];
        matches[j] = static_cast<float>(reach_a < reach_b ? reach_a : reach_b);
        const int32_t gap =
            length > lengths[j] ? length - lengths[j] : lengths[j] - length;
        const int32_t deficit = here[j] > there[j] ? here[j] : there[j];
        edits[j] = static_cast<float>(gap > deficit ? gap : deficit);
    }
}

// Raises or replaces the running best where a fuzzy level admits the pair.
template <bool kReplace>
void Admit(LevelType type, double threshold, int distance, float value, float inverse,
           const float* __restrict inverses, const float* __restrict matches,
           const float* __restrict edits, size_t count, float* __restrict best) {
    const bool jaro =
        type == LevelType::kJaroWinkler || type == LevelType::kContainsJaroWinkler;
    if (jaro) {
        const float cut = JaroCut(threshold);
        for (size_t j = 0; j < count; ++j) {
            const float raised = kReplace || value > best[j] ? value : best[j];
            best[j] = matches[j] * (inverse + inverses[j]) >= cut ? raised : best[j];
        }
        return;
    }
    const auto limit = static_cast<float>(distance);
    for (size_t j = 0; j < count; ++j) {
        const float raised = kReplace || value > best[j] ? value : best[j];
        best[j] = edits[j] <= limit ? raised : best[j];
    }
}

}  // namespace

void CeilingTile::Values::Resize(size_t count) {
    id.resize(count);
    mask.resize(count);
    length.resize(count);
    inverse.resize(count);
}

void CeilingTile::Values::Set(size_t at, uint32_t value,
                              const SignatureTable* signatures) {
    id[at] = value;
    const bool present = value != kNullId && signatures != nullptr;
    mask[at] = present ? signatures->Mask(value) : 0;
    length[at] = present ? static_cast<int32_t>(signatures->Length(value)) : 0;
    inverse[at] = length[at] > 0 ? 1.0F / static_cast<float>(length[at]) : 0.0F;
}

void PairCeiling::Gather(const uint32_t* rows, size_t count, CeilingTile* tile) const {
    tile->rows.assign(rows, rows + count);
    tile->strips.resize(probes_.size());
    for (size_t c = 0; c < probes_.size(); ++c) {
        const Probe& probe = probes_[c];
        const BoundComparison& bound = *probe.bound;
        CeilingTile::Strip& strip = tile->strips[c];
        switch (probe.shape) {
            case Shape::kString:
            case Shape::kStrings: {
                strip.slots.resize(bound.slots.size());
                strip.missing.assign(count, 0);
                for (size_t s = 0; s < bound.slots.size(); ++s) {
                    const std::vector<uint32_t>& ids = bound.slots[s].strings->ids;
                    CeilingTile::Values& values = strip.slots[s];
                    values.Resize(count);
                    for (size_t j = 0; j < count; ++j) {
                        values.Set(j, ids[rows[j]], bound.slots[s].signatures);
                        if (values.id[j] == kNullId) strip.missing[j] = 1;
                    }
                }
                if (probe.shape == Shape::kStrings) break;
                strip.when_null.assign(count, static_cast<float>(probe.null_value));
                if (bound.lists == nullptr) break;

                const StringListColumn& lists = *bound.lists;
                strip.alias.resize(count);
                strip.first.resize(count + 1);
                strip.first[0] = 0;
                for (size_t j = 0; j < count; ++j) {
                    const uint64_t size =
                        lists.offsets[rows[j] + 1] - lists.offsets[rows[j]];
                    strip.first[j + 1] = strip.first[j] + static_cast<uint32_t>(size);
                    const uint32_t id = strip.slots[0].id[j];
                    strip.alias[j] = bound.alias_ids != nullptr && id < bound.alias_size
                                         ? bound.alias_ids[id]
                                         : kNullId;
                    // With a list of its own to be searched the row is not missing.
                    if (size != 0) {
                        strip.when_null[j] = static_cast<float>(probe.else_value);
                        strip.missing[j] = 0;
                    }
                }
                strip.owner.resize(strip.first[count]);
                strip.elements.Resize(strip.first[count]);
                for (size_t j = 0; j < count; ++j) {
                    const uint32_t* ids = lists.ids.data() + lists.offsets[rows[j]];
                    for (uint32_t e = strip.first[j]; e < strip.first[j + 1]; ++e) {
                        strip.owner[e] = static_cast<uint32_t>(j);
                        strip.elements.Set(e, *ids++, bound.list_signatures);
                    }
                }
                break;
            }
            case Shape::kPartialDate: {
                strip.missing.resize(count);
                strip.date.resize(count);
                strip.digits.resize(count);
                strip.first.resize(count + 1);
                strip.first[0] = 0;
                strip.owner.clear();
                strip.more_dates.clear();
                strip.more_digits.clear();
                for (size_t j = 0; j < count; ++j) {
                    const uint32_t* ids = nullptr;
                    size_t size = 0;
                    if (bound.lists != nullptr) {
                        ids = bound.lists->ids.data() + bound.lists->offsets[rows[j]];
                        size = bound.lists->offsets[rows[j] + 1] -
                               bound.lists->offsets[rows[j]];
                    } else {
                        ids = &bound.strings->ids[rows[j]];
                        size = *ids == kNullId ? 0 : 1;
                    }
                    strip.missing[j] = size == 0 ? 1 : 0;
                    strip.date[j] = size == 0 ? 0 : bound.partial_dates[ids[0]];
                    strip.digits[j] = DateDigits(strip.date[j]);
                    for (size_t e = 1; e < size; ++e) {
                        const uint32_t date = bound.partial_dates[ids[e]];
                        strip.owner.push_back(static_cast<uint32_t>(j));
                        strip.more_dates.push_back(date);
                        strip.more_digits.push_back(DateDigits(date));
                    }
                    strip.first[j + 1] = static_cast<uint32_t>(strip.more_dates.size());
                }
                break;
            }
            case Shape::kDate:
                strip.day.resize(count);
                for (size_t j = 0; j < count; ++j) {
                    strip.day[j] = bound.dates->values[rows[j]];
                }
                break;
            case Shape::kBoolean:
                strip.day.resize(count);
                for (size_t j = 0; j < count; ++j) {
                    // Unsigned, as `BatchBoolean` reads the null marker.
                    strip.day[j] = static_cast<uint8_t>(bound.booleans->values[rows[j]]);
                }
                break;
            case Shape::kCoordinates:
                strip.latitude.resize(count);
                strip.missing.resize(count);
                for (size_t j = 0; j < count; ++j) {
                    const double latitude = bound.numbers->values[rows[j]];
                    const bool missing = std::isnan(latitude) ||
                                         std::isnan(bound.numbers2->values[rows[j]]);
                    strip.missing[j] = missing ? 1 : 0;
                    strip.latitude[j] = missing ? 0.0F : static_cast<float>(latitude);
                }
                break;
            case Shape::kSet:
                strip.size.resize(count);
                strip.hash.resize(count);
                for (size_t j = 0; j < count; ++j) {
                    const uint64_t from = bound.lists->offsets[rows[j]];
                    const uint64_t to = bound.lists->offsets[rows[j] + 1];
                    uint64_t hash = 0xCBF29CE484222325ULL;
                    for (uint64_t e = from; e < to; ++e) {
                        hash = (hash ^ bound.lists->ids[e]) * 0x100000001B3ULL;
                    }
                    strip.size[j] = static_cast<uint32_t>(to - from);
                    strip.hash[j] = hash;
                }
                break;
            case Shape::kGeneric:
                break;
        }
    }
}

float PairCeiling::BatchTarget(double base, double target) const {
    // A sum of a few dozen single precision terms is off by far less than this.
    return static_cast<float>(
        target - (1e-5 * (magnitude_ + std::abs(base) + std::abs(target))) - 1e-5);
}

void PairCeiling::BatchString(const Probe& probe, const CeilingTile::Strip& left,
                              size_t i, const CeilingTile::Strip& right, size_t begin,
                              size_t count, float* __restrict best) {
    const CeilingTile::Values& mine = left.slots[0];
    const CeilingTile::Values& theirs = right.slots[0];
    const uint32_t* __restrict ids = theirs.id.data() + begin;
    const float* __restrict when_null = right.when_null.data() + begin;
    const uint32_t id = mine.id[i];
    const auto otherwise = static_cast<float>(probe.else_value);

    if (left.missing[i] != 0) {
        std::fill(best, best + count, static_cast<float>(probe.null_value));
        return;  // with no value and no list, nothing below could raise it
    }
    std::fill(best, best + count, otherwise);
    if (id == kNullId) {
        for (size_t j = 0; j < count; ++j) {
            best[j] = ids[j] == kNullId ? when_null[j] : best[j];
        }
    } else {
        if (!probe.ladder.empty()) {
            float matches[kRun];
            float edits[kRun];
            Reach(mine.mask[i], mine.length[i], theirs.mask.data() + begin,
                  theirs.length.data() + begin, count, matches, edits);
            // Best last, so each rung overwrites the weaker ones it implies.
            for (size_t s = probe.ladder.size(); s-- > 0;) {
                const Step& step = probe.ladder[s];
                Admit<true>(step.type, step.threshold, step.distance,
                            static_cast<float>(step.value), mine.inverse[i],
                            theirs.inverse.data() + begin, matches, edits, count, best);
            }
        }
        const auto equal = static_cast<float>(probe.equal_value);
        for (size_t j = 0; j < count; ++j) {
            const float unequal = ids[j] == kNullId ? when_null[j] : best[j];
            best[j] = ids[j] == id ? equal : unequal;
        }
    }
    if (probe.bound->lists != nullptr) {
        BatchLists(probe, left, i, right, begin, count, best);
    }
}

// The levels that look in a list, in both directions. Each can only raise what the
// scalar values settled, so it is taken as a maximum over the element pairs.
void PairCeiling::BatchLists(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                             const CeilingTile::Strip& right, size_t begin, size_t count,
                             float* __restrict best) {
    const auto member = static_cast<float>(probe.member_value);

    // This row's value among the partners' elements.
    const uint32_t from = right.first[begin];
    const size_t elements = right.first[begin + count] - from;
    const CeilingTile::Values& mine = left.slots[0];
    if (elements != 0 && mine.id[i] != kNullId) {
        const uint32_t alias = left.alias[i];
        const uint32_t* owner = right.owner.data() + from;
        const uint32_t* ids = right.elements.id.data() + from;
        if (alias != kNullId) {
            for (size_t e = 0; e < elements; ++e) {
                if (ids[e] != alias) continue;
                float& at = best[owner[e] - begin];
                at = std::max(at, member);
            }
        }
        for (size_t done = 0; done < elements; done += kRun) {
            const size_t run = std::min(kRun, elements - done);
            float matches[kRun];
            float edits[kRun];
            float raised[kRun];
            bool measured = false;
            for (const Step& step : probe.steps) {
                if (step.type != LevelType::kContainsLevenshtein &&
                    step.type != LevelType::kContainsJaroWinkler) {
                    continue;
                }
                if (!measured) {
                    Reach(mine.mask[i], mine.length[i],
                          right.elements.mask.data() + from + done,
                          right.elements.length.data() + from + done, run, matches,
                          edits);
                    std::fill(raised, raised + run, kNever);
                    measured = true;
                }
                Admit<false>(step.type, step.threshold, step.distance,
                             static_cast<float>(step.value), mine.inverse[i],
                             right.elements.inverse.data() + from + done, matches, edits,
                             run, raised);
            }
            if (!measured) break;
            for (size_t e = 0; e < run; ++e) {
                float& at = best[owner[done + e] - begin];
                at = std::max(at, raised[e]);
            }
        }
    }

    // Each of this row's elements among the partners' values.
    const CeilingTile::Values& theirs = right.slots[0];
    for (uint32_t e = left.first[i]; e < left.first[i + 1]; ++e) {
        const uint32_t id = left.elements.id[e];
        const uint32_t* __restrict aliases = right.alias.data() + begin;
        for (size_t j = 0; j < count; ++j) {
            const float raised = member > best[j] ? member : best[j];
            best[j] = aliases[j] == id ? raised : best[j];
        }
        float matches[kRun];
        float edits[kRun];
        bool measured = false;
        for (const Step& step : probe.steps) {
            if (step.type != LevelType::kContainsLevenshtein &&
                step.type != LevelType::kContainsJaroWinkler) {
                continue;
            }
            if (!measured) {
                Reach(left.elements.mask[e], left.elements.length[e],
                      theirs.mask.data() + begin, theirs.length.data() + begin, count,
                      matches, edits);
                measured = true;
            }
            Admit<false>(step.type, step.threshold, step.distance,
                         static_cast<float>(step.value), left.elements.inverse[e],
                         theirs.inverse.data() + begin, matches, edits, count, best);
        }
    }
}

void PairCeiling::BatchStrings(const Probe& probe, const CeilingTile::Strip& left,
                               size_t i, const CeilingTile::Strip& right, size_t begin,
                               size_t count, float* __restrict best) {
    const auto missing = static_cast<float>(probe.null_value);
    if (left.missing[i] != 0) {
        std::fill(best, best + count, missing);
        return;
    }
    std::fill(best, best + count, static_cast<float>(probe.else_value));
    // Bottom up, so that a level certain to fire overwrites everything under it.
    for (size_t s = probe.steps.size(); s-- > 0;) {
        const Step& step = probe.steps[s];
        if (step.type == LevelType::kNull || step.type == LevelType::kElse) continue;
        const CeilingTile::Values& mine = left.slots[step.column];
        const CeilingTile::Values& theirs = right.slots[step.column];
        const auto value = static_cast<float>(step.value);
        if (step.type != LevelType::kExact) {
            float matches[kRun];
            float edits[kRun];
            Reach(mine.mask[i], mine.length[i], theirs.mask.data() + begin,
                  theirs.length.data() + begin, count, matches, edits);
            Admit<false>(step.type, step.threshold, step.distance, value, mine.inverse[i],
                         theirs.inverse.data() + begin, matches, edits, count, best);
        }
        const uint32_t id = mine.id[i];
        const uint32_t* __restrict ids = theirs.id.data() + begin;
        for (size_t j = 0; j < count; ++j) best[j] = ids[j] == id ? value : best[j];
    }
    const uint32_t* __restrict absent = right.missing.data() + begin;
    for (size_t j = 0; j < count; ++j) best[j] = absent[j] != 0 ? missing : best[j];
}

namespace {

// What each date question is worth, one of which a pair of dates answers.
struct DateWorth {
    float full;
    float typo;
    float month;
    float year;
    float none;
};

// `PartialDateMatches` without a branch. A keying error is asked of the digits and is
// slightly generous about two swapped ones; the rest is exact.
inline float WorthOf(const DateWorth& worth, uint32_t x, uint32_t x_digits, uint32_t y,
                     uint32_t y_digits) {
    const uint32_t x_day = x & 31U;
    const uint32_t y_day = y & 31U;
    const uint32_t x_month = (x >> 5U) & 15U;
    const uint32_t y_month = (y >> 5U) & 15U;
    const uint32_t complete =
        static_cast<uint32_t>(x_day != 0) & static_cast<uint32_t>(y_day != 0) &
        static_cast<uint32_t>(x_month != 0) & static_cast<uint32_t>(y_month != 0);
    const uint32_t dates = static_cast<uint32_t>(x != 0) & static_cast<uint32_t>(y != 0);

    const uint32_t differ = x_digits ^ y_digits;
    const uint32_t wrong =
        (differ | (differ >> 1U) | (differ >> 2U) | (differ >> 3U)) & 0x11111111U;
    const auto one = static_cast<uint32_t>((wrong & (wrong - 1U)) == 0);
    // Two digits that traded places differ by the same bits, side by side.
    const uint32_t pair = wrong & (wrong >> 4U);
    const uint32_t swapped =
        static_cast<uint32_t>(pair != 0) & static_cast<uint32_t>(wrong == (pair * 17U)) &
        static_cast<uint32_t>(((differ ^ (differ >> 4U)) & (pair * 15U)) == 0);
    const uint32_t turned = static_cast<uint32_t>((x >> 9U) == (y >> 9U)) &
                            static_cast<uint32_t>(x_day == y_month) &
                            static_cast<uint32_t>(x_month == y_day);
    const uint32_t typo = one | swapped | turned;

    const uint32_t agree =
        static_cast<uint32_t>((x >> 9U) == (y >> 9U)) &
        (static_cast<uint32_t>(x_month == y_month) | static_cast<uint32_t>(x_month == 0) |
         static_cast<uint32_t>(y_month == 0)) &
        (static_cast<uint32_t>(x_day == y_day) | static_cast<uint32_t>(x_day == 0) |
         static_cast<uint32_t>(y_day == 0));
    const uint32_t months =
        static_cast<uint32_t>(x_month != 0) & static_cast<uint32_t>(y_month != 0);

    const float when_typo = typo != 0 ? worth.typo : worth.none;
    const float when_complete = x == y ? worth.full : when_typo;
    const float when_agree = months != 0 ? worth.month : worth.year;
    const float when_partial = agree != 0 ? when_agree : worth.none;
    const float answer = complete != 0 ? when_complete : when_partial;
    return dates != 0 ? answer : worth.none;
}

}  // namespace

void PairCeiling::BatchPartialDate(const Probe& probe, const CeilingTile::Strip& left,
                                   size_t i, const CeilingTile::Strip& right,
                                   size_t begin, size_t count, float* __restrict best) {
    const auto missing = static_cast<float>(probe.null_value);
    if (left.missing[i] != 0) {
        std::fill(best, best + count, missing);
        return;
    }
    const auto year = DateMatchBit(DateMatch::kCompatibleYear);
    const auto month = DateMatchBit(DateMatch::kCompatibleMonth);
    const auto at = [&](unsigned found) {
        return static_cast<float>(probe.by_date_match[found]);
    };
    const DateWorth worth = {at(DateMatchBit(DateMatch::kFull)),
                             at(DateMatchBit(DateMatch::kTypo)),
                             at(static_cast<unsigned>(year) | month), at(year), at(0)};

    const uint32_t* __restrict dates = right.date.data() + begin;
    const uint32_t* __restrict digits = right.digits.data() + begin;
    const uint32_t x = left.date[i];
    const uint32_t x_digits = left.digits[i];
    for (size_t j = 0; j < count; ++j) {
        best[j] = WorthOf(worth, x, x_digits, dates[j], digits[j]);
    }
    // Any further dates. The level a pair gets is the first any of its date pairs
    // answers, so the best over them bounds it.
    for (uint32_t e = left.first[i]; e < left.first[i + 1]; ++e) {
        const uint32_t other = left.more_dates[e];
        const uint32_t other_digits = left.more_digits[e];
        for (size_t j = 0; j < count; ++j) {
            const float value = WorthOf(worth, other, other_digits, dates[j], digits[j]);
            best[j] = value > best[j] ? value : best[j];
        }
    }
    for (uint32_t e = right.first[begin]; e < right.first[begin + count]; ++e) {
        float& to = best[right.owner[e] - begin];
        to = std::max(
            to, WorthOf(worth, x, x_digits, right.more_dates[e], right.more_digits[e]));
        for (uint32_t m = left.first[i]; m < left.first[i + 1]; ++m) {
            to = std::max(to, WorthOf(worth, left.more_dates[m], left.more_digits[m],
                                      right.more_dates[e], right.more_digits[e]));
        }
    }
    const uint32_t* __restrict absent = right.missing.data() + begin;
    for (size_t j = 0; j < count; ++j) best[j] = absent[j] != 0 ? missing : best[j];
}

void PairCeiling::BatchDate(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                            const CeilingTile::Strip& right, size_t begin, size_t count,
                            float* __restrict best) {
    const int32_t day = left.day[i];
    const auto missing = static_cast<float>(probe.null_value);
    if (day == kNullDate) {
        std::fill(best, best + count, missing);
        return;
    }
    const int32_t* __restrict days = right.day.data() + begin;
    std::fill(best, best + count, static_cast<float>(probe.else_value));
    for (size_t s = probe.steps.size(); s-- > 0;) {
        const Step& step = probe.steps[s];
        if (step.type == LevelType::kNull || step.type == LevelType::kElse) continue;
        const double within = step.type == LevelType::kExact ? 0.0 : step.threshold;
        if (within < 0.0) continue;
        // Whole days, so the threshold's whole part is the threshold.
        const auto limit = static_cast<uint32_t>(std::min(within, 4294967295.0));
        const auto value = static_cast<float>(step.value);
        for (size_t j = 0; j < count; ++j) {
            const uint32_t apart =
                day > days[j]
                    ? static_cast<uint32_t>(day) - static_cast<uint32_t>(days[j])
                    : static_cast<uint32_t>(days[j]) - static_cast<uint32_t>(day);
            best[j] = apart <= limit ? value : best[j];
        }
    }
    for (size_t j = 0; j < count; ++j) best[j] = days[j] == kNullDate ? missing : best[j];
}

void PairCeiling::BatchBoolean(const Probe& probe, const CeilingTile::Strip& left,
                               size_t i, const CeilingTile::Strip& right, size_t begin,
                               size_t count, float* __restrict best) {
    const int32_t value = left.day[i];
    const int32_t null = static_cast<uint8_t>(kNullBoolean);
    const auto missing = static_cast<float>(probe.null_value);
    const auto equal = static_cast<float>(probe.equal_value);
    const auto otherwise = static_cast<float>(probe.else_value);
    const int32_t* __restrict values = right.day.data() + begin;
    for (size_t j = 0; j < count; ++j) {
        const float present = values[j] == value ? equal : otherwise;
        best[j] = value == null || values[j] == null ? missing : present;
    }
}

void PairCeiling::BatchCoordinates(const Probe& probe, const CeilingTile::Strip& left,
                                   size_t i, const CeilingTile::Strip& right,
                                   size_t begin, size_t count, float* __restrict best) {
    const auto missing = static_cast<float>(probe.null_value);
    if (left.missing[i] != 0) {
        std::fill(best, best + count, missing);
        return;
    }
    const float latitude = left.latitude[i];
    const float* __restrict latitudes = right.latitude.data() + begin;
    std::fill(best, best + count, static_cast<float>(probe.else_value));
    for (size_t s = probe.ladder.size(); s-- > 0;) {
        const Step& step = probe.ladder[s];
        // A degree in single precision is good to about a metre; ten is ample.
        const auto degrees =
            static_cast<float>((step.threshold + 0.01) / kKmPerDegreeLatitude * 1.000001);
        const auto value = static_cast<float>(step.value);
        for (size_t j = 0; j < count; ++j) {
            const float apart = std::fabs(latitude - latitudes[j]);
            best[j] = apart <= degrees ? value : best[j];
        }
    }
    const uint32_t* __restrict absent = right.missing.data() + begin;
    for (size_t j = 0; j < count; ++j) best[j] = absent[j] != 0 ? missing : best[j];
}

void PairCeiling::BatchSet(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                           const CeilingTile::Strip& right, size_t begin, size_t count,
                           float* __restrict best) {
    const uint32_t size = left.size[i];
    const uint64_t hash = left.hash[i];
    const auto missing = static_cast<float>(probe.null_value);
    const uint32_t* __restrict sizes = right.size.data() + begin;
    const uint64_t* __restrict hashes = right.hash.data() + begin;
    std::fill(best, best + count, static_cast<float>(probe.else_value));
    for (const Step& step : probe.steps) {
        const auto value = static_cast<float>(step.value);
        if (step.type == LevelType::kExact) {
            // Equal sets hash alike; unequal ones that do are admitted for nothing.
            for (size_t j = 0; j < count; ++j) {
                const float raised = value > best[j] ? value : best[j];
                best[j] = hashes[j] == hash ? raised : best[j];
            }
            continue;
        }
        const bool overlap = step.type == LevelType::kListOverlap;
        if (!overlap && step.type != LevelType::kListJaccard) continue;
        const float scale = overlap ? 0.0F : static_cast<float>(step.threshold);
        const float least = overlap ? static_cast<float>(step.threshold) : 0.0F;
        for (size_t j = 0; j < count; ++j) {
            const uint32_t small = size < sizes[j] ? size : sizes[j];
            const uint32_t large = size < sizes[j] ? sizes[j] : size;
            const float needed = (scale * static_cast<float>(large) * 0.99999F) + least;
            const float raised = value > best[j] ? value : best[j];
            best[j] = static_cast<float>(small) >= needed ? raised : best[j];
        }
    }
    for (size_t j = 0; j < count; ++j) {
        best[j] = size == 0 || sizes[j] == 0 ? missing : best[j];
    }
}

size_t PairCeiling::AddBest(const CeilingTile& left, size_t i, const CeilingTile& right,
                            size_t begin, size_t count, float target,
                            float* __restrict total) const {
    float best[kRun];
    size_t standing = count;
    for (size_t p = 0; p < batch_order_.size() && standing != 0; ++p) {
        const size_t c = batch_order_[p];
        const Probe& probe = probes_[c];
        const CeilingTile::Strip& mine = left.strips[c];
        const CeilingTile::Strip& theirs = right.strips[c];
        const float bar = target - batch_after_[p];
        switch (probe.shape) {
            case Shape::kString:
                BatchString(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kStrings:
                BatchStrings(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kPartialDate:
                BatchPartialDate(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kDate:
                BatchDate(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kBoolean:
                BatchBoolean(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kCoordinates:
                BatchCoordinates(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kSet:
                BatchSet(probe, mine, i, theirs, begin, count, best);
                break;
            case Shape::kGeneric: {
                // Only for the pairs this comparison at its best could still save.
                const auto widest = static_cast<float>(probe.widest);
                for (size_t j = 0; j < count; ++j) {
                    best[j] = total[j] + widest >= bar
                                  ? static_cast<float>(BestGeneric(probe, left.rows[i],
                                                                   right.rows[begin + j]))
                                  : widest;
                }
                break;
            }
        }
        int32_t left_standing = 0;
        for (size_t j = 0; j < count; ++j) {
            total[j] += best[j];
            left_standing += total[j] >= bar ? 1 : 0;
        }
        standing = static_cast<size_t>(left_standing);
    }
    return standing;
}

}  // namespace cpplink
