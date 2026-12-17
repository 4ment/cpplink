// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/pair_ceiling.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

#include "cpplink/partial_date.hpp"
#include "cpplink/popcount.hpp"
#include "cpplink/string_metrics.hpp"

namespace cpplink {
namespace {

constexpr double kNothing = -std::numeric_limits<double>::infinity();

// The ids one row of a list column holds.
struct Cell {
    const uint32_t* begin;
    const uint32_t* end;
    bool Empty() const { return begin == end; }
    size_t Size() const { return static_cast<size_t>(end - begin); }
};

inline Cell CellOf(const StringListColumn& lists, uint64_t row) {
    const uint32_t* ids = lists.ids.data();
    return {ids + lists.offsets[row], ids + lists.offsets[row + 1]};
}

// Cells are sorted at load, so the scan stops at the first id past the one sought.
inline bool Holds(const Cell& cell, uint32_t id) {
    for (const uint32_t* at = cell.begin; at != cell.end; ++at) {
        if (*at >= id) return *at == id;
    }
    return false;
}

bool FuzzyScalar(LevelType type) {
    return type == LevelType::kLevenshtein || type == LevelType::kJaroWinkler;
}

bool FuzzyMember(LevelType type) {
    return type == LevelType::kContainsLevenshtein ||
           type == LevelType::kContainsJaroWinkler;
}

}  // namespace

JaroNeed::JaroNeed(double threshold) : threshold_(threshold), need_{} {
    for (uint32_t len_a = 0; len_a <= kMaxLength; ++len_a) {
        for (uint32_t len_b = 0; len_b <= kMaxLength; ++len_b) {
            uint8_t need = kNever;
            for (uint32_t matches = 0; matches <= std::min(len_a, len_b); ++matches) {
                // A mask with this many bits the other lacks leaves `matches`
                // characters of the first value that could still find a partner.
                const uint32_t missing = len_a - matches;
                const uint64_t mask =
                    missing >= 64 ? ~uint64_t{0} : (uint64_t{1} << missing) - 1;
                if (JaroWinklerUpperBound(mask, len_a, 0, len_b) >= threshold) {
                    need = static_cast<uint8_t>(matches);
                    break;
                }
            }
            need_[len_a][len_b] = need;
        }
    }
}

bool JaroNeed::Admits(uint64_t mask_a, uint32_t len_a, uint64_t mask_b,
                      uint32_t len_b) const {
    if (len_a > kMaxLength || len_b > kMaxLength) {
        return JaroWinklerUpperBound(mask_a, len_a, mask_b, len_b) >= threshold_;
    }
    const int reach_a = static_cast<int>(len_a) - PopCount(mask_a & ~mask_b);
    const int reach_b = static_cast<int>(len_b) - PopCount(mask_b & ~mask_a);
    const int need = need_[len_a][len_b];
    return std::max(0, std::min(reach_a, reach_b)) >= need;
}

namespace {

// Whether a fuzzy level's own signature bound admits two values that differ.
inline bool Admits(const JaroNeed* need, int distance, const SignatureTable& left_table,
                   uint32_t left, const SignatureTable& right_table, uint32_t right) {
    const uint64_t mask_a = left_table.Mask(left);
    const uint64_t mask_b = right_table.Mask(right);
    const uint32_t len_a = left_table.Length(left);
    const uint32_t len_b = right_table.Length(right);
    if (need != nullptr) return need->Admits(mask_a, len_a, mask_b, len_b);
    // `LevenshteinLowerBound`, cheapest half first.
    const int gap = std::abs(static_cast<int>(len_a) - static_cast<int>(len_b));
    return gap <= distance && PopCount(mask_a & ~mask_b) <= distance &&
           PopCount(mask_b & ~mask_a) <= distance;
}

}  // namespace

PairCeiling::Shape PairCeiling::ShapeOf(const BoundComparison& bound) {
    const std::vector<LevelSpec>& levels = bound.spec->levels;
    const auto only = [&](auto accepts) {
        return std::all_of(levels.begin(), levels.end(), [&](const LevelSpec& level) {
            return level.type == LevelType::kNull || level.type == LevelType::kElse ||
                   accepts(level);
        });
    };
    const auto is = [](LevelType type) {
        return [type](const LevelSpec& level) { return level.type == type; };
    };

    if (bound.partial_dates != nullptr) {
        return only(is(LevelType::kPartialDate)) ? Shape::kPartialDate : Shape::kGeneric;
    }
    if (bound.strings != nullptr) {
        // Every fuzzy level must have the signatures its bound reads: without them
        // the only honest answer is "maybe", which is what the generic probe gives.
        const bool plain = only([&](const LevelSpec& level) {
            if (level.type == LevelType::kExact) return true;
            return FuzzyScalar(level.type) &&
                   bound.slots[level.column].signatures != nullptr;
        });
        if (bound.lists == nullptr) {
            if (!plain) return Shape::kGeneric;
            return bound.slots.size() == 1 ? Shape::kString : Shape::kStrings;
        }
        const bool members = only([&](const LevelSpec& level) {
            if (level.type == LevelType::kExact) return true;
            if (level.type == LevelType::kListContains) return bound.alias_ids != nullptr;
            if (FuzzyScalar(level.type)) return bound.signatures != nullptr;
            return FuzzyMember(level.type) && bound.signatures != nullptr &&
                   bound.list_signatures != nullptr && bound.alias_ids != nullptr;
        });
        return members && bound.slots.size() == 1 ? Shape::kString : Shape::kGeneric;
    }
    if (bound.lists != nullptr) {
        return only([](const LevelSpec& level) {
            return level.type == LevelType::kExact ||
                   level.type == LevelType::kListOverlap ||
                   level.type == LevelType::kListJaccard;
        })
                   ? Shape::kSet
                   : Shape::kGeneric;
    }
    if (bound.dates != nullptr) {
        return only([](const LevelSpec& level) {
            return level.type == LevelType::kExact ||
                   (level.type == LevelType::kDateWithin && !level.directed);
        })
                   ? Shape::kDate
                   : Shape::kGeneric;
    }
    if (bound.booleans != nullptr) {
        return only(is(LevelType::kExact)) ? Shape::kBoolean : Shape::kGeneric;
    }
    if (bound.numbers != nullptr && bound.numbers2 != nullptr) {
        return only(is(LevelType::kGeoWithin)) ? Shape::kCoordinates : Shape::kGeneric;
    }
    return Shape::kGeneric;
}

const JaroNeed* PairCeiling::NeedFor(double threshold) {
    for (const auto& need : needs_) {
        if (need->threshold() == threshold) return need.get();
    }
    needs_.push_back(std::make_unique<JaroNeed>(threshold));
    return needs_.back().get();
}

void PairCeiling::Bind(const ComparisonSet& comparisons,
                       const std::vector<std::vector<double>>& values) {
    comparisons_ = &comparisons;
    probes_.clear();
    needs_.clear();
    std::vector<double> spread;
    for (size_t c = 0; c < comparisons.Size(); ++c) {
        Probe probe;
        probe.bound = &comparisons.at(c);
        probe.comparison = c;
        probe.shape = ShapeOf(*probe.bound);
        const std::vector<LevelSpec>& levels = probe.bound->spec->levels;
        for (size_t l = 0; l < levels.size(); ++l) {
            Step step;
            step.type = levels[l].type;
            step.level = static_cast<uint8_t>(l);
            step.column = levels[l].column;
            step.threshold = levels[l].threshold;
            step.value = values[c][l];
            if (step.type == LevelType::kJaroWinkler ||
                step.type == LevelType::kContainsJaroWinkler) {
                step.need = NeedFor(step.threshold);
            } else if (step.type == LevelType::kLevenshtein ||
                       step.type == LevelType::kContainsLevenshtein) {
                step.distance = static_cast<int>(step.threshold);
            }
            probe.steps.push_back(step);
        }
        double best = kNothing;
        double least = std::numeric_limits<double>::infinity();
        for (size_t l = probe.steps.size(); l-- > 0;) {
            best = std::max(best, probe.steps[l].value);
            least = std::min(least, probe.steps[l].value);
            probe.steps[l].best_from_here = best;
        }
        probe.widest = best;
        spread.push_back(best - least);

        // What the settled cases are worth: the first level that fires for a pair
        // with a side missing, for a pair holding one value twice, and for a pair on
        // which nothing above "else" does.
        const auto first = [&](auto fires) {
            for (const Step& step : probe.steps) {
                if (step.type == LevelType::kElse || fires(step)) return step.value;
            }
            return probe.steps.back().value;
        };
        probe.null_value =
            first([](const Step& step) { return step.type == LevelType::kNull; });
        probe.equal_value = first([](const Step& step) {
            return step.type == LevelType::kExact || FuzzyScalar(step.type);
        });
        probe.else_value = first([](const Step&) { return false; });
        // Where a value is known to be a member, the list_contains level ends the
        // walk, and only a fuzzy level above it can have fired first.
        probe.member_value = kNothing;
        for (const Step& step : probe.steps) {
            if (FuzzyScalar(step.type) || FuzzyMember(step.type) ||
                step.type == LevelType::kListContains) {
                probe.member_value = std::max(probe.member_value, step.value);
            }
            if (step.type == LevelType::kListContains) break;
        }
        if (probe.shape == Shape::kPartialDate) {
            for (size_t found = 0; found < probe.by_date_match.size(); ++found) {
                probe.by_date_match[found] = first([&](const Step& step) {
                    return step.type == LevelType::kPartialDate &&
                           (found & DateMatchBit(levels[step.level].date_match)) != 0;
                });
            }
        }

        if (probe.shape == Shape::kGeneric) {
            // Best first, so the walk can stop at the first level admitted.
            std::sort(probe.steps.begin(), probe.steps.end(),
                      [](const Step& x, const Step& y) { return x.value > y.value; });
        }
        for (const Step& step : probe.steps) {
            if (!FuzzyScalar(step.type) && step.type != LevelType::kGeoWithin) continue;
            if (step.value > probe.else_value) probe.ladder.push_back(step);
        }
        std::sort(probe.ladder.begin(), probe.ladder.end(),
                  [](const Step& x, const Step& y) { return x.value > y.value; });
        probes_.push_back(std::move(probe));
    }

    order_.resize(probes_.size());
    std::iota(order_.begin(), order_.end(), size_t{0});
    std::stable_sort(order_.begin(), order_.end(),
                     [&](size_t x, size_t y) { return spread[x] > spread[y]; });
    widest_after_.assign(probes_.size(), 0.0);
    double after = 0.0;
    for (size_t i = order_.size(); i-- > 0;) {
        widest_after_[i] = after;
        after += probes_[order_[i]].widest;
    }

    // A generic shape has no loop over a run, so it goes last, for the few pairs the
    // others leave standing.
    batch_order_ = order_;
    std::stable_partition(batch_order_.begin(), batch_order_.end(),
                          [&](size_t c) { return probes_[c].shape != Shape::kGeneric; });
    batch_after_.assign(probes_.size(), 0.0F);
    after = 0.0;
    magnitude_ = 0.0;
    for (size_t i = batch_order_.size(); i-- > 0;) {
        const Probe& probe = probes_[batch_order_[i]];
        batch_after_[i] = static_cast<float>(after);
        after += probe.widest;
        magnitude_ += std::max(std::abs(probe.widest),
                               std::abs(probe.widest - spread[batch_order_[i]]));
    }
}

double PairCeiling::BestGeneric(const Probe& probe, uint64_t a, uint64_t b) const {
    for (const Step& step : probe.steps) {
        if (comparisons_->LevelPossible(probe.comparison, step.level, a, b)) {
            return step.value;
        }
    }
    return probe.widest;
}

// One value a side, and no list to look in on either: the common case, settled by
// two ids and one signature bound.
double PairCeiling::BestString(const Probe& probe, uint64_t a, uint64_t b) {
    const BoundComparison& bound = *probe.bound;
    const uint32_t left = bound.strings->ids[a];
    const uint32_t right = bound.strings->ids[b];
    if (bound.lists != nullptr) {
        const std::vector<uint64_t>& offsets = bound.lists->offsets;
        if (offsets[a] != offsets[a + 1] || offsets[b] != offsets[b + 1]) {
            return BestWithLists(probe, left, right, a, b);
        }
    }
    if (left == kNullId || right == kNullId) return probe.null_value;
    if (left == right) return probe.equal_value;
    if (!probe.ladder.empty()) {
        const SignatureTable& signatures = *bound.signatures;
        for (const Step& step : probe.ladder) {
            if (Admits(step.need, step.distance, signatures, left, signatures, right)) {
                return step.value;
            }
        }
    }
    return probe.else_value;
}

double PairCeiling::BestWithLists(const Probe& probe, uint32_t left, uint32_t right,
                                  uint64_t a, uint64_t b) {
    const BoundComparison& bound = *probe.bound;
    const Cell list_a = CellOf(*bound.lists, a);
    const Cell list_b = CellOf(*bound.lists, b);
    const bool has_left = left != kNullId;
    const bool has_right = right != kNullId;
    const bool missing = (!has_left && list_a.Empty()) || (!has_right && list_b.Empty());
    const bool comparable = has_left && has_right;

    // Either row's value among the other's list. A value adopted since the alias map
    // was built is past its end and has no alias.
    bool member = false;
    if (bound.alias_ids != nullptr) {
        const auto alias = [&](uint32_t id) {
            return id < bound.alias_size ? bound.alias_ids[id] : kNullId;
        };
        if (has_left && !list_b.Empty()) member = Holds(list_b, alias(left));
        if (!member && has_right && !list_a.Empty()) {
            member = Holds(list_a, alias(right));
        }
    }
    const auto near = [&](const Step& step, uint32_t value, const Cell& cell) {
        return std::any_of(cell.begin, cell.end, [&](uint32_t element) {
            return Admits(step.need, step.distance, *bound.signatures, value,
                          *bound.list_signatures, element);
        });
    };

    double best = kNothing;
    for (const Step& step : probe.steps) {
        if (step.best_from_here <= best) return best;
        switch (step.type) {
            case LevelType::kNull:
                if (missing) return std::max(best, step.value);
                break;
            case LevelType::kExact:
                if (comparable && left == right) return std::max(best, step.value);
                break;
            case LevelType::kListContains:
                if (member) return std::max(best, step.value);
                break;
            case LevelType::kLevenshtein:
            case LevelType::kJaroWinkler:
                if (!comparable) break;
                if (left == right) return std::max(best, step.value);
                if (step.value > best &&
                    Admits(step.need, step.distance, *bound.signatures, left,
                           *bound.signatures, right)) {
                    best = step.value;
                }
                break;
            case LevelType::kContainsLevenshtein:
            case LevelType::kContainsJaroWinkler:
                if (step.value > best &&
                    (member || (has_left && near(step, left, list_b)) ||
                     (has_right && near(step, right, list_a)))) {
                    best = step.value;
                }
                break;
            default:
                return std::max(best, step.value);
        }
    }
    return best;
}

double PairCeiling::BestStrings(const Probe& probe, uint64_t a, uint64_t b) {
    const std::vector<BoundComparison::StringSlot>& slots = probe.bound->slots;
    for (const BoundComparison::StringSlot& slot : slots) {
        if (slot.strings->ids[a] == kNullId || slot.strings->ids[b] == kNullId) {
            return probe.null_value;
        }
    }
    double best = kNothing;
    for (const Step& step : probe.steps) {
        if (step.best_from_here <= best) return best;
        if (step.type == LevelType::kNull) continue;
        if (step.type == LevelType::kElse) return std::max(best, step.value);
        const BoundComparison::StringSlot& slot = slots[step.column];
        const uint32_t left = slot.strings->ids[a];
        const uint32_t right = slot.strings->ids[b];
        if (left == right) return std::max(best, step.value);
        if (step.type == LevelType::kExact || step.value <= best) continue;
        if (Admits(step.need, step.distance, *slot.signatures, left, *slot.signatures,
                   right)) {
            best = step.value;
        }
    }
    return best;
}

// Exact rather than a bound: a level fires where some pair of dates, one from each
// row, answers its question, so the answers of every pair are collected first.
double PairCeiling::BestPartialDate(const Probe& probe, uint64_t a, uint64_t b) {
    const BoundComparison& bound = *probe.bound;
    const uint32_t* dates = bound.partial_dates;
    if (bound.lists == nullptr) {
        const uint32_t left = bound.strings->ids[a];
        const uint32_t right = bound.strings->ids[b];
        if (left == kNullId || right == kNullId) return probe.null_value;
        return probe.by_date_match[PartialDateMatches(dates[left], dates[right])];
    }
    const Cell left = CellOf(*bound.lists, a);
    const Cell right = CellOf(*bound.lists, b);
    if (left.Empty() || right.Empty()) return probe.null_value;
    unsigned found = 0;
    for (const uint32_t* x = left.begin; x != left.end; ++x) {
        for (const uint32_t* y = right.begin; y != right.end; ++y) {
            found |= PartialDateMatches(dates[*x], dates[*y]);
        }
    }
    return probe.by_date_match[found];
}

double PairCeiling::BestDate(const Probe& probe, uint64_t a, uint64_t b) {
    const int32_t left = probe.bound->dates->values[a];
    const int32_t right = probe.bound->dates->values[b];
    if (left == kNullDate || right == kNullDate) return probe.null_value;
    const auto apart = static_cast<double>(
        std::abs(static_cast<int64_t>(left) - static_cast<int64_t>(right)));
    for (const Step& step : probe.steps) {
        if (step.type == LevelType::kElse ||
            (step.type == LevelType::kExact && apart == 0.0) ||
            (step.type == LevelType::kDateWithin && apart <= step.threshold)) {
            return step.value;
        }
    }
    return probe.widest;
}

// The latitude arc alone is a lower bound on the great-circle distance, with the
// slack `LevelMaybe` gives it.
double PairCeiling::BestCoordinates(const Probe& probe, uint64_t a, uint64_t b) {
    const std::vector<double>& latitude = probe.bound->numbers->values;
    const std::vector<double>& longitude = probe.bound->numbers2->values;
    if (std::isnan(latitude[a]) || std::isnan(latitude[b]) || std::isnan(longitude[a]) ||
        std::isnan(longitude[b])) {
        return probe.null_value;
    }
    const double arc = kKmPerDegreeLatitude * std::abs(latitude[a] - latitude[b]);
    for (const Step& step : probe.ladder) {
        if (arc <= step.threshold + 0.001) return step.value;
    }
    return probe.else_value;
}

// The sizes bound both measures: the intersection is at most the smaller set and the
// union at least the larger.
double PairCeiling::BestSet(const Probe& probe, uint64_t a, uint64_t b) {
    const Cell left = CellOf(*probe.bound->lists, a);
    const Cell right = CellOf(*probe.bound->lists, b);
    if (left.Empty() || right.Empty()) return probe.null_value;
    const auto smaller = static_cast<double>(std::min(left.Size(), right.Size()));
    const auto larger = static_cast<double>(std::max(left.Size(), right.Size()));
    double best = kNothing;
    for (const Step& step : probe.steps) {
        if (step.best_from_here <= best) return best;
        switch (step.type) {
            case LevelType::kNull:
                break;
            case LevelType::kExact:
                if (smaller == larger && std::equal(left.begin, left.end, right.begin)) {
                    return std::max(best, step.value);
                }
                break;
            case LevelType::kListOverlap:
                if (smaller >= step.threshold) best = std::max(best, step.value);
                break;
            case LevelType::kListJaccard:
                if (smaller / larger >= step.threshold) best = std::max(best, step.value);
                break;
            default:
                return std::max(best, step.value);
        }
    }
    return best;
}

double PairCeiling::Best(const Probe& probe, uint64_t a, uint64_t b) const {
    switch (probe.shape) {
        case Shape::kString:
            return BestString(probe, a, b);
        case Shape::kStrings:
            return BestStrings(probe, a, b);
        case Shape::kPartialDate:
            return BestPartialDate(probe, a, b);
        case Shape::kDate:
            return BestDate(probe, a, b);
        case Shape::kBoolean: {
            const int8_t left = probe.bound->booleans->values[a];
            const int8_t right = probe.bound->booleans->values[b];
            if (left == kNullBoolean || right == kNullBoolean) return probe.null_value;
            return left == right ? probe.equal_value : probe.else_value;
        }
        case Shape::kCoordinates:
            return BestCoordinates(probe, a, b);
        case Shape::kSet:
            return BestSet(probe, a, b);
        case Shape::kGeneric:
            break;
    }
    return BestGeneric(probe, a, b);
}

double PairCeiling::Sum(double base, uint64_t a, uint64_t b) const {
    double total = base;
    for (const Probe& probe : probes_) total += Best(probe, a, b);
    return total;
}

bool PairCeiling::Reaches(double base, double target, uint64_t a, uint64_t b) const {
    double total = base;
    for (size_t i = 0; i < order_.size(); ++i) {
        total += Best(probes_[order_[i]], a, b);
        if (total + widest_after_[i] < target) return false;
    }
    return total >= target;
}

}  // namespace cpplink
