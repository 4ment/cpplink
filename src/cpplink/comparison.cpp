// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/comparison.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include "cpplink/string_metrics.hpp"

namespace cpplink {
namespace {

// Intersection size of two rows of a list column. Both are sorted and deduplicated
// at load, so this is a linear merge with no hashing and no allocation.
uint32_t OverlapSize(const StringListColumn& column, uint64_t a, uint64_t b) {
    uint64_t i = column.offsets[a];
    const uint64_t i_end = column.offsets[a + 1];
    uint64_t j = column.offsets[b];
    const uint64_t j_end = column.offsets[b + 1];
    uint32_t shared = 0;
    while (i < i_end && j < j_end) {
        const uint32_t left = column.ids[i];
        const uint32_t right = column.ids[j];
        if (left == right) {
            ++shared;
            ++i;
            ++j;
        } else if (left < right) {
            ++i;
        } else {
            ++j;
        }
    }
    return shared;
}

// Whether one row of a list column holds this value id. The cells are sorted at
// load, so the scan stops at the first id past the one sought and never runs the
// whole list.
bool ListContains(const StringListColumn& column, uint64_t row, uint32_t id) {
    if (id == kNullId) return false;
    const uint64_t end = column.offsets[row + 1];
    for (uint64_t i = column.offsets[row]; i < end; ++i) {
        if (column.ids[i] == id) return true;
        if (column.ids[i] > id) return false;
    }
    return false;
}

bool SameSet(const StringListColumn& column, uint64_t a, uint64_t b) {
    const uint64_t size_a = column.offsets[a + 1] - column.offsets[a];
    const uint64_t size_b = column.offsets[b + 1] - column.offsets[b];
    if (size_a != size_b) return false;
    const uint32_t* ids = column.ids.data();
    return std::equal(ids + column.offsets[a], ids + column.offsets[a + 1],
                      ids + column.offsets[b]);
}

// A date of birth as eight digits, DDMMYYYY, with 00 for an unknown day or month.
// Packed as `year << 9 | month << 5 | day`, which is never 0 because the year
// must be known. Anything else is refused with the reason, since a value that is
// not a date cannot be compared as one and guessing would make a level fire on
// a pair it should not.
bool ParsePartialDate(std::string_view text, uint32_t* packed, std::string* why) {
    if (text.size() != 8) {
        *why = "it is " + std::to_string(text.size()) + " characters, not 8";
        return false;
    }
    uint32_t digits[8];
    for (size_t i = 0; i < 8; ++i) {
        if (text[i] < '0' || text[i] > '9') {
            *why = "it holds a character that is not a digit";
            return false;
        }
        digits[i] = static_cast<uint32_t>(text[i] - '0');
    }
    const uint32_t day = (digits[0] * 10) + digits[1];
    const uint32_t month = (digits[2] * 10) + digits[3];
    const uint32_t year =
        (digits[4] * 1000) + (digits[5] * 100) + (digits[6] * 10) + digits[7];
    if (year == 0) {
        *why = "its year is 0000";
        return false;
    }
    if (month > 12) {
        *why = "its month is " + std::to_string(month);
        return false;
    }
    if (day > 31) {
        *why = "its day is " + std::to_string(day);
        return false;
    }
    *packed = (year << 9u) | (month << 5u) | day;
    return true;
}

constexpr uint32_t DateYear(uint32_t date) { return date >> 9u; }
constexpr uint32_t DateMonth(uint32_t date) { return (date >> 5u) & 15u; }
constexpr uint32_t DateDay(uint32_t date) { return date & 31u; }
constexpr bool DateComplete(uint32_t date) {
    return DateMonth(date) != 0 && DateDay(date) != 0;
}

// Whether two complete, different dates are one keying error apart as they were
// written, DDMMYYYY: one digit wrong, two adjacent digits swapped, or the day and
// month swapped whole. The digits are rebuilt from the parts, which hold exactly
// what the eight characters did.
bool OneKeyingError(uint32_t left, uint32_t right) {
    if (DateYear(left) == DateYear(right) && DateDay(left) == DateMonth(right) &&
        DateMonth(left) == DateDay(right)) {
        return true;
    }
    auto digits = [](uint32_t date, char* out) {
        const uint32_t day = DateDay(date);
        const uint32_t month = DateMonth(date);
        const uint32_t year = DateYear(date);
        out[0] = static_cast<char>(day / 10);
        out[1] = static_cast<char>(day % 10);
        out[2] = static_cast<char>(month / 10);
        out[3] = static_cast<char>(month % 10);
        out[4] = static_cast<char>(year / 1000);
        out[5] = static_cast<char>(year / 100 % 10);
        out[6] = static_cast<char>(year / 10 % 10);
        out[7] = static_cast<char>(year % 10);
    };
    char x[8];
    char y[8];
    digits(left, x);
    digits(right, y);
    int first = -1;
    int differing = 0;
    for (int i = 0; i < 8; ++i) {
        if (x[i] != y[i]) {
            if (first < 0) first = i;
            ++differing;
        }
    }
    if (differing == 1) return true;
    return differing == 2 && first < 7 && x[first] != x[first + 1] &&
           x[first] == y[first + 1] && x[first + 1] == y[first];
}

// The partial_date question for one pair of dates. An unknown part never
// disagrees; two dates that are not both complete can only be compatible, so two
// records that both say "1978" share a year and are never a full match.
bool PartialDatesMatch(DateMatch match, uint32_t left, uint32_t right) {
    if (left == 0 || right == 0) return false;
    const bool complete = DateComplete(left) && DateComplete(right);
    switch (match) {
        case DateMatch::kFull:
            return complete && left == right;
        case DateMatch::kTypo:
            return complete && left != right && OneKeyingError(left, right);
        case DateMatch::kCompatibleMonth:
        case DateMatch::kCompatibleYear: {
            if (complete || DateYear(left) != DateYear(right)) return false;
            const uint32_t month_l = DateMonth(left);
            const uint32_t month_r = DateMonth(right);
            const uint32_t day_l = DateDay(left);
            const uint32_t day_r = DateDay(right);
            if (month_l != 0 && month_r != 0 && month_l != month_r) return false;
            if (day_l != 0 && day_r != 0 && day_l != day_r) return false;
            if (match == DateMatch::kCompatibleMonth) {
                return month_l != 0 && month_r != 0;
            }
            return true;
        }
    }
    return false;
}

// The partial_date table for one dictionary: every distinct value parsed once, or
// 0 where it is not a date. Bind refuses the column on the first such value;
// ResizeTables, extending a table over values a query adopted, leaves it at 0 so
// it matches nothing.
void ParseDates(const Dictionary& dict, std::vector<uint32_t>* table) {
    const auto from = static_cast<uint32_t>(table->size());
    table->resize(dict.Size(), 0);
    std::string why;
    for (uint32_t id = from; id < dict.Size(); ++id) {
        uint32_t packed = 0;
        if (ParsePartialDate(dict.Value(id), &packed, &why)) table->at(id) = packed;
    }
}

}  // namespace

bool ComparisonSet::Bind(const Schema& schema, const RecordStore& store,
                         std::string* error, bool use_signatures, bool use_ladders) {
    bound_.clear();
    tables_.clear();
    table_dicts_.clear();
    date_tables_.clear();
    date_dicts_.clear();
    width_ = 0;
    dataset_starts_ = store.dataset_starts();
    // Several comparisons can read the same column, and the signatures belong to
    // the column's values, so they are built once per dictionary and shared.
    std::vector<std::pair<const Dictionary*, SignatureTable*>> built;
    for (const ComparisonSpec& spec : schema.comparisons) {
        BoundComparison bound;
        bound.spec = &spec;
        bound.bits = spec.bits;
        bound.shift = spec.shift;

        for (size_t i = 0; i < spec.columns.size(); ++i) {
            size_t index = 0;
            bool found = false;
            for (size_t c = 0; c < schema.columns.size(); ++c) {
                if (schema.columns[c].name == spec.columns[i]) {
                    index = c;
                    found = true;
                    break;
                }
            }
            if (!found) {
                *error = "comparison \"" + spec.name + "\" names unknown column \"" +
                         spec.columns[i] + "\"";
                return false;
            }
            const Column& column = store.column(index);
            if (const auto* typed = std::get_if<StringColumn>(&column)) {
                if (bound.strings == nullptr) bound.strings = typed;
                bound.slots.push_back({typed, nullptr});
            } else if (const auto* typed = std::get_if<DateColumn>(&column)) {
                bound.dates = typed;
            } else if (const auto* typed = std::get_if<BooleanColumn>(&column)) {
                bound.booleans = typed;
            } else if (const auto* typed = std::get_if<StringListColumn>(&column)) {
                bound.lists = typed;
            } else if (const auto* typed = std::get_if<DoubleColumn>(&column)) {
                if (i == 0) {
                    bound.numbers = typed;
                } else {
                    bound.numbers2 = typed;
                }
            }
        }
        bool fuzzy = false;
        bool list_fuzzy = false;
        bool contains = false;
        bool partial_date = false;
        // Which slots a fuzzy level reads: a table is built only for those, since
        // an exact level never touches a character and has no use for one.
        std::vector<bool> slot_fuzzy(bound.slots.size(), false);
        for (const LevelSpec& level : spec.levels) {
            if (level.type == LevelType::kLevenshtein ||
                level.type == LevelType::kJaroWinkler) {
                fuzzy = true;
                if (level.column < slot_fuzzy.size()) slot_fuzzy[level.column] = true;
            } else if (level.type == LevelType::kListLevenshtein ||
                       level.type == LevelType::kListJaroWinkler) {
                list_fuzzy = true;
            } else if (level.type == LevelType::kContainsLevenshtein ||
                       level.type == LevelType::kContainsJaroWinkler) {
                // A fuzzy membership level reads a value of one dictionary
                // against elements of the other, so it wants both tables -- and
                // the alias map besides, for the exact hit it short-circuits on.
                fuzzy = true;
                list_fuzzy = true;
                contains = true;
                if (!slot_fuzzy.empty()) slot_fuzzy[0] = true;
            } else if (level.type == LevelType::kListContains) {
                contains = true;
            } else if (level.type == LevelType::kPartialDate) {
                partial_date = true;
            }
        }
        if (partial_date) {
            // Parsed once per distinct value, so the pair path reads packed
            // integers. A value that is not a date fails the run here, before a
            // pair is compared, and names the value and the reason. A date beside
            // its aliases gets a table per dictionary, since ids are per column.
            if (bound.strings == nullptr && bound.lists == nullptr) {
                *error = "comparison \"" + spec.name +
                         "\" has a partial_date level but no string column of dates";
                return false;
            }
            auto parse = [&](const Dictionary& dict, const std::string& column) {
                auto table = std::make_unique<std::vector<uint32_t>>(dict.Size(), 0);
                std::string why;
                for (uint32_t id = 0; id < dict.Size(); ++id) {
                    uint32_t packed = 0;
                    if (!ParsePartialDate(dict.Value(id), &packed, &why)) {
                        *error = "column \"" + column + "\" holds \"" +
                                 std::string(dict.Value(id)) + "\", which comparison \"" +
                                 spec.name + "\" cannot read as a DDMMYYYY date: " + why;
                        return static_cast<const uint32_t*>(nullptr);
                    }
                    (*table)[id] = packed;
                }
                date_tables_.push_back(std::move(table));
                date_dicts_.push_back(&dict);
                return static_cast<const uint32_t*>(date_tables_.back()->data());
            };
            if (bound.strings != nullptr) {
                bound.partial_dates = parse(bound.strings->dict, spec.columns.front());
                if (bound.partial_dates == nullptr) return false;
            }
            if (bound.lists != nullptr) {
                bound.list_partial_dates = parse(bound.lists->dict, spec.columns.back());
                if (bound.list_partial_dates == nullptr) return false;
            }
        }
        // Signatures belong to a dictionary rather than to a comparison, so the
        // same table serves every comparison reading that column -- and a list
        // column asked for by a pairwise level is just another dictionary.
        auto table_for = [&](const Dictionary* dict) {
            for (const auto& entry : built) {
                if (entry.first == dict) return entry.second;
            }
            tables_.push_back(std::make_unique<SignatureTable>());
            table_dicts_.push_back(dict);
            tables_.back()->Build(*dict);
            built.emplace_back(dict, tables_.back().get());
            return tables_.back().get();
        };
        if (use_signatures && fuzzy && bound.strings != nullptr) {
            for (size_t i = 0; i < bound.slots.size(); ++i) {
                if (slot_fuzzy[i]) {
                    bound.slots[i].signatures = table_for(&bound.slots[i].strings->dict);
                }
            }
            bound.signatures = bound.slots.front().signatures;
        }
        if (use_signatures && list_fuzzy && bound.lists != nullptr) {
            bound.list_signatures = table_for(&bound.lists->dict);
        }
        if (contains && bound.strings != nullptr && bound.lists != nullptr) {
            // One pass over the list column's dictionary to index it, then one
            // over the scalar column's to translate it. Both are dictionaries,
            // not rows: aligning 150k surnames against 200k nicknames costs
            // nothing beside the pairs the result is then asked about.
            std::unordered_map<std::string_view, uint32_t> index;
            const Dictionary& target = bound.lists->dict;
            index.reserve(target.Size());
            for (uint32_t id = 0; id < target.Size(); ++id) {
                index.emplace(target.Value(id), id);
            }
            const Dictionary& source = bound.strings->dict;
            auto map = std::make_unique<std::vector<uint32_t>>(source.Size(), kNullId);
            for (uint32_t id = 0; id < source.Size(); ++id) {
                const auto found = index.find(source.Value(id));
                if (found != index.end()) (*map)[id] = found->second;
            }
            bound.alias_size = source.Size();
            alias_maps_.push_back(std::move(map));
            bound.alias_ids = alias_maps_.back()->data();
        }

        // The ladders: each maximal run of one fuzzy string type over one slot.
        // The screen is the loosest rung -- the lowest similarity, the widest
        // distance -- so that one screened metric call answers every rung with
        // the verdict it would give alone; the rungs need not be ordered for
        // that, only screened at the loosest of them.
        const size_t count = spec.levels.size();
        bound.run_end.resize(count);
        bound.run_screen.resize(count, 0.0);
        for (size_t i = 0; i < count; ++i) {
            const LevelSpec& head = spec.levels[i];
            size_t end = i + 1;
            double screen = head.threshold;
            if (use_ladders && (head.type == LevelType::kLevenshtein ||
                                head.type == LevelType::kJaroWinkler)) {
                while (end < count && spec.levels[end].type == head.type &&
                       spec.levels[end].column == head.column) {
                    const double threshold = spec.levels[end].threshold;
                    screen = head.type == LevelType::kJaroWinkler
                                 ? std::min(screen, threshold)
                                 : std::max(screen, threshold);
                    ++end;
                }
            }
            bound.run_end[i] = static_cast<uint8_t>(end);
            bound.run_screen[i] = screen;
        }

        for (const LevelSpec& level : spec.levels) {
            if (level.directed && store.NumDatasets() < 2) {
                *error = "comparison \"" + spec.name +
                         "\" has a directed date_within level, which reads which "
                         "input a row came from; it needs two inputs and one was given";
                return false;
            }
        }

        bound_.push_back(bound);
        width_ = static_cast<uint8_t>(width_ + bound.bits);
    }
    return true;
}

void ComparisonSet::ResizeTables() {
    for (size_t i = 0; i < tables_.size(); ++i) {
        tables_[i]->Extend(*table_dicts_[i]);
    }
    // A date table extends in place and may move, so every comparison pointing
    // at it is pointed at it again.
    for (size_t i = 0; i < date_tables_.size(); ++i) {
        const uint32_t* before = date_tables_[i]->data();
        ParseDates(*date_dicts_[i], date_tables_[i].get());
        for (BoundComparison& bound : bound_) {
            if (bound.partial_dates == before)
                bound.partial_dates = date_tables_[i]->data();
            if (bound.list_partial_dates == before)
                bound.list_partial_dates = date_tables_[i]->data();
        }
    }
}

bool ComparisonSet::PartialDateFires(const BoundComparison& comparison,
                                     const LevelSpec& level, uint64_t a, uint64_t b) {
    // A row's dates are its scalar, where the comparison reads one, and its cell
    // of the list column, where it reads one: a date beside its aliases holds
    // both. Each side is a run of packed dates of at most one scalar and a cell,
    // walked without gathering them anywhere.
    auto for_each_date = [&comparison](uint64_t row, auto&& visit) {
        if (comparison.partial_dates != nullptr) {
            const uint32_t id = comparison.strings->ids[row];
            if (id != kNullId && visit(comparison.partial_dates[id])) return true;
        }
        if (comparison.list_partial_dates != nullptr) {
            const StringListColumn& lists = *comparison.lists;
            for (uint64_t k = lists.offsets[row]; k < lists.offsets[row + 1]; ++k) {
                if (visit(comparison.list_partial_dates[lists.ids[k]])) return true;
            }
        }
        return false;
    };
    return for_each_date(a, [&](uint32_t x) {
        return for_each_date(
            b, [&](uint32_t y) { return PartialDatesMatch(level.date_match, x, y); });
    });
}

uint64_t ComparisonSet::SignatureBytes() const {
    uint64_t bytes = 0;
    for (const auto& table : tables_) bytes += table->BytesUsed();
    return bytes;
}

inline bool ComparisonSet::IsNull(const BoundComparison& comparison, uint64_t row) {
    if (comparison.strings != nullptr && comparison.lists != nullptr) {
        // A list_contains comparison reads two columns and fires in either
        // direction, so a row only makes it unevaluable when it holds neither
        // part: with no value of its own and no list to be searched, no partner
        // can produce a match. Requiring both would be wrong in the other
        // direction -- it would let the null level pre-empt a level that fires.
        return comparison.strings->ids[row] == kNullId &&
               comparison.lists->offsets[row + 1] == comparison.lists->offsets[row];
    }
    if (comparison.strings != nullptr) {
        // Every string column the comparison names, so an address whose username
        // is empty is missing for the whole comparison: a level reading either
        // half would have nothing on one side, and null is not "else".
        return std::any_of(comparison.slots.begin(), comparison.slots.end(),
                           [row](const BoundComparison::StringSlot& slot) {
                               return slot.strings->ids[row] == kNullId;
                           });
    }
    if (comparison.dates != nullptr) {
        return comparison.dates->values[row] == kNullDate;
    }
    if (comparison.booleans != nullptr) {
        return comparison.booleans->values[row] == kNullBoolean;
    }
    if (comparison.lists != nullptr) {
        return comparison.lists->offsets[row + 1] == comparison.lists->offsets[row];
    }
    if (comparison.numbers != nullptr) {
        if (std::isnan(comparison.numbers->values[row])) return true;
        if (comparison.numbers2 != nullptr &&
            std::isnan(comparison.numbers2->values[row])) {
            return true;
        }
        return false;
    }
    return true;
}

bool ComparisonSet::StringLevelFires(const LevelSpec& level, uint32_t left,
                                     uint32_t right) {
    // The fuzzy levels are StringRunLevel's, a run of one included. A null equals
    // nothing, not even another null.
    return level.type == LevelType::kExact && left != kNullId && left == right;
}

uint8_t ComparisonSet::StringRunLevel(const BoundComparison& comparison, size_t first,
                                      size_t end, uint32_t left, uint32_t right) {
    const std::vector<LevelSpec>& levels = comparison.spec->levels;
    const LevelSpec& head = levels[first];
    const BoundComparison::StringSlot& slot = comparison.slots[head.column];
    const SignatureTable* signatures = slot.signatures;
    const auto none = static_cast<uint8_t>(end);
    if (left == kNullId || right == kNullId) return none;
    // Identical ids: distance zero and similarity one, so the first rung fires.
    if (left == right) return static_cast<uint8_t>(first);
    const double screen = comparison.run_screen[first];

    if (head.type == LevelType::kJaroWinkler) {
        double similarity = 0.0;
        double length_bound = 0.0;
        bool computed = false;
        for (size_t i = first; i < end; ++i) {
            const double threshold = levels[i].threshold;
            // Two loads and two popcounts, and the strings are never touched. On a
            // candidate set this rejects the great majority of pairs, which is the
            // only reason the fuzzy levels are affordable at all.
            if (signatures != nullptr &&
                JaroWinklerUpperBound(signatures->Mask(left), signatures->Length(left),
                                      signatures->Mask(right),
                                      signatures->Length(right)) < threshold) {
                continue;
            }
            if (!computed) {
                const std::string_view a = slot.strings->dict.Value(left);
                const std::string_view b = slot.strings->dict.Value(right);
                length_bound = JaroWinklerLengthBound(a.size(), b.size());
                if (length_bound < screen) return none;
                similarity = JaroWinklerScreened(a, b, screen);
                computed = true;
            }
            // Both bounds are the ones `JaroWinklerAtLeast` tests, in its order.
            if (length_bound < threshold) continue;
            if (similarity >= threshold) return static_cast<uint8_t>(i);
        }
        return none;
    }

    int distance = 0;
    bool computed = false;
    for (size_t i = first; i < end; ++i) {
        const int limit = static_cast<int>(levels[i].threshold);
        if (signatures != nullptr &&
            LevenshteinLowerBound(signatures->Mask(left), signatures->Length(left),
                                  signatures->Mask(right),
                                  signatures->Length(right)) > limit) {
            continue;
        }
        if (!computed) {
            // Bounded at the widest rung: exact wherever any rung could fire, and
            // past every one of them otherwise.
            distance = BoundedLevenshtein(slot.strings->dict.Value(left),
                                          slot.strings->dict.Value(right),
                                          static_cast<int>(screen));
            computed = true;
        }
        if (distance <= limit) return static_cast<uint8_t>(i);
    }
    return none;
}

// The pairwise levels, over the cross product of two cells.
//
// The cost is |a| x |b| metric evaluations where every other fuzzy level pays
// one, which is why the two cheap tests in front of it matter more here than
// anywhere else: a shared element settles the level outright, and the signature
// bound rejects an element pair for two popcounts. Neither reads a character.
bool ComparisonSet::ClosestPairFires(const BoundComparison& comparison,
                                     const LevelSpec& level, uint64_t a, uint64_t b,
                                     bool bounds_only) {
    const StringListColumn& lists = *comparison.lists;
    const uint64_t a_begin = lists.offsets[a];
    const uint64_t a_end = lists.offsets[a + 1];
    const uint64_t b_begin = lists.offsets[b];
    const uint64_t b_end = lists.offsets[b + 1];
    // An empty list holds no element pair, so there is nothing that could fire.
    if (a_begin == a_end || b_begin == b_end) return false;

    const bool jaro = level.type == LevelType::kListJaroWinkler;
    const int limit = static_cast<int>(level.threshold);
    // A shared element is a pair at distance zero and similarity one, which no
    // other pair of the two cells can beat. Finding one therefore settles the
    // level either way, and both cells are sorted, so it is a linear merge in
    // front of a quadratic walk rather than a special case of it.
    if (OverlapSize(lists, a, b) > 0) {
        return jaro ? level.threshold <= 1.0 : limit >= 0;
    }

    const SignatureTable* signatures = comparison.list_signatures;
    const Dictionary& dict = lists.dict;
    for (uint64_t i = a_begin; i < a_end; ++i) {
        const uint32_t left = lists.ids[i];
        for (uint64_t j = b_begin; j < b_end; ++j) {
            const uint32_t right = lists.ids[j];
            // The cells share no element, so no two ids here are equal and the
            // identical-value shortcut the scalar levels take cannot apply.
            if (signatures != nullptr) {
                if (jaro) {
                    if (JaroWinklerUpperBound(
                            signatures->Mask(left), signatures->Length(left),
                            signatures->Mask(right),
                            signatures->Length(right)) < level.threshold) {
                        continue;
                    }
                } else if (LevenshteinLowerBound(signatures->Mask(left),
                                                 signatures->Length(left),
                                                 signatures->Mask(right),
                                                 signatures->Length(right)) > limit) {
                    continue;
                }
            }
            if (bounds_only) return true;
            if (jaro) {
                if (JaroWinklerAtLeast(dict.Value(left), dict.Value(right),
                                       level.threshold)) {
                    return true;
                }
            } else if (BoundedLevenshtein(dict.Value(left), dict.Value(right), limit) <=
                       limit) {
                return true;
            }
        }
    }
    return false;
}

// One direction of a fuzzy membership level: a value of the scalar column against
// every element of one row's list.
//
// The two columns have separate dictionaries, so this is the one place a level
// reads a value id of each -- which is why the signature tables of both are held,
// and why the exact hit is asked of the alias map rather than of an id equality.
bool ComparisonSet::NearCell(const BoundComparison& comparison, const LevelSpec& level,
                             uint32_t value, uint64_t row, bool bounds_only) {
    if (value == kNullId) return false;
    const StringListColumn& lists = *comparison.lists;
    const uint64_t begin = lists.offsets[row];
    const uint64_t end = lists.offsets[row + 1];
    if (begin == end) return false;

    const bool jaro = level.type == LevelType::kContainsJaroWinkler;
    const int limit = static_cast<int>(level.threshold);
    // Membership is the value at distance zero from itself, which no element can
    // beat, so an exact hit settles this direction either way. The alias map has
    // it for one integer lookup and a walk over sorted ids.
    if (comparison.alias_ids != nullptr && value < comparison.alias_size &&
        ListContains(lists, row, comparison.alias_ids[value])) {
        return jaro ? level.threshold <= 1.0 : limit >= 0;
    }

    const std::string_view text = comparison.strings->dict.Value(value);
    const SignatureTable* scalar = comparison.signatures;
    const SignatureTable* elements = comparison.list_signatures;
    const bool bounded = scalar != nullptr && elements != nullptr;
    for (uint64_t i = begin; i < end; ++i) {
        const uint32_t element = lists.ids[i];
        if (bounded) {
            if (jaro) {
                if (JaroWinklerUpperBound(scalar->Mask(value), scalar->Length(value),
                                          elements->Mask(element),
                                          elements->Length(element)) < level.threshold) {
                    continue;
                }
            } else if (LevenshteinLowerBound(scalar->Mask(value), scalar->Length(value),
                                             elements->Mask(element),
                                             elements->Length(element)) > limit) {
                continue;
            }
        }
        if (bounds_only) return true;
        const std::string_view other = lists.dict.Value(element);
        if (jaro) {
            if (JaroWinklerAtLeast(text, other, level.threshold)) return true;
        } else if (BoundedLevenshtein(text, other, limit) <= limit) {
            return true;
        }
    }
    return false;
}

// Both directions, for the reason the exact level tests both: the relation is
// asymmetric, and "Bill is one of William's aliases" is evidence whichever row
// was drawn first. Comparing the two alias lists to each other instead would be
// the pairwise level above, which agrees where membership does not.
bool ComparisonSet::NearListFires(const BoundComparison& comparison,
                                  const LevelSpec& level, uint64_t a, uint64_t b,
                                  bool bounds_only) {
    return NearCell(comparison, level, comparison.strings->ids[a], b, bounds_only) ||
           NearCell(comparison, level, comparison.strings->ids[b], a, bounds_only);
}

uint8_t ComparisonSet::LevelForValues(size_t comparison, uint32_t left,
                                      uint32_t right) const {
    const BoundComparison& bound = bound_[comparison];
    const std::vector<LevelSpec>& levels = bound.spec->levels;
    for (size_t i = 0; i < levels.size();) {
        const LevelSpec& level = levels[i];
        if (level.type == LevelType::kElse) return static_cast<uint8_t>(i);
        if (level.type == LevelType::kLevenshtein ||
            level.type == LevelType::kJaroWinkler) {
            const size_t end = bound.run_end[i];
            const uint8_t hit = StringRunLevel(bound, i, end, left, right);
            if (hit < end) return hit;
            i = end;
            continue;
        }
        // The null level is not a value's business; every other type falls to
        // StringLevelFires, which answers false for what it does not evaluate.
        if (level.type != LevelType::kNull && StringLevelFires(level, left, right)) {
            return static_cast<uint8_t>(i);
        }
        ++i;
    }
    return static_cast<uint8_t>(levels.size() - 1);
}

bool ComparisonSet::StringLevelForValues(size_t comparison, size_t level, uint32_t left,
                                         uint32_t right) const {
    const BoundComparison& bound = bound_[comparison];
    const LevelSpec& spec = bound.spec->levels[level];
    if (spec.type == LevelType::kLevenshtein || spec.type == LevelType::kJaroWinkler) {
        // One rung of the run, which is what the level would be asked alone. The
        // screen is the run's, looser than this rung's threshold and so still
        // admissible for it.
        return StringRunLevel(bound, level, level + 1, left, right) == level;
    }
    if (spec.type == LevelType::kNull || spec.type == LevelType::kElse) return false;
    return StringLevelFires(spec, left, right);
}

bool ComparisonSet::LevelFires(const BoundComparison& comparison, size_t index,
                               uint64_t a, uint64_t b) const {
    const LevelSpec& level = comparison.spec->levels[index];
    switch (level.type) {
        case LevelType::kNull:
            return IsNull(comparison, a) || IsNull(comparison, b);

        case LevelType::kElse:
            return true;

        case LevelType::kExact:
            if (comparison.strings != nullptr) {
                const StringColumn& strings = *comparison.slots[level.column].strings;
                return StringLevelFires(level, strings.ids[a], strings.ids[b]);
            }
            if (comparison.dates != nullptr) {
                const int32_t left = comparison.dates->values[a];
                return left != kNullDate && left == comparison.dates->values[b];
            }
            if (comparison.booleans != nullptr) {
                const int8_t left = comparison.booleans->values[a];
                return left != kNullBoolean && left == comparison.booleans->values[b];
            }
            if (comparison.lists != nullptr) return SameSet(*comparison.lists, a, b);
            if (comparison.numbers != nullptr) {
                const double left = comparison.numbers->values[a];
                return !std::isnan(left) && left == comparison.numbers->values[b];
            }
            return false;

        case LevelType::kLevenshtein:
        case LevelType::kJaroWinkler: {
            // A fuzzy level alone is a run of one: the same code, one rung.
            const StringColumn& strings = *comparison.slots[level.column].strings;
            return StringRunLevel(comparison, index, index + 1, strings.ids[a],
                                  strings.ids[b]) == index;
        }

        case LevelType::kDateWithin: {
            const int32_t left = comparison.dates->values[a];
            const int32_t right = comparison.dates->values[b];
            if (left == kNullDate || right == kNullDate) return false;
            int64_t difference = static_cast<int64_t>(right) - static_cast<int64_t>(left);
            if (level.directed) {
                // Later input minus earlier input, whichever argument is which:
                // the sampler and the enumerator do not agree on the order of a
                // pair, and the level must not depend on it. Two rows of one
                // input have no earlier side and fall through to the window.
                const size_t side_a = DatasetOf(a);
                const size_t side_b = DatasetOf(b);
                if (side_a != side_b) {
                    if (side_a > side_b) difference = -difference;
                    return difference >= 0 &&
                           static_cast<double>(difference) <= level.threshold;
                }
            }
            return static_cast<double>(std::abs(difference)) <= level.threshold;
        }

        case LevelType::kNumericWithin: {
            const double left = comparison.numbers->values[a];
            const double right = comparison.numbers->values[b];
            if (std::isnan(left) || std::isnan(right)) return false;
            return std::abs(left - right) <= level.threshold;
        }

        case LevelType::kPercentageWithin: {
            // splink's definition, kept strict and with its denominator: the
            // larger of the two values, not their mean or the left one. Two
            // equal values, zero included, are at zero difference and fire.
            const double left = comparison.numbers->values[a];
            const double right = comparison.numbers->values[b];
            if (std::isnan(left) || std::isnan(right)) return false;
            if (left == right) return true;
            const double larger = std::max(left, right);
            if (larger == 0.0) return false;
            return std::abs(left - right) / larger < level.threshold;
        }

        case LevelType::kGeoWithin: {
            const double lat_a = comparison.numbers->values[a];
            const double lat_b = comparison.numbers->values[b];
            const double lon_a = comparison.numbers2->values[a];
            const double lon_b = comparison.numbers2->values[b];
            if (std::isnan(lat_a) || std::isnan(lat_b) || std::isnan(lon_a) ||
                std::isnan(lon_b)) {
                return false;
            }
            return HaversineKm(lat_a, lon_a, lat_b, lon_b) <= level.threshold;
        }

        case LevelType::kListOverlap:
            return static_cast<double>(OverlapSize(*comparison.lists, a, b)) >=
                   level.threshold;

        case LevelType::kListJaccard: {
            const uint32_t shared = OverlapSize(*comparison.lists, a, b);
            const uint64_t size_a =
                comparison.lists->offsets[a + 1] - comparison.lists->offsets[a];
            const uint64_t size_b =
                comparison.lists->offsets[b + 1] - comparison.lists->offsets[b];
            const uint64_t together = size_a + size_b - shared;
            if (together == 0) return false;
            return static_cast<double>(shared) / static_cast<double>(together) >=
                   level.threshold;
        }

        case LevelType::kListLevenshtein:
        case LevelType::kListJaroWinkler:
            return ClosestPairFires(comparison, level, a, b, false);

        case LevelType::kContainsLevenshtein:
        case LevelType::kContainsJaroWinkler:
            return NearListFires(comparison, level, a, b, false);

        case LevelType::kPartialDate:
            return PartialDateFires(comparison, level, a, b);

        case LevelType::kListContains: {
            // Both directions, because the relation is asymmetric: a nickname
            // list is a property of the row that owns it, and "Bill is one of
            // William's aliases" is evidence whichever row was drawn first.
            // Intersecting the two lists instead would agree on two rows that
            // share an alias without either being the other's name.
            if (comparison.alias_ids == nullptr) return false;
            const uint32_t left = comparison.strings->ids[a];
            const uint32_t right = comparison.strings->ids[b];
            if (left != kNullId && left < comparison.alias_size &&
                ListContains(*comparison.lists, b, comparison.alias_ids[left])) {
                return true;
            }
            return right != kNullId && right < comparison.alias_size &&
                   ListContains(*comparison.lists, a, comparison.alias_ids[right]);
        }
    }
    return false;
}

// The cheap half of `LevelFires`. Every case here either evaluates the level
// exactly, because that costs a load and a compare, or answers with an admissible
// bound that can only ever say "maybe" where the truth is "no".
bool ComparisonSet::LevelMaybe(const BoundComparison& comparison, size_t index,
                               uint64_t a, uint64_t b) const {
    const LevelSpec& level = comparison.spec->levels[index];
    switch (level.type) {
        case LevelType::kNull:
        case LevelType::kElse:
        case LevelType::kExact:
        case LevelType::kDateWithin:
        case LevelType::kNumericWithin:
        case LevelType::kPercentageWithin:
        case LevelType::kListContains:
        case LevelType::kPartialDate:
            // Exact already, and cheaper than any bound would be: two integer
            // lookups and a walk over a cell that holds a handful of ids.
            return LevelFires(comparison, index, a, b);

        case LevelType::kLevenshtein: {
            const BoundComparison::StringSlot& slot = comparison.slots[level.column];
            const uint32_t left = slot.strings->ids[a];
            const uint32_t right = slot.strings->ids[b];
            if (left == kNullId || right == kNullId) return false;
            if (left == right) return true;
            if (slot.signatures == nullptr) return true;
            return LevenshteinLowerBound(
                       slot.signatures->Mask(left), slot.signatures->Length(left),
                       slot.signatures->Mask(right), slot.signatures->Length(right)) <=
                   static_cast<int>(level.threshold);
        }

        case LevelType::kJaroWinkler: {
            const BoundComparison::StringSlot& slot = comparison.slots[level.column];
            const uint32_t left = slot.strings->ids[a];
            const uint32_t right = slot.strings->ids[b];
            if (left == kNullId || right == kNullId) return false;
            if (left == right) return true;
            if (slot.signatures == nullptr) return true;
            return JaroWinklerUpperBound(
                       slot.signatures->Mask(left), slot.signatures->Length(left),
                       slot.signatures->Mask(right),
                       slot.signatures->Length(right)) >= level.threshold;
        }

        case LevelType::kGeoWithin: {
            const double lat_a = comparison.numbers->values[a];
            const double lat_b = comparison.numbers->values[b];
            const double lon_a = comparison.numbers2->values[a];
            const double lon_b = comparison.numbers2->values[b];
            if (std::isnan(lat_a) || std::isnan(lat_b) || std::isnan(lon_a) ||
                std::isnan(lon_b)) {
                return false;
            }
            // The latitude arc alone is a lower bound on the great-circle
            // distance, and it costs a subtract where the haversine costs four
            // trigonometric calls. The metre of slack absorbs rounding rather
            // than risking a bound that is wrong at the boundary.
            const double arc = kKmPerDegreeLatitude * std::abs(lat_a - lat_b);
            return arc <= level.threshold + 0.001;
        }

        case LevelType::kListOverlap: {
            const uint64_t size_a =
                comparison.lists->offsets[a + 1] - comparison.lists->offsets[a];
            const uint64_t size_b =
                comparison.lists->offsets[b + 1] - comparison.lists->offsets[b];
            // The intersection cannot be larger than the smaller set, and the
            // sizes are two subtractions off the offset array.
            return static_cast<double>(std::min(size_a, size_b)) >= level.threshold;
        }

        case LevelType::kListLevenshtein:
        case LevelType::kListJaroWinkler:
            // The same walk over the same element pairs, stopped at the bound.
            // Every pair the metric would accept clears its own bound first, so
            // this is never false where the level fires.
            return ClosestPairFires(comparison, level, a, b, true);

        case LevelType::kContainsLevenshtein:
        case LevelType::kContainsJaroWinkler:
            return NearListFires(comparison, level, a, b, true);

        case LevelType::kListJaccard: {
            const uint64_t size_a =
                comparison.lists->offsets[a + 1] - comparison.lists->offsets[a];
            const uint64_t size_b =
                comparison.lists->offsets[b + 1] - comparison.lists->offsets[b];
            const uint64_t smaller = std::min(size_a, size_b);
            const uint64_t larger = std::max(size_a, size_b);
            if (larger == 0) return false;
            // shared <= smaller and union >= larger, so smaller/larger is an
            // upper bound on the Jaccard coefficient.
            return static_cast<double>(smaller) / static_cast<double>(larger) >=
                   level.threshold;
        }
    }
    return true;
}

bool ComparisonSet::LevelPossible(size_t comparison, size_t level, uint64_t a,
                                  uint64_t b) const {
    const BoundComparison& bound = bound_[comparison];
    return LevelMaybe(bound, level, a, b);
}

uint8_t ComparisonSet::EvaluateOne(size_t comparison, uint64_t a, uint64_t b) const {
    const BoundComparison& bound = bound_[comparison];
    const std::vector<LevelSpec>& levels = bound.spec->levels;
    for (size_t i = 0; i < levels.size();) {
        const LevelSpec& level = levels[i];
        if (level.type == LevelType::kLevenshtein ||
            level.type == LevelType::kJaroWinkler) {
            // A run of fuzzy levels is one metric call, whichever rung it lands on.
            const size_t end = bound.run_end[i];
            const StringColumn& strings = *bound.slots[level.column].strings;
            const uint8_t hit =
                StringRunLevel(bound, i, end, strings.ids[a], strings.ids[b]);
            if (hit < end) return hit;
            i = end;
            continue;
        }
        if (LevelFires(bound, i, a, b)) return static_cast<uint8_t>(i);
        ++i;
    }
    // Parsing guarantees a trailing "else", so this is unreachable in practice.
    return static_cast<uint8_t>(levels.size() - 1);
}

uint32_t ComparisonSet::Evaluate(uint64_t a, uint64_t b) const {
    uint32_t gamma = 0;
    for (size_t i = 0; i < bound_.size(); ++i) {
        gamma |= static_cast<uint32_t>(EvaluateOne(i, a, b)) << bound_[i].shift;
    }
    return gamma;
}

bool ComparisonSet::IsNullValue(size_t comparison, uint64_t row) const {
    return IsNull(bound_[comparison], row);
}

uint8_t ComparisonSet::LevelOf(uint32_t gamma, size_t comparison) const {
    const BoundComparison& bound = bound_[comparison];
    const uint32_t mask = (1u << bound.bits) - 1u;
    return static_cast<uint8_t>((gamma >> bound.shift) & mask);
}

}  // namespace cpplink
