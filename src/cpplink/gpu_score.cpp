// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/gpu_score.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <string_view>
#include <thread>
#include <utility>

#include "cpplink/partial_date.hpp"
#include "cpplink/string_metrics.hpp"

namespace cpplink {
namespace {

constexpr uint64_t kPiece = 4096;
// A number no float holds: not a number, and not the mark of a missing one either.
constexpr uint32_t kUnheld = 0x7FC00001U;
// Past any sum of weights.
constexpr float kFar = 3.0e38F;

// What is at or under a limit on a whole number, which is not below zero.
uint32_t Whole(double limit) {
    return static_cast<uint32_t>(std::min(std::floor(limit), 4294967294.0));
}

bool Fits(std::string_view text) { return text.size() <= GPU_TEXT; }

uint64_t TextWords(std::string_view text) {
    return 1 + (Fits(text) ? (text.size() + 3) / 4 : 0);
}

float Narrow(double value) {
    return static_cast<float>(std::max(-3.0e38, std::min(3.0e38, value)));
}

void PutNumber(double value, uint32_t* to) {
    if (std::isnan(value)) {
        std::fill(to, to + 4, GPU_NONE);
        return;
    }
    const double key = value == 0.0 ? 0.0 : value;  // the two zeros are equal
    std::memcpy(to + 2, &key, sizeof(key));
    const bool held = std::abs(value) < 3.0e38;
    const float rounded = held ? static_cast<float>(value) : 0.0F;
    to[0] = held ? GpuFloatWord(rounded) : kUnheld;
    to[1] = GpuFloatWord(held ? static_cast<float>(value - static_cast<double>(rounded))
                              : 0.0F);
}

bool ReadsNumbers(const BoundComparison& bound) {
    return bound.strings == nullptr && bound.lists == nullptr && bound.dates == nullptr &&
           bound.booleans == nullptr && bound.numbers != nullptr;
}

}  // namespace

float GpuHaversine(double kilometres) {
    constexpr double kPi = 3.14159265358979323846;
    const double turn = kilometres / kKmPerDegreeLatitude * kPi / 180.0;
    if (turn >= kPi) return 2.0F;  // everywhere
    if (turn < 0.0) return -1.0F;  // nowhere
    const double half = std::sin(turn / 2.0);
    return static_cast<float>(half * half);
}

void InPieces(unsigned threads, uint64_t count, uint64_t piece,
              const std::function<void(uint64_t, uint64_t)>& work) {
    std::atomic<uint64_t> next{0};
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
        workers.emplace_back([&] {
            for (;;) {
                const uint64_t begin = next.fetch_add(piece);
                if (begin >= count) return;
                work(begin, std::min(begin + piece, count));
            }
        });
    }
    for (std::thread& worker : workers) worker.join();
}

uint64_t GpuScorer::Reserve(uint64_t words) {
    const uint64_t place = size_;
    size_ += words;
    return place;
}

uint64_t GpuScorer::StartsOf(const Dictionary& dict) {
    for (const Texts& texts : texts_) {
        if (texts.dict == &dict) return texts.starts;
    }
    texts_.push_back({&dict, Reserve(dict.Size())});
    return texts_.back().starts;
}

uint64_t GpuScorer::IdsOf(const StringListColumn& lists) {
    for (const Ids& ids : ids_) {
        if (ids.lists == &lists) return ids.place;
    }
    ids_.push_back({&lists, Reserve(lists.ids.size())});
    return ids_.back().place;
}

// Where the comparison finds its words: in the record the bound reads where that has
// them, and otherwise in words of its own, whose place in the row is the caller's to say.
uint32_t GpuScorer::DescribeWords(const GpuComparison& bounded,
                                  const BoundComparison& bound, GpuQuestion* question) {
    GpuQuestion& q = *question;
    const bool lists = bound.lists != nullptr;
    const bool dates = bound.partial_dates != nullptr;
    q.offset = bounded.offset;
    q.elements = bounded.elements;
    q.record = 1;
    q.strings = static_cast<uint32_t>(bound.slots.size());
    q.stride = 4;
    q.nulls = GPU_NULL_STRINGS;
    switch (bounded.shape) {
        case GPU_SHAPE_STRING:
        case GPU_SHAPE_STRINGS:
            q.screened = 1;
            return 0;
        case GPU_SHAPE_MEMBERS:
            q.screened = 1;
            q.alias = 4;
            q.cell = 5;
            q.nulls = GPU_NULL_MEMBERS;
            return 0;
        case GPU_SHAPE_PARTIAL_DATE:
            q.nulls = GPU_NULL_DATES;
            return 0;
        case GPU_SHAPE_SAME:
        case GPU_SHAPE_DATE:
            q.nulls = GPU_NULL_WORD;
            return 0;
        default:
            break;
    }
    q.record = 0;
    q.stride = 1;
    uint32_t words = q.strings;
    if (words == 0 && !lists) {
        q.nulls = GPU_NULL_WORD;
        words = 1;
        if (ReadsNumbers(bound)) words = bound.numbers2 != nullptr ? 2 : 4;
    }
    if (lists) {
        q.nulls = bound.strings != nullptr ? GPU_NULL_MEMBERS : GPU_NULL_LIST;
        if (bound.strings != nullptr) q.alias = words++;
        q.cell = words;
        words += 2;
        q.ids = IdsOf(*bound.lists);
    }
    if (dates && !lists) {
        q.dates = words;
        words += 4;
    }
    return words;
}

GpuLevel GpuScorer::DescribeLevel(const GpuQuestion& question,
                                  const BoundComparison& bound, const LevelSpec& spec) {
    GpuLevel level = {};
    level.kind = GPU_LEVEL_HOST;
    level.column = question.stride * spec.column;
    level.limit = Narrow(spec.threshold);
    level.whole = spec.threshold >= 0.0 ? Whole(spec.threshold) : 0;
    const bool below_zero = spec.threshold < 0.0;
    const auto jaro = [&](uint32_t kind) {
        level.kind = kind;
        level.cut = GpuJaroCut(spec.threshold);
    };
    switch (spec.type) {
        case LevelType::kNull:
            level.kind = GPU_LEVEL_NULL;
            break;
        case LevelType::kElse:
            level.kind = GPU_LEVEL_ELSE;
            break;
        case LevelType::kExact:
            if (bound.strings != nullptr) {
                level.kind = GPU_LEVEL_SAME;
            } else if (bound.lists != nullptr) {
                level.kind = question.record == 0 ? GPU_LEVEL_LIST_SAME : GPU_LEVEL_HOST;
            } else if (bound.dates != nullptr || bound.booleans != nullptr) {
                level.column = 0;
                level.kind = GPU_LEVEL_SAME;
            } else if (bound.numbers != nullptr && bound.numbers2 == nullptr) {
                level.kind = GPU_LEVEL_NUMBER_SAME;
            }
            break;
        case LevelType::kLevenshtein:
            if (below_zero) break;
            level.kind = GPU_LEVEL_EDITS;
            level.starts = StartsOf(bound.slots[spec.column].strings->dict);
            break;
        case LevelType::kJaroWinkler:
            jaro(GPU_LEVEL_JARO);
            level.starts = StartsOf(bound.slots[spec.column].strings->dict);
            break;
        case LevelType::kListContains:
            level.kind = GPU_LEVEL_MEMBER;
            break;
        case LevelType::kContainsLevenshtein:
        case LevelType::kContainsJaroWinkler:
            // A value in the list settles the level there, so a level that not even a
            // value equal to itself would reach is left to the host.
            if (spec.type == LevelType::kContainsJaroWinkler) {
                if (spec.threshold > 1.0) break;
                jaro(GPU_LEVEL_MEMBER_JARO);
            } else {
                if (below_zero) break;
                level.kind = GPU_LEVEL_MEMBER_EDITS;
            }
            level.starts = StartsOf(bound.strings->dict);
            level.list_starts = StartsOf(bound.lists->dict);
            break;
        case LevelType::kListLevenshtein:
            if (below_zero) break;
            level.kind = GPU_LEVEL_LIST_EDITS;
            level.list_starts = StartsOf(bound.lists->dict);
            break;
        case LevelType::kListJaroWinkler:
            if (spec.threshold > 1.0) break;
            jaro(GPU_LEVEL_LIST_JARO);
            level.list_starts = StartsOf(bound.lists->dict);
            break;
        case LevelType::kListOverlap:
            level.kind = GPU_LEVEL_LIST_OVERLAP;
            level.whole = below_zero ? 0 : Whole(std::ceil(spec.threshold));
            break;
        case LevelType::kListJaccard:
            level.kind = GPU_LEVEL_LIST_JACCARD;
            level.table = Reserve(GPU_JACCARD + 1);
            tables_.push_back({spec.threshold, level.table});
            break;
        case LevelType::kPartialDate:
            // A list column read both as dates and as something else.
            if (question.record == 0 && bound.lists != nullptr) break;
            level.kind = GPU_LEVEL_PARTIAL_DATE;
            level.whole = DateMatchBit(spec.date_match);
            break;
        case LevelType::kDateWithin:
            if (below_zero) break;
            level.kind = spec.directed ? GPU_LEVEL_DAYS_FORWARD : GPU_LEVEL_DAYS;
            break;
        case LevelType::kNumericWithin:
            if (bound.numbers2 == nullptr) level.kind = GPU_LEVEL_NUMBER_WITHIN;
            break;
        case LevelType::kPercentageWithin:
            if (bound.numbers2 == nullptr) level.kind = GPU_LEVEL_PERCENT_WITHIN;
            break;
        case LevelType::kGeoWithin:
            level.kind = GPU_LEVEL_DISTANCE;
            level.limit = GpuHaversine(spec.threshold);
            break;
    }
    return level;
}

void GpuScorer::DescribeMove(const TermFrequencyAdjustment& move, GpuLevel* level) {
    uint64_t values = 0;
    if (move.fuzzy) {
        values = move.ball->Values();
        level->move = GPU_MOVE_BOTH;
    } else {
        level->move = GPU_MOVE_VALUE;
        if (move.strings != nullptr) {
            values = move.strings->tf.size();
        } else if (move.dates != nullptr) {
            values = move.dates->tf.size();
            level->origin = GpuDayWord(move.dates->tf_origin);
        } else {
            values = move.booleans->tf.size();
        }
    }
    level->moves = Reserve(values);
    moves_.push_back({&move, level->moves, values});
    level->high = static_cast<float>(move.delta_max);
}

bool GpuScorer::Describe(GpuModel* model, std::string* reason) {
    size_ = 0;
    texts_.clear();
    moves_.clear();
    tables_.clear();
    ids_.clear();

    GpuScoring scoring = {};
    double magnitude = std::abs(scorer_.PriorWeight()) + std::abs(scorer_.threshold());
    datasets_ = false;
    for (size_t c = 0; c < comparisons_.Size(); ++c) {
        for (const LevelSpec& level : comparisons_.at(c).spec->levels) {
            datasets_ = datasets_ || level.directed;
        }
    }
    // The row's words first, since what follows is counted from their end.
    uint32_t stride = datasets_ ? 1 : 0;
    std::vector<GpuQuestion> questions;
    questions.reserve(model->comparisons.size());
    for (size_t p = 0; p < model->comparisons.size(); ++p) {
        const BoundComparison& bound = comparisons_.at(model->schema_order[p]);
        GpuQuestion question = {};
        const uint32_t words = DescribeWords(model->comparisons[p], bound, &question);
        question.shift = bound.shift;
        if (question.record == 0) question.offset = stride;
        stride += words;
        questions.push_back(question);
    }
    // The lists' ids were reserved from nothing; the rows go in front of them.
    const uint64_t rows = std::max<uint64_t>(store_.NumRecords() * stride, 1);
    for (Ids& ids : ids_) ids.place += rows;
    for (GpuQuestion& question : questions) question.ids += rows;
    size_ += rows;

    std::vector<GpuLevel> levels;
    std::vector<double> widest;
    for (size_t p = 0; p < questions.size(); ++p) {
        GpuQuestion& question = questions[p];
        const size_t c = model->schema_order[p];
        const BoundComparison& bound = comparisons_.at(c);
        question.levels = static_cast<uint32_t>(levels.size());
        double most = -std::numeric_limits<double>::infinity();
        double size = 0.0;
        for (size_t l = 0; l < bound.spec->levels.size(); ++l) {
            GpuLevel level = DescribeLevel(question, bound, bound.spec->levels[l]);
            const double value = scorer_.LevelWeight(c, static_cast<uint8_t>(l));
            double high = 0.0;
            level.value = static_cast<float>(value);
            for (const TermFrequencyAdjustment& move : scorer_.adjustments()) {
                if (!move.active || move.comparison != c || move.level != l) continue;
                DescribeMove(move, &level);
                high = move.delta_max;
                size = std::max(size, std::abs(move.delta_min));
            }
            most = std::max(most, value + high);
            size = std::max(size, std::abs(value) + std::abs(high));
            levels.push_back(level);
        }
        question.levels_end = static_cast<uint32_t>(levels.size());
        widest.push_back(most);
        magnitude += size;
    }
    std::vector<GpuTerm> terms;
    double corrections = 0.0;
    for (const Scorer::BoundInteraction& term : scorer_.interactions()) {
        const BoundComparison& left = comparisons_.at(term.left);
        const BoundComparison& right = comparisons_.at(term.right);
        terms.push_back({left.shift, (1U << left.bits) - 1U, right.shift,
                         (1U << right.bits) - 1U, term.right_levels,
                         Reserve(term.bits.size())});
        double most = 0.0;
        double size = 0.0;
        for (const double bits : term.bits) {
            most = std::max(most, bits);
            size = std::max(size, std::abs(bits));
        }
        corrections += most;
        magnitude += size;
    }
    if (!std::isfinite(magnitude)) {
        *reason = "a weight or the threshold is infinite";
        return false;
    }

    scoring.texts = size_;
    uint64_t text = 0;
    for (const Texts& texts : texts_) {
        for (uint32_t id = 0; id < texts.dict->Size(); ++id) {
            text += TextWords(texts.dict->Value(id));
        }
    }
    if (text > GPU_NONE) {
        *reason = "the values hold more text than it can address";
        return false;
    }
    Reserve(text);

    // Many times what single precision can lose over a few dozen sums of this size.
    const double slack = 1e-4 + (magnitude * 4e-6);
    const double threshold = scorer_.threshold();
    const bool bounds = scorer_.uses_bounds();
    scoring.stride = stride;
    scoring.terms = static_cast<uint32_t>(terms.size());
    scoring.base = static_cast<float>(scorer_.PriorWeight());
    scoring.drop = bounds ? static_cast<float>(threshold - slack) : -kFar;
    scoring.settle = bounds ? static_cast<float>(threshold + slack) : -kFar;
    scoring.under = static_cast<float>(threshold - slack);
    double after = corrections;
    for (size_t p = questions.size(); p-- > 0;) {
        questions[p].bar = bounds ? static_cast<float>(threshold - slack - after) : -kFar;
        after += widest[p];
    }
    model->scoring = scoring;
    model->questions = std::move(questions);
    model->levels = std::move(levels);
    model->terms = std::move(terms);
    model->pool = size_;
    return true;
}

void GpuScorer::PackRow(const GpuModel& model, uint64_t row, uint32_t* to) const {
    if (datasets_) to[0] = store_.DatasetOf(row);
    for (size_t p = 0; p < model.questions.size(); ++p) {
        const GpuQuestion& q = model.questions[p];
        if (q.record != 0) continue;
        const BoundComparison& bound = comparisons_.at(model.schema_order[p]);
        uint32_t* words = to + q.offset;
        for (size_t s = 0; s < bound.slots.size(); ++s) {
            words[s] = bound.slots[s].strings->ids[row];
        }
        if (bound.lists != nullptr) {
            const uint64_t first = bound.lists->offsets[row];
            words[q.cell] = static_cast<uint32_t>(first);
            words[q.cell + 1] =
                static_cast<uint32_t>(bound.lists->offsets[row + 1] - first);
            if (bound.strings != nullptr) {
                const uint32_t id = bound.strings->ids[row];
                words[q.alias] = bound.alias_ids != nullptr && id < bound.alias_size
                                     ? bound.alias_ids[id]
                                     : GPU_NONE;
            }
        } else if (bound.partial_dates != nullptr) {
            const uint32_t id = bound.strings->ids[row];
            const uint32_t date = id == kNullId ? 0 : bound.partial_dates[id];
            words[q.dates] = date;
            words[q.dates + 1] = DateDigits(date);
            words[q.dates + 2] = 0;
            words[q.dates + 3] = id == kNullId ? GPU_NONE : 0;
        } else if (bound.dates != nullptr) {
            words[0] = GpuDayWord(bound.dates->values[row]);
        } else if (bound.booleans != nullptr) {
            const int8_t value = bound.booleans->values[row];
            words[0] = value == kNullBoolean ? GPU_NONE : static_cast<uint32_t>(value);
        } else if (ReadsNumbers(bound) && bound.numbers2 == nullptr) {
            PutNumber(bound.numbers->values[row], words);
        } else if (ReadsNumbers(bound)) {
            const double north = bound.numbers->values[row];
            const double east = bound.numbers2->values[row];
            const bool missing = std::isnan(north) || std::isnan(east);
            words[0] = missing ? GPU_NONE : GpuFloatWord(Narrow(north));
            words[1] = missing ? GPU_NONE : GpuFloatWord(Narrow(east));
        }
    }
}

void GpuScorer::Pack(const GpuModel& model, unsigned threads, uint32_t* pool) const {
    const uint32_t stride = model.scoring.stride;
    pool[0] = 0;
    if (stride != 0) {
        InPieces(threads, store_.NumRecords(), kPiece, [&](uint64_t begin, uint64_t end) {
            for (uint64_t row = begin; row < end; ++row) {
                PackRow(model, row, pool + (row * stride));
            }
        });
    }
    for (const Ids& ids : ids_) {
        std::copy(ids.lists->ids.begin(), ids.lists->ids.end(), pool + ids.place);
    }
    for (const Table& table : tables_) {
        for (uint32_t together = 0; together <= GPU_JACCARD; ++together) {
            uint32_t shared = 0;
            // As the level asks it, so that the two round alike.
            while (shared <= together &&
                   !(static_cast<double>(shared) / static_cast<double>(together) >=
                     table.threshold)) {
                ++shared;
            }
            pool[table.place + together] = shared;
        }
    }
    for (const Moves& moves : moves_) {
        const TermFrequencyAdjustment& move = *moves.adjustment;
        const std::vector<uint32_t>* counts = nullptr;
        if (!move.fuzzy) {
            if (move.strings != nullptr) {
                counts = &move.strings->tf;
            } else if (move.dates != nullptr) {
                counts = &move.dates->tf;
            }
        }
        InPieces(threads, moves.values, kPiece, [&](uint64_t begin, uint64_t end) {
            for (uint64_t v = begin; v < end; ++v) {
                double size = 0.0;
                if (move.fuzzy) {
                    size = move.ball->Mass(move.level, static_cast<uint32_t>(v));
                } else if (counts != nullptr) {
                    size = (*counts)[v];
                } else {
                    size = move.booleans->tf[v];
                }
                // No pair lands on a level where its value has none.
                float bits = 0.0F;
                if (size > 0.0) {
                    const double whole =
                        move.damping * (move.log_u_times_records - std::log2(size));
                    bits = static_cast<float>(move.fuzzy ? whole * 0.5 : whole);
                }
                pool[moves.place + v] = GpuFloatWord(bits);
            }
        });
    }
    for (size_t t = 0; t < model.terms.size(); ++t) {
        const std::vector<double>& bits = scorer_.interactions()[t].bits;
        for (size_t i = 0; i < bits.size(); ++i) {
            pool[model.terms[t].bits + i] = GpuFloatWord(static_cast<float>(bits[i]));
        }
    }
    uint32_t start = 0;
    for (const Texts& texts : texts_) {
        const Dictionary& dict = *texts.dict;
        uint32_t* starts = pool + texts.starts;
        for (uint32_t id = 0; id < dict.Size(); ++id) {
            starts[id] = start;
            start += static_cast<uint32_t>(TextWords(dict.Value(id)));
        }
        InPieces(threads, dict.Size(), kPiece, [&](uint64_t begin, uint64_t end) {
            for (uint64_t id = begin; id < end; ++id) {
                const std::string_view text = dict.Value(static_cast<uint32_t>(id));
                uint32_t* to = pool + model.scoring.texts + starts[id];
                const uint64_t words = TextWords(text);
                std::fill(to, to + words, 0U);
                to[0] = static_cast<uint32_t>(text.size());
                if (words > 1) std::memcpy(to + 1, text.data(), text.size());
            }
        });
    }
}

}  // namespace cpplink
