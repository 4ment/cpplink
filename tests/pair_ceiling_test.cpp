// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// The pair ceiling answers a whole comparison with one probe, from code of its own,
// so it is held here to the two things it must agree with: the level the comparison
// really lands on, which it may never price too low, and the best level
// `LevelPossible` admits, which it may never price higher than.

#include "cpplink/pair_ceiling.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "cpplink/comparison.hpp"
#include "cpplink/gpu_device.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/string_metrics.hpp"

namespace {

// One comparison per shape the ceiling has a probe for, some with their levels in an
// order nobody would write, and some it has no probe for.
constexpr const char* kSchema = R"({
  "unique_id": "id",
  "columns": [
    {"name": "name", "type": "string"},
    {"name": "names", "type": "string_list"},
    {"name": "other", "type": "string"},
    {"name": "born", "type": "string"},
    {"name": "borns", "type": "string_list"},
    {"name": "day", "type": "date"},
    {"name": "flag", "type": "boolean"},
    {"name": "lat", "type": "double"},
    {"name": "lon", "type": "double"}
  ],
  "comparisons": [
    {"name": "plain", "columns": ["name"], "levels": [
      {"type": "null"}, {"type": "exact"},
      {"type": "jaro_winkler", "threshold": 0.92},
      {"type": "jaro_winkler", "threshold": 0.8},
      {"type": "levenshtein", "threshold": 2}, {"type": "else"}]},
    {"name": "no_null", "columns": ["name"], "levels": [
      {"type": "levenshtein", "threshold": 1}, {"type": "exact"}, {"type": "else"}]},
    {"name": "members", "columns": ["name", "names"], "levels": [
      {"type": "null"}, {"type": "exact"}, {"type": "list_contains"},
      {"type": "jaro_winkler", "threshold": 0.92},
      {"type": "contains_jaro_winkler", "threshold": 0.92},
      {"type": "jaro_winkler", "threshold": 0.8}, {"type": "else"}]},
    {"name": "members_odd", "columns": ["name", "names"], "levels": [
      {"type": "contains_levenshtein", "threshold": 1},
      {"type": "levenshtein", "threshold": 1}, {"type": "null"},
      {"type": "list_contains"}, {"type": "exact"}, {"type": "else"}]},
    {"name": "two", "columns": ["name", "other"], "levels": [
      {"type": "null"}, {"type": "exact"}, {"type": "exact", "column": "other"},
      {"type": "jaro_winkler", "threshold": 0.88},
      {"type": "levenshtein", "threshold": 1, "column": "other"}, {"type": "else"}]},
    {"name": "born", "columns": ["born"], "levels": [
      {"type": "null"}, {"type": "partial_date", "match": "full"},
      {"type": "partial_date", "match": "typo"},
      {"type": "partial_date", "match": "compatible_month"},
      {"type": "partial_date", "match": "compatible_year"}, {"type": "else"}]},
    {"name": "borns", "columns": ["borns"], "levels": [
      {"type": "null"}, {"type": "partial_date", "match": "compatible_year"},
      {"type": "partial_date", "match": "full"},
      {"type": "partial_date", "match": "typo"}, {"type": "else"}]},
    {"name": "born_text", "columns": ["born"], "levels": [
      {"type": "null"}, {"type": "exact"},
      {"type": "partial_date", "match": "typo"}, {"type": "else"}]},
    {"name": "day", "columns": ["day"], "levels": [
      {"type": "null"}, {"type": "exact"}, {"type": "date_within", "threshold": 2},
      {"type": "date_within", "threshold": 30}, {"type": "else"}]},
    {"name": "flag", "columns": ["flag"], "levels": [
      {"type": "null"}, {"type": "exact"}, {"type": "else"}]},
    {"name": "place", "columns": ["lat", "lon"], "levels": [
      {"type": "null"}, {"type": "geo_within", "threshold": 5},
      {"type": "geo_within", "threshold": 100}, {"type": "else"}]},
    {"name": "set", "columns": ["names"], "levels": [
      {"type": "null"}, {"type": "exact"}, {"type": "list_jaccard", "threshold": 0.6},
      {"type": "list_overlap", "threshold": 2}, {"type": "else"}]},
    {"name": "pairwise", "columns": ["names"], "levels": [
      {"type": "null"}, {"type": "list_jaro_winkler", "threshold": 0.9},
      {"type": "else"}]},
    {"name": "number", "columns": ["lat"], "levels": [
      {"type": "null"}, {"type": "exact"},
      {"type": "numeric_within", "threshold": 0.5}, {"type": "else"}]}
  ]
})";

constexpr uint64_t kRows = 220;

class PairCeilingTest : public ::testing::TestWithParam<bool> {
   protected:
    void SetUp() override {
        std::string error;
        // The comparisons pack past 32 bits together, so they are read off the store
        // one schema at a time.
        ASSERT_TRUE(cpplink::ParseSchema(Schema(0), &whole_, &error)) << error;
        store_ = std::make_unique<cpplink::RecordStore>(whole_);
        Fill();
        for (size_t half = 0; half < 2; ++half) {
            ASSERT_TRUE(cpplink::ParseSchema(Schema(half), &schemas_[half], &error))
                << error;
            ASSERT_TRUE(sets_[half].Bind(schemas_[half], *store_, &error,
                                         /*use_signatures=*/GetParam()))
                << error;
        }
    }

    // The schema with one half of its comparisons.
    static std::string Schema(size_t half) {
        const std::string text = kSchema;
        const size_t start = text.find("    {\"name\": \"plain\"");
        const size_t middle = text.find("    {\"name\": \"borns\", \"columns\"");
        const size_t end = text.rfind("\n  ]");
        if (half == 0) {
            const size_t comma = text.rfind(',', middle);
            return text.substr(0, comma) + text.substr(end);
        }
        return text.substr(0, start) + text.substr(middle);
    }

    void Fill() {
        auto pick = [&](size_t count) { return static_cast<size_t>(random_() % count); };
        // A small pool of near-duplicates, so every level fires somewhere, with an
        // empty value and two past the length a signature table covers.
        std::vector<std::string> words = {"",         "will",  "william", "willian",
                                          "bill",     "billy", "maria",   "marie",
                                          "mariana",  "ann",   "anne",    "jonathan",
                                          "jonathon", "jon",   "a",       "b"};
        words.push_back(std::string(70, 'x') + "end");
        words.push_back(std::string(71, 'x') + "end");
        const std::vector<std::string> dates = {
            "25111978", "25111979", "25101978", "05111978", "11051978", "00111978",
            "00001978", "25001978", "01012000", "10012000", "00002000", "21111978"};

        auto& name = std::get<cpplink::StringColumn>(store_->mutable_column(0));
        auto& names = std::get<cpplink::StringListColumn>(store_->mutable_column(1));
        auto& other = std::get<cpplink::StringColumn>(store_->mutable_column(2));
        auto& born = std::get<cpplink::StringColumn>(store_->mutable_column(3));
        auto& borns = std::get<cpplink::StringListColumn>(store_->mutable_column(4));
        auto& day = std::get<cpplink::DateColumn>(store_->mutable_column(5));
        auto& flag = std::get<cpplink::BooleanColumn>(store_->mutable_column(6));
        auto& lat = std::get<cpplink::DoubleColumn>(store_->mutable_column(7));
        auto& lon = std::get<cpplink::DoubleColumn>(store_->mutable_column(8));
        const auto scalar = [&](cpplink::StringColumn* column,
                                const std::vector<std::string>& from) {
            column->ids.push_back(pick(6) == 0
                                      ? cpplink::kNullId
                                      : column->dict.Intern(from[pick(from.size())]));
        };
        const auto cell = [&](cpplink::StringListColumn* column,
                              const std::vector<std::string>& from) {
            std::vector<uint32_t> ids;
            for (size_t i = pick(4); i > 0; --i) {
                ids.push_back(column->dict.Intern(from[pick(from.size())]));
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            column->ids.insert(column->ids.end(), ids.begin(), ids.end());
            column->offsets.push_back(column->ids.size());
        };
        names.offsets.push_back(0);
        borns.offsets.push_back(0);
        for (uint64_t row = 0; row < kRows; ++row) {
            scalar(&name, words);
            cell(&names, words);
            scalar(&other, words);
            scalar(&born, dates);
            cell(&borns, dates);
            day.values.push_back(pick(6) == 0 ? cpplink::kNullDate
                                              : static_cast<int32_t>(pick(50)));
            flag.values.push_back(static_cast<int8_t>(static_cast<int>(pick(3)) - 1));
            const double missing = std::numeric_limits<double>::quiet_NaN();
            lat.values.push_back(pick(8) == 0 ? missing
                                              : 0.01 * static_cast<double>(pick(200)));
            lon.values.push_back(pick(8) == 0 ? missing
                                              : 0.01 * static_cast<double>(pick(200)));
            store_->mutable_ids().Append("r" + std::to_string(row));
        }
        store_->set_num_records(kRows);
        store_->Finalize();
    }

    // What each level is worth: the order a model gives them, and orders it would
    // not, since nothing promises that a stronger level carries more weight.
    std::vector<std::vector<double>> Values(const cpplink::ComparisonSet& set) {
        std::uniform_real_distribution<double> bits(-8.0, 16.0);
        std::vector<std::vector<double>> values;
        for (size_t c = 0; c < set.Size(); ++c) {
            values.emplace_back();
            for (size_t l = 0; l < set.at(c).spec->levels.size(); ++l) {
                values.back().push_back(bits(random_));
            }
        }
        return values;
    }

    std::mt19937_64 random_{20261217};
    cpplink::Schema whole_;
    std::unique_ptr<cpplink::RecordStore> store_;
    cpplink::Schema schemas_[2];
    cpplink::ComparisonSet sets_[2];
};

// One comparison at a time, every pair, under several weightings.
TEST_P(PairCeilingTest, IsNeverBelowTheLevelNorAboveTheBestPossibleOne) {
    for (const cpplink::ComparisonSet& set : sets_) {
        for (size_t c = 0; c < set.Size(); ++c) {
            const size_t levels = set.at(c).spec->levels.size();
            std::vector<uint64_t> landed(levels, 0);
            for (int pass = 0; pass < 6; ++pass) {
                std::vector<std::vector<double>> values = Values(set);
                for (size_t other = 0; other < set.Size(); ++other) {
                    if (other == c) continue;
                    std::fill(values[other].begin(), values[other].end(), 0.0);
                }
                if (pass == 0) std::sort(values[c].rbegin(), values[c].rend());
                cpplink::PairCeiling ceiling;
                ceiling.Bind(set, values);
                for (uint64_t a = 0; a < kRows; ++a) {
                    for (uint64_t b = a + 1; b < kRows; ++b) {
                        const uint8_t level = set.EvaluateOne(c, a, b);
                        ++landed[level];
                        double loosest = -1e9;
                        for (size_t l = 0; l < levels; ++l) {
                            if (set.LevelPossible(c, l, a, b)) {
                                loosest = std::max(loosest, values[c][l]);
                            }
                        }
                        const double bound = ceiling.Sum(0.0, a, b);
                        ASSERT_GE(bound, values[c][level])
                            << set.at(c).spec->name << " level "
                            << static_cast<int>(level) << " rows " << a << ", " << b;
                        ASSERT_LE(bound, loosest)
                            << set.at(c).spec->name << " rows " << a << ", " << b;
                        ASSERT_EQ(ceiling.Sum(0.0, b, a), bound)
                            << set.at(c).spec->name << " depends on the pair's order";
                    }
                }
            }
            // A level no pair reaches would leave its branch unchecked. Two are
            // shadowed by the level above them in the odd orderings.
            size_t reached = 0;
            for (const uint64_t count : landed) reached += count > 0 ? 1 : 0;
            EXPECT_GE(reached + 2, levels) << set.at(c).spec->name;
        }
    }
}

// Stopping early must give the answer the whole sum gives.
TEST_P(PairCeilingTest, ReachesAgreesWithTheSum) {
    for (const cpplink::ComparisonSet& set : sets_) {
        cpplink::PairCeiling ceiling;
        ceiling.Bind(set, Values(set));
        uint64_t admitted = 0;
        uint64_t refused = 0;
        for (const double target : {-20.0, 0.0, 15.0, 40.0}) {
            for (uint64_t a = 0; a < kRows; ++a) {
                for (uint64_t b = a + 1; b < kRows; ++b) {
                    const double sum = ceiling.Sum(-3.0, a, b);
                    if (std::abs(sum - target) < 1e-9) continue;
                    const bool reaches = ceiling.Reaches(-3.0, target, a, b);
                    ASSERT_EQ(reaches, sum >= target) << a << ", " << b;
                    ++(reaches ? admitted : refused);
                }
            }
        }
        EXPECT_GT(admitted, 0u);
        EXPECT_GT(refused, 0u);
    }
}

// A run of partners must admit every pair that asking one at a time admits, whatever
// the tiles hold and wherever the run starts, and must not admit much else.
TEST_P(PairCeilingTest, ARunAdmitsEveryPairThatReachesAlone) {
    std::vector<uint32_t> rows(kRows);
    for (uint32_t row = 0; row < kRows; ++row) rows[row] = row;
    std::shuffle(rows.begin(), rows.end(), random_);
    for (const cpplink::ComparisonSet& set : sets_) {
        // Every comparison alone, then all of them together.
        for (size_t c = 0; c <= set.Size(); ++c) {
            const std::string name =
                c < set.Size() ? set.at(c).spec->name : std::string("together");
            uint64_t alone = 0;
            uint64_t batched = 0;
            for (int pass = 0; pass < 4; ++pass) {
                std::vector<std::vector<double>> values = Values(set);
                for (size_t other = 0; other < set.Size(); ++other) {
                    if (other == c || c == set.Size()) continue;
                    std::fill(values[other].begin(), values[other].end(), 0.0);
                }
                if (pass == 0 && c < set.Size()) {
                    std::sort(values[c].rbegin(), values[c].rend());
                }
                cpplink::PairCeiling ceiling;
                ceiling.Bind(set, values);
                cpplink::CeilingTile left;
                cpplink::CeilingTile right;
                ceiling.Gather(rows.data(), 40, &left);
                ceiling.Gather(rows.data() + 25, kRows - 25, &right);
                // Each level's own value is a target, so the comparison with the
                // single-precision total is made where it is tightest.
                std::vector<double> targets = {-3.0, 10.0};
                if (c < set.Size()) targets = values[c];
                for (const double target : targets) {
                    const float bar = ceiling.BatchTarget(0.0, target);
                    for (size_t i = 0; i < 40; ++i) {
                        const size_t begin = i * 3;
                        const size_t count = kRows - 25 - begin;
                        std::vector<float> total(count, 0.0F);
                        // One the caller has ruled out must stay out.
                        total[i] = -std::numeric_limits<float>::infinity();
                        const size_t left_over = ceiling.AddBest(
                            left, i, right, begin, count, bar, total.data());
                        size_t admitted = 0;
                        for (size_t j = 0; j < count; ++j) {
                            const bool in = left_over > 0 && total[j] >= bar;
                            admitted += in ? 1 : 0;
                            if (j == i) {
                                ASSERT_FALSE(in) << name;
                                continue;
                            }
                            const bool reaches = ceiling.Reaches(0.0, target, rows[i],
                                                                 rows[25 + begin + j]);
                            ASSERT_TRUE(in || !reaches)
                                << name << " rows " << rows[i] << ", "
                                << rows[25 + begin + j] << " target " << target;
                            alone += reaches ? 1 : 0;
                        }
                        ASSERT_LE(admitted, left_over == 0 ? 0 : left_over) << name;
                        batched += admitted;
                    }
                }
            }
            EXPECT_GT(alone, 0u) << name;
            EXPECT_LE(batched, alone + alone / 4) << name;
        }
    }
}

// The same of the GPU's kernel, out of packed records: every pair of the store in jobs
// of every width, on the host and on a GPU where the build and the machine have one.
// What else comes through is held to what the host's run of partners lets through,
// whose arithmetic it shares, save that a shape the kernel has no probe for is admitted
// whatever it holds.
TEST_P(PairCeilingTest, TheGpuKernelAdmitsEveryPairThatReaches) {
    std::vector<uint32_t> order(kRows);
    std::iota(order.begin(), order.end(), 0U);
    std::shuffle(order.begin(), order.end(), random_);
    std::vector<cpplink::GpuJob> jobs;
    for (uint32_t left = 0; left < kRows; left += 29) {
        const uint32_t lefts = std::min<uint32_t>(29, kRows - left);
        for (uint32_t right = left + 1; right < kRows; right += 83) {
            jobs.push_back({left, lefts, right, std::min<uint32_t>(83, kRows - right)});
        }
    }
    std::vector<std::unique_ptr<cpplink::GpuDevice>> devices;
    devices.push_back(cpplink::OpenHostDevice());
    std::string error;
    if (auto gpu = cpplink::OpenGpu(&error)) devices.push_back(std::move(gpu));

    for (const cpplink::ComparisonSet& set : sets_) {
        // Each comparison under weights in the order a model gives them and under any,
        // then all of them together.
        for (size_t turn = 0; turn <= 2 * set.Size(); ++turn) {
            const size_t c = turn / 2;
            const std::string name =
                c < set.Size() ? set.at(c).spec->name : std::string("together");
            std::vector<std::vector<double>> values = Values(set);
            for (size_t other = 0; other < set.Size(); ++other) {
                if (other == c || c == set.Size()) continue;
                std::fill(values[other].begin(), values[other].end(), 0.0);
            }
            if (turn % 2 == 0 && c < set.Size()) {
                std::sort(values[c].rbegin(), values[c].rend());
            }
            cpplink::PairCeiling ceiling;
            ceiling.Bind(set, values);
            std::vector<double> targets = {-3.0, 10.0};
            if (c < set.Size()) targets = values[c];
            for (const double target : targets) {
                std::set<std::pair<uint32_t, uint32_t>> reaching;
                for (uint32_t i = 0; i < kRows; ++i) {
                    for (uint32_t j = i + 1; j < kRows; ++j) {
                        if (ceiling.Reaches(0.0, target, order[i], order[j])) {
                            reaching.emplace(order[i], order[j]);
                        }
                    }
                }
                cpplink::GpuModel model;
                ceiling.DescribeForGpu(0.0, target, &model);
                model.params.capacity = cpplink::GpuDevice::kCapacity;
                cpplink::CeilingTile tile;
                ceiling.Gather(order.data(), kRows, &tile);
                size_t batched = 0;
                const float bar = ceiling.BatchTarget(0.0, target);
                for (uint32_t i = 0; i + 1 < kRows; ++i) {
                    std::vector<float> total(kRows - i - 1, 0.0F);
                    if (ceiling.AddBest(tile, i, tile, i + 1, total.size(), bar,
                                        total.data()) == 0) {
                        continue;
                    }
                    batched += static_cast<size_t>(
                        std::count_if(total.begin(), total.end(),
                                      [&](float sum) { return sum >= bar; }));
                }
                const bool probed =
                    std::none_of(model.comparisons.begin(), model.comparisons.end(),
                                 [](const cpplink::GpuComparison& comparison) {
                                     return comparison.shape == GPU_SHAPE_ANYTHING &&
                                            comparison.widest != 0.0F;
                                 });
                for (const auto& device : devices) {
                    uint32_t* records = nullptr;
                    uint32_t* elements = nullptr;
                    ASSERT_TRUE(device->Allocate(
                        static_cast<uint64_t>(kRows) * model.params.stride,
                        4 * model.elements, &records, &elements, &error))
                        << error;
                    ceiling.PackForGpu(model, tile, records);
                    ceiling.PackElementsForGpu(model, elements);
                    cpplink::GpuResult result;
                    ASSERT_TRUE(device->Load(model, &error) &&
                                device->SetOrder(order, &error) &&
                                device->Submit(0, model.params, jobs, &error) &&
                                device->Wait(0, &result, &error))
                        << error;
                    EXPECT_EQ(result.counters.candidates, kRows * (kRows - 1) / 2);
                    std::set<std::pair<uint32_t, uint32_t>> kept;
                    for (uint32_t k = 0; k < result.counters.kept; ++k) {
                        kept.emplace(result.pairs[k].a, result.pairs[k].b);
                    }
                    EXPECT_EQ(kept.size(), result.counters.kept)
                        << "a pair came back twice";
                    EXPECT_TRUE(std::includes(kept.begin(), kept.end(), reaching.begin(),
                                              reaching.end()))
                        << name << " target " << target << " on " << device->Name();
                    if (probed) {
                        EXPECT_LE(kept.size(), batched + batched / 100)
                            << name << " target " << target << " on " << device->Name();
                    }
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Signatures, PairCeilingTest, ::testing::Bool(),
                         [](const auto& info) { return info.param ? "On" : "Off"; });

TEST(JaroNeed, AgreesWithTheBoundItTabulates) {
    std::mt19937_64 random(7);
    for (const double threshold : {0.0, 0.7, 0.8, 0.88, 0.92, 1.0}) {
        const cpplink::JaroNeed need(threshold);
        for (uint32_t len_a = 0; len_a <= 68; ++len_a) {
            for (uint32_t len_b = 0; len_b <= 68; ++len_b) {
                for (int draw = 0; draw < 12; ++draw) {
                    // Sparse and dense masks both, or the deficit is always large.
                    const uint64_t shared = random() & random();
                    const uint64_t mask_a = shared | (random() & random() & random());
                    const uint64_t mask_b =
                        draw == 0 ? mask_a : shared | (random() & random() & random());
                    ASSERT_EQ(need.Admits(mask_a, len_a, mask_b, len_b),
                              cpplink::JaroWinklerUpperBound(mask_a, len_a, mask_b,
                                                             len_b) >= threshold)
                        << threshold << " " << len_a << " " << len_b;
                }
            }
        }
    }
}

}  // namespace
