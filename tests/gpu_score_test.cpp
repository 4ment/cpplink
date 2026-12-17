// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// The GPU's scoring kernel compares and weighs a pair with code of its own, in single
// precision, so every pair it claims to have settled is held to what `Evaluate` and
// `Weight` make of it: on the host one pair after another, and on a GPU where the build
// and the machine have one.

#include "cpplink/gpu_score.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "cpplink/comparison.hpp"
#include "cpplink/model.hpp"
#include "cpplink/neighbourhood.hpp"
#include "cpplink/partial_date.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/score.hpp"
#include "cpplink/string_metrics.hpp"

namespace {

constexpr uint32_t kRows = 320;

constexpr const char* kColumns = R"({
  "unique_id": "id",
  "columns": [
    {"name": "name", "type": "string"}, {"name": "names", "type": "string_list"},
    {"name": "other", "type": "string"}, {"name": "born", "type": "string"},
    {"name": "borns", "type": "string_list"}, {"name": "day", "type": "date"},
    {"name": "flag", "type": "boolean"}, {"name": "lat", "type": "double"},
    {"name": "lon", "type": "double"}, {"name": "amount", "type": "double"},
    {"name": "noise", "type": "string"}
  ],
  "comparisons": [)";

struct Case {
    const char* name;
    const char* comparisons;
};

// Every type of level, in orders that make the kernel look past each of them.
const Case kCases[] = {
    {"Scalar", R"({"name": "c", "columns": ["name"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "jaro_winkler", "threshold": 0.93},
        {"type": "jaro_winkler", "threshold": 0.81},
        {"type": "levenshtein", "threshold": 3}, {"type": "else"}]})"},
    {"Noise", R"({"name": "c", "columns": ["noise"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "levenshtein", "threshold": 2},
        {"type": "jaro_winkler", "threshold": 0.871},
        {"type": "levenshtein", "threshold": 9},
        {"type": "jaro_winkler", "threshold": 0.613}, {"type": "else"}]})"},
    {"Columns", R"({"name": "c", "columns": ["name", "other"], "term_frequency": true,
      "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "exact", "column": "other"},
        {"type": "jaro_winkler", "threshold": 0.93},
        {"type": "jaro_winkler", "threshold": 0.89, "column": "other"},
        {"type": "jaro_winkler", "threshold": 0.71},
        {"type": "levenshtein", "threshold": 2, "column": "other"},
        {"type": "levenshtein", "threshold": 4},
        {"type": "levenshtein", "threshold": 5, "column": "other"},
        {"type": "else"}]})"},
    {"Members", R"({"name": "c", "columns": ["name", "names"], "term_frequency": true,
      "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "list_contains"},
        {"type": "jaro_winkler", "threshold": 0.93},
        {"type": "contains_jaro_winkler", "threshold": 0.91},
        {"type": "contains_levenshtein", "threshold": 2}, {"type": "else"}]})"},
    {"Pairwise", R"({"name": "c", "columns": ["names"], "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "list_overlap", "threshold": 1.5},
        {"type": "list_jaro_winkler", "threshold": 0.93},
        {"type": "list_levenshtein", "threshold": 1}, {"type": "else"}]})"},
    {"Sets", R"({"name": "c", "columns": ["names"], "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "list_jaccard", "threshold": 0.6},
        {"type": "list_jaccard", "threshold": 0.2}, {"type": "else"}]})"},
    {"Dates", R"({"name": "c", "columns": ["born"], "levels": [
        {"type": "null"}, {"type": "partial_date", "match": "full"},
        {"type": "partial_date", "match": "typo"},
        {"type": "partial_date", "match": "compatible_month"},
        {"type": "partial_date", "match": "compatible_year"}, {"type": "else"}]})"},
    {"DateLists", R"({"name": "c", "columns": ["borns"], "levels": [
        {"type": "null"}, {"type": "partial_date", "match": "compatible_year"},
        {"type": "partial_date", "match": "full"},
        {"type": "partial_date", "match": "typo"}, {"type": "else"}]})"},
    {"DateText", R"({"name": "c", "columns": ["born"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "exact"},
        {"type": "partial_date", "match": "typo"}, {"type": "else"}]})"},
    {"Days", R"({"name": "c", "columns": ["day"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "date_within", "threshold": 2.5},
        {"type": "date_within", "threshold": 30}, {"type": "else"}]})"},
    {"DaysForward", R"({"name": "c", "columns": ["day"], "levels": [
        {"type": "null"}, {"type": "date_within", "threshold": 0},
        {"type": "date_within", "threshold": 9, "direction": "forward"},
        {"type": "date_within", "threshold": 15}, {"type": "else"}]})"},
    {"Flag", R"({"name": "c", "columns": ["flag"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "else"}]})"},
    {"Place", R"({"name": "c", "columns": ["lat", "lon"], "levels": [
        {"type": "null"}, {"type": "geo_within", "threshold": 5},
        {"type": "geo_within", "threshold": 100},
        {"type": "geo_within", "threshold": 9000},
        {"type": "geo_within", "threshold": 30000}, {"type": "else"}]})"},
    {"Number", R"({"name": "c", "columns": ["amount"], "levels": [
        {"type": "null"}, {"type": "exact"},
        {"type": "percentage_within", "threshold": 0.013},
        {"type": "numeric_within", "threshold": 0.5},
        {"type": "percentage_within", "threshold": 0.31}, {"type": "else"}]})"},
    {"NumberWithin", R"({"name": "c", "columns": ["amount"], "levels": [
        {"type": "null"}, {"type": "numeric_within", "threshold": 0.25},
        {"type": "numeric_within", "threshold": 1.75}, {"type": "else"}]})"},
    {"Together", R"({"name": "a", "columns": ["name"], "term_frequency": true, "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "jaro_winkler", "threshold": 0.93},
        {"type": "levenshtein", "threshold": 2}, {"type": "else"}]},
      {"name": "b", "columns": ["born"], "levels": [
        {"type": "null"}, {"type": "partial_date", "match": "full"},
        {"type": "partial_date", "match": "compatible_year"}, {"type": "else"}]},
      {"name": "d", "columns": ["day"], "term_frequency": true, "levels": [
        {"type": "exact"}, {"type": "date_within", "threshold": 4}, {"type": "else"}]},
      {"name": "e", "columns": ["names"], "levels": [
        {"type": "null"}, {"type": "list_overlap", "threshold": 1}, {"type": "else"}]},
      {"name": "f", "columns": ["flag"], "levels": [
        {"type": "null"}, {"type": "exact"}, {"type": "else"}]})"},
};

class GpuScoreTest : public ::testing::TestWithParam<std::tuple<Case, bool>> {
   protected:
    void SetUp() override {
        std::string error;
        ASSERT_TRUE(cpplink::ParseSchema(
            std::string(kColumns) + std::get<0>(GetParam()).comparisons + "]}", &schema_,
            &error))
            << error;
        store_ = std::make_unique<cpplink::RecordStore>(schema_);
        Fill();
        ASSERT_TRUE(comparisons_.Bind(schema_, *store_, &error,
                                      /*use_signatures=*/std::get<1>(GetParam())))
            << error;
        std::uniform_real_distribution<double> bits(-6.0, 9.0);
        model_.lambda = 0.02;
        model_.records = kRows;
        for (const cpplink::ComparisonSpec& spec : schema_.comparisons) {
            cpplink::ModelComparison comparison;
            comparison.name = spec.name;
            comparison.term_frequency = spec.term_frequency;
            for (size_t l = 0; l < spec.levels.size(); ++l) {
                cpplink::ModelLevel level;
                level.u = 0.05 + 0.01 * static_cast<double>(l);
                level.m = level.u * std::exp2(bits(random_));
                comparison.levels.push_back(level);
            }
            model_.comparisons.push_back(comparison);
        }
        // Between the first comparison and the fourth, which are not asked in that
        // order.
        if (schema_.comparisons.size() > 3) {
            cpplink::ModelInteraction term;
            term.left = schema_.comparisons[0].name;
            term.right = schema_.comparisons[3].name;
            term.left_levels = model_.comparisons[0].levels.size();
            term.right_levels = model_.comparisons[3].levels.size();
            std::uniform_real_distribution<double> small(-3.0, 3.0);
            const size_t cells =
                model_.comparisons[0].levels.size() * model_.comparisons[3].levels.size();
            term.bits.reserve(cells);
            for (size_t i = 0; i < cells; ++i) {
                term.bits.push_back(small(random_));
            }
            model_.interactions.push_back(term);
        }
        std::vector<bool> wanted;
        wanted.reserve(schema_.comparisons.size());
        for (const cpplink::ComparisonSpec& spec : schema_.comparisons) {
            wanted.push_back(spec.term_frequency);
        }
        balls_.Build(comparisons_, kRows, cpplink::BallOptions(), &wanted);
    }

    void Fill() {
        const auto pick = [&](size_t count) {
            return static_cast<size_t>(random_() % count);
        };
        std::vector<std::string> words = {"",
                                          "will",
                                          "william",
                                          "willian",
                                          "bill",
                                          "billy",
                                          "maria",
                                          "marie",
                                          "mariana",
                                          "ann",
                                          "anne",
                                          "jonathan",
                                          "jonathon",
                                          "jon",
                                          "a",
                                          "b",
                                          "dwayne",
                                          "duane",
                                          "martha",
                                          "marhta",
                                          "o'connor",
                                          "oconnor",
                                          "Jos\xc3\xa9",
                                          "Jose",
                                          "van der berg",
                                          "van den berg",
                                          "vandenberg"};
        // On both sides of the longest the kernel compares, and as long but alike in
        // nothing save their letters.
        words.reserve(words.size() + 15);
        for (const size_t size : {63, 64, 65, 66, 90}) {
            words.push_back(std::string(size, 'x') + "end");
            words.push_back(std::string(size - 3, 'x') + "end");
        }
        for (const size_t size : {61, 64, 64, 68, 68}) {
            std::string text(size, ' ');
            for (char& c : text) c = static_cast<char>('a' + pick(3));
            words.push_back(text);
        }
        const std::vector<std::string> dates = {
            "25111978", "25111979", "25101978", "05111978", "11051978", "00111978",
            "00001978", "25001978", "01012000", "10012000", "00002000", "21111978"};
        const std::vector<double> amounts = {
            1e9,        1e9 + 0.5, 1e9 + 2, 0.0,  -0.0,   1.0,   1.013,   1.01,
            100.0,      101.3,     99.5,    -5.0, -5.2,   1e300, 1.1e300, 1e15,
            1e15 + 0.5, 1e15 + 2,  70.0,    70.5, 1e-200, 2e-200};
        auto& name = std::get<cpplink::StringColumn>(store_->mutable_column(0));
        auto& names = std::get<cpplink::StringListColumn>(store_->mutable_column(1));
        auto& other = std::get<cpplink::StringColumn>(store_->mutable_column(2));
        auto& born = std::get<cpplink::StringColumn>(store_->mutable_column(3));
        auto& borns = std::get<cpplink::StringListColumn>(store_->mutable_column(4));
        auto& day = std::get<cpplink::DateColumn>(store_->mutable_column(5));
        auto& flag = std::get<cpplink::BooleanColumn>(store_->mutable_column(6));
        auto& lat = std::get<cpplink::DoubleColumn>(store_->mutable_column(7));
        auto& lon = std::get<cpplink::DoubleColumn>(store_->mutable_column(8));
        auto& amount = std::get<cpplink::DoubleColumn>(store_->mutable_column(9));
        auto& noise = std::get<cpplink::StringColumn>(store_->mutable_column(10));
        const auto scalar = [&](cpplink::StringColumn* column, const std::string& value) {
            column->ids.push_back(pick(9) == 0 ? cpplink::kNullId
                                               : column->dict.Intern(value));
        };
        const auto cell = [&](cpplink::StringListColumn* column,
                              const std::vector<std::string>& from) {
            std::vector<uint32_t> ids;
            for (size_t i = pick(5); i > 0; --i) {
                ids.push_back(column->dict.Intern(from[pick(from.size())]));
            }
            std::sort(ids.begin(), ids.end());
            ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
            column->ids.insert(column->ids.end(), ids.begin(), ids.end());
            column->offsets.push_back(column->ids.size());
        };
        names.offsets.push_back(0);
        borns.offsets.push_back(0);
        const double missing = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::string> noises;
        for (uint64_t row = 0; row < kRows; ++row) {
            scalar(&name, words[pick(words.size())]);
            cell(&names, words);
            scalar(&other, words[pick(words.size())]);
            scalar(&born, dates[pick(dates.size())]);
            cell(&borns, dates);
            day.values.push_back(pick(9) == 0 ? cpplink::kNullDate
                                              : static_cast<int32_t>(pick(60)) - 20);
            flag.values.push_back(static_cast<int8_t>(static_cast<int>(pick(3)) - 1));
            // Half of them in one town, the rest anywhere.
            const bool town = pick(2) == 0;
            double north = 0.1 * static_cast<double>(pick(1800)) - 90.0;
            double east = 0.1 * static_cast<double>(pick(3600)) - 180.0;
            if (town) {
                north = 0.001 * static_cast<double>(pick(900)) - 33.0;
                east = 0.001 * static_cast<double>(pick(900)) + 151.0;
            }
            lat.values.push_back(pick(9) == 0 ? missing : north);
            lon.values.push_back(pick(9) == 0 ? missing : east);
            amount.values.push_back(pick(9) == 0 ? missing
                                                 : amounts[pick(amounts.size())]);
            // Three letters and any length: most characters have somewhere to match.
            std::string text;
            if (row % 2 == 1) {
                text = noises.back();
                for (size_t i = pick(4); i > 0 && !text.empty(); --i) {
                    const size_t at = pick(text.size());
                    if (pick(3) == 0) {
                        text.erase(at, 1);
                    } else if (pick(2) == 0) {
                        text.insert(at, 1, static_cast<char>('a' + pick(3)));
                    } else {
                        std::swap(text[at], text[text.size() - 1 - at]);
                    }
                }
            } else {
                for (size_t i = pick(pick(3) == 0 ? 80 : 14); i > 0; --i) {
                    text.push_back(static_cast<char>('a' + pick(3)));
                }
            }
            noises.push_back(text);
            scalar(&noise, text);
            store_->mutable_ids().Append("r" + std::to_string(row));

            // Rows the kernel may give back every pair of: it holds neither a long text
            // nor a number past a float's range.
            const auto lengthy = [](const cpplink::Dictionary& dict, uint32_t id) {
                return id != cpplink::kNullId && dict.Value(id).size() > GPU_TEXT;
            };
            bool awkward = std::abs(amount.values.back()) > 1e38 ||
                           lengthy(name.dict, name.ids.back()) ||
                           lengthy(other.dict, other.ids.back()) ||
                           lengthy(noise.dict, noise.ids.back());
            for (uint64_t e = names.offsets[row]; e < names.offsets[row + 1]; ++e) {
                awkward = awkward || lengthy(names.dict, names.ids[e]);
            }
            awkward_.push_back(awkward);
        }
        store_->set_num_records(kRows);
        store_->set_datasets({0, 90, 200, kRows});
        store_->Finalize();
    }

    // Every pair of the store through the kernel, whatever the bound makes of it.
    void Check(cpplink::GpuDevice* device, const cpplink::ScoreOptions& options,
               const cpplink::BallTables* balls) {
        std::string error;
        cpplink::Scorer scorer;
        ASSERT_TRUE(scorer.Bind(model_, comparisons_, *store_, options, &error, balls))
            << error;
        cpplink::GpuModel model;
        scorer.ceiling().DescribeForGpu(0.0, -1e6, &model);
        cpplink::GpuScorer weigher(*store_, comparisons_, scorer);
        ASSERT_TRUE(weigher.Describe(&model, &error)) << error;

        // Shuffled, so that the later row of a pair is as often the first.
        std::vector<uint32_t> order(kRows);
        std::iota(order.begin(), order.end(), 0U);
        std::shuffle(order.begin(), order.end(), random_);
        std::vector<cpplink::GpuJob> jobs;
        for (uint32_t left = 0; left < kRows; left += GPU_LANES) {
            const uint32_t lefts = std::min<uint32_t>(GPU_LANES, kRows - left);
            for (uint32_t right = left; right < kRows; right += GPU_PARTNERS) {
                jobs.push_back({left, lefts, right,
                                std::min<uint32_t>(GPU_PARTNERS, kRows - right)});
            }
        }
        uint32_t* records = nullptr;
        uint32_t* elements = nullptr;
        uint32_t* pool = nullptr;
        ASSERT_TRUE(device->Allocate(static_cast<uint64_t>(kRows) * model.params.stride,
                                     4 * model.elements, &records, &elements, &error) &&
                    device->AllocatePool(model.pool, &pool, &error))
            << error;
        // What is not written must not be read: make it something no test survives.
        std::fill(pool, pool + model.pool, 0xFFFFFFF0U);
        cpplink::CeilingTile tile;
        scorer.ceiling().Gather(order.data(), kRows, &tile);
        scorer.ceiling().PackForGpu(model, tile, records);
        scorer.ceiling().PackElementsForGpu(model, elements);
        weigher.Pack(model, 3, pool);
        model.params.capacity = cpplink::GpuDevice::kCapacity;
        cpplink::GpuResult result;
        ASSERT_TRUE(device->Load(model, &error) && device->SetOrder(order, &error) &&
                    device->Submit(0, model.params, jobs, &error) &&
                    device->Wait(0, &result, &error))
            << error;

        const uint64_t pairs = static_cast<uint64_t>(kRows) * (kRows - 1) / 2;
        ASSERT_EQ(result.counters.kept, pairs);
        ASSERT_EQ(
            result.counters.scored + result.counters.dropped + result.counters.checked,
            pairs);
        std::map<std::pair<uint32_t, uint32_t>, cpplink::GpuScored> scored;
        uint64_t unsure = 0;
        for (uint32_t i = 0; i < result.counters.scored; ++i) {
            const cpplink::GpuScored& pair = result.scored[i];
            ASSERT_TRUE(scored.emplace(std::make_pair(pair.a, pair.b), pair).second)
                << "a pair came back twice";
            if (pair.sure == 0 && !awkward_[pair.a] && !awkward_[pair.b]) ++unsure;
        }
        uint64_t dropped = 0;
        uint64_t checked = 0;
        const std::string where =
            device->Name() + " at " + std::to_string(options.threshold);
        for (uint32_t i = 0; i < kRows; ++i) {
            for (uint32_t j = i + 1; j < kRows; ++j) {
                const uint32_t a = order[i];
                const uint32_t b = order[j];
                const uint32_t gamma = comparisons_.Evaluate(a, b);
                const double weight = scorer.Weight(gamma, a, b);
                const auto found = scored.find({a, b});
                if (found != scored.end()) {
                    if (found->second.sure == 0) continue;
                    ASSERT_EQ(found->second.gamma, gamma)
                        << where << " rows " << a << ", " << b;
                    ASSERT_GE(weight, options.threshold - 0.01) << where;
                    continue;
                }
                ASSERT_LT(weight, options.threshold)
                    << where << " rows " << a << ", " << b << " gamma " << gamma;
                ++(scorer.Classify(gamma) == cpplink::Zone::kDrop ? dropped : checked);
            }
        }
        EXPECT_EQ(result.counters.dropped, dropped) << where;
        EXPECT_EQ(result.counters.checked, checked) << where;
        // Values that sit on a threshold, and no more.
        if (!crowded_) EXPECT_LE(unsure, pairs / 50) << where;
    }

    static std::vector<std::unique_ptr<cpplink::GpuDevice>> Devices() {
        std::vector<std::unique_ptr<cpplink::GpuDevice>> devices;
        devices.push_back(cpplink::OpenHostDevice());
        std::string error;
        if (auto gpu = cpplink::OpenGpu(&error)) devices.push_back(std::move(gpu));
        return devices;
    }

    std::mt19937_64 random_{20261217};
    std::vector<bool> awkward_;
    bool crowded_ = false;  // a threshold many pairs sit on
    cpplink::Schema schema_;
    std::unique_ptr<cpplink::RecordStore> store_;
    cpplink::ComparisonSet comparisons_;
    cpplink::Model model_;
    cpplink::BallTables balls_;
};

// Under a threshold nothing misses every pattern comes back, and at the others the
// pairs that do not are the ones the host would have dropped.
TEST_P(GpuScoreTest, SettlesAPairAsTheHostWould) {
    for (const auto& device : Devices()) {
        for (const double threshold : {-1000.0, -8.0, -2.0, 1.0, 5.0}) {
            cpplink::ScoreOptions options;
            options.threshold = threshold;
            Check(device.get(), options, &balls_);
            if (HasFatalFailure()) return;
        }
    }
}

TEST_P(GpuScoreTest, UnderEveryOptionOfTheScorer) {
    for (const auto& device : Devices()) {
        cpplink::ScoreOptions options;
        options.threshold = -3.0;
        options.tf_damping = 0.4;
        Check(device.get(), options, nullptr);
        options.use_bounds = false;
        options.uninformative_nulls = true;
        Check(device.get(), options, &balls_);
        options.use_interactions = false;
        options.use_bounds = true;
        Check(device.get(), options, &balls_);
        if (HasFatalFailure()) return;
    }
}

// With the threshold on a pair's own weight, or on the most its pattern could weigh,
// single precision cannot say which side the pair is and has to give it back.
TEST_P(GpuScoreTest, GivesBackWhatSitsOnTheThreshold) {
    cpplink::ScoreOptions options;
    cpplink::Scorer scorer;
    std::string error;
    ASSERT_TRUE(scorer.Bind(model_, comparisons_, *store_, options, &error, &balls_))
        << error;
    const auto device = cpplink::OpenHostDevice();
    for (int draw = 0; draw < 12; ++draw) {
        const uint32_t a = random_() % kRows;
        const uint32_t b = (a + 1 + random_() % (kRows - 1)) % kRows;
        const uint32_t gamma = comparisons_.Evaluate(a, b);
        options.threshold = draw % 2 == 0
                                ? scorer.Weight(gamma, a, b)
                                : scorer.BaseWeight(gamma) + scorer.DeltaMax(gamma);
        // As close above it as a double goes, every other time.
        if (draw % 4 >= 2) options.threshold = std::nextafter(options.threshold, 1e9);
        crowded_ = true;
        Check(device.get(), options, &balls_);
        if (HasFatalFailure()) return;
    }
}

INSTANTIATE_TEST_SUITE_P(Levels, GpuScoreTest,
                         ::testing::Combine(::testing::ValuesIn(kCases),
                                            ::testing::Bool()),
                         [](const auto& info) {
                             return std::string(std::get<0>(info.param).name) +
                                    (std::get<1>(info.param) ? "" : "NoSignatures");
                         });

// The metrics alone, against the ones they restate, over far more strings.
TEST(GpuMetrics, AreTheHostsMetrics) {
    std::mt19937_64 random(5);
    const auto text = [&](const std::string& value) {
        cpplink::GpuText out = {};
        out.length = static_cast<uint32_t>(value.size());
        std::memcpy(out.words, value.data(), value.size());
        return out;
    };
    uint64_t unsure = 0;
    constexpr int kDraws = 60000;
    for (int draw = 0; draw < kDraws; ++draw) {
        const size_t letters = 2 + random() % 9;
        const auto some = [&] {
            std::string value(random() % (draw % 4 == 0 ? 65 : 12), ' ');
            for (char& c : value) {
                // Bytes over 127 too: a name is UTF-8.
                c = static_cast<char>((draw % 5 == 0 ? 0xbb : 'a') + random() % letters);
            }
            return value;
        };
        const std::string a = some();
        std::string b = some();
        if (draw % 2 == 0) {
            b = a;
            for (size_t i = random() % 4; i > 0 && !b.empty(); --i) {
                std::swap(b[random() % b.size()], b[random() % b.size()]);
                b[random() % b.size()] = 'a';
            }
        }
        const cpplink::GpuText x = text(a);
        const cpplink::GpuText y = text(b);
        ASSERT_EQ(cpplink::GpuEdits(&x, &y), cpplink::BoundedLevenshtein(a, b, 100))
            << a << " " << b;
        const float jaro = cpplink::GpuJaro(&x, &y);
        if (jaro < 0.0F) {
            ++unsure;
            continue;
        }
        const double exact = cpplink::JaroWinkler(a, b);
        ASSERT_NEAR(jaro, exact, 2e-6) << a << " " << b;
        // A threshold the similarity sits on, and the next one up.
        ASSERT_NE(cpplink::GpuAlike(jaro, static_cast<float>(exact)), GPU_NO);
        ASSERT_NE(cpplink::GpuAlike(jaro, static_cast<float>(std::nextafter(exact, 2.0))),
                  GPU_YES);
    }
    EXPECT_LT(unsure, kDraws / 50);
}

TEST(GpuMetrics, DistancesOnTheThresholdAreGivenBack) {
    std::mt19937_64 random(6);
    std::uniform_real_distribution<double> north(-90.0, 90.0);
    std::uniform_real_distribution<double> east(-180.0, 180.0);
    std::uniform_real_distribution<double> scale(-5.0, 0.0);
    for (int draw = 0; draw < 200000; ++draw) {
        // From neighbours to the other side of the world.
        const double size = std::pow(10.0, scale(random));
        const double lat_a = north(random);
        const double lon_a = east(random);
        const double lat_b = lat_a + (north(random) - lat_a) * size;
        const double lon_b = lon_a + (east(random) - lon_a) * size;
        const double far = cpplink::HaversineKm(lat_a, lon_a, lat_b, lon_b);
        uint32_t a[2] = {cpplink::GpuFloatWord(static_cast<float>(lat_a)),
                         cpplink::GpuFloatWord(static_cast<float>(lon_a))};
        uint32_t b[2] = {cpplink::GpuFloatWord(static_cast<float>(lat_b)),
                         cpplink::GpuFloatWord(static_cast<float>(lon_b))};
        cpplink::GpuLevel level = {};
        level.limit = cpplink::GpuHaversine(far);
        ASSERT_EQ(cpplink::GpuDistance(&level, a, b), GPU_UNSURE) << far;
        // And what is clear of it is called.
        level.limit = cpplink::GpuHaversine(far * 1.5 + 1.0);
        ASSERT_NE(cpplink::GpuDistance(&level, a, b), GPU_NO) << far;
        level.limit = cpplink::GpuHaversine(far * 0.5 - 1.0);
        ASSERT_NE(cpplink::GpuDistance(&level, a, b), GPU_YES) << far;
    }
}

// Every complete date of three years against every other, and against the partial ones.
TEST(GpuMetrics, DatesAnswerWhatTheHostsDo) {
    std::vector<uint32_t> dates = {0};
    for (const uint32_t year : {1978U, 1987U, 1979U}) {
        for (uint32_t month = 0; month <= 12; ++month) {
            for (uint32_t day = 0; day <= 31; ++day) {
                dates.push_back(year << 9U | month << 5U | day);
            }
        }
    }
    for (const uint32_t x : dates) {
        for (const uint32_t y : dates) {
            ASSERT_EQ(cpplink::GpuDateMatch(x, cpplink::DateDigits(x), y,
                                            cpplink::DateDigits(y)),
                      cpplink::PartialDateMatches(x, y))
                << x << " " << y;
        }
    }
}

}  // namespace
