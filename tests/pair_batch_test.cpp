// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// The batched walk enumerates and deduplicates with code of its own, so it is held to
// the plan's own pair stream: the same pairs, each once, under every kind of source,
// in both modes, and then the same predictions out of a whole run.

#include "cpplink/pair_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "cpplink/blocking.hpp"
#include "cpplink/comparison.hpp"
#include "cpplink/gpu_device.hpp"
#include "cpplink/model.hpp"
#include "cpplink/pair_stream.hpp"
#include "cpplink/predict.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/score.hpp"

namespace {

using Pair = std::pair<uint32_t, uint32_t>;

// Past one tile of rows, with two values of `city` each on more rows than a tile
// holds, so runs of partners start and stop on every side of a tile's edge.
constexpr uint32_t kRows = 2600;

constexpr const char* kHead = R"({"columns":[
    {"name":"surname","type":"string"},
    {"name":"dob","type":"date"},
    {"name":"city","type":"string"}],
  "comparisons":[
    {"name":"surname","columns":["surname"],"term_frequency":true,"levels":[
      {"type":"null"},{"type":"exact"},{"type":"jaro_winkler","threshold":0.9},
      {"type":"levenshtein","threshold":2},{"type":"else"}]},
    {"name":"dob","columns":["dob"],"levels":[
      {"type":"null"},{"type":"exact"},{"type":"date_within","threshold":5},
      {"type":"else"}]},
    {"name":"city","columns":["city"],"levels":[
      {"type":"null"},{"type":"exact"},{"type":"else"}]}],
  "blocking":)";

struct Case {
    const char* name;
    const char* blocking;
};

const Case kCases[] = {
    {"Exact", R"([{"type":"exact_value","column":"city"}])"},
    {"Window", R"([{"type":"sorted_neighbourhood","column":"surname","window":30}])"},
    {"NarrowWindow",
     R"([{"type":"sorted_neighbourhood","column":"surname","window":2}])"},
    {"EveryKind", R"([{"type":"rare_value","column":"surname","max_frequency":12},
                      {"type":"sorted_neighbourhood","column":"surname","window":40},
                      {"type":"minhash","column":"surname","bands":4,"rows_per_band":2,
                       "ngram":2},
                      {"type":"exact_value","column":"dob"},
                      {"type":"sorted_neighbourhood","column":"dob","window":25},
                      {"type":"exact_value","column":"city"}])"},
    {"Unblocked", R"([{"type":"exact_value","column":"dob"},{"type":"all_pairs"}])"},
    {"NothingLeft", R"([{"type":"all_pairs"},{"type":"exact_value","column":"city"}])"},
};

// The last input holds a handful of rows, so most of a run's partners are its own.
std::vector<std::vector<uint64_t>> Splits() { return {{}, {0, 900, 2580, kRows}}; }

// A device with room for the records and none for what weighing a pair takes.
class SmallDevice : public cpplink::GpuDevice {
   public:
    std::string Name() const override { return "a small one"; }
    bool Allocate(uint64_t record_words, uint64_t element_words, uint32_t** records,
                  uint32_t** elements, std::string* error) override {
        return host_->Allocate(record_words, element_words, records, elements, error);
    }
    bool AllocatePool(uint64_t /*words*/, uint32_t** /*pool*/,
                      std::string* error) override {
        *error = "no room";
        return false;
    }
    bool Load(const cpplink::GpuModel& model, std::string* error) override {
        return host_->Load(model, error);
    }
    bool SetOrder(const std::vector<uint32_t>& order, std::string* error) override {
        return host_->SetOrder(order, error);
    }
    bool Submit(size_t slot, const cpplink::GpuParams& params,
                const std::vector<cpplink::GpuJob>& jobs, std::string* error) override {
        return host_->Submit(slot, params, jobs, error);
    }
    bool Wait(size_t slot, cpplink::GpuResult* result, std::string* error) override {
        return host_->Wait(slot, result, error);
    }

   private:
    std::unique_ptr<cpplink::GpuDevice> host_ = cpplink::OpenHostDevice();
};

class PairBatchTest
    : public ::testing::TestWithParam<std::tuple<Case, std::vector<uint64_t>>> {
   protected:
    void SetUp() override {
        std::string error;
        const std::string json =
            std::string(kHead) + std::get<0>(GetParam()).blocking + "}";
        ASSERT_TRUE(cpplink::ParseSchema(json, &schema_, &error)) << error;
        store_ = std::make_unique<cpplink::RecordStore>(schema_);
        std::mt19937_64 random(11);
        const auto pick = [&](uint64_t count) { return random() % count; };
        auto& surname = std::get<cpplink::StringColumn>(store_->mutable_column(0));
        auto& dob = std::get<cpplink::DateColumn>(store_->mutable_column(1));
        auto& city = std::get<cpplink::StringColumn>(store_->mutable_column(2));
        const std::string vowels = "aeiou";
        for (uint32_t row = 0; row < kRows; ++row) {
            const auto letter = [&] { return static_cast<char>('a' + pick(20)); };
            const auto vowel = [&] { return vowels[pick(5)]; };
            const std::string name = {letter(), vowel(), 'n', 't', vowel(), 's'};
            surname.ids.push_back(pick(15) == 0 ? cpplink::kNullId
                                                : surname.dict.Intern(name));
            dob.values.push_back(pick(15) == 0 ? cpplink::kNullDate
                                               : static_cast<int32_t>(pick(300)));
            city.ids.push_back(pick(40) == 0
                                   ? cpplink::kNullId
                                   : city.dict.Intern(pick(2) == 0 ? "here" : "there"));
            store_->mutable_ids().Append("r" + std::to_string(row));
        }
        store_->set_num_records(kRows);
        const std::vector<uint64_t>& split = std::get<1>(GetParam());
        if (!split.empty()) store_->set_datasets(split);
        store_->Finalize();
        const auto mode =
            split.empty() ? cpplink::PairMode::kAll : cpplink::PairMode::kCrossDataset;
        ASSERT_TRUE(plan_.Build(schema_, *store_, mode, &error)) << error;
        ASSERT_TRUE(comparisons_.Bind(schema_, *store_, &error)) << error;

        const std::vector<std::vector<std::pair<double, double>>> rates = {
            {{0.05, 0.1}, {0.7, 0.01}, {0.1, 0.02}, {0.05, 0.03}, {0.1, 0.84}},
            {{0.05, 0.1}, {0.7, 0.01}, {0.15, 0.05}, {0.1, 0.84}},
            {{0.02, 0.05}, {0.9, 0.45}, {0.08, 0.5}}};
        model_.lambda = 0.01;
        model_.records = kRows;
        for (size_t c = 0; c < rates.size(); ++c) {
            cpplink::ModelComparison comparison;
            comparison.name = schema_.comparisons[c].name;
            comparison.term_frequency = c == 0;
            for (const auto& [m, u] : rates[c]) {
                cpplink::ModelLevel level;
                level.m = m;
                level.u = u;
                level.m_estimated = true;
                comparison.levels.push_back(level);
            }
            model_.comparisons.push_back(comparison);
        }
    }

    void Bind(double threshold, bool use_ceiling, cpplink::Scorer* scorer) {
        cpplink::ScoreOptions options;
        options.threshold = threshold;
        options.use_ceiling = use_ceiling;
        std::string error;
        ASSERT_TRUE(scorer->Bind(model_, comparisons_, *store_, options, &error))
            << error;
    }

    static std::vector<Pair> Merge(const std::vector<std::vector<Pair>>& parts) {
        std::vector<Pair> all;
        for (const auto& part : parts) all.insert(all.end(), part.begin(), part.end());
        std::sort(all.begin(), all.end());
        return all;
    }

    cpplink::Schema schema_;
    std::unique_ptr<cpplink::RecordStore> store_;
    cpplink::BlockingPlan plan_;
    cpplink::ComparisonSet comparisons_;
    cpplink::Model model_;
};

// With a threshold every pair reaches, what is handed on is the stream itself.
TEST_P(PairBatchTest, WalksThePlansOwnStream) {
    const std::vector<size_t> sources = plan_.AllSources();
    cpplink::Scorer scorer;
    Bind(-1000.0, true, &scorer);
    const cpplink::CeilingBar bar{&scorer.ceiling(), scorer.CeilingBase(),
                                  scorer.CeilingTarget()};
    for (const unsigned threads : {1U, 4U}) {
        std::vector<std::vector<Pair>> expected(threads);
        cpplink::ForEachPairParallel(plan_, sources, threads, [&](unsigned t) {
            return [&expected, t](uint32_t a, uint32_t b) {
                expected[t].emplace_back(a, b);
            };
        });
        std::vector<std::vector<Pair>> got(threads);
        std::vector<uint64_t> counted(threads, 0);
        cpplink::ForEachTaskParallel(plan_, sources, threads, [&](unsigned t) {
            auto batcher = std::make_unique<cpplink::PairBatcher>(plan_, sources, bar);
            return [&got, &counted, t, batcher = std::move(batcher)](
                       size_t position, const cpplink::SourceGroups& groups, bool window,
                       const cpplink::PairTask& task) {
                batcher->Walk(
                    position, groups, window, task,
                    [&](uint64_t pairs) { counted[t] += pairs; },
                    [&](uint32_t a, uint32_t b) { got[t].emplace_back(a, b); });
            };
        });
        const std::vector<Pair> stream = Merge(expected);
        EXPECT_FALSE(stream.empty());
        EXPECT_TRUE(Merge(got) == stream) << threads << " threads";
        uint64_t total = 0;
        for (const uint64_t count : counted) total += count;
        EXPECT_EQ(total, stream.size());
    }
}

// And at real thresholds a run predicts what asking pair by pair predicts, which is
// what scoring every candidate predicts.
TEST_P(PairBatchTest, PredictsWhatTheOtherPathsDo) {
    using Row = std::tuple<uint32_t, uint32_t, uint32_t, double>;
    for (const double threshold : {-6.0, 0.0, 3.0, 7.0}) {
        std::vector<Row> rows[3];
        cpplink::PredictReport reports[3];
        for (int pass = 0; pass < 3; ++pass) {
            cpplink::Scorer scorer;
            Bind(threshold, /*use_ceiling=*/pass != 2, &scorer);
            cpplink::EdgeTable table;
            cpplink::PredictOptions options;
            options.table = &table;
            options.threads = 4;
            options.batch = pass == 0;
            std::string error;
            ASSERT_TRUE(cpplink::Predict(*store_, comparisons_, plan_, scorer, options,
                                         &reports[pass], &error))
                << error;
            for (size_t i = 0; i < table.Size(); ++i) {
                rows[pass].emplace_back(table.a[i], table.b[i], table.gamma[i],
                                        table.weight[i]);
            }
            std::sort(rows[pass].begin(), rows[pass].end());
        }
        EXPECT_FALSE(rows[2].empty()) << threshold;
        EXPECT_TRUE(rows[0] == rows[2]) << threshold;
        EXPECT_TRUE(rows[1] == rows[2]) << threshold;
        EXPECT_EQ(reports[0].enumerated, reports[2].enumerated);
        EXPECT_EQ(reports[0].skipped + reports[0].dropped, reports[2].dropped);
        // A run's bound is the looser of the two, and only just.
        EXPECT_LE(reports[0].skipped, reports[1].skipped);
        EXPECT_GE(reports[0].skipped, reports[1].skipped - reports[1].skipped / 20);
    }
}

// The device's walk cuts the stream into jobs of its own, so it is held to the plan's
// stream too, and a run through it to the predictions of a run without. The small
// output is there to overflow: what did not fit must be asked for again and counted
// once.
TEST_P(PairBatchTest, AGpuRunIsTheSameRun) {
    using Row = std::tuple<uint32_t, uint32_t, uint32_t, double>;
    const auto run = [&](cpplink::GpuDevice* gpu, double threshold,
                         cpplink::PredictReport* report) {
        cpplink::Scorer scorer;
        Bind(threshold, /*use_ceiling=*/true, &scorer);
        cpplink::EdgeTable table;
        cpplink::PredictOptions options;
        options.table = &table;
        options.threads = 4;
        options.gpu = gpu;
        std::string error;
        EXPECT_TRUE(cpplink::Predict(*store_, comparisons_, plan_, scorer, options,
                                     report, &error))
            << error;
        std::vector<Row> rows;
        rows.reserve(table.Size());
        for (size_t i = 0; i < table.Size(); ++i) {
            rows.emplace_back(table.a[i], table.b[i], table.gamma[i], table.weight[i]);
        }
        std::sort(rows.begin(), rows.end());
        return rows;
    };
    std::vector<std::unique_ptr<cpplink::GpuDevice>> devices;
    devices.push_back(cpplink::OpenHostDevice());
    devices.push_back(cpplink::OpenHostDevice(1000));
    devices.push_back(std::make_unique<SmallDevice>());
    std::string error;
    if (auto gpu = cpplink::OpenGpu(&error)) devices.push_back(std::move(gpu));
    // Every pair reaches the first, so there the predictions are the stream.
    for (const double threshold : {-1000.0, 0.0, 7.0}) {
        cpplink::PredictReport plain;
        const std::vector<Row> expected = run(nullptr, threshold, &plain);
        EXPECT_FALSE(expected.empty());
        for (const auto& device : devices) {
            cpplink::PredictReport report;
            EXPECT_TRUE(run(device.get(), threshold, &report) == expected)
                << threshold << " on " << device->Name();
            EXPECT_EQ(report.enumerated, plain.enumerated);
            EXPECT_EQ(report.skipped + report.dropped, plain.skipped + plain.dropped);
            EXPECT_EQ(report.gpu.candidates + report.gpu.host_candidates,
                      report.enumerated);
            EXPECT_GT(report.gpu.candidates, 0u);
            EXPECT_EQ(report.checked, plain.checked);
            EXPECT_EQ(report.certain, plain.certain);
            EXPECT_EQ(report.tf_lookups, plain.tf_lookups);
            const bool weighs = device->Name() != "a small one";
            EXPECT_EQ(report.gpu.unweighed, weighs ? "" : "no room");
            if (!weighs) EXPECT_EQ(report.gpu.weighed, 0u);
            if (weighs && threshold < -100.0) EXPECT_GT(report.gpu.weighed, 0u);
            // One letter in six is a similarity of 0.9 exactly, which is the threshold.
            EXPECT_LE(report.gpu.unsure, report.gpu.weighed / 4);
        }
    }
}

TEST(GpuRun, RefusesWhatItCannotDo) {
    cpplink::Schema schema;
    std::string error;
    const std::string json =
        std::string(kHead) + R"([{"type":"exact_value","column":"city"}]})";
    ASSERT_TRUE(cpplink::ParseSchema(json, &schema, &error)) << error;
    cpplink::RecordStore store(schema);
    store.Finalize();
    cpplink::BlockingPlan plan;
    ASSERT_TRUE(plan.Build(schema, store, &error)) << error;
    cpplink::ComparisonSet comparisons;
    ASSERT_TRUE(comparisons.Bind(schema, store, &error)) << error;
    cpplink::Scorer scorer;
    cpplink::ScoreOptions score;
    score.use_ceiling = false;
    cpplink::Model model;
    model.lambda = 0.1;
    for (const cpplink::ComparisonSpec& spec : schema.comparisons) {
        cpplink::ModelComparison comparison;
        comparison.name = spec.name;
        comparison.levels.resize(spec.levels.size());
        for (cpplink::ModelLevel& level : comparison.levels) level.m = level.u = 0.2;
        model.comparisons.push_back(comparison);
    }
    ASSERT_TRUE(scorer.Bind(model, comparisons, store, score, &error)) << error;
    const auto device = cpplink::OpenHostDevice();
    cpplink::EdgeTable table;
    cpplink::PredictOptions options;
    options.table = &table;
    options.gpu = device.get();
    cpplink::PredictReport report;
    EXPECT_FALSE(
        cpplink::Predict(store, comparisons, plan, scorer, options, &report, &error));
    EXPECT_NE(error.find("--no-ceiling"), std::string::npos) << error;
}

INSTANTIATE_TEST_SUITE_P(Sources, PairBatchTest,
                         ::testing::Combine(::testing::ValuesIn(kCases),
                                            ::testing::ValuesIn(Splits())),
                         [](const auto& info) {
                             return std::string(std::get<0>(info.param).name) +
                                    (std::get<1>(info.param).empty() ? "Dedup" : "Link");
                         });

}  // namespace
