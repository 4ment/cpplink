// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// A null level on both sides: it fires only where both rows lack the field, and
// the plain null level under it takes the pairs where one side alone does.

#include <cmath>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "cpplink/blocking.hpp"
#include "cpplink/comparison.hpp"
#include "cpplink/estimate.hpp"
#include "cpplink/init.hpp"
#include "cpplink/model.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/score.hpp"
#include "cpplink/search.hpp"

namespace {

constexpr uint64_t kRecords = 300;

// The same columns compared twice: once with a single null level and once with
// the null split by side, so every pair can be read under both.
const char* const kSchemaJson = R"({
  "unique_id": "id",
  "columns": [
    {"name": "surname", "type": "string"},
    {"name": "city", "type": "string"},
    {"name": "licence", "type": "string"}
  ],
  "comparisons": [
    {"name": "surname", "columns": ["surname"],
     "levels": [{"type": "null", "both": true}, {"type": "null"}, {"type": "exact"},
                {"type": "jaro_winkler", "threshold": 0.9}, {"type": "else"}]},
    {"name": "city", "columns": ["city"],
     "levels": [{"type": "null", "both": true}, {"type": "null"}, {"type": "exact"},
                {"type": "else"}]},
    {"name": "licence", "columns": ["licence"],
     "levels": [{"type": "null", "both": true}, {"type": "null"}, {"type": "exact"},
                {"type": "else"}]},
    {"name": "surname_one", "columns": ["surname"],
     "levels": [{"type": "null"}, {"type": "exact"},
                {"type": "jaro_winkler", "threshold": 0.9}, {"type": "else"}]}
  ],
  "blocking": [{"type": "exact_value", "column": "city"},
               {"type": "exact_value", "column": "licence"}]
})";

bool Missing(uint64_t row, int column) {
    switch (column) {
        case 0:
            return row % 5 == 0;
        case 1:
            return row % 7 == 2;
        default:
            return row % 3 != 0;  // most people hold no licence
    }
}

class NullBothFixture : public ::testing::Test {
   protected:
    void SetUp() override {
        std::string error;
        ASSERT_TRUE(cpplink::ParseSchema(kSchemaJson, &schema_, &error)) << error;
        store_ = std::make_unique<cpplink::RecordStore>(schema_);
        auto& surname = std::get<cpplink::StringColumn>(store_->mutable_column(0));
        auto& city = std::get<cpplink::StringColumn>(store_->mutable_column(1));
        auto& licence = std::get<cpplink::StringColumn>(store_->mutable_column(2));
        for (uint64_t row = 0; row < kRecords; ++row) {
            const std::string name = "sander" + std::to_string((row * row) % 23);
            surname.ids.push_back(Missing(row, 0) ? cpplink::kNullId
                                                  : surname.dict.Intern(name));
            city.ids.push_back(Missing(row, 1)
                                   ? cpplink::kNullId
                                   : city.dict.Intern("c" + std::to_string(row % 6)));
            licence.ids.push_back(
                Missing(row, 2) ? cpplink::kNullId
                                : licence.dict.Intern("L" + std::to_string(row / 6)));
            store_->mutable_ids().Append("r" + std::to_string(row));
        }
        store_->set_num_records(kRecords);
        store_->Finalize();
        ASSERT_TRUE(comparisons_.Bind(schema_, *store_, &error)) << error;
    }

    cpplink::Schema schema_;
    std::unique_ptr<cpplink::RecordStore> store_;
    cpplink::ComparisonSet comparisons_;
};

cpplink::ModelComparison Comparison(const std::string& name,
                                    const std::vector<std::pair<double, double>>& rates) {
    cpplink::ModelComparison comparison;
    comparison.name = name;
    for (const auto& entry : rates) {
        cpplink::ModelLevel level;
        level.m = entry.first;
        level.u = entry.second;
        level.m_estimated = true;
        comparison.levels.push_back(level);
    }
    return comparison;
}

// Both sides missing is level 0, one side is level 1, and a pair with the field on
// both sides lands where the single-null comparison puts it, one level down.
TEST_F(NullBothFixture, TheTwoNullLevelsSplitTheOneBySide) {
    for (uint64_t a = 0; a < kRecords; ++a) {
        for (uint64_t b = a + 1; b < kRecords; ++b) {
            const uint8_t split = comparisons_.EvaluateOne(0, a, b);
            const uint8_t one = comparisons_.EvaluateOne(3, a, b);
            const bool left = Missing(a, 0);
            const bool right = Missing(b, 0);
            if (left && right) {
                ASSERT_EQ(split, 0u) << a << " " << b;
            } else if (left || right) {
                ASSERT_EQ(split, 1u) << a << " " << b;
            } else {
                ASSERT_EQ(split, one + 1) << a << " " << b;
            }
            ASSERT_EQ(one == 0, split <= 1) << a << " " << b;
        }
    }
}

// u for both null levels is closed form, and it is the share of ordered pairs of
// distinct rows that land on each.
TEST_F(NullBothFixture, BothNullLevelsHaveAClosedFormU) {
    cpplink::BlockingPlan plan;
    std::string error;
    ASSERT_TRUE(plan.Build(schema_, *store_, &error)) << error;
    cpplink::EstimateOptions options;
    options.seed = 3;
    cpplink::Model model;
    cpplink::EstimateReport report;
    ASSERT_TRUE(
        cpplink::Estimate(*store_, comparisons_, plan, options, &model, &report, &error))
        << error;
    for (size_t c = 0; c < 3; ++c) {
        double both = 0.0;
        double one = 0.0;
        for (uint64_t a = 0; a < kRecords; ++a) {
            for (uint64_t b = 0; b < kRecords; ++b) {
                if (a == b) continue;
                const int missing = static_cast<int>(Missing(a, static_cast<int>(c))) +
                                    static_cast<int>(Missing(b, static_cast<int>(c)));
                both += missing == 2 ? 1.0 : 0.0;
                one += missing == 1 ? 1.0 : 0.0;
            }
        }
        const double space = static_cast<double>(kRecords) * (kRecords - 1);
        const cpplink::ModelComparison& learned = model.comparisons[c];
        EXPECT_TRUE(learned.levels[0].u_exact) << learned.name;
        EXPECT_TRUE(learned.levels[1].u_exact) << learned.name;
        EXPECT_NEAR(learned.levels[0].u, both / space, 1e-12) << learned.name;
        EXPECT_NEAR(learned.levels[1].u, one / space, 1e-12) << learned.name;
    }
}

// Held uninformative, the two null levels are both 0 bits and the value levels
// condition on the field being present on both sides: the scorer sums their mass.
TEST_F(NullBothFixture, UninformativeZeroesBothAndRenormalisesOverTheirSum) {
    cpplink::Model model;
    model.lambda = 0.01;
    model.records = kRecords;
    model.comparisons = {
        Comparison("surname",
                   {{0.05, 0.03}, {0.05, 0.30}, {0.7, 0.01}, {0.1, 0.02}, {0.1, 0.64}}),
        Comparison("city", {{0.1, 0.02}, {0.1, 0.25}, {0.7, 0.13}, {0.1, 0.60}}),
        Comparison("licence", {{0.4, 0.4}, {0.1, 0.45}, {0.45, 0.001}, {0.05, 0.149}}),
        Comparison("surname_one", {{0.1, 0.33}, {0.7, 0.01}, {0.1, 0.02}, {0.1, 0.64}})};
    cpplink::ScoreOptions options;
    options.uninformative_null_comparisons = {"surname"};
    cpplink::Scorer scorer;
    std::string error;
    ASSERT_TRUE(scorer.Bind(model, comparisons_, *store_, options, &error)) << error;
    EXPECT_EQ(scorer.LevelWeight(0, 0), 0.0);
    EXPECT_EQ(scorer.LevelWeight(0, 1), 0.0);
    EXPECT_NEAR(scorer.LevelWeight(0, 2), std::log2((0.7 / 0.9) / (0.01 / 0.67)), 1e-12);
    EXPECT_NEAR(scorer.LevelWeight(1, 0), std::log2(0.1 / 0.02), 1e-12);
}

// A query missing a value a comparison splits by side is not a constant: rows
// missing it too are on the null on both sides, the rest on the plain one, and the
// searcher has to agree with the pair path row for row.
TEST_F(NullBothFixture, SearchSplitsAMissingQueryValueByTheRowsSide) {
    cpplink::Model model;
    model.lambda = 0.01;
    model.records = kRecords;
    model.comparisons = {
        Comparison("surname",
                   {{0.05, 0.03}, {0.05, 0.30}, {0.7, 0.01}, {0.1, 0.02}, {0.1, 0.64}}),
        Comparison("city", {{0.1, 0.02}, {0.1, 0.25}, {0.7, 0.13}, {0.1, 0.60}}),
        Comparison("licence", {{0.4, 0.4}, {0.1, 0.45}, {0.45, 0.001}, {0.05, 0.149}}),
        Comparison("surname_one", {{0.1, 0.33}, {0.7, 0.01}, {0.1, 0.02}, {0.1, 0.64}})};
    cpplink::Scorer scorer;
    std::string error;
    ASSERT_TRUE(
        scorer.Bind(model, comparisons_, *store_, cpplink::ScoreOptions(), &error))
        << error;
    cpplink::Searcher searcher;
    ASSERT_TRUE(searcher.Bind(store_.get(), &comparisons_, &scorer, &error)) << error;

    cpplink::QueryRecord query;
    query.Set("surname", "sander4");
    query.Set("city", "c1");
    cpplink::SearchOptions options;
    options.k = kRecords;
    options.threshold = -1e9;
    cpplink::SearchReport report;
    ASSERT_TRUE(searcher.Search(query, options, &report, &error)) << error;
    ASSERT_EQ(report.hits.size(), kRecords);
    for (const cpplink::SearchHit& hit : report.hits) {
        const uint8_t level = comparisons_.LevelOf(hit.gamma, 2);
        EXPECT_EQ(level, Missing(hit.row, 2) ? 0u : 1u) << hit.row;
        EXPECT_EQ(comparisons_.LevelOf(hit.gamma, 0) <= 1, Missing(hit.row, 0))
            << hit.row;
    }
}

TEST(NullBothSchema, ParsesAndSurvivesTheWriter) {
    const char* const text = R"({"unique_id": "id",
      "columns": [{"name": "a", "type": "string"}],
      "comparisons": [{"name": "a", "columns": ["a"], "levels": [
        {"type": "null", "both": true, "informative": false},
        {"type": "null", "informative": false}, {"type": "exact"},
        {"type": "else"}]}]})";
    cpplink::Schema schema;
    std::string error;
    ASSERT_TRUE(cpplink::ParseSchema(text, &schema, &error)) << error;
    EXPECT_TRUE(schema.comparisons[0].levels[0].both);
    EXPECT_FALSE(schema.comparisons[0].levels[1].both);
    EXPECT_EQ(schema.comparisons[0].levels[0].Describe(), "null on both");
    cpplink::Schema reread;
    ASSERT_TRUE(cpplink::ParseSchema(cpplink::SchemaToJson(schema), &reread, &error))
        << error;
    EXPECT_TRUE(reread.comparisons[0].levels[0].both);
    EXPECT_FALSE(reread.comparisons[0].levels[0].informative);
    EXPECT_FALSE(reread.comparisons[0].levels[1].both);
}

TEST(NullBothSchema, RefusesEveryOtherShape) {
    const auto parse = [](const std::string& levels) {
        const std::string text =
            R"({"unique_id": "id", "columns": [{"name": "a", "type": "string"}],
            "comparisons": [{"name": "a", "columns": ["a"], "levels": [)" +
            levels + "]}]}";
        cpplink::Schema schema;
        std::string error;
        EXPECT_FALSE(cpplink::ParseSchema(text, &schema, &error)) << levels;
        return error;
    };
    EXPECT_NE(parse(R"({"type": "exact", "both": true}, {"type": "else"})")
                  .find("only a null level"),
              std::string::npos);
    EXPECT_NE(parse(R"({"type": "null", "both": 1}, {"type": "null"}, {"type": "else"})")
                  .find("true or false"),
              std::string::npos);
    // Alone, a pair missing one side would read as a disagreement.
    EXPECT_NE(parse(R"({"type": "null", "both": true}, {"type": "exact"},
                       {"type": "else"})")
                  .find("followed by a plain null level"),
              std::string::npos);
    // Under the plain one it could never fire.
    EXPECT_NE(parse(R"({"type": "null"}, {"type": "null", "both": true},
                       {"type": "else"})")
                  .find("not the first level"),
              std::string::npos);
    EXPECT_NE(parse(R"({"type": "null", "both": true, "informative": false},
                       {"type": "null"}, {"type": "else"})")
                  .find("different"),
              std::string::npos);
}

}  // namespace
