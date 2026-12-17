// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpplink/comparison.hpp"
#include "cpplink/gpu_device.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/score.hpp"

namespace cpplink {

// A run's scoring laid out for gpu_score_kernel.hpp: every level with its weight, and a
// pool of what they read that the bound does not. The pool holds a few words a row, the
// text of every value a metric reads, and the term-frequency move of every value.
class GpuScorer {
   public:
    GpuScorer(const RecordStore& store, const ComparisonSet& comparisons,
              const Scorer& scorer)
        : store_(store), comparisons_(comparisons), scorer_(scorer) {}

    // Adds the scoring to a model the ceiling has described. False with the reason where
    // a device cannot hold it, which leaves the model with none.
    bool Describe(GpuModel* model, std::string* reason);
    // Fills the pool, which is `model.pool` words.
    void Pack(const GpuModel& model, unsigned threads, uint32_t* pool) const;

   private:
    // Where a dictionary's texts start, by value id, and the dictionary.
    struct Texts {
        const Dictionary* dict;
        uint64_t starts;
    };
    struct Moves {
        const TermFrequencyAdjustment* adjustment;
        uint64_t place;
        uint64_t values;
    };
    struct Table {
        double threshold;
        uint64_t place;
    };
    struct Ids {
        const StringListColumn* lists;
        uint64_t place;
    };

    uint64_t Reserve(uint64_t words);
    uint64_t StartsOf(const Dictionary& dict);
    uint64_t IdsOf(const StringListColumn& lists);
    // Returns how many words of its own it needs in every row.
    uint32_t DescribeWords(const GpuComparison& bounded, const BoundComparison& bound,
                           GpuQuestion* question);
    GpuLevel DescribeLevel(const GpuQuestion& question, const BoundComparison& bound,
                           const LevelSpec& spec);
    void DescribeMove(const TermFrequencyAdjustment& move, GpuLevel* level);
    void PackRow(const GpuModel& model, uint64_t row, uint32_t* to) const;

    const RecordStore& store_;
    const ComparisonSet& comparisons_;
    const Scorer& scorer_;
    uint64_t size_ = 0;  // words reserved so far
    bool datasets_ = false;
    std::vector<Texts> texts_;
    std::vector<Moves> moves_;
    std::vector<Table> tables_;
    std::vector<Ids> ids_;
};

// The haversine of a distance, which a GPU_LEVEL_DISTANCE compares.
float GpuHaversine(double kilometres);

// Runs `work(begin, end)` over [0, count) in pieces, on this many threads.
void InPieces(unsigned threads, uint64_t count, uint64_t piece,
              const std::function<void(uint64_t, uint64_t)>& work);

}  // namespace cpplink
