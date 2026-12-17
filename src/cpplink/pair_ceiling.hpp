// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cpplink/comparison.hpp"

namespace cpplink {

struct GpuModel;

// The fewest characters two values of given lengths must still be able to match for
// their Jaro-Winkler bound to reach a threshold.
//
// `JaroWinklerUpperBound` reads its masks only through that match count, so at one
// threshold it is an integer compare against a table indexed by the two lengths. The
// table is filled by calling it, so the two cannot come to round differently.
class JaroNeed {
   public:
    // The longest value the table covers; a longer one asks the bound itself.
    static constexpr uint32_t kMaxLength = 64;

    explicit JaroNeed(double threshold);

    double threshold() const { return threshold_; }
    bool Admits(uint64_t mask_a, uint32_t len_a, uint64_t mask_b, uint32_t len_b) const;

   private:
    static constexpr uint8_t kNever = 255;

    double threshold_;
    std::array<std::array<uint8_t, kMaxLength + 1>, kMaxLength + 1> need_;
};

// The values a run of rows holds, gathered out of the columns into arrays in the
// order the rows will be visited. A blocking group is walked all against all, so each
// row is read from the store once here and then compared hundreds of times out of
// contiguous memory. Owned by one thread and refilled for every run.
struct CeilingTile {
    // A column of values with the signature its bound reads, all zero where missing.
    struct Values {
        std::vector<uint32_t> id;
        std::vector<uint64_t> mask;
        std::vector<int32_t> length;
        std::vector<float> inverse;  // 1 / length, and 0 for an empty value
        void Resize(size_t count);
        void Set(size_t at, uint32_t value, const SignatureTable* signatures);
    };
    // What one comparison reads.
    struct Strip {
        std::vector<Values> slots;
        std::vector<uint32_t> alias;   // the first slot's value in the list's dictionary
        std::vector<float> when_null;  // what the comparison is worth with no value here
        // The elements of every row's list, and the row each belongs to.
        std::vector<uint32_t> first;  // rows + 1 offsets into the elements
        std::vector<uint32_t> owner;
        Values elements;
        // Dates: the packed date and its digits, the row's first one by row and any
        // others as elements.
        std::vector<uint32_t> date;
        std::vector<uint32_t> digits;
        std::vector<uint32_t> more_dates;
        std::vector<uint32_t> more_digits;
        std::vector<int32_t> day;
        std::vector<float> latitude;
        std::vector<uint32_t> size;
        std::vector<uint64_t> hash;
        std::vector<uint32_t> missing;  // 1 where the row has nothing to compare
    };
    std::vector<uint32_t> rows;
    std::vector<Strip> strips;  // by comparison
};

// An upper bound on what a pair's comparisons can add up to, from the cheap tests
// alone: one probe per comparison, which loads the pair's values once and reads off
// the best level they still admit.
//
// Levels are walked in the schema's order, because the first that fires is the one
// the pair gets. A level known to fire (equal ids, a missing value) ends the walk and
// nothing under it can be reached, which makes this tighter than taking the best of
// every level `LevelPossible` admits one at a time. It is never below the true sum,
// and that is the whole of its contract.
class PairCeiling {
   public:
    // `values[c][l]` is the most level l of comparison c can be worth to any pair.
    // `comparisons` must outlive this object.
    void Bind(const ComparisonSet& comparisons,
              const std::vector<std::vector<double>>& values);

    // `base` plus the most each comparison could contribute.
    double Sum(double base, uint64_t a, uint64_t b) const;
    // Whether that sum reaches `target`. The comparisons are probed widest spread
    // first and the walk stops once the rest, all at their best, could not make up
    // the difference.
    bool Reaches(double base, double target, uint64_t a, uint64_t b) const;

    // The same question for one row against a run of partners. `Gather` reads the rows
    // into a tile; `AddBest` then prices row `i` of `left` against rows
    // [begin, begin + count) of `right`, adding into `total`, which the caller starts
    // at the base and may start far below it for a pair it does not want.
    //
    // The arithmetic is single precision and a few bounds are looser than the pair at
    // a time ones, always upwards: where `Reaches` is true for `target`, the total
    // comes out at or above `BatchTarget(target)`. It returns how many pairs still
    // could, and stops early once none can.
    static constexpr size_t kMaxRun = 256;
    void Gather(const uint32_t* rows, size_t count, CeilingTile* tile) const;
    float BatchTarget(double base, double target) const;
    size_t AddBest(const CeilingTile& left, size_t i, const CeilingTile& right,
                   size_t begin, size_t count, float target,
                   float* __restrict total) const;

    // The same bound laid out for a GPU (gpu_kernel.hpp): what each comparison asks,
    // a packed record per row, and the elements of the list columns. A shape with no
    // probe of its own is worth its best there, so `Reaches` still has to be asked of
    // what comes back.
    void DescribeForGpu(double base, double target, GpuModel* model) const;
    void PackForGpu(const GpuModel& model, const CeilingTile& tile,
                    uint32_t* records) const;
    void PackElementsForGpu(const GpuModel& model, uint32_t* elements) const;

   private:
    // What a probe has to read. Anything without a probe of its own asks
    // `LevelPossible` level by level.
    enum class Shape : uint8_t {
        kGeneric,
        kString,       // one string column, and perhaps the list it is read against
        kStrings,      // several string columns, each level naming the one it reads
        kPartialDate,  // partial_date levels over a column of dates
        kDate,         // a date column
        kBoolean,      // a boolean column
        kCoordinates,  // geo_within over a latitude and a longitude
        kSet,          // a list column compared as a set
    };

    // One level, with everything a probe needs to settle it.
    struct Step {
        LevelType type = LevelType::kElse;
        uint8_t level = 0;
        uint8_t column = 0;
        double threshold = 0.0;
        int distance = 0;
        const JaroNeed* need = nullptr;
        double value = 0.0;
        // The most this level or any under it is worth: once something at least this
        // good is in hand there is no reason to look further down.
        double best_from_here = 0.0;
    };

    struct Probe {
        const BoundComparison* bound = nullptr;
        Shape shape = Shape::kGeneric;
        size_t comparison = 0;
        std::vector<Step> steps;   // in the schema's order
        std::vector<Step> ladder;  // the fuzzy scalar levels above else, best first
        double widest = 0.0;       // the most this comparison can be worth
        double null_value = 0.0;   // where a side has nothing to compare
        double equal_value = 0.0;  // where both sides hold the same value
        double else_value = 0.0;
        std::array<double, 16> by_date_match{};  // indexed by `PartialDateMatches`
        // The most a pair is worth once a value is known to be in the other's list.
        double member_value = 0.0;
    };

    static Shape ShapeOf(const BoundComparison& bound);
    const JaroNeed* NeedFor(double threshold);

    double Best(const Probe& probe, uint64_t a, uint64_t b) const;
    double BestGeneric(const Probe& probe, uint64_t a, uint64_t b) const;
    static double BestString(const Probe& probe, uint64_t a, uint64_t b);
    static double BestWithLists(const Probe& probe, uint32_t left, uint32_t right,
                                uint64_t a, uint64_t b);
    static double BestStrings(const Probe& probe, uint64_t a, uint64_t b);
    static double BestPartialDate(const Probe& probe, uint64_t a, uint64_t b);
    static double BestDate(const Probe& probe, uint64_t a, uint64_t b);
    static double BestCoordinates(const Probe& probe, uint64_t a, uint64_t b);
    static double BestSet(const Probe& probe, uint64_t a, uint64_t b);

    static void BatchString(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                            const CeilingTile::Strip& right, size_t begin, size_t count,
                            float* __restrict best);
    static void BatchLists(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                           const CeilingTile::Strip& right, size_t begin, size_t count,
                           float* __restrict best);
    static void BatchStrings(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                             const CeilingTile::Strip& right, size_t begin, size_t count,
                             float* __restrict best);
    static void BatchPartialDate(const Probe& probe, const CeilingTile::Strip& left,
                                 size_t i, const CeilingTile::Strip& right, size_t begin,
                                 size_t count, float* __restrict best);
    static void BatchDate(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                          const CeilingTile::Strip& right, size_t begin, size_t count,
                          float* __restrict best);
    static void BatchBoolean(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                             const CeilingTile::Strip& right, size_t begin, size_t count,
                             float* __restrict best);
    static void BatchCoordinates(const Probe& probe, const CeilingTile::Strip& left,
                                 size_t i, const CeilingTile::Strip& right, size_t begin,
                                 size_t count, float* __restrict best);
    static void BatchSet(const Probe& probe, const CeilingTile::Strip& left, size_t i,
                         const CeilingTile::Strip& right, size_t begin, size_t count,
                         float* __restrict best);

    const ComparisonSet* comparisons_ = nullptr;
    std::vector<Probe> probes_;         // in the schema's order
    std::vector<size_t> order_;         // the order `Reaches` takes them in
    std::vector<double> widest_after_;  // by position in `order_`
    std::vector<size_t> batch_order_;   // the same, generic shapes last
    std::vector<float> batch_after_;    // by position in `batch_order_`
    double magnitude_ = 0.0;            // the largest any sum of these values can be
    std::vector<std::unique_ptr<JaroNeed>> needs_;  // one per distinct threshold
};

}  // namespace cpplink
