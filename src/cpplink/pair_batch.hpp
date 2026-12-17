// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "cpplink/blocking.hpp"
#include "cpplink/pair_ceiling.hpp"
#include "cpplink/pair_stream.hpp"

namespace cpplink {

// What a pair's ceiling has to reach: the sum starts at `base`.
struct CeilingBar {
    const PairCeiling* ceiling = nullptr;
    double base = 0.0;
    double target = 0.0;
};

// Walks one thread's tasks of a pair stream a run of partners at a time, handing on
// only the pairs whose ceiling reaches the bar.
//
// It visits exactly the pairs `BlockingPlan`'s own enumerators do, with the same
// earlier-source predicate, and counts them all; what changes is that both the
// predicate and the ceiling are answered for a run at once out of values gathered
// beforehand. Where a run would be too short to repay the gathering it asks pair by
// pair. It holds no more than a few thousand rows.
class PairBatcher {
   public:
    PairBatcher(const BlockingPlan& plan, const std::vector<size_t>& selected,
                const CeilingBar& bar)
        : plan_(plan),
          selected_(selected),
          bar_(bar),
          target_(bar.ceiling->BatchTarget(bar.base, bar.target)) {}

    // `count(n)` is told of every n candidates looked at, and `emit(a, b)` gets those
    // that could reach the bar.
    template <typename Count, typename Emit>
    void Walk(size_t position, const SourceGroups& groups, bool window,
              const PairTask& task, Count&& count, Emit&& emit) {
        if (window) {
            WalkWindow(position, task.begin, task.end, count, emit);
        } else if (task.row_end != 0) {
            WalkGroup(position, groups, task.begin, task.row_begin, task.row_end, count,
                      emit);
        } else {
            for (uint64_t g = task.begin; g < task.end; ++g) {
                WalkGroup(position, groups, g, 0, groups.Size(g), count, emit);
            }
        }
    }

   private:
    // Rows gathered at a time: enough that a row is read once for hundreds of pairs,
    // few enough that what is gathered stays in the second-level cache.
    static constexpr uint64_t kRows = 1024;
    // The fewest pairs a gathered row must serve for gathering it to pay.
    static constexpr uint64_t kWorthIt = 3;

    // A run of rows with what the ceiling and the earlier sources read of each.
    struct Run {
        CeilingTile tile;
        std::vector<std::vector<uint64_t>> keys;   // by earlier source, keyed ones
        std::vector<std::vector<uint32_t>> ranks;  // by earlier source, windowed ones
        std::vector<uint32_t> dataset;             // only where a window needs it
    };

    void Gather(size_t position, bool datasets, Run* run) const;
    // Prices row `i` of `left` against [begin, end) of `right` and leaves the partners
    // that could reach the bar in `found_`, returning how many were candidates.
    uint64_t Price(size_t position, bool datasets, const Run& left, size_t i,
                   const Run& right, size_t begin, size_t end);

    template <typename Count, typename Emit>
    void OnePair(size_t position, uint32_t a, uint32_t b, Count&& count,
                 Emit&& emit) const {
        if (plan_.ProducedEarlierIn(selected_, position, a, b)) return;
        count(1);
        if (bar_.ceiling->Reaches(bar_.base, bar_.target, a, b)) emit(a, b);
    }

    template <typename Count, typename Emit>
    void WalkGroup(size_t position, const SourceGroups& groups, uint64_t group,
                   uint64_t begin, uint64_t end, Count&& count, Emit&& emit) {
        const auto* keyed = groups.keyed.data() + groups.starts[group];
        const uint64_t size = groups.Size(group);
        const bool cross = plan_.mode() == PairMode::kCrossDataset;
        uint64_t partner = begin + 1;
        for (uint64_t from = begin; from < end; from += kRows) {
            const uint64_t to = std::min(from + kRows, end);
            // Where each row's partners start: the next row, or in link mode the end
            // of its own input, which only moves forward as the rows do.
            starts_.clear();
            uint64_t pairs = 0;
            for (uint64_t i = from; i < to; ++i) {
                partner = std::max(partner, i + 1);
                if (cross) {
                    const uint64_t boundary = plan_.DatasetEndFor(keyed[i].second);
                    while (partner < size && keyed[partner].second < boundary) ++partner;
                }
                starts_.push_back(partner);
                pairs += size - std::min(partner, size);
            }
            if (pairs == 0) continue;
            if (pairs < kWorthIt * (size - from)) {
                for (uint64_t i = from; i < to; ++i) {
                    for (uint64_t j = starts_[i - from]; j < size; ++j) {
                        OnePair(position, keyed[i].second, keyed[j].second, count, emit);
                    }
                }
                continue;
            }
            rows_.clear();
            for (uint64_t i = from; i < to; ++i) rows_.push_back(keyed[i].second);
            Gather(position, false, &left_);
            for (uint64_t low = from; low < size; low += kRows) {
                const uint64_t high = std::min(low + kRows, size);
                if (starts_.front() >= high) continue;
                // The first run of partners begins with the rows themselves, so where
                // it is no longer than they are there is nothing more to read.
                const bool same = low == from && high == to;
                if (!same) {
                    rows_.clear();
                    for (uint64_t j = low; j < high; ++j) {
                        rows_.push_back(keyed[j].second);
                    }
                    Gather(position, false, &right_);
                }
                const Run& right = same ? left_ : right_;
                for (uint64_t i = from; i < to; ++i) {
                    const uint64_t first = std::max(starts_[i - from], low);
                    if (first >= high) break;
                    count(Price(position, false, left_, i - from, right, first - low,
                                high - low));
                    for (const uint32_t at : found_) {
                        emit(keyed[i].second, right.tile.rows[at]);
                    }
                }
            }
        }
    }

    template <typename Count, typename Emit>
    void WalkWindow(size_t position, uint64_t begin, uint64_t end, Count&& count,
                    Emit&& emit) {
        const BoundSource& source = plan_.at(selected_[position]);
        const uint64_t size = source.order.size();
        const bool cross = plan_.mode() == PairMode::kCrossDataset;
        for (uint64_t from = begin; from < end; from += kRows) {
            const uint64_t to = std::min(from + kRows, end);
            const uint64_t high = std::min<uint64_t>(to + source.window, size);
            if ((to - from) * source.window < kWorthIt * (high - from)) {
                for (uint64_t i = from; i < to; ++i) {
                    const uint64_t last = std::min<uint64_t>(i + source.window + 1, size);
                    for (uint64_t j = i + 1; j < last; ++j) {
                        const uint32_t a = source.order[i];
                        const uint32_t b = source.order[j];
                        if (cross && !plan_.CrossDataset(a, b)) continue;
                        OnePair(position, a, b, count, emit);
                    }
                }
                continue;
            }
            rows_.assign(source.order.begin() + static_cast<std::ptrdiff_t>(from),
                         source.order.begin() + static_cast<std::ptrdiff_t>(high));
            Gather(position, cross, &left_);
            for (uint64_t i = from; i < to; ++i) {
                const uint64_t last = std::min<uint64_t>(i + source.window + 1, size);
                if (i + 1 >= last) break;
                count(Price(position, cross, left_, i - from, left_, i + 1 - from,
                            last - from));
                for (const uint32_t at : found_) {
                    emit(left_.tile.rows[i - from], left_.tile.rows[at]);
                }
            }
        }
    }

    const BlockingPlan& plan_;
    const std::vector<size_t>& selected_;
    CeilingBar bar_;
    float target_;
    Run left_;
    Run right_;
    std::vector<uint32_t> rows_;
    std::vector<uint64_t> starts_;
    std::vector<uint32_t> found_;
};

}  // namespace cpplink
