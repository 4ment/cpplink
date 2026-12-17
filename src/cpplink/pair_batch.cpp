// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/pair_batch.hpp"

#include <limits>

namespace cpplink {

void PairBatcher::Gather(size_t position, bool datasets, Run* run) const {
    bar_.ceiling->Gather(rows_.data(), rows_.size(), &run->tile);
    const size_t count = rows_.size();
    run->keys.resize(position);
    run->ranks.resize(position);
    for (size_t p = 0; p < position; ++p) {
        const BoundSource& source = plan_.at(selected_[p]);
        if (source.kind == SourceKind::kAllPairs) continue;
        if (source.kind == SourceKind::kSortedNeighbourhood) {
            run->ranks[p].resize(count);
            for (size_t j = 0; j < count; ++j) run->ranks[p][j] = source.rank[rows_[j]];
            continue;
        }
        run->keys[p].resize(count);
        for (size_t j = 0; j < count; ++j) {
            run->keys[p][j] = plan_.KeyOf(selected_[p], rows_[j]);
        }
    }
    if (datasets) {
        run->dataset.resize(count);
        for (size_t j = 0; j < count; ++j) {
            run->dataset[j] = static_cast<uint32_t>(plan_.DatasetOf(rows_[j]));
        }
    }
}

uint64_t PairBatcher::Price(size_t position, bool datasets, const Run& left, size_t i,
                            const Run& right, size_t begin, size_t end) {
    found_.clear();
    uint64_t candidates = 0;
    for (size_t from = begin; from < end; from += PairCeiling::kMaxRun) {
        const size_t count = std::min(PairCeiling::kMaxRun, end - from);
        // Nonzero where the pair is not this source's to produce.
        uint32_t taken[PairCeiling::kMaxRun] = {};
        for (size_t p = 0; p < position; ++p) {
            const BoundSource& source = plan_.at(selected_[p]);
            if (source.kind == SourceKind::kAllPairs) {
                std::fill(taken, taken + count, 1U);
            } else if (source.kind == SourceKind::kSortedNeighbourhood) {
                const uint32_t rank = left.ranks[p][i];
                if (rank == kNoRank) continue;
                const uint32_t* __restrict ranks = right.ranks[p].data() + from;
                for (size_t j = 0; j < count; ++j) {
                    const uint32_t gap =
                        rank > ranks[j] ? rank - ranks[j] : ranks[j] - rank;
                    const bool near = gap <= source.window && ranks[j] != kNoRank;
                    taken[j] |= static_cast<uint32_t>(near);
                }
            } else {
                const uint64_t key = left.keys[p][i];
                if (key == kNoKey) continue;
                const uint64_t* __restrict keys = right.keys[p].data() + from;
                for (size_t j = 0; j < count; ++j) {
                    taken[j] |= static_cast<uint32_t>(keys[j] == key);
                }
            }
        }
        if (datasets) {
            const uint32_t dataset = left.dataset[i];
            const uint32_t* __restrict others = right.dataset.data() + from;
            for (size_t j = 0; j < count; ++j) {
                taken[j] |= static_cast<uint32_t>(others[j] == dataset);
            }
        }

        float total[PairCeiling::kMaxRun];
        const auto base = static_cast<float>(bar_.base);
        uint32_t wanted = 0;
        for (size_t j = 0; j < count; ++j) {
            wanted += 1U - taken[j];
            total[j] = taken[j] != 0 ? -std::numeric_limits<float>::infinity() : base;
        }
        candidates += wanted;
        if (wanted == 0) continue;
        if (bar_.ceiling->AddBest(left.tile, i, right.tile, from, count, target_,
                                  total) == 0) {
            continue;
        }
        for (size_t j = 0; j < count; ++j) {
            if (total[j] >= target_) found_.push_back(static_cast<uint32_t>(from + j));
        }
    }
    return candidates;
}

}  // namespace cpplink
