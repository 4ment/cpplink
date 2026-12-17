// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "cpplink/blocking.hpp"
#include "cpplink/gpu_device.hpp"
#include "cpplink/gpu_score.hpp"
#include "cpplink/pair_batch.hpp"
#include "cpplink/pair_stream.hpp"

namespace cpplink {

// What the walk reports to, all on worker t: `count(t, n)` is told of every n candidates
// looked at and `emit(t, a, b)` gets those that could reach the bar. Every candidate is
// counted before any of its batch is emitted.
//
// Where the device weighs them, what it settled comes to `settle(t, dropped, checked)`,
// the pairs whose pattern or whose weight is under the threshold, and
// `weighed(t, a, b, gamma)` gets those that are not; `emit` then gets only those it
// could not settle.
struct ReachingPairs {
    std::function<void(unsigned, uint64_t)> count;
    std::function<void(unsigned, uint32_t, uint32_t)> emit;
    std::function<void(unsigned, uint64_t, uint64_t)> settle;
    std::function<void(unsigned, uint32_t, uint32_t, uint32_t)> weighed;
};

struct GpuWalkReport {
    std::string device;
    uint64_t bytes = 0;            // of records and list elements put on the device
    double load_seconds = 0.0;     // packing and copying them
    uint64_t candidates = 0;       // looked at by the device
    uint64_t host_candidates = 0;  // in groups too small to be worth sending
    uint64_t weighed = 0;          // pairs the device compared and settled
    uint64_t unsure = 0;           // and those it compared and gave back to the host
    std::string unweighed;         // why it compared none, where it did not
};

// `PairBatcher` over every source with the device doing the pairs: the same stream,
// the same earlier-source predicate and the same bound. The device is given a record
// of every row once, then each source's order and jobs over it; what survives comes
// back in bounded pieces, and `threads` workers ask the exact ceiling of it and emit.
// Groups of a few rows are walked by the same workers.
//
// With a `scorer` the device also weighs what survives, where it has room for what that
// takes, and only what it did not rule out comes back.
bool WalkOnGpu(GpuDevice* device, const BlockingPlan& plan,
               const std::vector<size_t>& selected, const CeilingBar& bar,
               GpuScorer* scorer, uint64_t records, unsigned threads,
               const ReachingPairs& to, PairProgress* progress, GpuWalkReport* report,
               std::string* error);

}  // namespace cpplink
