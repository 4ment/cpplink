// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "cpplink/gpu_kernel.hpp"
#include "cpplink/gpu_score_kernel.hpp"

namespace cpplink {

// The parts of a run a GPU is given once: what to ask of a pair, and how a row's
// record is laid out. The records themselves are written straight into the device's
// own memory.
struct GpuModel {
    GpuParams params = {};
    std::vector<GpuComparison> comparisons;  // in the order they are asked
    std::vector<size_t> schema_order;        // which comparison each of those is
    std::vector<GpuStep> steps;
    std::vector<GpuSource> sources;
    uint64_t elements = 0;  // in the element pool, four words each

    // What `GpuScore` needs to weigh the pairs that come through, in the same order.
    // With no questions the pairs come back as they are.
    GpuScoring scoring = {};
    std::vector<GpuQuestion> questions;
    std::vector<GpuLevel> levels;
    std::vector<GpuTerm> terms;
    uint64_t pool = 0;  // words
};

// How values are laid out for a device. A day is counted from the earliest there can
// be, which leaves the null marker as GPU_NONE, and a Jaro threshold is what the match
// count has to make up, less the slack the ceiling takes over single precision.
inline uint32_t GpuDayWord(int32_t day) {
    return static_cast<uint32_t>(day) - 0x80000001U;
}
inline uint32_t GpuFloatWord(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
inline float GpuJaroCut(double threshold) {
    return static_cast<float>(((threshold - 0.4) / 0.6 * 3.0) - 1.0 - 1e-4);
}

// The kernels' text with the model written into it as constants, for a device that
// compiles it when a run starts. `constant` is how that language says a global one.
std::string GpuProgram(const std::string& kernel, const GpuModel& model,
                       const std::string& constant);

// What a batch counts, in this order.
struct GpuCounters {
    uint32_t candidates = 0;
    // Pairs that reached the bar. More than the capacity, the room there was, means some
    // were not written and the jobs have to be asked again in smaller parts.
    uint32_t kept = 0;
    uint32_t scored = 0;  // of those, the ones the host has to see
    uint32_t dropped = 0;
    uint32_t checked = 0;
};
constexpr size_t kGpuCounters = sizeof(GpuCounters) / sizeof(uint32_t);

struct GpuResult {
    GpuCounters counters;
    uint32_t capacity = 0;
    // One or the other, valid until the slot is submitted to again: the pairs kept, or
    // where the device weighs them those scored.
    const GpuPair* pairs = nullptr;
    const GpuScored* scored = nullptr;
};

// Somewhere `GpuLane` and `GpuScore` can run. One thread drives it. Work goes out in two
// slots, so that the device has the next batch while the last one's survivors are
// collected.
class GpuDevice {
   public:
    static constexpr size_t kSlots = 2;
    // Pairs a slot's output holds.
    static constexpr uint32_t kCapacity = 1u << 21;

    GpuDevice() = default;
    GpuDevice(const GpuDevice&) = delete;
    GpuDevice& operator=(const GpuDevice&) = delete;
    virtual ~GpuDevice() = default;

    virtual std::string Name() const = 0;
    // Makes room for this many words of records and of list elements, to be filled
    // in by the caller before `Load`.
    virtual bool Allocate(uint64_t record_words, uint64_t element_words,
                          uint32_t** records, uint32_t** elements,
                          std::string* error) = 0;
    // The same for the pool scoring reads. A failure leaves the device as it was, to
    // be loaded without it.
    virtual bool AllocatePool(uint64_t words, uint32_t** pool, std::string* error) = 0;
    virtual bool Load(const GpuModel& model, std::string* error) = 0;
    // The rows of the source about to be walked, in its order. No slot may be in
    // flight.
    virtual bool SetOrder(const std::vector<uint32_t>& order, std::string* error) = 0;
    // `jobs` must stay as it is until the slot is waited for.
    virtual bool Submit(size_t slot, const GpuParams& params,
                        const std::vector<GpuJob>& jobs, std::string* error) = 0;
    virtual bool Wait(size_t slot, GpuResult* result, std::string* error) = 0;
};

// The GPU this build and this machine have, or null with the reason.
std::unique_ptr<GpuDevice> OpenGpu(std::string* error);
// The same kernel run by the host one lane after another: what the tests hold a run
// against where there is no GPU. It is not a way to go faster.
std::unique_ptr<GpuDevice> OpenHostDevice(uint32_t capacity = GpuDevice::kCapacity);

// What `OpenGpu` calls in a build with one or the other.
std::unique_ptr<GpuDevice> OpenMetal(std::string* error);
std::unique_ptr<GpuDevice> OpenCuda(std::string* error);

}  // namespace cpplink
