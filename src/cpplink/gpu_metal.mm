// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// `GpuDevice` over Metal. The kernel is gpu_kernel.hpp, embedded as text at configure
// time and compiled when the run starts.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>

#include "cpplink/gpu_device.hpp"
#include "cpplink/gpu_kernel_text.hpp"

namespace cpplink {
namespace {

constexpr const char* kEntry = R"(
using namespace cpplink;
kernel void Walk(constant GpuParams& params [[buffer(0)]],
                 constant GpuSource* sources [[buffer(1)]],
                 device const uint32_t* records [[buffer(2)]],
                 device const uint32_t* elements [[buffer(3)]],
                 device const uint32_t* order [[buffer(4)]],
                 device const GpuJob* jobs [[buffer(5)]],
                 device metal::atomic_uint* counters [[buffer(6)]],
                 device GpuPair* pairs [[buffer(7)]],
                 uint at [[thread_position_in_grid]]) {
    GpuLane(&params, sources, &kComparison0, kSteps, records, elements, order,
            jobs + at / GPU_LANES, at % GPU_LANES, counters, pairs);
}
)";

// One thread for every pair the walk wrote. `kept` is what it counted, which nothing
// here changes.
constexpr const char* kScoreEntry = R"(
using namespace cpplink;
kernel void Score(constant GpuParams& params [[buffer(0)]],
                  device const uint32_t* records [[buffer(1)]],
                  device const uint32_t* elements [[buffer(2)]],
                  device const uint32_t* pool [[buffer(3)]],
                  device const GpuPair* pairs [[buffer(4)]],
                  device metal::atomic_uint* counters [[buffer(5)]],
                  device GpuScored* scored [[buffer(6)]],
                  uint at [[thread_position_in_grid]]) {
    const uint32_t kept =
        metal::atomic_load_explicit(counters + 1, metal::memory_order_relaxed);
    GpuScore(&kScoring, &kQuestion0, 0u, kLevels, kTerms, params.stride, params.capacity,
             records, elements, pool, pairs, at, kept, counters, scored);
}
)";

std::string Text(NSError* error) {
    return error == nil ? "no reason given" : error.localizedDescription.UTF8String;
}

class MetalDevice : public GpuDevice {
   public:
    bool Open(std::string* error) {
        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) {
            *error = "this machine has no Metal device";
            return false;
        }
        queue_ = [device_ newCommandQueue];
        for (Slot& slot : slots_) {
            slot.counters = Buffer(sizeof(GpuCounters));
            slot.pairs = Buffer(kCapacity * sizeof(GpuPair));
            if (slot.counters == nil || slot.pairs == nil) {
                *error = "the GPU has no room for its output";
                return false;
            }
        }
        return true;
    }

    std::string Name() const override { return device_.name.UTF8String; }

    bool Allocate(uint64_t record_words, uint64_t element_words, uint32_t** records,
                  uint32_t** elements, std::string* error) override {
        // Memory is shared with the host, so this is where the records live and not a
        // copy of them.
        records_ = Buffer(record_words * sizeof(uint32_t));
        elements_ = Buffer(element_words * sizeof(uint32_t));
        if (records_ == nil || elements_ == nil) {
            *error = "the GPU has no room for " +
                     std::to_string((record_words + element_words) * 4 / 1000000) +
                     " MB of records";
            return false;
        }
        *records = static_cast<uint32_t*>(records_.contents);
        *elements = static_cast<uint32_t*>(elements_.contents);
        return true;
    }

    bool AllocatePool(uint64_t words, uint32_t** pool, std::string* error) override {
        pool_ = Buffer(words * sizeof(uint32_t));
        bool room = pool_ != nil;
        for (Slot& slot : slots_) {
            if (slot.scored == nil) slot.scored = Buffer(kCapacity * sizeof(GpuScored));
            room = room && slot.scored != nil;
        }
        if (!room) {
            pool_ = nil;
            *error = "no room for another " + std::to_string(words * 4 / 1000000) + " MB";
            return false;
        }
        *pool = static_cast<uint32_t*>(pool_.contents);
        return true;
    }

    bool Load(const GpuModel& model, std::string* error) override {
        sources_ = Filled(model.sources);
        if (sources_ == nil) {
            *error = "the GPU has no room for the model";
            return false;
        }
        scoring_ = nil;
        const std::string program = GpuProgram(kGpuKernelText, model, "constant");
        if (!Compile(program + kEntry, @"Walk", /*fast=*/true, &walk_, error)) {
            return false;
        }
        // Scoring keeps what is left over of a number apart from the number, which
        // arithmetic free to reorder itself would put back together.
        return model.questions.empty() ||
               Compile(program + kScoreEntry, @"Score", /*fast=*/false, &scoring_, error);
    }

    bool SetOrder(const std::vector<uint32_t>& order, std::string* error) override {
        order_ = Filled(order);
        if (order_ == nil) *error = "the GPU has no room for a source's rows";
        return order_ != nil;
    }

    bool Submit(size_t at, const GpuParams& params, const std::vector<GpuJob>& jobs,
                std::string* error) override {
        @autoreleasepool {
            Slot& slot = slots_[at];
            const size_t bytes = jobs.size() * sizeof(GpuJob);
            if (slot.jobs == nil || slot.jobs.length < bytes) slot.jobs = Buffer(bytes);
            if (slot.jobs == nil) {
                *error = "the GPU has no room for its jobs";
                return false;
            }
            std::memcpy(slot.jobs.contents, jobs.data(), bytes);
            std::memset(slot.counters.contents, 0, sizeof(GpuCounters));
            slot.command = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [slot.command computeCommandEncoder];
            [encoder setComputePipelineState:walk_];
            [encoder setBytes:&params length:sizeof(params) atIndex:0];
            const std::array<id<MTLBuffer>, 7> buffers = {
                sources_,  records_,      elements_, order_,
                slot.jobs, slot.counters, slot.pairs};
            for (size_t b = 0; b < buffers.size(); ++b) {
                [encoder setBuffer:buffers[b] offset:0 atIndex:b + 1];
            }
            [encoder dispatchThreads:MTLSizeMake(jobs.size() * GPU_LANES, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(GPU_LANES, 1, 1)];
            [encoder endEncoding];
            if (scoring_ != nil) Score(&slot, params, jobs);
            [slot.command commit];
        }
        return true;
    }

    bool Wait(size_t at, GpuResult* result, std::string* error) override {
        Slot& slot = slots_[at];
        [slot.command waitUntilCompleted];
        if (slot.command.status != MTLCommandBufferStatusCompleted) {
            *error = "the GPU stopped: " + Text(slot.command.error);
            return false;
        }
        slot.command = nil;
        std::memcpy(&result->counters, slot.counters.contents, sizeof(GpuCounters));
        result->capacity = kCapacity;
        const bool scored = scoring_ != nil;
        result->pairs =
            scored ? nullptr : static_cast<const GpuPair*>(slot.pairs.contents);
        result->scored =
            scored ? static_cast<const GpuScored*>(slot.scored.contents) : nullptr;
        return true;
    }

   private:
    struct Slot {
        id<MTLBuffer> jobs;
        id<MTLBuffer> counters;
        id<MTLBuffer> pairs;
        id<MTLBuffer> scored;
        id<MTLCommandBuffer> command;
    };

    bool Compile(const std::string& text, NSString* name, bool fast,
                 id<MTLComputePipelineState> __strong* pipeline, std::string* error) {
        @autoreleasepool {
            MTLCompileOptions* options = [MTLCompileOptions new];
            options.fastMathEnabled = fast ? YES : NO;
            NSError* reason = nil;
            id<MTLLibrary> library =
                [device_ newLibraryWithSource:[NSString stringWithUTF8String:text.c_str()]
                                      options:options
                                        error:&reason];
            if (library == nil) {
                *error = "the GPU kernel did not compile: " + Text(reason);
                return false;
            }
            *pipeline = [device_
                newComputePipelineStateWithFunction:[library newFunctionWithName:name]
                                              error:&reason];
            if (*pipeline == nil) {
                *error = "the GPU kernel was refused: " + Text(reason);
                return false;
            }
        }
        return true;
    }

    // Weighs what the walk before it in the same command keeps. How many that will be
    // is not known yet, so there is a thread for as many as there could be and those
    // past the count do nothing.
    void Score(Slot* slot, const GpuParams& params, const std::vector<GpuJob>& jobs) {
        uint64_t most = 0;
        for (const GpuJob& job : jobs) {
            most += static_cast<uint64_t>(job.lefts) * job.rights;
        }
        most = std::min<uint64_t>(most, kCapacity);
        id<MTLComputeCommandEncoder> encoder = [slot->command computeCommandEncoder];
        [encoder setComputePipelineState:scoring_];
        [encoder setBytes:&params length:sizeof(params) atIndex:0];
        const std::array<id<MTLBuffer>, 6> buffers = {
            records_, elements_, pool_, slot->pairs, slot->counters, slot->scored};
        for (size_t b = 0; b < buffers.size(); ++b) {
            [encoder setBuffer:buffers[b] offset:0 atIndex:b + 1];
        }
        const NSUInteger group =
            std::min<NSUInteger>(scoring_.maxTotalThreadsPerThreadgroup, 64);
        [encoder dispatchThreads:MTLSizeMake(most, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
        [encoder endEncoding];
    }

    // A buffer of nothing is refused, and an unused argument still needs one.
    id<MTLBuffer> Buffer(uint64_t bytes) {
        return [device_ newBufferWithLength:std::max<uint64_t>(bytes, 16)
                                    options:MTLResourceStorageModeShared];
    }
    template <typename T>
    id<MTLBuffer> Filled(const std::vector<T>& values) {
        id<MTLBuffer> buffer = Buffer(values.size() * sizeof(T));
        if (buffer != nil && !values.empty()) {
            std::memcpy(buffer.contents, values.data(), values.size() * sizeof(T));
        }
        return buffer;
    }

    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    id<MTLComputePipelineState> walk_;
    id<MTLComputePipelineState> scoring_;
    id<MTLBuffer> records_;
    id<MTLBuffer> elements_;
    id<MTLBuffer> pool_;
    id<MTLBuffer> sources_;
    id<MTLBuffer> order_;
    std::array<Slot, kSlots> slots_;
};

}  // namespace

std::unique_ptr<GpuDevice> OpenMetal(std::string* error) {
    auto device = std::make_unique<MetalDevice>();
    if (!device->Open(error)) return nullptr;
    return device;
}

}  // namespace cpplink
