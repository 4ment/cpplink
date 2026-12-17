// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// `GpuDevice` over CUDA. The kernel is gpu_kernel.hpp, embedded as text at configure
// time and compiled by NVRTC when the run starts, with the model written into it. So
// the build takes any C++ compiler and never runs nvcc, and an empty translation unit
// is what a build without CUDA makes of this file.

#include "cpplink/gpu_device.hpp"

#ifdef CPPLINK_GPU_CUDA

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <cuda.h>
#include <nvrtc.h>

#include "cpplink/gpu_kernel_text.hpp"

namespace cpplink {
namespace {

constexpr const char* kEntry = R"(
using namespace cpplink;
extern "C" __global__ void Walk(const GpuParams params, const GpuSource* sources,
                                const uint32_t* records, const uint32_t* elements,
                                const uint32_t* order, const GpuJob* jobs,
                                uint32_t count, unsigned int* counters,
                                GpuPair* pairs) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t job = at / GPU_LANES;
    if (job >= count) return;
    GpuLane(&params, sources, &kComparison0, kSteps, records, elements, order,
            jobs + job, at % GPU_LANES, counters, pairs);
}
)";

// One thread for every pair the walk wrote. `counters[1]` is what it counted, which
// nothing here changes.
constexpr const char* kScoreEntry = R"(
extern "C" __global__ void Score(const GpuParams params, const uint32_t* records,
                                 const uint32_t* elements, const uint32_t* pool,
                                 const GpuPair* pairs, unsigned int* counters,
                                 GpuScored* scored) {
    const uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
    GpuScore(&kScoring, &kQuestion0, 0u, kLevels, kTerms, params.stride, params.capacity,
             records, elements, pool, pairs, at, counters[1], counters, scored);
}
)";

// Eight jobs to a block.
constexpr unsigned kBlock = 8 * GPU_LANES;

bool Ok(CUresult status, const char* doing, std::string* error) {
    if (status == CUDA_SUCCESS) return true;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    *error = std::string("the GPU failed while ") + doing + ": " +
             (reason != nullptr ? reason : "no reason given");
    return false;
}

// Memory on the device, freed by its owner while the context is current.
template <typename T>
class Array {
   public:
    // Room for `count`, keeping what there is where it is enough.
    bool Reserve(size_t count, const char* doing, std::string* error) {
        if (data_ != 0 && count <= size_) return true;
        Free();
        size_ = std::max<size_t>(count, 1);
        return Ok(cuMemAlloc(&data_, size_ * sizeof(T)), doing, error);
    }
    bool Fill(const std::vector<T>& values, const char* doing, std::string* error) {
        if (!Reserve(values.size(), doing, error)) return false;
        if (values.empty()) return true;
        return Ok(cuMemcpyHtoD(data_, values.data(), values.size() * sizeof(T)), doing,
                  error);
    }
    void Free() {
        if (data_ != 0) cuMemFree(data_);
        data_ = 0;
    }
    CUdeviceptr* address() { return &data_; }
    CUdeviceptr data() const { return data_; }

   private:
    CUdeviceptr data_ = 0;
    size_t size_ = 0;
};

class CudaDevice : public GpuDevice {
   public:
    ~CudaDevice() override {
        if (context_ == nullptr) return;
        cuCtxSetCurrent(context_);
        for (Slot& slot : slots_) {
            if (slot.stream != nullptr) {
                cuStreamSynchronize(slot.stream);
                cuStreamDestroy(slot.stream);
            }
            slot.jobs.Free();
            slot.counters.Free();
            slot.pairs.Free();
            slot.scored.Free();
            if (slot.read != nullptr) cuMemFreeHost(slot.read);
            if (slot.counted != nullptr) cuMemFreeHost(slot.counted);
            if (slot.kept != nullptr) cuMemFreeHost(slot.kept);
        }
        records_.Free();
        elements_.Free();
        pool_.Free();
        sources_.Free();
        order_.Free();
        if (module_ != nullptr) cuModuleUnload(module_);
        cuCtxSetCurrent(nullptr);
        cuDevicePrimaryCtxRelease(device_);
    }

    bool Open(std::string* error) {
        int count = 0;
        if (!Ok(cuInit(0), "starting", error) ||
            !Ok(cuDeviceGetCount(&count), "looking for a device", error)) {
            return false;
        }
        if (count == 0) {
            *error = "this machine has no CUDA device";
            return false;
        }
        std::array<char, 256> name = {};
        if (!Ok(cuDeviceGet(&device_, 0), "opening it", error) ||
            !Ok(cuDeviceGetName(name.data(), static_cast<int>(name.size()), device_),
                "reading its name", error) ||
            !Ok(cuDevicePrimaryCtxRetain(&context_, device_), "opening it", error) ||
            !Current(error)) {
            return false;
        }
        name_ = name.data();
        for (Slot& slot : slots_) {
            void* counted = nullptr;
            void* kept = nullptr;
            const char* doing = "reserving its output";
            if (!Ok(cuStreamCreate(&slot.stream, 0), "opening a stream", error) ||
                !slot.counters.Reserve(kGpuCounters, doing, error) ||
                !slot.pairs.Reserve(kCapacity, doing, error) ||
                !Ok(cuMemAllocHost(&counted, sizeof(GpuCounters)), doing, error)) {
                return false;
            }
            slot.counted = static_cast<GpuCounters*>(counted);
            if (!Ok(cuMemAllocHost(&kept, kCapacity * sizeof(GpuPair)), doing, error)) {
                return false;
            }
            slot.kept = static_cast<GpuPair*>(kept);
        }
        return true;
    }

    std::string Name() const override { return name_; }

    bool Allocate(uint64_t record_words, uint64_t element_words, uint32_t** records,
                  uint32_t** elements, std::string* error) override {
        if (!Current(error) ||
            !records_.Reserve(record_words, "reserving room for the records", error) ||
            !elements_.Reserve(element_words, "reserving room for the lists", error)) {
            *error += " (" +
                      std::to_string((record_words + element_words) * 4 / 1000000) +
                      " MB wanted)";
            return false;
        }
        staged_records_.resize(record_words);
        staged_elements_.resize(element_words);
        *records = staged_records_.data();
        *elements = staged_elements_.data();
        return true;
    }

    bool AllocatePool(uint64_t words, uint32_t** pool, std::string* error) override {
        bool room = Current(error) &&
                    pool_.Reserve(words, "reserving room for the weights", error);
        for (Slot& slot : slots_) {
            const char* doing = "reserving its output";
            room = room && slot.scored.Reserve(kCapacity, doing, error);
            if (room && slot.read == nullptr) {
                void* read = nullptr;
                room = Ok(cuMemAllocHost(&read, kCapacity * sizeof(GpuScored)), doing,
                          error);
                slot.read = static_cast<GpuScored*>(read);
            }
        }
        if (!room) {
            pool_.Free();
            for (Slot& slot : slots_) slot.scored.Free();
            return false;
        }
        staged_pool_.resize(words);
        *pool = staged_pool_.data();
        return true;
    }

    bool Load(const GpuModel& model, std::string* error) override {
        if (!Current(error)) return false;
        const bool ok = records_.Fill(staged_records_, "copying the records", error) &&
                        elements_.Fill(staged_elements_, "copying the lists", error) &&
                        sources_.Fill(model.sources, "copying the sources", error) &&
                        (model.questions.empty() ||
                         pool_.Fill(staged_pool_, "copying the weights", error));
        staged_records_ = std::vector<uint32_t>();
        staged_elements_ = std::vector<uint32_t>();
        staged_pool_ = std::vector<uint32_t>();
        if (!ok) return false;
        if (Compile(model, "__device__ constexpr", error)) return true;
        // Read from memory rather than folded into the code: several times slower, for
        // a compiler that will not have the other, and said so in the report.
        if (!Compile(model, "__constant__", error)) return false;
        name_ += " (slow kernel)";
        return true;
    }

    bool SetOrder(const std::vector<uint32_t>& order, std::string* error) override {
        return Current(error) && order_.Fill(order, "copying a source's rows", error);
    }

    bool Submit(size_t at, const GpuParams& params, const std::vector<GpuJob>& jobs,
                std::string* error) override {
        Slot& slot = slots_[at];
        if (!Current(error) ||
            !slot.jobs.Reserve(jobs.size(), "reserving room for jobs", error) ||
            !Ok(cuMemcpyHtoDAsync(slot.jobs.data(), jobs.data(),
                                  jobs.size() * sizeof(GpuJob), slot.stream),
                "copying jobs", error) ||
            !Ok(cuMemsetD32Async(slot.counters.data(), 0, kGpuCounters, slot.stream),
                "clearing its counters", error)) {
            return false;
        }
        GpuParams own = params;
        auto count = static_cast<uint32_t>(jobs.size());
        std::array<void*, 9> arguments = {&own,
                                          sources_.address(),
                                          records_.address(),
                                          elements_.address(),
                                          order_.address(),
                                          slot.jobs.address(),
                                          &count,
                                          slot.counters.address(),
                                          slot.pairs.address()};
        const unsigned blocks = ((count * GPU_LANES) + kBlock - 1) / kBlock;
        return Ok(cuLaunchKernel(walk_, blocks, 1, 1, kBlock, 1, 1, 0, slot.stream,
                                 arguments.data(), nullptr),
                  "starting the kernel", error) &&
               (score_ == nullptr || Score(&slot, own, jobs, error)) &&
               Ok(cuMemcpyDtoHAsync(slot.counted, slot.counters.data(),
                                    sizeof(GpuCounters), slot.stream),
                  "reading its counters", error);
    }

    bool Wait(size_t at, GpuResult* result, std::string* error) override {
        Slot& slot = slots_[at];
        if (!Current(error) ||
            !Ok(cuStreamSynchronize(slot.stream), "running the kernel", error)) {
            return false;
        }
        // Only what was written: a batch keeps a few thousand of its millions. Where
        // there were too many the caller asks again and reads none of these.
        const uint32_t kept = slot.counted->kept;
        const uint32_t scored = slot.counted->scored;
        result->counters = *slot.counted;
        result->capacity = kCapacity;
        result->pairs = score_ == nullptr ? slot.kept : nullptr;
        result->scored = score_ == nullptr ? nullptr : slot.read;
        if (score_ != nullptr) {
            return scored == 0 || Ok(cuMemcpyDtoH(slot.read, slot.scored.data(),
                                                  scored * sizeof(GpuScored)),
                                     "reading its output", error);
        }
        return kept == 0 || kept > kCapacity ||
               Ok(cuMemcpyDtoH(slot.kept, slot.pairs.data(), kept * sizeof(GpuPair)),
                  "reading its output", error);
    }

   private:
    struct Slot {
        CUstream stream = nullptr;
        Array<GpuJob> jobs;
        Array<uint32_t> counters;
        Array<GpuPair> pairs;
        Array<GpuScored> scored;
        GpuCounters* counted = nullptr;
        GpuPair* kept = nullptr;
        GpuScored* read = nullptr;
    };

    // Weighs what the walk before it in the stream keeps. How many that will be is not
    // known yet, so there is a thread for as many as there could be and those past the
    // count do nothing.
    bool Score(Slot* slot, const GpuParams& params, const std::vector<GpuJob>& jobs,
               std::string* error) {
        uint64_t most = 0;
        for (const GpuJob& job : jobs) {
            most += static_cast<uint64_t>(job.lefts) * job.rights;
        }
        most = std::min<uint64_t>(most, kCapacity);
        GpuParams own = params;
        std::array<void*, 7> arguments = {&own,
                                          records_.address(),
                                          elements_.address(),
                                          pool_.address(),
                                          slot->pairs.address(),
                                          slot->counters.address(),
                                          slot->scored.address()};
        const auto blocks = static_cast<unsigned>((most + kBlock - 1) / kBlock);
        return Ok(cuLaunchKernel(score_, blocks, 1, 1, kBlock, 1, 1, 0, slot->stream,
                                 arguments.data(), nullptr),
                  "starting the weights", error);
    }

    // A context belongs to the thread that made it current, and a run opens the
    // device on one thread and drives it from another.
    bool Current(std::string* error) const {
        return Ok(cuCtxSetCurrent(context_), "changing threads", error);
    }

    bool Compile(const GpuModel& model, const char* constant, std::string* error) {
        int major = 0;
        int minor = 0;
        if (!Ok(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                     device_),
                "reading what it is", error) ||
            !Ok(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                     device_),
                "reading what it is", error)) {
            return false;
        }
        std::string text = GpuProgram(kGpuKernelText, model, constant) + kEntry;
        if (!model.questions.empty()) text += kScoreEntry;
        const std::string target =
            "-arch=sm_" + std::to_string(major) + std::to_string(minor);
        const std::array<const char*, 2> options = {"-std=c++17", target.c_str()};
        nvrtcProgram program = nullptr;
        nvrtcResult status = nvrtcCreateProgram(&program, text.c_str(), "gpu_kernel.cu",
                                                0, nullptr, nullptr);
        if (status == NVRTC_SUCCESS) {
            status = nvrtcCompileProgram(program, static_cast<int>(options.size()),
                                         options.data());
        }
        size_t size = 0;
        if (status != NVRTC_SUCCESS) {
            *error = std::string("the GPU kernel did not compile for ") + target + ": " +
                     nvrtcGetErrorString(status);
            if (program != nullptr &&
                nvrtcGetProgramLogSize(program, &size) == NVRTC_SUCCESS && size > 1) {
                std::string log(size, '\0');
                nvrtcGetProgramLog(program, log.data());
                *error += "\n" + log;
            }
            nvrtcDestroyProgram(&program);
            return false;
        }
        std::string code;
        if (nvrtcGetCUBINSize(program, &size) == NVRTC_SUCCESS) {
            code.resize(size);
            nvrtcGetCUBIN(program, code.data());
        }
        nvrtcDestroyProgram(&program);
        return Ok(cuModuleLoadData(&module_, code.data()), "loading the kernel", error) &&
               Ok(cuModuleGetFunction(&walk_, module_, "Walk"), "loading the kernel",
                  error) &&
               (model.questions.empty() ||
                Ok(cuModuleGetFunction(&score_, module_, "Score"), "loading the kernel",
                   error));
    }

    CUdevice device_ = 0;
    CUcontext context_ = nullptr;
    CUmodule module_ = nullptr;
    CUfunction walk_ = nullptr;
    CUfunction score_ = nullptr;
    std::string name_;
    std::vector<uint32_t> staged_records_;
    std::vector<uint32_t> staged_elements_;
    std::vector<uint32_t> staged_pool_;
    Array<uint32_t> records_;
    Array<uint32_t> elements_;
    Array<uint32_t> pool_;
    Array<GpuSource> sources_;
    Array<uint32_t> order_;
    std::array<Slot, kSlots> slots_;
};

}  // namespace

std::unique_ptr<GpuDevice> OpenCuda(std::string* error) {
    auto device = std::make_unique<CudaDevice>();
    if (!device->Open(error)) return nullptr;
    return device;
}

}  // namespace cpplink

#endif
