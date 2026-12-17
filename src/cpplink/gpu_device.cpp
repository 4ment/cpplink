// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/gpu_device.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>

namespace cpplink {
namespace {

// Exactly the value, as every compiler here reads it.
std::string Literal(float value) {
    // An infinite one has no spelling, and is past every sum as it is.
    const float held = std::max(-3.0e38F, std::min(3.0e38F, value));
    char text[48];
    std::snprintf(text, sizeof(text), "%af", static_cast<double>(held));
    return text;
}

// The members of a constant, in order.
class Members {
   public:
    Members& operator<<(uint32_t value) { return Put(std::to_string(value) + "u"); }
    Members& operator<<(uint64_t value) { return Put(std::to_string(value) + "ul"); }
    Members& operator<<(float value) { return Put(Literal(value)); }
    std::string str() const { return "{" + text_ + "}"; }

   private:
    Members& Put(const std::string& value) {
        text_ += (text_.empty() ? "" : ", ") + value;
        return *this;
    }
    std::string text_;
};

void Replace(std::string* text, const std::string& what, const std::string& with) {
    const size_t at = text->find(what);
    if (at != std::string::npos) text->replace(at, what.size(), with);
}

// What `GpuScore` is asked, as constants.
std::string ScoringText(const GpuModel& model, const std::string& constant) {
    std::ostringstream text;
    text << constant << " GpuLevel kLevels[] = {\n";
    for (const GpuLevel& level : model.levels) {
        Members members;
        members << level.kind << level.column << level.whole << level.limit << level.cut
                << level.value << level.high << level.move << level.origin << level.moves
                << level.starts << level.list_starts << level.table;
        text << "    " << members.str() << ",\n";
    }
    text << "    {}};\n" << constant << " GpuTerm kTerms[] = {\n";
    for (const GpuTerm& term : model.terms) {
        Members members;
        members << term.left_shift << term.left_mask << term.right_shift
                << term.right_mask << term.right_levels << term.bits;
        text << "    " << members.str() << ",\n";
    }
    const GpuScoring& g = model.scoring;
    Members scoring;
    scoring << g.stride << g.terms << g.texts << g.base << g.drop << g.settle << g.under;
    text << "    {}};\n"
         << constant << " GpuScoring kScoring = " << scoring.str() << ";\n";
    std::ostringstream land;
    for (size_t p = 0; p < model.questions.size(); ++p) {
        const GpuQuestion& q = model.questions[p];
        const std::string name = "kQuestion" + std::to_string(p);
        Members members;
        members << q.record << q.offset << q.nulls << q.strings << q.stride << q.screened
                << q.alias << q.cell << q.dates << q.elements << q.shift << q.levels
                << q.levels_end << q.ids << q.bar;
        text << constant << " GpuQuestion " << name << " = " << members.str() << ";\n";
        land << " \\\n    if (!GpuLand(g, &" << name
             << ", levels, pool, elements, record_a, record_b, facts_a, facts_b, tally)) "
                "return GPU_ASK_HOST; \\\n    if (tally->best < "
             << Literal(q.bar) << ") return GPU_DROPPED;";
    }
    text << "#define GPU_LAND" << land.str() << "\n";
    return text.str();
}

class HostDevice : public GpuDevice {
   public:
    explicit HostDevice(uint32_t capacity) : capacity_(capacity) {}

    std::string Name() const override { return "the host, one lane at a time"; }

    bool Allocate(uint64_t record_words, uint64_t element_words, uint32_t** records,
                  uint32_t** elements, std::string* /*error*/) override {
        records_.resize(record_words);
        elements_.resize(element_words);
        *records = records_.data();
        *elements = elements_.data();
        return true;
    }

    bool AllocatePool(uint64_t words, uint32_t** pool, std::string* /*error*/) override {
        pool_.resize(words);
        *pool = pool_.data();
        return true;
    }

    bool Load(const GpuModel& model, std::string* /*error*/) override {
        model_ = model;
        return true;
    }

    bool SetOrder(const std::vector<uint32_t>& order, std::string* /*error*/) override {
        order_ = order;
        return true;
    }

    bool Submit(size_t slot, const GpuParams& params, const std::vector<GpuJob>& jobs,
                std::string* /*error*/) override {
        Slot& out = slots_[slot];
        GpuParams own = params;
        own.capacity = std::min(own.capacity, capacity_);
        out.counters = {};
        out.pairs.resize(own.capacity);
        for (const GpuJob& job : jobs) {
            for (uint32_t lane = 0; lane < GPU_LANES; ++lane) {
                GpuLane(&own, model_.sources.data(), model_.comparisons.data(),
                        model_.steps.data(), records_.data(), elements_.data(),
                        order_.data(), &job, lane, out.counters.data(), out.pairs.data());
            }
        }
        if (model_.questions.empty()) return true;
        const uint32_t kept = out.counters[1];
        out.scored.resize(own.capacity);
        for (uint32_t at = 0; at < std::min(kept, own.capacity); ++at) {
            GpuScore(&model_.scoring, model_.questions.data(),
                     static_cast<uint32_t>(model_.questions.size()), model_.levels.data(),
                     model_.terms.data(), own.stride, own.capacity, records_.data(),
                     elements_.data(), pool_.data(), out.pairs.data(), at, kept,
                     out.counters.data(), out.scored.data());
        }
        return true;
    }

    bool Wait(size_t slot, GpuResult* result, std::string* /*error*/) override {
        const Slot& out = slots_[slot];
        std::memcpy(&result->counters, out.counters.data(), sizeof(GpuCounters));
        result->capacity = static_cast<uint32_t>(out.pairs.size());
        const bool scored = !model_.questions.empty();
        result->pairs = scored ? nullptr : out.pairs.data();
        result->scored = scored ? out.scored.data() : nullptr;
        return true;
    }

   private:
    struct Slot {
        std::array<uint32_t, kGpuCounters> counters = {};
        std::vector<GpuPair> pairs;
        std::vector<GpuScored> scored;
    };

    uint32_t capacity_;
    GpuModel model_;
    std::vector<uint32_t> records_;
    std::vector<uint32_t> elements_;
    std::vector<uint32_t> pool_;
    std::vector<uint32_t> order_;
    std::array<Slot, kSlots> slots_;
};

}  // namespace

std::string GpuProgram(const std::string& kernel, const GpuModel& model,
                       const std::string& constant) {
    std::ostringstream text;
    text << constant << " GpuStep kSteps[] = {\n";
    for (const GpuStep& step : model.steps) {
        text << "    {" << step.kind << "u, " << step.column << "u, " << step.whole
             << "u, " << Literal(step.limit) << ", " << Literal(step.value) << "},\n";
    }
    // An array of nothing is not one.
    text << "    {0u, 0u, 0u, 0.0f, 0.0f}};\n";
    std::ostringstream ask;
    for (size_t c = 0; c < model.comparisons.size(); ++c) {
        const GpuComparison& q = model.comparisons[c];
        const std::string name = "kComparison" + std::to_string(c);
        text << constant << " GpuComparison " << name << " = {" << q.shape << "u, "
             << q.offset << "u, " << q.elements << "u, " << q.columns << "u, " << q.steps
             << "u, " << q.steps_end << "u, " << q.members << "u, " << q.members_end
             << "u";
        for (const float value : {q.missing, q.equal, q.otherwise, q.member, q.widest,
                                  q.bar, q.full, q.typo, q.month, q.year}) {
            text << ", " << Literal(value);
        }
        text << "};\n";
        ask << " \\\n    total += GpuBest(&" << name << ", kSteps, elements, a + "
            << q.offset << "u, b + " << q.offset << "u); \\\n    if (total < "
            << Literal(q.bar) << ") return false;";
    }
    // A record of nothing still needs somewhere to be read into.
    text << "#define GPU_STRIDE " << std::max(model.params.stride, 1U) << "u\n"
         << "#define GPU_KEYS " << model.sources.size() << "u\n"
         << "#define GPU_ASK" << ask.str() << "\n";

    std::string program = kernel;
    Replace(&program, "// GPU_MODEL\n", text.str());
    Replace(&program, "// GPU_SCORING\n", ScoringText(model, constant));
    // It says nothing in a text that is not a file, and a compiler may object to that.
    // Each of the two texts has one.
    Replace(&program, "#pragma once\n", "");
    Replace(&program, "#pragma once\n", "");
    return program;
}

std::unique_ptr<GpuDevice> OpenHostDevice(uint32_t capacity) {
    return std::make_unique<HostDevice>(capacity);
}

std::unique_ptr<GpuDevice> OpenGpu(std::string* error) {
#ifdef CPPLINK_GPU_CUDA
    return OpenCuda(error);
#elif defined(CPPLINK_GPU_METAL)
    return OpenMetal(error);
#else
    *error =
        "this build has no GPU support: configure with -DCPPLINK_GPU=CUDA or "
        "-DCPPLINK_GPU=METAL";
    return nullptr;
#endif
}

}  // namespace cpplink
