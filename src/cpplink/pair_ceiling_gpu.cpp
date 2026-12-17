// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

// The pair ceiling laid out for gpu_kernel.hpp, out of the same probes and the same
// gathered tiles the host's batch path reads.

#include <algorithm>
#include <cstring>
#include <limits>

#include "cpplink/gpu_device.hpp"
#include "cpplink/pair_ceiling.hpp"
#include "cpplink/partial_date.hpp"
#include "cpplink/string_metrics.hpp"

namespace cpplink {
namespace {

// A level no pair can have is worth minus infinity, which is no literal.
float Finite(double value) {
    constexpr double kMost = 1e30;
    return static_cast<float>(std::max(-kMost, std::min(kMost, value)));
}

void PutString(const CeilingTile::Values& values, size_t at, uint32_t* to) {
    to[0] = values.id[at];
    to[1] = static_cast<uint32_t>(values.mask[at]);
    to[2] = static_cast<uint32_t>(values.mask[at] >> 32U);
    to[3] = static_cast<uint32_t>(values.length[at]);
}

}  // namespace

void PairCeiling::DescribeForGpu(double base, double target, GpuModel* model) const {
    *model = GpuModel();
    const float bar = BatchTarget(base, target);
    uint32_t offset = 0;
    for (size_t p = 0; p < batch_order_.size(); ++p) {
        const Probe& probe = probes_[batch_order_[p]];
        const BoundComparison& bound = *probe.bound;
        GpuComparison out = {};
        out.offset = offset;
        out.elements = static_cast<uint32_t>(model->elements);
        out.missing = Finite(probe.null_value);
        out.equal = Finite(probe.equal_value);
        out.otherwise = Finite(probe.else_value);
        out.member = Finite(probe.member_value);
        out.widest = Finite(probe.widest);
        out.bar = bar - batch_after_[p];

        const auto push = [&](const Step& step, uint32_t kind, uint32_t whole,
                              float limit) {
            model->steps.push_back(
                {kind, 4U * step.column, whole, limit, Finite(step.value)});
        };
        const auto fuzzy = [&](const Step& step) {
            const bool member = step.type == LevelType::kContainsJaroWinkler ||
                                step.type == LevelType::kContainsLevenshtein;
            if (step.need != nullptr) {
                push(step, member ? GPU_STEP_MEMBER_JARO : GPU_STEP_JARO, 0,
                     GpuJaroCut(step.threshold));
            } else if (member || step.type == LevelType::kLevenshtein) {
                push(step, member ? GPU_STEP_MEMBER_EDITS : GPU_STEP_EDITS,
                     static_cast<uint32_t>(std::max(0, step.distance)), 0.0F);
            }
        };

        out.steps = static_cast<uint32_t>(model->steps.size());
        uint32_t words = 0;
        switch (probe.shape) {
            case Shape::kString:
                if (bound.lists == nullptr && probe.ladder.empty()) {
                    out.shape = GPU_SHAPE_SAME;
                    words = 1;
                    break;
                }
                out.shape = bound.lists == nullptr ? GPU_SHAPE_STRING : GPU_SHAPE_MEMBERS;
                words = bound.lists == nullptr ? 4 : 7;
                for (const Step& step : probe.ladder) fuzzy(step);
                break;
            case Shape::kStrings:
                out.shape = GPU_SHAPE_STRINGS;
                out.columns = static_cast<uint32_t>(bound.slots.size());
                words = 4 * out.columns;
                for (const Step& step : probe.steps) {
                    if (step.type == LevelType::kExact) {
                        push(step, GPU_STEP_EXACT, 0, 0.0F);
                    } else {
                        fuzzy(step);
                    }
                }
                break;
            case Shape::kPartialDate: {
                out.shape = GPU_SHAPE_PARTIAL_DATE;
                words = 4;
                const auto year = DateMatchBit(DateMatch::kCompatibleYear);
                const auto month = DateMatchBit(DateMatch::kCompatibleMonth);
                const auto at = [&](unsigned found) {
                    return Finite(probe.by_date_match[found]);
                };
                out.full = at(DateMatchBit(DateMatch::kFull));
                out.typo = at(DateMatchBit(DateMatch::kTypo));
                out.month = at(static_cast<unsigned>(year) | month);
                out.year = at(year);
                break;
            }
            case Shape::kDate:
                out.shape = GPU_SHAPE_DATE;
                words = 1;
                for (const Step& step : probe.steps) {
                    if (step.type == LevelType::kNull || step.type == LevelType::kElse) {
                        continue;
                    }
                    const double within =
                        step.type == LevelType::kExact ? 0.0 : step.threshold;
                    if (within < 0.0) continue;
                    push(step, GPU_STEP_WITHIN,
                         static_cast<uint32_t>(std::min(within, 4294967295.0)), 0.0F);
                }
                break;
            case Shape::kBoolean:
                out.shape = GPU_SHAPE_SAME;
                words = 1;
                break;
            case Shape::kCoordinates:
                out.shape = GPU_SHAPE_COORDINATES;
                words = 2;
                for (const Step& step : probe.ladder) {
                    push(step, GPU_STEP_WITHIN, 0,
                         static_cast<float>((step.threshold + 0.01) /
                                            kKmPerDegreeLatitude * 1.000001));
                }
                break;
            case Shape::kSet:
                out.shape = GPU_SHAPE_SET;
                words = 3;
                for (const Step& step : probe.steps) {
                    if (step.type == LevelType::kExact) {
                        push(step, GPU_STEP_EXACT, 0, 0.0F);
                    } else if (step.type == LevelType::kListOverlap) {
                        push(step, GPU_STEP_OVERLAP, 0,
                             static_cast<float>(step.threshold));
                    } else if (step.type == LevelType::kListJaccard) {
                        push(step, GPU_STEP_JACCARD, 0,
                             static_cast<float>(step.threshold));
                    }
                }
                break;
            case Shape::kGeneric:
                out.shape = GPU_SHAPE_ANYTHING;
                break;
        }
        out.steps_end = static_cast<uint32_t>(model->steps.size());
        out.members = out.steps_end;
        if (out.shape == GPU_SHAPE_MEMBERS) {
            for (const Step& step : probe.steps) {
                if (step.type == LevelType::kContainsJaroWinkler ||
                    step.type == LevelType::kContainsLevenshtein) {
                    fuzzy(step);
                }
            }
        }
        out.members_end = static_cast<uint32_t>(model->steps.size());
        if (bound.lists != nullptr &&
            (out.shape == GPU_SHAPE_MEMBERS || out.shape == GPU_SHAPE_PARTIAL_DATE)) {
            model->elements += bound.lists->ids.size();
        }
        offset += words;
        model->comparisons.push_back(out);
        model->schema_order.push_back(batch_order_[p]);
    }
    model->params.comparisons = static_cast<uint32_t>(model->comparisons.size());
    model->params.stride = offset;
    model->params.base = static_cast<float>(base);
}

void PairCeiling::PackForGpu(const GpuModel& model, const CeilingTile& tile,
                             uint32_t* records) const {
    const uint32_t stride = model.params.stride;
    for (size_t p = 0; p < model.comparisons.size(); ++p) {
        const GpuComparison& comparison = model.comparisons[p];
        const CeilingTile::Strip& strip = tile.strips[model.schema_order[p]];
        const StringListColumn* lists = probes_[model.schema_order[p]].bound->lists;
        for (size_t j = 0; j < tile.rows.size(); ++j) {
            const uint32_t row = tile.rows[j];
            uint32_t* to =
                records + (static_cast<uint64_t>(row) * stride) + comparison.offset;
            switch (comparison.shape) {
                case GPU_SHAPE_MEMBERS:
                    to[4] = strip.alias[j];
                    to[5] = static_cast<uint32_t>(lists->offsets[row]);
                    to[6] = strip.first[j + 1] - strip.first[j];
                    PutString(strip.slots[0], j, to);
                    break;
                case GPU_SHAPE_STRING:
                case GPU_SHAPE_STRINGS:
                    for (size_t s = 0; s < strip.slots.size(); ++s) {
                        PutString(strip.slots[s], j, to + (4 * s));
                    }
                    break;
                case GPU_SHAPE_PARTIAL_DATE:
                    to[0] = strip.date[j];
                    to[1] = strip.digits[j];
                    to[2] =
                        lists != nullptr ? static_cast<uint32_t>(lists->offsets[row]) : 0;
                    to[3] = strip.missing[j] != 0 ? GPU_NONE
                                                  : strip.first[j + 1] - strip.first[j];
                    break;
                case GPU_SHAPE_DATE:
                    to[0] = GpuDayWord(strip.day[j]);
                    break;
                case GPU_SHAPE_SAME:
                    if (!strip.slots.empty()) {
                        to[0] = strip.slots[0].id[j];
                    } else {
                        to[0] = strip.day[j] > 1 ? GPU_NONE
                                                 : static_cast<uint32_t>(strip.day[j]);
                    }
                    break;
                case GPU_SHAPE_COORDINATES:
                    to[0] = GpuFloatWord(strip.latitude[j]);
                    to[1] = strip.missing[j];
                    break;
                case GPU_SHAPE_SET:
                    to[0] = strip.size[j];
                    to[1] = static_cast<uint32_t>(strip.hash[j]);
                    to[2] = static_cast<uint32_t>(strip.hash[j] >> 32U);
                    break;
                default:
                    break;
            }
        }
    }
}

void PairCeiling::PackElementsForGpu(const GpuModel& model, uint32_t* elements) const {
    CeilingTile::Values one;
    one.Resize(1);
    for (size_t p = 0; p < model.comparisons.size(); ++p) {
        const GpuComparison& comparison = model.comparisons[p];
        const BoundComparison& bound = *probes_[model.schema_order[p]].bound;
        if (bound.lists == nullptr) continue;
        uint32_t* to = elements + (4 * static_cast<uint64_t>(comparison.elements));
        if (comparison.shape == GPU_SHAPE_MEMBERS) {
            for (const uint32_t id : bound.lists->ids) {
                one.Set(0, id, bound.list_signatures);
                PutString(one, 0, to);
                to += 4;
            }
        } else if (comparison.shape == GPU_SHAPE_PARTIAL_DATE) {
            for (const uint32_t id : bound.lists->ids) {
                to[0] = bound.partial_dates[id];
                to[1] = DateDigits(to[0]);
                to[2] = 0;
                to[3] = 0;
                to += 4;
            }
        }
    }
}

}  // namespace cpplink
