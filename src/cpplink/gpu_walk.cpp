// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/gpu_walk.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <numeric>
#include <thread>
#include <utility>

namespace cpplink {
namespace {

// Groups smaller than this stay on the host: a job is one row per lane, and a group
// that leaves most lanes idle costs the device what a full one does.
constexpr uint64_t kMinGroup = 48;
// Jobs sent at once, which at 8,192 pairs each keeps a batch well inside both a
// 32-bit count and the time a desktop's driver lets one run.
constexpr size_t kBatchJobs = 16384;
// Survivors handed to a worker at a time, and how many such pieces may wait.
constexpr size_t kPiece = 8192;
constexpr size_t kMaxPieces = 512;
constexpr uint64_t kPackRows = 1024;
// What progress is counted in: about a million pairs, as a host task is.
constexpr uint64_t kUnit = 1u << 20;

// Runs `work(t)` on every one of `threads` threads.
template <typename Work>
void OnThreads(unsigned threads, Work&& work) {
    std::vector<std::thread> workers;
    workers.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) workers.emplace_back([&work, t] { work(t); });
    for (std::thread& worker : workers) worker.join();
}

// A source's keys in 32 bits. A value id and a day already are; a MinHash band key is
// a hash, so it is numbered, because two that fell on one number would make the later
// source skip a pair the earlier one never produced.
class KeyWords {
   public:
    KeyWords(const BlockingPlan& plan, size_t source)
        : plan_(plan), source_(source), bound_(plan.at(source)) {
        if (bound_.kind != SourceKind::kMinHash) return;
        std::vector<uint64_t> keys = bound_.band_key;
        std::sort(keys.begin(), keys.end());
        keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
        numbered_.reserve(bound_.band_key.size());
        for (const uint64_t key : bound_.band_key) {
            numbered_.push_back(
                key == kNoKey ? GPU_NONE
                              : static_cast<uint32_t>(
                                    std::lower_bound(keys.begin(), keys.end(), key) -
                                    keys.begin()));
        }
    }

    uint32_t operator()(uint32_t row) const {
        if (bound_.kind == SourceKind::kSortedNeighbourhood) return bound_.rank[row];
        if (bound_.kind == SourceKind::kMinHash) {
            const uint32_t id = bound_.strings->ids[row];
            return id == kNullId ? GPU_NONE : numbered_[id];
        }
        const uint64_t key = plan_.KeyOf(source_, row);
        return key == kNoKey ? GPU_NONE : static_cast<uint32_t>(key);
    }

   private:
    const BlockingPlan& plan_;
    size_t source_;
    const BoundSource& bound_;
    std::vector<uint32_t> numbered_;
};

// What the driver hands the workers.
class Pieces {
   public:
    struct Piece {
        uint64_t candidates = 0;
        uint64_t dropped = 0;
        uint64_t checked = 0;
        std::vector<GpuPair> pairs;
        std::vector<GpuScored> scored;
    };

    void Push(Piece piece) {
        std::unique_lock<std::mutex> lock(mutex_);
        room_.wait(lock, [&] { return pieces_.size() < kMaxPieces; });
        pieces_.push_back(std::move(piece));
        ready_.notify_one();
    }
    void Close() {
        const std::scoped_lock lock(mutex_);
        closed_ = true;
        ready_.notify_all();
    }
    // Takes a piece, waiting for one only where `wait`. False where there is none,
    // which with `wait` means there will never be.
    bool Pop(bool wait, Piece* piece) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (wait) ready_.wait(lock, [&] { return closed_ || !pieces_.empty(); });
        if (pieces_.empty()) return false;
        *piece = std::move(pieces_.front());
        pieces_.pop_front();
        room_.notify_one();
        return true;
    }

   private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::condition_variable room_;
    std::deque<Piece> pieces_;
    bool closed_ = false;
};

// Cuts one source into jobs and keeps both of the device's slots busy with them.
class Driver {
   public:
    Driver(GpuDevice* device, const GpuParams& params, Pieces* pieces,
           std::atomic<uint64_t>* done)
        : device_(device), params_(params), pieces_(pieces), done_(done) {}

    // `group` rows from `first`, where row i of the run has its first partner no
    // earlier than `partner(i)`, which never moves back.
    template <typename Partner>
    bool Group(uint64_t first, uint64_t group, Partner&& partner) {
        for (uint64_t i = 0; i < group; i += GPU_LANES) {
            const uint64_t lefts = std::min<uint64_t>(GPU_LANES, group - i);
            for (uint64_t j = partner(i); j < group; j += GPU_PARTNERS) {
                if (!Add(first + i, lefts, first + j,
                         std::min<uint64_t>(GPU_PARTNERS, group - j))) {
                    return false;
                }
            }
        }
        return true;
    }

    bool Window(uint64_t size, uint64_t window) {
        for (uint64_t i = 0; i < size; i += GPU_LANES) {
            const uint64_t lefts = std::min<uint64_t>(GPU_LANES, size - i);
            const uint64_t end = std::min(i + lefts + window, size);
            for (uint64_t j = i + 1; j < end; j += GPU_PARTNERS) {
                if (!Add(i, lefts, j, std::min<uint64_t>(GPU_PARTNERS, end - j))) {
                    return false;
                }
            }
        }
        return true;
    }

    bool Finish() {
        if (!jobs_[slot_].empty() && !Send()) return false;
        for (size_t s = 0; s < GpuDevice::kSlots; ++s) {
            if (!Collect((slot_ + s) % GpuDevice::kSlots)) return false;
        }
        return true;
    }

    uint64_t candidates() const { return candidates_; }
    const std::string& error() const { return error_; }

   private:
    bool Add(uint64_t left, uint64_t lefts, uint64_t right, uint64_t rights) {
        jobs_[slot_].push_back({static_cast<uint32_t>(left), static_cast<uint32_t>(lefts),
                                static_cast<uint32_t>(right),
                                static_cast<uint32_t>(rights)});
        return jobs_[slot_].size() < kBatchJobs || Send();
    }

    // Sends the slot being filled and frees the other to be filled next.
    bool Send() {
        if (!device_->Submit(slot_, params_, jobs_[slot_], &error_)) return false;
        flying_[slot_] = true;
        slot_ = (slot_ + 1) % GpuDevice::kSlots;
        return Collect(slot_);
    }

    bool Collect(size_t slot) {
        if (flying_[slot]) {
            flying_[slot] = false;
            GpuResult result;
            if (!device_->Wait(slot, &result, &error_)) return false;
            if (!Deliver(slot, &jobs_[slot], result)) return false;
            uint64_t pairs = 0;
            for (const GpuJob& job : jobs_[slot]) {
                pairs += static_cast<uint64_t>(job.lefts) * job.rights;
            }
            done_->fetch_add(pairs, std::memory_order_relaxed);
        }
        jobs_[slot].clear();
        return true;
    }

    // Hands a batch's survivors on, or asks for it again in two halves where there
    // were more than the output holds.
    bool Deliver(size_t slot, std::vector<GpuJob>* jobs, const GpuResult& result) {
        const GpuCounters& counters = result.counters;
        if (counters.kept > result.capacity) {
            if (jobs->size() == 1) {
                // One job's pairs are fewer than any output's room, save a test's.
                std::vector<GpuJob> halves = Halves(jobs->front());
                if (halves.empty()) {
                    error_ = "the device's output is too small for one pair";
                    return false;
                }
                for (const GpuJob& half : halves) {
                    std::vector<GpuJob> one = {half};
                    if (!Again(slot, &one)) return false;
                }
                return true;
            }
            const auto middle =
                jobs->begin() + static_cast<std::ptrdiff_t>(jobs->size() / 2);
            std::vector<GpuJob> low(jobs->begin(), middle);
            std::vector<GpuJob> high(middle, jobs->end());
            return Again(slot, &low) && Again(slot, &high);
        }
        candidates_ += counters.candidates;
        // The first piece carries the counts, so that a pair is counted before it is
        // scored.
        Pieces::Piece piece;
        piece.candidates = counters.candidates;
        piece.dropped = counters.dropped;
        piece.checked = counters.checked;
        const size_t count = result.scored != nullptr ? counters.scored : counters.kept;
        size_t at = 0;
        do {
            const size_t end = std::min(at + kPiece, count);
            if (result.scored != nullptr) {
                piece.scored.assign(result.scored + at, result.scored + end);
            } else {
                piece.pairs.assign(result.pairs + at, result.pairs + end);
            }
            pieces_->Push(std::move(piece));
            piece = Pieces::Piece();
            at = end;
        } while (at < count);
        return true;
    }

    bool Again(size_t slot, std::vector<GpuJob>* jobs) {
        GpuResult result;
        return device_->Submit(slot, params_, *jobs, &error_) &&
               device_->Wait(slot, &result, &error_) && Deliver(slot, jobs, result);
    }

    static std::vector<GpuJob> Halves(const GpuJob& job) {
        GpuJob low = job;
        GpuJob high = job;
        if (job.rights > 1) {
            low.rights = job.rights / 2;
            high.right += low.rights;
            high.rights -= low.rights;
        } else if (job.lefts > 1) {
            low.lefts = job.lefts / 2;
            high.left += low.lefts;
            high.lefts -= low.lefts;
        } else {
            return {};
        }
        return {low, high};
    }

    GpuDevice* device_;
    GpuParams params_;
    Pieces* pieces_;
    std::atomic<uint64_t>* done_;
    std::array<std::vector<GpuJob>, GpuDevice::kSlots> jobs_;
    std::array<bool, GpuDevice::kSlots> flying_ = {};
    size_t slot_ = 0;
    uint64_t candidates_ = 0;
    std::string error_;
};

// Puts every row on the device.
bool LoadRecords(GpuDevice* device, const BlockingPlan& plan,
                 const std::vector<size_t>& selected, const CeilingBar& bar,
                 GpuScorer* scorer, uint64_t records, unsigned threads, GpuModel* model,
                 GpuWalkReport* report, std::string* error) {
    const auto started = std::chrono::steady_clock::now();
    bar.ceiling->DescribeForGpu(bar.base, bar.target, model);
    GpuParams& params = model->params;
    const bool cross = plan.mode() == PairMode::kCrossDataset;
    params.cross = cross ? 1 : 0;
    params.dataset = params.stride;
    params.stride += cross ? 1 : 0;
    params.keys = params.stride;
    std::vector<KeyWords> keys;
    for (size_t p = 0; p + 1 < selected.size(); ++p) {
        const BoundSource& source = plan.at(selected[p]);
        if (source.kind == SourceKind::kAllPairs) break;  // nothing follows it
        keys.emplace_back(plan, selected[p]);
        const bool ranked = source.kind == SourceKind::kSortedNeighbourhood;
        model->sources.push_back(
            {ranked ? GPU_SOURCE_RANKED : GPU_SOURCE_KEYED, source.window});
    }
    params.stride += static_cast<uint32_t>(keys.size());
    if (model->elements > GPU_NONE) {
        *error = "the list columns hold more elements than the device can address";
        return false;
    }

    uint32_t* words = nullptr;
    uint32_t* elements = nullptr;
    const uint64_t record_words = records * params.stride;
    const uint64_t element_words = 4 * model->elements;
    if (!device->Allocate(record_words, element_words, &words, &elements, error)) {
        return false;
    }
    // Scoring is worth having and not worth failing for.
    uint32_t* pool = nullptr;
    if (scorer != nullptr &&
        (!scorer->Describe(model, &report->unweighed) ||
         !device->AllocatePool(model->pool, &pool, &report->unweighed))) {
        model->questions.clear();
        model->pool = 0;
    }
    InPieces(threads, records, kPackRows, [&](uint64_t begin, uint64_t end) {
        CeilingTile tile;
        std::vector<uint32_t> rows(end - begin);
        std::iota(rows.begin(), rows.end(), static_cast<uint32_t>(begin));
        bar.ceiling->Gather(rows.data(), rows.size(), &tile);
        bar.ceiling->PackForGpu(*model, tile, words);
        for (const uint32_t row : rows) {
            uint32_t* record = words + (static_cast<uint64_t>(row) * params.stride);
            if (cross) {
                record[params.dataset] = static_cast<uint32_t>(plan.DatasetOf(row));
            }
            for (size_t p = 0; p < keys.size(); ++p) {
                record[params.keys + p] = keys[p](row);
            }
        }
    });
    bar.ceiling->PackElementsForGpu(*model, elements);
    if (pool != nullptr && !model->questions.empty()) {
        scorer->Pack(*model, threads, pool);
    }
    if (!device->Load(*model, error)) return false;
    report->device = device->Name();
    report->bytes = 4 * (record_words + element_words + model->pool);
    report->load_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return true;
}

}  // namespace

bool WalkOnGpu(GpuDevice* device, const BlockingPlan& plan,
               const std::vector<size_t>& selected, const CeilingBar& bar,
               GpuScorer* scorer, uint64_t records, unsigned threads,
               const ReachingPairs& to, PairProgress* progress, GpuWalkReport* report,
               std::string* error) {
    *report = GpuWalkReport();
    GpuModel model;
    if (!LoadRecords(device, plan, selected, bar, scorer, records, threads, &model,
                     report, error)) {
        return false;
    }

    SourceGroups groups;
    std::vector<uint32_t> order;
    std::vector<uint64_t> small;  // the groups left to the host
    for (size_t position = 0; position < selected.size(); ++position) {
        const BoundSource& source = plan.at(selected[position]);
        const bool window = source.kind == SourceKind::kSortedNeighbourhood;
        GpuParams params = model.params;
        params.earlier = static_cast<uint32_t>(position);
        params.window = window ? source.window : 0;
        params.capacity = GpuDevice::kCapacity;

        small.clear();
        uint64_t total = 0;
        if (window) {
            groups = SourceGroups();
            total = source.order.size() * (source.window + uint64_t{GPU_LANES});
        } else {
            plan.BuildGroups(selected[position], &groups);
            order.clear();
            order.reserve(groups.keyed.size());
            for (const auto& [key, row] : groups.keyed) order.push_back(row);
            for (uint64_t g = 0; g < groups.GroupCount(); ++g) {
                const uint64_t size = groups.Size(g);
                if (size < kMinGroup) {
                    small.push_back(g);
                } else {
                    total += size * size / 2;
                }
            }
        }
        total = (total / kUnit) + 1;
        if (!device->SetOrder(window ? source.order : order, error)) return false;

        Pieces pieces;
        std::atomic<uint64_t> done{0};
        std::atomic<size_t> next{0};
        std::atomic<uint64_t> on_host{0};
        std::atomic<uint64_t> weighed{0};
        std::atomic<uint64_t> unsure{0};
        std::mutex mutex;
        std::condition_variable finished;
        bool over = false;
        Driver driver(device, params, &pieces, &done);
        bool ok = true;

        std::thread driving([&] {
            const auto walk = [&] {
                if (window) {
                    // A window of nothing is a source of nothing.
                    return source.window == 0 ||
                           driver.Window(source.order.size(), source.window);
                }
                for (uint64_t g = 0; g < groups.GroupCount(); ++g) {
                    const uint64_t size = groups.Size(g);
                    if (size < kMinGroup) continue;
                    const uint64_t first = groups.starts[g];
                    uint64_t partner = 0;
                    const bool sent =
                        driver.Group(first, size, [&](uint64_t i) -> uint64_t {
                            partner = std::max(partner, i + 1);
                            if (model.params.cross == 0) return partner;
                            const uint64_t end =
                                plan.DatasetEndFor(groups.keyed[first + i].second);
                            while (partner < size &&
                                   groups.keyed[first + partner].second < end) {
                                ++partner;
                            }
                            return partner;
                        });
                    if (!sent) return false;
                }
                return true;
            };
            ok = walk() && driver.Finish();
            pieces.Close();
        });

        std::thread working([&] {
            OnThreads(threads, [&](unsigned t) {
                PairBatcher batcher(plan, selected, bar);
                Pieces::Piece piece;
                uint64_t settled = 0;
                uint64_t returned = 0;
                const auto handle = [&] {
                    to.count(t, piece.candidates);
                    if (piece.dropped + piece.checked != 0) {
                        to.settle(t, piece.dropped, piece.checked);
                        settled += piece.dropped + piece.checked;
                    }
                    for (const GpuScored& pair : piece.scored) {
                        if (pair.sure != 0) {
                            ++settled;
                            to.weighed(t, pair.a, pair.b, pair.gamma);
                        } else {
                            ++returned;
                            to.emit(t, pair.a, pair.b);
                        }
                    }
                    for (const GpuPair& pair : piece.pairs) {
                        if (bar.ceiling->Reaches(bar.base, bar.target, pair.a, pair.b)) {
                            to.emit(t, pair.a, pair.b);
                        }
                    }
                };
                // The device's survivors first, so it never waits for room.
                uint64_t host = 0;
                constexpr size_t kGroups = 256;
                for (;;) {
                    while (pieces.Pop(/*wait=*/false, &piece)) handle();
                    const size_t begin = next.fetch_add(kGroups);
                    if (begin >= small.size()) break;
                    const size_t end = std::min(begin + kGroups, small.size());
                    for (size_t g = begin; g < end; ++g) {
                        batcher.Walk(
                            position, groups, false, {small[g], small[g] + 1, 0, 0},
                            [&](uint64_t pairs) {
                                host += pairs;
                                to.count(t, pairs);
                            },
                            [&](uint32_t a, uint32_t b) { to.emit(t, a, b); });
                    }
                }
                on_host.fetch_add(host);
                while (pieces.Pop(/*wait=*/true, &piece)) handle();
                weighed.fetch_add(settled);
                unsure.fetch_add(returned);
            });
            const std::scoped_lock lock(mutex);
            over = true;
            finished.notify_all();
        });
        if (progress != nullptr) {
            progress->BeginSource(position, total);
            std::unique_lock<std::mutex> lock(mutex);
            while (!finished.wait_for(lock, progress->Interval(), [&] { return over; })) {
                const uint64_t units = done.load(std::memory_order_relaxed) / kUnit;
                progress->Tick(position, std::min(total, units), total);
            }
        }
        driving.join();
        working.join();
        if (!ok) {
            *error = driver.error();
            return false;
        }
        if (progress != nullptr) progress->Tick(position, total, total);
        report->candidates += driver.candidates();
        report->host_candidates += on_host.load();
        report->weighed += weighed.load();
        report->unsure += unsure.load();
        // Every pair there is has been produced.
        if (source.kind == SourceKind::kAllPairs) break;
    }
    return true;
}

}  // namespace cpplink
