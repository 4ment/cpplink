// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <fstream>
#include <iosfwd>
#include <string>
#include <string_view>
#include <vector>

#include "cpplink/blocking.hpp"
#include "cpplink/comparison.hpp"
#include "cpplink/gpu_walk.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/score.hpp"

namespace cpplink {

// The binary shard format, shared with the reader in cluster.cpp so the writer
// and the reader cannot drift apart.
inline constexpr char kEdgeMagic[8] = {'C', 'P', 'P', 'L', 'N', 'K', 'E', '1'};
inline constexpr size_t kEdgeBytes = 20;  // a, b, gamma as u32, then weight as f64

enum class EdgeFormat : uint8_t {
    kBinary,  // 20 bytes a row: a, b, gamma, weight. What clustering reads back.
    kCsv,     // record ids and the weight, for reading with your eyes.
};

// The csv header, in its two shapes. A single input writes
// `id_a,id_b,gamma,match_weight,match_probability`; a run over several inputs
// writes `dataset_a,id_a,dataset_b,id_b,...`, because an id is unique within its
// input and not across them, so the dataset is the other half of the record's
// name. The binary shard names rows and needs neither.
const char* EdgeCsvHeader(bool datasets);

// One thread's edge output buffer, flushed in bulk so no two threads ever contend
// on the writer. Public because `rescore` writes the same shards from a spill.
class EdgeShardWriter {
   public:
    // `datasets` picks the csv header: true for a store of more than one input.
    bool Open(const std::string& path, EdgeFormat format, bool datasets = false);
    void WriteBinary(uint32_t a, uint32_t b, uint32_t gamma, double weight);
    // The ids, and the dataset names when the header has them, come from the
    // store, so a caller cannot write a row the header does not describe.
    void WriteCsv(const RecordStore& store, uint32_t a, uint32_t b, uint32_t gamma,
                  double weight);
    bool Close();

   private:
    void Flush();

    EdgeFormat format_ = EdgeFormat::kBinary;
    bool datasets_ = false;
    std::ofstream file_;
    std::string buffer_;
};

std::string EdgeShardName(unsigned thread);

// Every prediction of a run held in memory, as parallel columns: what a front
// end hands out as a table with no file in between. Filled one shard per thread
// and joined at the end, so the rows are in the order the threads finished, as
// the shard files are. Twenty bytes a prediction, the shard's own width.
struct EdgeTable {
    std::vector<uint32_t> a;
    std::vector<uint32_t> b;
    std::vector<uint32_t> gamma;
    std::vector<double> weight;

    uint64_t Size() const { return a.size(); }
    void Push(uint32_t row_a, uint32_t row_b, uint32_t pattern, double w) {
        a.push_back(row_a);
        b.push_back(row_b);
        gamma.push_back(pattern);
        weight.push_back(w);
    }
    void Append(EdgeTable* other);
};

struct PredictOptions {
    // The shard directory. Empty writes no shard at all, which needs `table`.
    std::string out_dir;
    // When set, `out_dir` is a staging directory: the per-thread shards are
    // written into it and merged into this one file at the end of the run, and
    // the staging directory is removed. The extension picks csv or parquet.
    // Threads still write a shard each, because a single writer would have them
    // contending on it; the merge is one sequential pass afterwards.
    std::string merge_path;
    EdgeFormat format = EdgeFormat::kBinary;
    unsigned threads = 0;
    uint64_t max_edges = 0;  // 0 is unlimited
    // Apply the pair ceiling to a run of candidates at a time. Off asks it pair by
    // pair, which changes nothing but the time; a sampled spill always does.
    bool batch = true;
    // Where set, the duplicate removal and the ceiling run there, and then the
    // comparison and the weight of what survives. The predictions are the same: the
    // weight written is worked out here in double precision, and a pair the device
    // cannot settle in single is compared here. It needs the ceiling and cannot sample
    // a spill.
    GpuDevice* gpu = nullptr;
    // Where to spill (a, b, gamma) alongside the edges, so the run can be
    // re-scored under a new model without paying for the comparison again.
    std::string spill_dir;
    // Additionally keep this fraction of every candidate, above threshold or not.
    // Without it a spill holds only what cleared the threshold, which is enough to
    // re-tune upward and not enough to see what a lower threshold would find.
    double spill_sample = 0.0;
    uint64_t spill_seed = 20260904;
    // Where to keep every prediction in memory, beside or instead of the shards.
    EdgeTable* table = nullptr;
    // Where to report progress while the run walks the pair stream, or null for
    // none. With `progress_columns` set the stream is a terminal that wide and
    // one line is redrawn in place; without it a line is printed every few
    // percent, which is what a log file wants.
    std::ostream* progress = nullptr;
    unsigned progress_columns = 0;
};

struct PredictReport {
    uint64_t enumerated = 0;
    // Bounded away before the pattern was ever produced: the pair could not have
    // cleared the threshold whatever the string metrics said, so none ran.
    uint64_t skipped = 0;
    uint64_t dropped = 0;  // pattern below threshold even at its rarest values
    uint64_t checked = 0;  // bracket straddled the threshold
    uint64_t certain = 0;  // pattern above threshold even at its commonest values
    uint64_t edges = 0;
    uint64_t tf_lookups = 0;
    uint64_t patterns_drop = 0;
    uint64_t patterns_check = 0;
    uint64_t patterns_certain = 0;
    uint64_t pattern_space = 0;
    unsigned threads = 0;
    double seconds = 0.0;
    // What a GPU run was given, with no device name where there was none.
    GpuWalkReport gpu;
    bool truncated = false;
    uint64_t spilled = 0;
    PairMode mode = PairMode::kAll;
    size_t datasets = 1;
    std::vector<std::string> shards;
    // The single file the shards were merged into, empty when they were kept.
    std::string merged_path;
    double merge_seconds = 0.0;
};

// What the run is about to do, printed before a pair is enumerated: the inputs,
// the threshold and the zones it cuts the pattern space into, where the output
// goes, and every source priced by `CountPairs`. The sum over sources bounds the
// candidates from above, and it is the denominator the progress line reports
// against.
void PrintPredictPlan(const RecordStore& store, const BlockingPlan& plan,
                      const ComparisonSet& comparisons, const Scorer& scorer,
                      const PredictOptions& options, double load_seconds,
                      std::ostream& out);

// Scores the deduplicated union of every source and writes the edges above the
// threshold, one shard per thread. Nothing holds a row per candidate pair: a pair
// is scored, written or dropped, and forgotten.
bool Predict(const RecordStore& store, const ComparisonSet& comparisons,
             const BlockingPlan& plan, const Scorer& scorer,
             const PredictOptions& options, PredictReport* report, std::string* error);

void PrintPredictReport(const PredictReport& report, const Scorer& scorer,
                        std::ostream& out);

}  // namespace cpplink
