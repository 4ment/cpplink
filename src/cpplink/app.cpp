// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/app.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <ostream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpplink/blocking.hpp"
#include "cpplink/cluster.hpp"
#include "cpplink/comparison.hpp"
#include "cpplink/completeness.hpp"
#include "cpplink/estimate.hpp"
#include "cpplink/explain.hpp"
#include "cpplink/explain_blocking.hpp"
#include "cpplink/gpu_device.hpp"
#include "cpplink/id_index.hpp"
#include "cpplink/init.hpp"
#include "cpplink/inspect.hpp"
#include "cpplink/levels.hpp"
#include "cpplink/merge_edges.hpp"
#include "cpplink/model.hpp"
#include "cpplink/neighbourhood.hpp"
#include "cpplink/parquet_loader.hpp"
#include "cpplink/pipeline.hpp"
#include "cpplink/predict.hpp"
#include "cpplink/profile.hpp"
#include "cpplink/recall.hpp"
#include "cpplink/record_store.hpp"
#include "cpplink/rescore.hpp"
#include "cpplink/sample_data.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/score.hpp"
#include "cpplink/search.hpp"
#include "cpplink/simplify.hpp"
#include "cpplink/waterfall.hpp"

// The terminal query below is the one platform-specific call. windows.h comes after
// every project header so that its macros -- and it defines several hundred, from
// ERROR to far -- rewrite nothing the project declares.
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX  // windows.h's min/max macros would break std::min below.
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <cstdio>

#include <io.h>
#include <windows.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

namespace cpplink {

const char* const kVersion = "0.1.0";

namespace {

void PrintUsage(std::ostream& out) {
    out << "usage: cpplink <command> [options]\n"
        << "\n"
        << "commands:\n"
        << "  init        draft a schema from a parquet file: guess what each column\n"
        << "              is from its name, and write default comparisons and blocking\n"
        << "  inspect     load a parquet file and report cardinality and memory\n"
        << "  profile     what the columns can be worth, what a matching pair "
           "will\n"
        << "              score, and which pairs of them are the same evidence "
           "twice\n"
        << "  levels      check the schema's fuzzy thresholds against the column "
           "they\n"
        << "              run on, and propose better ones\n"
        << "  simplify    merge the levels a scored stream cannot tell apart\n"
        << "  explain     show the levels a single pair lands on, and with a "
           "model\n"
        << "              the waterfall of bits behind its score\n"
        << "  explain-blocking  price every blocking source without enumerating\n"
        << "  recall      measure what fraction of known pairs blocking reaches,\n"
        << "              and with --why, diagnose the ones it does not\n"
        << "  estimate    learn m, u and lambda and write the model\n"
        << "  completeness  estimate blocking recall with no known pairs at all\n"
        << "  predict     score the candidate pairs and write the predictions "
           "above a\n"
        << "              threshold, as one file or as one shard per thread\n"
        << "  cluster     join the predictions into duplicate clusters, from "
           "either a\n"
        << "              merged prediction file or a shard directory\n"
        << "  merge-predictions  combine the prediction shards into one csv or "
           "parquet file\n"
        << "  rescore     re-score a spilled run under a new model, without "
           "comparing again\n"
        << "  search      find the records a query record scores highest against,\n"
           "              top-k over the same weight predict writes\n"
        << "  gen-sample  write a sample parquet file with planted duplicates\n"
        << "\n"
        << "options:\n"
        << "  -h, --help       show this message and exit\n"
        << "  -v, --version    show the version and exit\n"
        << "\n"
        << "Every command taking data accepts more than one parquet file. Files\n"
        << "are read in order into one store and each becomes a dataset, so two\n"
        << "files mean linking: --mode link scores only pairs that cross the two,\n"
        << "--mode dedup (or link-and-dedup) scores every pair of the whole store.\n"
        << "One file is a deduplication and needs no --mode. A record's id need only\n"
        << "be unique within its file: each dataset is named by its file's stem, the\n"
        << "prediction and cluster files carry the dataset beside the id, and an id\n"
        << "typed or listed in a truth file is qualified as <dataset>:<id> wherever\n"
        << "the inputs share ids.\n"
        << "\n"
        << "--all-pairs runs the five plan-building commands with no blocking at\n"
        << "all: every pair the mode admits becomes a candidate. On an input small\n"
        << "enough to enumerate that is cheap, and it leaves blocking nothing to\n"
        << "miss. Estimating from it holds no column out; see the documentation.\n"
        << "\n"
        << "cpplink init [--out <schema.json>] [--id COLUMN] [--role COLUMN=ROLE]...\n"
        << "             <file.parquet>...\n"
        << "cpplink inspect --schema <schema.json> <file.parquet>...\n"
        << "cpplink profile --schema <schema.json> [--sample-rows N] [--no-pairs]\n"
        << "                [--expected-matches N] [--threads N] [--json] "
           "[--mode MODE]\n"
        << "                [--no-anchors] [--anchor-rows N] [--anchor-margin BITS]\n"
        << "                [--anchor-pairs N] [--truth <pairs.csv>] "
           "<file.parquet>...\n"
        << "cpplink levels --schema <schema.json> [--out <schema.json>] [--json]\n"
        << "               [--truth <pairs.csv>]\n"
        << "               [--levels N] [--max-levels N] [--jaro-floor F]\n"
        << "               [--jaro-step F] [--edit-max N] [--min-match-pairs N]\n"
        << "               [--anchor-margin BITS] [--anchor-rows N]\n"
        << "               [--anchor-pairs N] [--ball-budget N] [--threads N]\n"
        << "               [--mode MODE] <file.parquet>...\n"
        << "cpplink simplify --schema <schema.json> --model <model.json>\n"
        << "                 [--out <schema.json>] [--alpha F] [--min-gap BITS]\n"
        << "                 [--pair-cap N] [--threads N] [--seed N] [--json]\n"
        << "                 [--mode MODE] <file.parquet>...\n"
        << "cpplink explain --schema <schema.json> --pair <id_a>,<id_b>\n"
        << "                [--rows <i>,<j>] [--pairs <file|->] [--row-pairs <file|->]\n"
        << "                [--predictions <file> --out <file.csv|file.parquet>]\n"
        << "                [--model <model.json>] [--threshold BITS] [--tf-damping F]\n"
        << "                [--fuzzy-tf] [--ball-budget N] [--no-interactions]\n"
        << "                [--uninformative-nulls] [--uninformative-null NAME]\n"
        << "                [--json]\n"
        << "                <file.parquet>...\n"
        << "cpplink explain-blocking --schema <schema.json> [--count] "
           "[--mode MODE]\n"
        << "                [--all-pairs] <file.parquet>...\n"
        << "cpplink recall --schema <schema.json> --truth <truth.csv> [--why]\n"
        << "               [--show-misses N] [--count] [--json] [--mode MODE]\n"
        << "               [--all-pairs] <file.parquet>...\n"
        << "cpplink estimate --schema <schema.json> [--out <model.json>] [--report "
           "<file>]\n"
        << "                 [--u-sample N] [--session-pairs N] [--threads N]\n"
        << "                 [--iterations N] [--lambda F] [--seed N] "
           "[--mode MODE]\n"
        << "                 [--fuzzy-u] [--ball-budget N] [--no-tie-holdout]\n"
        << "                 [--tied-bits F] [--tie-sample-rows N]\n"
        << "                 [--interactions] [--max-interactions N]\n"
        << "                 [--interaction-bits F] [--all-pairs] "
           "<file.parquet>...\n"
        << "cpplink predict --schema <schema.json> --model <model.json>\n"
        << "                --out <dir|file.csv|file.parquet>\n"
        << "                [--threshold BITS | --probability P] [--format bin|csv]\n"
        << "                [--threads N] [--limit N] [--no-bounds] [--no-ceiling]\n"
        << "                [--gpu] [--tf-damping F] [--no-signatures] [--no-ladders]\n"
        << "                [--spill <dir>] [--spill-sample R] [--fuzzy-tf]\n"
        << "                [--ball-budget N]\n"
        << "                [--no-interactions] [--uninformative-nulls]\n"
        << "                [--uninformative-null NAME]\n"
        << "                [--mode MODE] [--all-pairs]\n"
        << "                [-v | --verbose] <file.parquet>...\n"
        << "cpplink completeness --schema <schema.json> --model <model.json>\n"
        << "                [--truth <pairs.csv>] [--sample R] [--threads N]\n"
        << "                [--value-weighting records|pairs] [--min-observed N]\n"
        << "                [--bound-only] [--json] [--mode MODE] [--all-pairs]\n"
        << "                <file.parquet>...\n"
        << "cpplink rescore --schema <schema.json> --model <model.json> --spill <dir>\n"
        << "                --out <dir|file.csv|file.parquet>\n"
        << "                [--threshold BITS | --probability P]\n"
        << "                [--format bin|csv] [--threads N] [--limit N] "
           "[--mode MODE]\n"
        << "                [--uninformative-nulls] [--uninformative-null NAME]\n"
        << "                <file.parquet>...\n"
        << "cpplink cluster --schema <schema.json>\n"
        << "                --predictions <dir|file.csv|file.parquet>\n"
        << "                [--out <file.csv|file.parquet>]\n"
        << "                [--threshold BITS | --probability P] [--truth <file.csv>]\n"
        << "                [--min-size N] <file.parquet>...\n"
        << "cpplink merge-predictions --shards <dir> "
           "--out <file.csv|file.parquet>\n"
        << "                          [--format csv|parquet] [--from bin|csv]\n"
        << "                          [--threshold BITS | --probability P]\n"
        << "                          [--schema <schema.json>] "
           "[<file.parquet>...]\n"
        << "cpplink gen-sample --out <file.parquet> [--rows N] [--seed N]\n"
        << "                   [--duplicate-rate F] [--truth <file.csv>]\n"
        << "                   [--out-b <file.parquet>]...\n";
}

// Reads "--name value" pairs. Returns false and reports on a missing value.
bool TakeValue(const std::vector<std::string>& args, size_t* index, std::string* value,
               std::ostream& err) {
    if (*index + 1 >= args.size()) {
        err << "cpplink: " << args[*index] << " needs a value\n";
        return false;
    }
    *value = args[++(*index)];
    return true;
}

// `--mode`, with the reason a bad one is refused printed where a command's
// other argument errors go.
bool ParseMode(const std::string& text, PairMode* mode, std::ostream& err) {
    std::string error;
    if (cpplink::ParseMode(text, mode, &error)) return true;
    err << "cpplink: " << error << "\n";
    return false;
}

// The pipeline's loaders, with their reason printed as a command prints one.
bool LoadForBlocking(const std::string& schema_path,
                     const std::vector<std::string>& data_paths, PairMode mode,
                     Schema* schema, std::unique_ptr<RecordStore>* store,
                     BlockingPlan* plan, std::ostream& err, bool all_pairs = false,
                     LoadStats* stats = nullptr, bool for_estimation = false) {
    std::string error;
    if (cpplink::LoadForBlocking(schema_path, data_paths, mode, schema, store, plan,
                                 &error, all_pairs, stats, for_estimation)) {
        return true;
    }
    err << "cpplink: " << error << "\n";
    return false;
}

bool LoadIdsOnly(const std::string& schema_path,
                 const std::vector<std::string>& data_paths,
                 std::unique_ptr<RecordStore>* store, std::ostream& err) {
    std::string error;
    if (cpplink::LoadIdsOnly(schema_path, data_paths, store, &error)) return true;
    err << "cpplink: " << error << "\n";
    return false;
}

bool ResolveEdgeOutput(const std::string& command, const std::string& out,
                       bool format_given, std::string* out_dir, std::string* merge_path,
                       std::ostream& err) {
    std::string error;
    if (cpplink::ResolveEdgeOutput(command, out, format_given, out_dir, merge_path,
                                   &error)) {
        return true;
    }
    err << "cpplink " << error << "\n";
    return false;
}

// The schema goes to --out, or to stdout where there is none so the command can
// be redirected; the report then goes to stderr, where it is still read but not
// captured into the file.
int RunInit(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    DraftOptions options;
    std::string out_path;
    std::string value;
    std::vector<std::string> data_paths;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--id") {
            if (!TakeValue(args, &i, &options.unique_id, err)) return 1;
        } else if (args[i] == "--role") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            const size_t equals = value.find('=');
            if (equals == std::string::npos || equals == 0 ||
                equals + 1 == value.size()) {
                err << "cpplink init: --role takes COLUMN=ROLE, where ROLE is one of "
                    << KnownRoles() << "\n";
                return 1;
            }
            options.roles.emplace_back(value.substr(0, equals), value.substr(equals + 1));
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink init: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (data_paths.empty()) {
        err << "cpplink init: a parquet file is required\n";
        return 1;
    }

    DraftReport report;
    std::string error;
    if (!DraftSchema(data_paths, options, &report, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (out_path.empty()) {
        PrintDraftReport(report, err);
        out << report.json;
        return 0;
    }
    std::ofstream file(out_path);
    if (!file) {
        err << "cpplink: cannot write " << out_path << "\n";
        return 1;
    }
    file << report.json;
    PrintDraftReport(report, out);
    out << "\nWrote " << out_path << "\n";
    return 0;
}

int RunInspect(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink inspect: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink inspect: --schema <schema.json> and a parquet file are "
               "required\n";
        return 1;
    }

    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    RecordStore store(schema);
    LoadStats stats;
    if (!LoadParquetFiles(data_paths, schema, &store, &stats, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    for (size_t i = 0; i < data_paths.size(); ++i) {
        out << (i == 0 ? "File         " : "             ") << data_paths[i];
        if (data_paths.size() > 1) {
            out << "  (dataset " << store.DatasetName(i) << ", " << stats.dataset_rows[i]
                << " rows)";
        }
        out << "\n";
    }
    PrintInspection(store, stats, out);
    return 0;
}

int RunProfile(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::string truth_path;
    std::string value;
    std::vector<std::string> data_paths;
    ProfileOptions options;
    bool as_json = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--sample-rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.sample_rows = std::stoull(value);
        } else if (args[i] == "--expected-matches") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.expected_matches = std::stoull(value);
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--anchor-rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.anchor_rows = std::stoull(value);
        } else if (args[i] == "--anchor-pairs") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.anchor_pairs = std::stoull(value);
        } else if (args[i] == "--anchor-margin") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.anchor_margin = std::stod(value);
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &truth_path, err)) return 1;
        } else if (args[i] == "--no-pairs") {
            options.pairs = false;
        } else if (args[i] == "--no-anchors") {
            options.anchors = false;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink profile: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink profile: --schema <schema.json> and a parquet file are "
               "required\n";
        return 1;
    }

    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    RecordStore store(schema);
    LoadStats stats;
    if (!LoadParquetFiles(data_paths, schema, &store, &stats, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    TruthPairs truth;
    if (!truth_path.empty() && !LoadTruthPairs(truth_path, store, &truth, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    const ProfileReport report =
        BuildProfile(store, DefaultMode(mode_given, mode, data_paths.size()), options,
                     truth_path.empty() ? nullptr : &truth);
    if (as_json) {
        WriteProfileJson(report, out);
    } else {
        PrintProfileReport(report, out);
    }
    return 0;
}

int RunLevels(const std::vector<std::string>& args, std::ostream& out,
              std::ostream& err) {
    std::string schema_path;
    std::string out_path;
    std::string truth_path;
    std::string value;
    std::vector<std::string> data_paths;
    LevelsOptions options;
    bool as_json = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &truth_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--jaro-floor") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.jaro_floor = std::stod(value);
        } else if (args[i] == "--jaro-step") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.jaro_step = std::stod(value);
        } else if (args[i] == "--edit-max") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.edit_max = static_cast<uint32_t>(std::stoul(value));
        } else if (args[i] == "--max-levels") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.max_levels = static_cast<size_t>(std::stoul(value));
        } else if (args[i] == "--levels") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.levels = static_cast<size_t>(std::stoul(value));
        } else if (args[i] == "--min-match-pairs") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.min_match_pairs = std::stoull(value);
        } else if (args[i] == "--anchor-margin") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.profile.anchor_margin = std::stod(value);
        } else if (args[i] == "--anchor-rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.profile.anchor_rows = std::stoull(value);
        } else if (args[i] == "--anchor-pairs") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.profile.anchor_pairs = std::stoull(value);
        } else if (args[i] == "--expected-matches") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.profile.expected_matches = std::stoull(value);
        } else if (args[i] == "--ball-budget") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.ball.budget = std::stoull(value);
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
            options.profile.threads = options.threads;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink levels: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink levels: --schema <schema.json> and a parquet file are "
               "required\n";
        return 1;
    }
    if (options.max_levels < 2) {
        err << "cpplink levels: --max-levels must be at least 2\n";
        return 1;
    }

    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink levels: the schema declares no comparisons\n";
        return 1;
    }

    RecordStore store(schema);
    LoadStats stats;
    if (!LoadParquetFiles(data_paths, schema, &store, &stats, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    TruthPairs truth;
    if (!truth_path.empty() && !LoadTruthPairs(truth_path, store, &truth, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    const LevelsReport report =
        BuildLevels(store, comparisons, DefaultMode(mode_given, mode, data_paths.size()),
                    options, truth_path.empty() ? nullptr : &truth);
    if (as_json) {
        WriteLevelsJson(report, out);
    } else {
        PrintLevelsReport(report, out);
    }

    if (out_path.empty()) return 0;
    std::ifstream source(schema_path);
    if (!source) {
        err << "cpplink levels: cannot reread " << schema_path << "\n";
        return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(source)),
                           std::istreambuf_iterator<char>());
    std::string rewritten;
    if (!RewriteSchema(text, report, &rewritten, &error)) {
        err << "cpplink levels: " << error << "\n";
        return 1;
    }
    std::ofstream target(out_path);
    if (!target) {
        err << "cpplink levels: cannot write " << out_path << "\n";
        return 1;
    }
    target << rewritten;
    if (!as_json) out << "\nWrote the proposal to " << out_path << "\n";
    return 0;
}

int RunSimplify(const std::vector<std::string>& args, std::ostream& out,
                std::ostream& err) {
    std::string schema_path;
    std::string model_path;
    std::string out_path;
    std::string value;
    std::vector<std::string> data_paths;
    SimplifyOptions options;
    bool as_json = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--alpha") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.alpha = std::stod(value);
        } else if (args[i] == "--min-gap") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.min_gap = std::stod(value);
        } else if (args[i] == "--pair-cap") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.pair_cap = std::stoull(value);
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--seed") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.seed = std::stoull(value);
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink simplify: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || model_path.empty() || data_paths.empty()) {
        err << "cpplink simplify: --schema <schema.json>, --model <model.json> and a "
               "parquet file are required\n";
        return 1;
    }
    if (options.alpha <= 0.0 || options.alpha >= 1.0) {
        err << "cpplink simplify: --alpha must be between 0 and 1\n";
        return 1;
    }

    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink simplify: the schema declares no comparisons\n";
        return 1;
    }
    Model model;
    if (!LoadModel(model_path, &model, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    RecordStore store(schema);
    LoadStats stats;
    if (!LoadParquetFiles(data_paths, schema, &store, &stats, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (!ModelMatches(model, comparisons, &error)) {
        err << "cpplink simplify: " << error << "\n";
        return 1;
    }
    BlockingPlan plan;
    if (!plan.Build(SchemaForPrediction(schema), store,
                    DefaultMode(mode_given, mode, data_paths.size()), &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    const SimplifyReport report = BuildSimplify(store, comparisons, plan, model, options);
    if (as_json) {
        WriteSimplifyJson(report, out);
    } else {
        PrintSimplifyReport(report, out);
    }

    if (out_path.empty()) return 0;
    if (report.merged_levels == 0) {
        if (!as_json) out << "\nNothing to write: the schema is already simple.\n";
        return 0;
    }
    std::ifstream source(schema_path);
    if (!source) {
        err << "cpplink simplify: cannot reread " << schema_path << "\n";
        return 1;
    }
    const std::string text((std::istreambuf_iterator<char>(source)),
                           std::istreambuf_iterator<char>());
    std::string rewritten;
    if (!RewriteSchema(text, report, &rewritten, &error)) {
        err << "cpplink simplify: " << error << "\n";
        return 1;
    }
    std::ofstream target(out_path);
    if (!target) {
        err << "cpplink simplify: cannot write " << out_path << "\n";
        return 1;
    }
    target << rewritten;
    if (!as_json) out << "\nWrote the simplified schema to " << out_path << "\n";
    return 0;
}

int RunExplain(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string pair;
    std::string rows;
    std::string pairs_path;
    bool pairs_by_row = false;
    std::string model_path;
    std::string value;
    ScoreOptions score;
    BallOptions ball;
    WaterfallOptions waterfalls;
    bool fuzzy_tf = false;
    bool as_json = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--predictions") {
            if (!TakeValue(args, &i, &waterfalls.predictions_path, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &waterfalls.out_path, err)) return 1;
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.threshold = std::stod(value);
        } else if (args[i] == "--tf-damping") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.tf_damping = std::stod(value);
        } else if (args[i] == "--fuzzy-tf") {
            fuzzy_tf = true;
        } else if (args[i] == "--ball-budget") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            ball.budget = std::stoull(value);
        } else if (args[i] == "--no-interactions") {
            score.use_interactions = false;
        } else if (args[i] == "--uninformative-nulls") {
            score.uninformative_nulls = true;
        } else if (args[i] == "--uninformative-null") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.uninformative_null_comparisons.push_back(value);
        } else if (args[i] == "--pair") {
            if (!TakeValue(args, &i, &pair, err)) return 1;
        } else if (args[i] == "--rows") {
            if (!TakeValue(args, &i, &rows, err)) return 1;
        } else if (args[i] == "--pairs") {
            if (!TakeValue(args, &i, &pairs_path, err)) return 1;
            pairs_by_row = false;
        } else if (args[i] == "--row-pairs") {
            if (!TakeValue(args, &i, &pairs_path, err)) return 1;
            pairs_by_row = true;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink explain: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink explain: --schema <schema.json> and a parquet file are "
               "required\n";
        return 1;
    }
    const bool file_mode = !waterfalls.predictions_path.empty();
    if ((pair.empty() ? 0 : 1) + (rows.empty() ? 0 : 1) + (pairs_path.empty() ? 0 : 1) +
            (file_mode ? 1 : 0) !=
        1) {
        err << "cpplink explain: give exactly one of --pair <id_a>,<id_b>, "
               "--rows <i>,<j>, --pairs <file>, --row-pairs <file> or "
               "--predictions <file>\n";
        return 1;
    }
    // The JSON object and the waterfall file are the waterfall, and there is no
    // waterfall without a model.
    if ((as_json || file_mode) && model_path.empty()) {
        err << "cpplink explain: " << (file_mode ? "--predictions" : "--json")
            << " needs --model <model.json>\n";
        return 1;
    }
    if (file_mode && waterfalls.out_path.empty()) {
        err << "cpplink explain: --predictions needs --out <file.csv|file.parquet>\n";
        return 1;
    }
    if (!file_mode && !waterfalls.out_path.empty()) {
        err << "cpplink explain: --out goes with --predictions <file>\n";
        return 1;
    }

    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink explain: the schema declares no \"comparisons\"\n";
        return 1;
    }

    RecordStore store(schema);
    if (!LoadParquetFiles(data_paths, schema, &store, nullptr, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    // Without a model there is no weight to explain: the levels are the whole
    // story, and the waterfall is simply not printed.
    Model model;
    Scorer scorer;
    BallTables balls;
    if (!model_path.empty()) {
        if (!LoadModel(model_path, &model, &error)) {
            err << "cpplink: " << error << "\n";
            return 1;
        }
        // In JSON mode `out` carries nothing but the objects, so the ball-table
        // report goes where a tool reading them will not have to parse it.
        if (fuzzy_tf)
            BuildBallTables(comparisons, store, ball, &balls, as_json ? err : out);
        if (!scorer.Bind(model, comparisons, store, score, &error,
                         fuzzy_tf ? &balls : nullptr)) {
            err << "cpplink explain: " << error << "\n";
            return 1;
        }
    }

    const auto explain_one = [&](uint64_t row_a, uint64_t row_b) {
        if (as_json) {
            out << PairWaterfallJson(BuildPairWaterfall(store, comparisons, scorer, row_a,
                                                        row_b, &model))
                << "\n";
            return;
        }
        PrintPairExplanation(store, comparisons, row_a, row_b, out);
        if (!model_path.empty()) {
            PrintPairWaterfall(store, comparisons, scorer, row_a, row_b, out);
        }
    };

    // Every prediction a run wrote, as one wide row each: the file a viewer
    // draws from, so the arithmetic never leaves the scorer.
    if (file_mode) {
        WaterfallReport report;
        if (!WriteWaterfalls(store, comparisons, scorer, model, waterfalls, &report,
                             &error)) {
            err << "cpplink " << error << "\n";
            return 1;
        }
        PrintWaterfallReport(report, out);
        return 0;
    }

    if (pairs_path.empty()) {
        uint64_t row_a = 0;
        uint64_t row_b = 0;
        const bool by_row = pair.empty();
        if (!ResolvePair(store, by_row ? rows : pair, by_row, &row_a, &row_b, &error)) {
            err << "cpplink explain: " << (by_row ? "--rows " : "--pair ") << error
                << "\n";
            return 1;
        }
        if (!as_json) {
            PrintGammaLayout(comparisons, out);
            out << "\n";
        }
        explain_one(row_a, row_b);
        return 0;
    }

    // One pair per line, answered one line at a time and flushed, so a tool that
    // holds this process open can write a pair and read its answer. The store is
    // loaded once, which is the whole point: at 20M records the load is the cost,
    // and the pair is free. A bad line is reported and does not end the batch.
    std::ifstream file;
    std::istream* in = &std::cin;
    if (pairs_path != "-") {
        file.open(pairs_path);
        if (!file) {
            err << "cpplink explain: cannot open " << pairs_path << "\n";
            return 1;
        }
        in = &file;
    }
    std::string line;
    while (std::getline(*in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        uint64_t row_a = 0;
        uint64_t row_b = 0;
        if (!ResolvePair(store, line, pairs_by_row, &row_a, &row_b, &error)) {
            if (as_json) {
                out << nlohmann::json{{"pair", line}, {"error", error}}.dump() << "\n";
            } else {
                out << "Pair " << line << ": " << error << "\n\n";
            }
            out.flush();
            continue;
        }
        explain_one(row_a, row_b);
        if (!as_json) out << "\n";
        out.flush();
    }
    return 0;
}

// The width of the terminal behind `stream`, or zero when it is not one. Progress
// is redrawn in place only on a terminal; anywhere else -- a file, a pipe, a test's
// string stream -- it is printed as lines. The stream is compared to the process's
// own stderr because an ostream carries no descriptor to ask.
unsigned TerminalColumns(const std::ostream& stream) {
    if (&stream != &std::cerr) return 0;
#ifdef _WIN32
    if (_isatty(_fileno(stderr)) == 0) return 0;
    CONSOLE_SCREEN_BUFFER_INFO info{};
    if (GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &info) == 0) return 80;
    const int columns = info.srWindow.Right - info.srWindow.Left + 1;
    return columns > 0 ? static_cast<unsigned>(columns) : 80;
#else
    if (isatty(STDERR_FILENO) == 0) return 0;
    winsize size{};
    if (ioctl(STDERR_FILENO, TIOCGWINSZ, &size) != 0 || size.ws_col == 0) return 80;
    return size.ws_col;
#endif
}

int RunExplainBlocking(const std::vector<std::string>& args, std::ostream& out,
                       std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string value;
    bool count_union = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    bool all_pairs = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--all-pairs") {
            all_pairs = true;
        } else if (args[i] == "--count") {
            count_union = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink explain-blocking: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink explain-blocking: --schema <schema.json> and a parquet file "
               "are required\n";
        return 1;
    }

    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err, all_pairs)) {
        return 1;
    }
    PrintBlockingReport(plan, *store, count_union, out);
    return 0;
}

int RunRecall(const std::vector<std::string>& args, std::ostream& out,
              std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string truth_path;
    std::string value;
    bool why = false;
    size_t show_misses = 0;
    bool count_union = false;
    bool as_json = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    bool all_pairs = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--all-pairs") {
            all_pairs = true;
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &truth_path, err)) return 1;
        } else if (args[i] == "--why") {
            why = true;
        } else if (args[i] == "--count") {
            count_union = true;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (args[i] == "--show-misses") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            show_misses = static_cast<size_t>(std::stoul(value));
            why = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink recall: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || truth_path.empty()) {
        err << "cpplink recall: --schema <schema.json>, --truth <truth.csv> and a "
               "parquet file are required\n";
        return 1;
    }

    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err, all_pairs)) {
        return 1;
    }

    TruthPairs truth;
    std::string error;
    if (!LoadTruthPairs(truth_path, *store, &truth, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    const RecallMetrics metrics = MeasureRecall(plan, *store, truth, count_union);
    if (as_json) {
        WriteRecallJson(metrics, out);
    } else {
        PrintRecallReport(metrics, out);
    }

    if (why) {
        if (schema.comparisons.empty()) {
            err << "cpplink recall: --why needs the schema to declare "
                   "\"comparisons\", to say what still agrees on a missed pair\n";
            return 1;
        }
        ComparisonSet comparisons;
        if (!comparisons.Bind(schema, *store, &error)) {
            err << "cpplink: " << error << "\n";
            return 1;
        }
        MissReport report;
        report.example_limit = show_misses;
        DiagnoseMisses(plan, comparisons, truth, &report);
        PrintMissReport(plan, report, out);
    }
    return 0;
}

int RunCompleteness(const std::vector<std::string>& args, std::ostream& out,
                    std::ostream& err) {
    std::string schema_path;
    std::string model_path;
    std::string truth_path;
    std::vector<std::string> data_paths;
    std::string value;
    CompletenessOptions options;
    bool as_json = false;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    bool all_pairs = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &truth_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--all-pairs") {
            all_pairs = true;
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--sample") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.sample = std::stod(value);
            if (options.sample <= 0.0 || options.sample > 1.0) {
                err << "cpplink completeness: --sample wants a rate in (0, 1]\n";
                return 1;
            }
        } else if (args[i] == "--min-observed") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.min_observed = std::stoull(value);
        } else if (args[i] == "--value-weighting") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (value == "pairs") {
                options.pair_weighting = true;
            } else if (value == "records") {
                options.pair_weighting = false;
            } else {
                err << "cpplink completeness: --value-weighting wants "
                       "\"records\" or \"pairs\"\n";
                return 1;
            }
        } else if (args[i] == "--bound-only") {
            options.skip_observed = true;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink completeness: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || model_path.empty()) {
        err << "cpplink completeness: --schema <schema.json>, --model <model.json> "
               "and a parquet file are required\n";
        return 1;
    }

    Model model;
    std::string error;
    if (!LoadModel(model_path, &model, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err, all_pairs)) {
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink completeness: the schema declares no \"comparisons\"\n";
        return 1;
    }
    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, *store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    CompletenessReport report;
    if (!EstimateCompleteness(*store, comparisons, plan, model, options, &report,
                              &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    // With a truth file the estimator is scored against the thing it exists to
    // replace, which is the only way to know whether to believe it without one.
    if (!truth_path.empty()) {
        TruthPairs truth;
        if (!LoadTruthPairs(truth_path, *store, &truth, &error)) {
            err << "cpplink: " << error << "\n";
            return 1;
        }
        const RecallMetrics metrics = MeasureRecall(plan, *store, truth, false);
        if (metrics.truth_pairs > 0) {
            report.measured = true;
            report.truth_pairs = metrics.truth_pairs;
            report.pc_measured = static_cast<double>(metrics.union_found) /
                                 static_cast<double>(metrics.truth_pairs);
        }
    }

    if (as_json) {
        WriteCompletenessJson(report, out);
    } else {
        PrintCompletenessReport(report, out);
    }
    return 0;
}

int RunEstimate(const std::vector<std::string>& args, std::ostream& out,
                std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string model_path;
    std::string report_path;
    std::string value;
    EstimateOptions options;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    bool all_pairs = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--all-pairs") {
            all_pairs = true;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--report") {
            if (!TakeValue(args, &i, &report_path, err)) return 1;
        } else if (args[i] == "--u-sample") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.u_sample = std::stoull(value);
        } else if (args[i] == "--session-pairs") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.session_pairs = std::stoull(value);
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--iterations") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.max_iterations = std::stoi(value);
        } else if (args[i] == "--lambda") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.lambda = std::stod(value);
        } else if (args[i] == "--seed") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.seed = std::stoull(value);
        } else if (args[i] == "--no-tie-holdout") {
            options.exclude_tied = false;
        } else if (args[i] == "--tied-bits") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.tied_bits = std::stod(value);
        } else if (args[i] == "--tie-sample-rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.tie_sample_rows = std::stoull(value);
        } else if (args[i] == "--interactions") {
            options.interactions.enabled = true;
        } else if (args[i] == "--max-interactions") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.interactions.enabled = true;
            options.interactions.max_terms = std::stoull(value);
        } else if (args[i] == "--interaction-clamp") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.interactions.clamp_bits = std::stod(value);
        } else if (args[i] == "--min-interaction-sessions") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.interactions.min_sessions = std::stoull(value);
        } else if (args[i] == "--min-pairs-per-parameter") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.interactions.min_pairs_per_parameter = std::stod(value);
        } else if (args[i] == "--interaction-bits") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.interactions.enabled = true;
            options.interactions.min_bits = std::stod(value);
        } else if (args[i] == "--fuzzy-u") {
            options.fuzzy_u = true;
        } else if (args[i] == "--ball-budget") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.ball.budget = std::stoull(value);
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink estimate: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty()) {
        err << "cpplink estimate: --schema <schema.json> and a parquet file are "
               "required\n";
        return 1;
    }

    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err, all_pairs, nullptr,
                         /*for_estimation=*/true)) {
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink estimate: the schema declares no \"comparisons\"\n";
        return 1;
    }

    ComparisonSet comparisons;
    std::string error;
    if (!comparisons.Bind(schema, *store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    Model model;
    EstimateReport report;
    if (!Estimate(*store, comparisons, plan, options, &model, &report, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    PrintEstimateReport(report, out);
    PrintModel(model, out);
    if (!model_path.empty()) {
        if (!WriteModelJson(model, model_path, &error)) {
            err << "cpplink: " << error << "\n";
            return 1;
        }
        out << "\nWrote " << model_path << "\n";
    }
    // The full report is the same text with every residual pair of every session
    // listed, plus the model, so the file stands on its own.
    if (!report_path.empty()) {
        std::ofstream file(report_path);
        if (!file) {
            err << "cpplink: cannot write " << report_path << "\n";
            return 1;
        }
        PrintEstimateReport(report, file, ReportDetail::kFull);
        PrintModel(model, file);
        out << "Wrote the full report to " << report_path << "\n";
    }
    return 0;
}

int RunPredict(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string model_path;
    std::string value;
    PredictOptions options;
    ScoreOptions score;
    BallOptions ball;
    bool fuzzy_tf = false;
    bool use_gpu = false;
    bool have_threshold = false;
    bool use_signatures = true;
    bool use_ladders = true;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    bool all_pairs = false;
    bool format_given = false;
    bool verbose = false;
    std::string out_path;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--all-pairs") {
            all_pairs = true;
        } else if (args[i] == "-v" || args[i] == "--verbose") {
            verbose = true;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.threshold = std::stod(value);
            have_threshold = true;
        } else if (args[i] == "--probability") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            const double probability = std::stod(value);
            if (probability <= 0.0 || probability >= 1.0) {
                err << "cpplink predict: --probability wants a value in (0, 1)\n";
                return 1;
            }
            score.threshold = WeightForProbability(probability);
            have_threshold = true;
        } else if (args[i] == "--format") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (value == "bin") {
                options.format = EdgeFormat::kBinary;
            } else if (value == "csv") {
                options.format = EdgeFormat::kCsv;
            } else {
                err << "cpplink predict: --format wants bin or csv\n";
                return 1;
            }
            format_given = true;
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--limit") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.max_edges = std::stoull(value);
        } else if (args[i] == "--tf-damping") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.tf_damping = std::stod(value);
        } else if (args[i] == "--no-bounds") {
            score.use_bounds = false;
        } else if (args[i] == "--gpu") {
            use_gpu = true;
        } else if (args[i] == "--no-ceiling") {
            score.use_ceiling = false;
        } else if (args[i] == "--fuzzy-tf") {
            fuzzy_tf = true;
        } else if (args[i] == "--ball-budget") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            ball.budget = std::stoull(value);
        } else if (args[i] == "--spill") {
            if (!TakeValue(args, &i, &options.spill_dir, err)) return 1;
        } else if (args[i] == "--spill-sample") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.spill_sample = std::stod(value);
            if (options.spill_sample <= 0.0 || options.spill_sample > 1.0) {
                err << "cpplink predict: --spill-sample wants a rate in (0, 1]\n";
                return 1;
            }
        } else if (args[i] == "--no-signatures") {
            use_signatures = false;
        } else if (args[i] == "--no-ladders") {
            use_ladders = false;
        } else if (args[i] == "--no-interactions") {
            score.use_interactions = false;
        } else if (args[i] == "--uninformative-nulls") {
            score.uninformative_nulls = true;
        } else if (args[i] == "--uninformative-null") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.uninformative_null_comparisons.push_back(value);
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink predict: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || model_path.empty() ||
        out_path.empty()) {
        err << "cpplink predict: --schema <schema.json>, --model <model.json>, "
               "--out <dir|file.csv|file.parquet> and a parquet file are "
               "required\n";
        return 1;
    }
    if (!ResolveEdgeOutput("predict", out_path, format_given, &options.out_dir,
                           &options.merge_path, err)) {
        return 1;
    }
    if (!have_threshold) {
        err << "cpplink predict: give a --threshold in bits or a --probability\n";
        return 1;
    }

    Model model;
    std::string error;
    if (!LoadModel(model_path, &model, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    // Opened before the files are, so that a machine without one says so at once.
    std::unique_ptr<GpuDevice> gpu;
    if (use_gpu) {
        gpu = OpenGpu(&error);
        if (gpu == nullptr) {
            err << "cpplink predict: --gpu: " << error << "\n";
            return 1;
        }
        options.gpu = gpu.get();
    }

    if (verbose) {
        out << "Loading " << data_paths.size()
            << (data_paths.size() == 1 ? " file" : " files") << "...\n";
        out.flush();
    }
    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    LoadStats stats;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err, all_pairs, &stats)) {
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink predict: the schema declares no \"comparisons\"\n";
        return 1;
    }

    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, *store, &error, use_signatures, use_ladders)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    BallTables balls;
    if (fuzzy_tf) {
        ball.threads = options.threads;
        BuildBallTables(comparisons, *store, ball, &balls, out);
    }

    Scorer scorer;
    if (!scorer.Bind(model, comparisons, *store, score, &error,
                     fuzzy_tf ? &balls : nullptr)) {
        err << "cpplink predict: " << error << "\n";
        return 1;
    }

    if (verbose) {
        PrintPredictPlan(*store, plan, comparisons, scorer, options, stats.seconds, out);
        // Progress goes beside the report rather than into it, so a report
        // redirected to a file stays a report.
        options.progress = &err;
        options.progress_columns = TerminalColumns(err);
    }

    PredictReport report;
    if (!Predict(*store, comparisons, plan, scorer, options, &report, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    PrintPredictReport(report, scorer, out);
    return 0;
}

int RunCluster(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string truth_path;
    std::string value;
    ClusterOptions options;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--predictions") {
            if (!TakeValue(args, &i, &options.edge_path, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &options.out_path, err)) return 1;
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &truth_path, err)) return 1;
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threshold = std::stod(value);
        } else if (args[i] == "--probability") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            const double probability = std::stod(value);
            if (probability <= 0.0 || probability >= 1.0) {
                err << "cpplink cluster: --probability wants a value in (0, 1)\n";
                return 1;
            }
            options.threshold = WeightForProbability(probability);
        } else if (args[i] == "--min-size") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.min_size = std::stoull(value);
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink cluster: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || options.edge_path.empty()) {
        err << "cpplink cluster: --schema <schema.json>, --predictions <dir|file> "
               "and a parquet file are required\n";
        return 1;
    }

    std::unique_ptr<RecordStore> store;
    if (!LoadIdsOnly(schema_path, data_paths, &store, err)) return 1;

    std::string error;
    ClusterAssignment assignment;
    ClusterReport report;
    if (!Cluster(*store, options, &assignment, &report, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (!WriteClusters(assignment, *store, options, &report.written, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    PrintClusterReport(report, out);

    if (!truth_path.empty()) {
        TruthPairs truth;
        if (!LoadTruthPairs(truth_path, *store, &truth, &error)) {
            err << "cpplink: " << error << "\n";
            return 1;
        }
        PrintClusterQuality(MeasureClusters(assignment, truth), out);
    }
    if (!options.out_path.empty()) {
        out << "\nWrote " << options.out_path << "\n";
    }
    return 0;
}

int RunMergeEdges(const std::vector<std::string>& args, std::ostream& out,
                  std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string value;
    MergeOptions options;
    bool format_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--shards") {
            if (!TakeValue(args, &i, &options.edge_dir, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &options.out_path, err)) return 1;
        } else if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--format") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (value == "csv") {
                options.format = MergeFormat::kCsv;
            } else if (value == "parquet") {
                options.format = MergeFormat::kParquet;
            } else {
                err << "cpplink merge-predictions: --format wants csv or parquet\n";
                return 1;
            }
            format_given = true;
        } else if (args[i] == "--from") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (value == "bin") {
                options.source = MergeSource::kBinary;
            } else if (value == "csv") {
                options.source = MergeSource::kCsv;
            } else {
                err << "cpplink merge-predictions: --from wants bin or csv\n";
                return 1;
            }
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threshold = std::stod(value);
        } else if (args[i] == "--probability") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            const double probability = std::stod(value);
            if (probability <= 0.0 || probability >= 1.0) {
                err << "cpplink merge-predictions: --probability wants a value in (0, "
                       "1)\n";
                return 1;
            }
            options.threshold = WeightForProbability(probability);
        } else if (args[i] == "--batch-rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.batch_rows = static_cast<size_t>(std::stoull(value));
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink merge-predictions: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (options.edge_dir.empty() || options.out_path.empty()) {
        err << "cpplink merge-predictions: --shards <dir> and --out <file> are "
               "required\n";
        return 1;
    }
    // The extension is what a user means by the format; --format is for a name
    // that does not carry one.
    if (!format_given) {
        const std::string suffix =
            std::filesystem::path(options.out_path).extension().string();
        if (suffix == ".parquet" || suffix == ".pq") {
            options.format = MergeFormat::kParquet;
        }
    }
    if (schema_path.empty() != data_paths.empty()) {
        err << "cpplink merge-predictions: naming the ids takes both --schema and the "
               "parquet input\n";
        return 1;
    }

    // Binary shards name rows; only the store can turn one back into an id.
    std::unique_ptr<RecordStore> store;
    if (!schema_path.empty() && !LoadIdsOnly(schema_path, data_paths, &store, err)) {
        return 1;
    }

    std::string error;
    MergeReport report;
    if (!MergeEdges(store.get(), options, &report, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    PrintMergeReport(report, out);
    return 0;
}

int RunRescore(const std::vector<std::string>& args, std::ostream& out,
               std::ostream& err) {
    std::string schema_path;
    std::vector<std::string> data_paths;
    std::string model_path;
    std::string value;
    RescoreOptions options;
    ScoreOptions score;
    bool have_threshold = false;
    bool format_given = false;
    std::string out_path;
    PairMode mode = PairMode::kAll;
    bool mode_given = false;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--mode") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (!ParseMode(value, &mode, err)) return 1;
            mode_given = true;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--spill") {
            if (!TakeValue(args, &i, &options.spill_dir, err)) return 1;
        } else if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.threshold = std::stod(value);
            have_threshold = true;
        } else if (args[i] == "--probability") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            const double probability = std::stod(value);
            if (probability <= 0.0 || probability >= 1.0) {
                err << "cpplink rescore: --probability wants a value in (0, 1)\n";
                return 1;
            }
            score.threshold = WeightForProbability(probability);
            have_threshold = true;
        } else if (args[i] == "--uninformative-nulls") {
            score.uninformative_nulls = true;
        } else if (args[i] == "--uninformative-null") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.uninformative_null_comparisons.push_back(value);
        } else if (args[i] == "--format") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            if (value == "bin") {
                options.format = EdgeFormat::kBinary;
            } else if (value == "csv") {
                options.format = EdgeFormat::kCsv;
            } else {
                err << "cpplink rescore: --format wants bin or csv\n";
                return 1;
            }
            format_given = true;
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--limit") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.max_edges = std::stoull(value);
        } else if (args[i] == "--tf-damping") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.tf_damping = std::stod(value);
        } else if (args[i] == "--no-bounds") {
            score.use_bounds = false;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink rescore: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || model_path.empty() ||
        options.spill_dir.empty() || out_path.empty()) {
        err << "cpplink rescore: --schema <schema.json>, --model <model.json>, "
               "--spill <dir>, --out <dir|file.csv|file.parquet> and a parquet "
               "file are required\n";
        return 1;
    }
    if (!ResolveEdgeOutput("rescore", out_path, format_given, &options.out_dir,
                           &options.merge_path, err)) {
        return 1;
    }
    if (!have_threshold) {
        err << "cpplink rescore: give a --threshold in bits or a --probability\n";
        return 1;
    }

    Model model;
    std::string error;
    if (!LoadModel(model_path, &model, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }

    Schema schema;
    std::unique_ptr<RecordStore> store;
    BlockingPlan plan;
    if (!LoadForBlocking(schema_path, data_paths,
                         DefaultMode(mode_given, mode, data_paths.size()), &schema,
                         &store, &plan, err)) {
        return 1;
    }
    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, *store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    Scorer scorer;
    if (!scorer.Bind(model, comparisons, *store, score, &error)) {
        err << "cpplink rescore: " << error << "\n";
        return 1;
    }

    RescoreReport report;
    if (!Rescore(*store, comparisons, scorer, options, &report, &error)) {
        err << error << "\n";
        return 1;
    }
    PrintRescoreReport(report, scorer, out);
    return 0;
}

int RunGenSample(const std::vector<std::string>& args, std::ostream& out,
                 std::ostream& err) {
    SampleOptions options;
    std::string out_path;
    std::string value;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--out") {
            if (!TakeValue(args, &i, &out_path, err)) return 1;
        } else if (args[i] == "--rows") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.rows = std::stoull(value);
        } else if (args[i] == "--seed") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.seed = std::stoull(value);
        } else if (args[i] == "--duplicate-rate") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.duplicate_rate = std::stod(value);
        } else if (args[i] == "--out-b") {
            // Repeatable: each names one more file the planted duplicates are
            // spread across, so three of them make a four-way link fixture.
            std::string link_path;
            if (!TakeValue(args, &i, &link_path, err)) return 1;
            options.link_paths.push_back(link_path);
        } else if (args[i] == "--truth") {
            if (!TakeValue(args, &i, &options.truth_path, err)) return 1;
        } else {
            err << "cpplink gen-sample: unknown option '" << args[i] << "'\n";
            return 1;
        }
    }
    if (out_path.empty()) {
        err << "cpplink gen-sample: --out <file.parquet> is required\n";
        return 1;
    }

    std::string error;
    if (!WriteSampleParquet(out_path, options, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    out << "Wrote " << options.rows << " rows to " << out_path << "\n";
    if (!options.truth_path.empty()) {
        out << "Planted duplicate pairs listed in " << options.truth_path << "\n";
    }
    return 0;
}

// Top-k retrieval over the match weight. There is no blocking here and no plan:
// the query is compared against every record, which is affordable because the
// comparison is a table lookup per column rather than a string metric per row.
int RunSearch(const std::vector<std::string>& args, std::ostream& out,
              std::ostream& err) {
    std::string schema_path;
    std::string model_path;
    std::string cluster_path;
    std::vector<std::string> data_paths;
    QueryRecord query;
    SearchOptions options;
    ScoreOptions score;
    std::string value;
    bool explain = false;
    bool as_json = false;
    bool expected_given = false;
    double expected = 0.0;
    bool fuzzy_tf = false;
    BallOptions ball;
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "--schema") {
            if (!TakeValue(args, &i, &schema_path, err)) return 1;
        } else if (args[i] == "--model") {
            if (!TakeValue(args, &i, &model_path, err)) return 1;
        } else if (args[i] == "--field") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            QueryField field;
            std::string error;
            if (!ParseQueryField(value, &field, &error)) {
                err << "cpplink search: " << error << "\n";
                return 1;
            }
            query.fields.push_back(field);
        } else if (args[i] == "-k" || args[i] == "--top") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.k = std::stoull(value);
        } else if (args[i] == "--threshold") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threshold = std::stod(value);
        } else if (args[i] == "--threads") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.threads = static_cast<unsigned>(std::stoul(value));
        } else if (args[i] == "--expected-matches") {
            // How many records of the person asked about the store is expected to
            // hold. It becomes bits once the record count is known.
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.override_prior = true;
            expected_given = true;
            expected = std::stod(value);
        } else if (args[i] == "--prior-weight") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            options.override_prior = true;
            expected_given = false;
            options.prior_weight = std::stod(value);
        } else if (args[i] == "--tf-damping") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.tf_damping = std::stod(value);
        } else if (args[i] == "--fuzzy-tf") {
            fuzzy_tf = true;
        } else if (args[i] == "--ball-budget") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            ball.budget = std::stoull(value);
        } else if (args[i] == "--no-interactions") {
            score.use_interactions = false;
        } else if (args[i] == "--uninformative-nulls") {
            score.uninformative_nulls = true;
        } else if (args[i] == "--uninformative-null") {
            if (!TakeValue(args, &i, &value, err)) return 1;
            score.uninformative_null_comparisons.push_back(value);
        } else if (args[i] == "--clusters") {
            if (!TakeValue(args, &i, &cluster_path, err)) return 1;
        } else if (args[i] == "--explain") {
            explain = true;
        } else if (args[i] == "--json") {
            as_json = true;
        } else if (!args[i].empty() && args[i][0] == '-') {
            err << "cpplink search: unknown option '" << args[i] << "'\n";
            return 1;
        } else {
            data_paths.push_back(args[i]);
        }
    }
    if (schema_path.empty() || data_paths.empty() || model_path.empty()) {
        err << "cpplink search: --schema <schema.json>, --model <model.json> and a "
               "parquet file are required\n";
        return 1;
    }
    if (query.fields.empty()) {
        err << "cpplink search: give at least one --field <column>=<value>\n";
        return 1;
    }
    Schema schema;
    std::string error;
    if (!LoadSchemaFor(schema_path, data_paths, &schema, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    if (schema.comparisons.empty()) {
        err << "cpplink search: the schema declares no \"comparisons\"\n";
        return 1;
    }
    RecordStore store(schema);
    if (!LoadParquetFiles(data_paths, schema, &store, nullptr, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    ComparisonSet comparisons;
    if (!comparisons.Bind(schema, store, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    Model model;
    if (!LoadModel(model_path, &model, &error)) {
        err << "cpplink: " << error << "\n";
        return 1;
    }
    // In JSON mode `out` carries nothing but the object, so the ball-table
    // report goes to `err`, as `explain` does it. Only the comparisons the query
    // names get a table: the rest are their null level on every row.
    BallTables balls;
    if (fuzzy_tf) {
        const std::vector<bool> named = ComparisonsNamedBy(schema, query);
        BuildBallTables(comparisons, store, ball, &balls, as_json ? err : out, &named);
    }
    Scorer scorer;
    if (!scorer.Bind(model, comparisons, store, score, &error,
                     fuzzy_tf ? &balls : nullptr)) {
        err << "cpplink search: " << error << "\n";
        return 1;
    }

    Searcher searcher;
    if (!searcher.Bind(&store, &comparisons, &scorer, &error)) {
        err << "cpplink search: " << error << "\n";
        return 1;
    }
    if (expected_given) {
        options.prior_weight = PriorWeightForExpected(expected, store.NumRecords());
    }
    SearchReport report;
    if (!searcher.Search(query, options, &report, &error)) {
        err << "cpplink search: " << error << "\n";
        return 1;
    }
    if (!cluster_path.empty() &&
        !GroupHitsByCluster(store, cluster_path, &report, &error)) {
        err << "cpplink search: " << error << "\n";
        return 1;
    }
    if (as_json) {
        out << SearchReportJson(report) << "\n";
        return 0;
    }
    PrintSearchReport(report, out);
    if (explain) {
        // The store row is the first side throughout, so a term-frequency move
        // reads the frequency of a value the table was built over.
        for (const SearchHit& hit : report.hits) {
            out << "\n";
            PrintPairWaterfall(store, comparisons, scorer, hit.row, searcher.QueryRow(),
                               out);
        }
    }
    return 0;
}

}  // namespace

int Run(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    if (args.empty()) {
        PrintUsage(out);
        return 0;
    }
    const std::string& first = args[0];
    if (first == "-h" || first == "--help") {
        PrintUsage(out);
        return 0;
    }
    if (first == "-v" || first == "--version") {
        out << kVersion << "\n";
        return 0;
    }

    const std::vector<std::string> rest(args.begin() + 1, args.end());
    if (first == "init") return RunInit(rest, out, err);
    if (first == "inspect") return RunInspect(rest, out, err);
    if (first == "profile") return RunProfile(rest, out, err);
    if (first == "levels") return RunLevels(rest, out, err);
    if (first == "simplify") return RunSimplify(rest, out, err);
    if (first == "explain") return RunExplain(rest, out, err);
    if (first == "explain-blocking") return RunExplainBlocking(rest, out, err);
    if (first == "recall") return RunRecall(rest, out, err);
    if (first == "estimate") return RunEstimate(rest, out, err);
    if (first == "completeness") return RunCompleteness(rest, out, err);
    if (first == "predict") return RunPredict(rest, out, err);
    if (first == "rescore") return RunRescore(rest, out, err);
    if (first == "cluster") return RunCluster(rest, out, err);
    if (first == "merge-predictions") return RunMergeEdges(rest, out, err);
    if (first == "search") return RunSearch(rest, out, err);
    if (first == "gen-sample") return RunGenSample(rest, out, err);

    err << "cpplink: unknown command '" << first << "'\n";
    PrintUsage(err);
    return 1;
}

}  // namespace cpplink
