// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#include "cpplink/recall.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "cpplink/format.hpp"

namespace cpplink {
namespace {

std::string Percent(uint64_t part, uint64_t whole) {
    if (whole == 0) return "-";
    char buffer[16];
    std::snprintf(buffer, sizeof(buffer), "%.2f%%",
                  100.0 * static_cast<double>(part) / static_cast<double>(whole));
    return buffer;
}

double Share(uint64_t part, double whole) {
    return whole > 0.0 ? static_cast<double>(part) / whole : 0.0;
}

// Pair quality runs from a few percent down to parts per million across the
// sources of one plan, so a fixed number of decimals either rounds the small
// values to zero or pads the large ones. Three significant digits keeps both.
std::string Significant(uint64_t part, double whole) {
    if (whole <= 0.0) return "-";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.3g%%", 100.0 * Share(part, whole));
    return buffer;
}

std::string Reduction(uint64_t candidates, double space) {
    if (space <= 0.0) return "-";
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.6f",
                  1.0 - static_cast<double>(candidates) / space);
    return buffer;
}

}  // namespace

bool LoadTruthPairs(const std::string& path, const RecordStore& store, TruthPairs* truth,
                    std::string* error) {
    std::ifstream in(path);
    if (!in) {
        *error = "cannot open truth file: " + path;
        return false;
    }
    const IdColumn& ids = store.ids();
    if (ids.offsets.empty()) {
        *error = "the schema has no unique_id, so truth pairs cannot be resolved";
        return false;
    }

    // One record the file asks for: the id it wrote, the dataset it qualified it
    // with or kAnyDataset, and what the pass over the id column found. An id can
    // be asked for under several qualifications (`a:5` and `b:5`, or `5` alone),
    // and each is its own slot under the bare id the column is scanned by.
    struct Slot {
        size_t dataset = kAnyDataset;
        uint32_t row = kNoRank;
        uint32_t matches = 0;
    };
    std::unordered_map<std::string, std::vector<Slot>> wanted;
    auto slot_for = [&](std::string_view text) -> std::pair<std::string, size_t> {
        size_t dataset = kAnyDataset;
        std::string_view id;
        store.SplitQualifiedId(text, &dataset, &id);
        std::vector<Slot>& slots = wanted[std::string(id)];
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].dataset == dataset) return {std::string(id), i};
        }
        Slot slot;
        slot.dataset = dataset;
        slots.push_back(slot);
        return {std::string(id), slots.size() - 1};
    };

    std::vector<std::pair<std::pair<std::string, size_t>, std::pair<std::string, size_t>>>
        named;
    std::string line;
    bool first = true;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        if (first) {
            first = false;
            if (line.rfind("id_a", 0) == 0) continue;  // header
        }
        const size_t comma = line.find(',');
        if (comma == std::string::npos) continue;
        std::string a = line.substr(0, comma);
        std::string b = line.substr(comma + 1);
        while (!b.empty() && (b.back() == '\r' || b.back() == '\n')) b.pop_back();
        named.emplace_back(slot_for(a), slot_for(b));
    }
    truth->lines = named.size();

    // One pass over the id column against the set of wanted ids, rather than an
    // index over every id. A slot counts every record that answers to it, so an
    // id two records share is seen as ambiguous rather than taken as the first.
    for (uint64_t row = 0; row < store.NumRecords(); ++row) {
        auto it = wanted.find(std::string(ids.Get(row)));
        if (it == wanted.end()) continue;
        for (Slot& slot : it->second) {
            if (slot.dataset != kAnyDataset && store.DatasetOf(row) != slot.dataset) {
                continue;
            }
            if (slot.matches++ == 0) slot.row = static_cast<uint32_t>(row);
        }
    }

    truth->rows.reserve(named.size());
    for (const auto& pair : named) {
        const Slot& a = wanted[pair.first.first][pair.first.second];
        const Slot& b = wanted[pair.second.first][pair.second.second];
        if (a.matches > 1 || b.matches > 1) {
            ++truth->ambiguous;
            ++truth->unresolved;
            continue;
        }
        if (a.matches == 0 || b.matches == 0 || a.row == b.row) {
            ++truth->unresolved;
            continue;
        }
        truth->rows.emplace_back(a.row, b.row);
    }
    return true;
}

RecallMetrics MeasureRecall(const BlockingPlan& plan, const RecordStore& store,
                            const TruthPairs& truth, bool count_union) {
    RecallMetrics metrics;
    metrics.truth_pairs = truth.rows.size();
    metrics.unresolved = truth.unresolved;
    metrics.ambiguous = truth.ambiguous;
    metrics.pair_space = store.PairSpace(plan.mode());

    // A link run scores only pairs that cross its inputs, so a known pair inside
    // one of them is not a miss -- it is out of scope, and counting it as a miss
    // would understate recall by however much of the truth file belongs to a
    // deduplication. `Produces` gates on the mode too, so such a pair is credited
    // to no source and only the denominator has to be corrected.
    if (plan.mode() == PairMode::kCrossDataset) {
        for (const auto& pair : truth.rows) {
            if (!plan.CrossDataset(pair.first, pair.second)) ++metrics.out_of_scope;
        }
        metrics.truth_pairs -= metrics.out_of_scope;
    }

    metrics.sources.resize(plan.Size());
    for (size_t s = 0; s < plan.Size(); ++s) {
        metrics.sources[s].name = plan.at(s).name;
        metrics.sources[s].candidate_pairs = plan.CountPairs(s);
        metrics.candidate_sum += metrics.sources[s].candidate_pairs;
    }

    // Attribution to the first source that produces a pair, which is also the
    // source that would emit it: later sources are only credited with what they
    // add, not with what they duplicate.
    for (const auto& pair : truth.rows) {
        bool any = false;
        for (size_t s = 0; s < plan.Size(); ++s) {
            if (!plan.Produces(s, pair.first, pair.second)) continue;
            ++metrics.sources[s].found;
            if (!any) ++metrics.sources[s].first_to;
            any = true;
        }
        if (any) ++metrics.union_found;
    }

    if (count_union) {
        metrics.candidate_union = plan.CountUnion();
        metrics.counted_union = true;
    }
    return metrics;
}

void PrintRecallReport(const RecallMetrics& metrics, std::ostream& out) {
    const uint64_t total = metrics.truth_pairs;
    out << "Known pairs  " << total << " resolved";
    if (metrics.unresolved > 0) {
        out << ", " << metrics.unresolved << " unresolved";
    }
    out << "\n";
    if (metrics.ambiguous > 0) {
        out << "             " << metrics.ambiguous
            << " of the unresolved name an id more than one record carries; write "
               "it as dataset:id\n";
    }
    if (metrics.out_of_scope > 0) {
        out << "             " << metrics.out_of_scope
            << " known pairs lie inside one input and are out of scope\n";
    }
    out << "Pairs unblocked  " << WithThousands(static_cast<uint64_t>(metrics.pair_space))
        << "\n\n";

    // Reduction ratio is a monotone function of the candidate count against a
    // constant pair space, so per source it ranks nothing the candidate column
    // does not already rank. It is reported once, for the plan.
    out << std::left << std::setw(26) << "Source" << std::right << std::setw(12)
        << "Found" << std::setw(8) << "PC" << std::setw(16) << "Candidates"
        << std::setw(10) << "PQ" << std::setw(12) << "First to" << std::setw(10)
        << "Marg PQ" << "\n";
    out << std::string(94, '-') << "\n";
    for (const SourceRecall& source : metrics.sources) {
        const auto cost = static_cast<double>(source.candidate_pairs);
        out << std::left << std::setw(26) << Truncate(source.name, 25) << std::right
            << std::setw(12) << WithThousands(source.found) << std::setw(8)
            << Percent(source.found, total) << std::setw(16)
            << WithThousands(source.candidate_pairs) << std::setw(10)
            << Significant(source.found, cost) << std::setw(12)
            << WithThousands(source.first_to) << std::setw(10)
            << Significant(source.first_to, cost) << "\n";
    }
    const uint64_t candidates = metrics.UnionCandidates();
    out << std::string(94, '-') << "\n";
    out << std::left << std::setw(26) << "Union" << std::right << std::setw(12)
        << WithThousands(metrics.union_found) << std::setw(8)
        << Percent(metrics.union_found, total) << std::setw(16)
        << WithThousands(candidates) << std::setw(10)
        << Significant(metrics.union_found, static_cast<double>(candidates)) << "\n";
    out << std::left << std::setw(26) << "Reduction ratio" << std::right << std::setw(12)
        << Reduction(candidates, metrics.pair_space) << "\n";

    out << "\nPC is pair completeness, the share of known pairs blocking reaches, and "
           "it caps\nthe pipeline's recall. PQ is pair quality, known pairs per "
           "candidate. RR is the\nshare of the unblocked pairs above that blocking "
           "removes. Candidate counts are\nexact and come from the term frequencies, "
           "so nothing here enumerates a pair.\n";
    if (!metrics.counted_union) {
        out << "\nThe union is priced by the sum over sources, which double-counts "
               "pairs two\nsources both produce: its PQ and RR are therefore lower "
               "bounds. Pass --count\nfor the deduplicated union, which enumerates.\n";
    }
    out << "\nMarg PQ prices a source by what it alone reaches, over what it costs. "
           "That is\nthe number to drop a source on: a source with high PC and low "
           "marginal PQ is\npaying for pairs an earlier source already produced. Its "
           "denominator is the\nsource's whole candidate count rather than its "
           "marginal one, so it too is a\nlower bound.\n";
    if (metrics.union_found < total) {
        out << "\n"
            << (total - metrics.union_found)
            << " known pairs are reachable by no source. No amount of scoring "
               "recovers\nthem: they are never generated as candidates.\n";
    }
}

void WriteRecallJson(const RecallMetrics& metrics, std::ostream& out) {
    nlohmann::json root;
    root["truth_pairs"] = metrics.truth_pairs;
    root["unresolved"] = metrics.unresolved;
    root["ambiguous"] = metrics.ambiguous;
    root["out_of_scope"] = metrics.out_of_scope;
    root["pair_space"] = metrics.pair_space;
    root["union_found"] = metrics.union_found;
    root["candidate_sum"] = metrics.candidate_sum;
    root["counted_union"] = metrics.counted_union;
    if (metrics.counted_union) root["candidate_union"] = metrics.candidate_union;
    root["candidates"] = metrics.UnionCandidates();
    root["pair_completeness"] =
        Share(metrics.union_found, static_cast<double>(metrics.truth_pairs));
    root["pair_quality"] =
        Share(metrics.union_found, static_cast<double>(metrics.UnionCandidates()));
    root["reduction_ratio"] =
        metrics.pair_space > 0.0
            ? 1.0 - static_cast<double>(metrics.UnionCandidates()) / metrics.pair_space
            : 0.0;

    root["sources"] = nlohmann::json::array();
    for (const SourceRecall& source : metrics.sources) {
        nlohmann::json item;
        item["name"] = source.name;
        item["found"] = source.found;
        item["first_to"] = source.first_to;
        item["candidate_pairs"] = source.candidate_pairs;
        item["pair_completeness"] =
            Share(source.found, static_cast<double>(metrics.truth_pairs));
        item["pair_quality"] =
            Share(source.found, static_cast<double>(source.candidate_pairs));
        item["marginal_pair_quality"] =
            Share(source.first_to, static_cast<double>(source.candidate_pairs));
        root["sources"].push_back(std::move(item));
    }
    out << root.dump(2) << "\n";
}

namespace {

// The key one value source would give a row, plus how many records share it.
// Returns false when the column is null on that row, which is the case that has
// to be told apart from "the values differ".
bool KeyAndFrequency(const BoundSource& source, uint64_t row, uint64_t* key,
                     uint32_t* frequency) {
    if (source.strings != nullptr) {
        const uint32_t id = source.strings->ids[row];
        if (id == kNullId) return false;
        *key = source.kind == SourceKind::kMinHash ? source.band_key[id] : id;
        *frequency = source.strings->tf[id];
        return true;
    }
    if (source.dates != nullptr) {
        const int32_t value = source.dates->values[row];
        if (value == kNullDate) return false;
        // Equality is all this needs, so the raw value serves as the key.
        *key = static_cast<uint64_t>(static_cast<int64_t>(value));
        *frequency =
            source.dates->tf[static_cast<size_t>(value - source.dates->tf_origin)];
        return true;
    }
    if (source.booleans != nullptr) {
        const int8_t value = source.booleans->values[row];
        if (value == kNullBoolean) return false;
        // 0 or 1 once the null is gone.
        const auto at = static_cast<uint8_t>(value);
        *key = at;
        *frequency = source.booleans->tf[at];
        return true;
    }
    return false;
}

MissReason Classify(const BlockingPlan& plan, size_t index, uint64_t a, uint64_t b,
                    uint64_t* gap_needed) {
    const BoundSource& source = plan.at(index);
    if (plan.Produces(index, a, b)) return MissReason::kProduced;

    if (source.kind == SourceKind::kSortedNeighbourhood) {
        const uint32_t rank_a = source.rank[a];
        const uint32_t rank_b = source.rank[b];
        if (rank_a == kNoRank || rank_b == kNoRank) return MissReason::kNull;
        *gap_needed = rank_a > rank_b ? rank_a - rank_b : rank_b - rank_a;
        return MissReason::kOutsideWindow;
    }

    uint64_t key_a = 0;
    uint64_t key_b = 0;
    uint32_t frequency_a = 0;
    uint32_t frequency_b = 0;
    if (!KeyAndFrequency(source, a, &key_a, &frequency_a) ||
        !KeyAndFrequency(source, b, &key_b, &frequency_b)) {
        return MissReason::kNull;
    }
    if (key_a != key_b) return MissReason::kDisagreed;
    // The values match, so the only thing left that can have excluded them is the
    // rare-value cap.
    return MissReason::kTooCommon;
}

}  // namespace

const char* MissReasonName(MissReason reason) {
    switch (reason) {
        case MissReason::kProduced:
            return "produced";
        case MissReason::kNull:
            return "null";
        case MissReason::kDisagreed:
            return "disagreed";
        case MissReason::kTooCommon:
            return "too common";
        case MissReason::kOutsideWindow:
            return "outside window";
    }
    return "?";
}

void DiagnoseMisses(const BlockingPlan& plan, const ComparisonSet& comparisons,
                    const TruthPairs& truth, MissReport* report) {
    constexpr size_t kReasons = 5;
    report->truth_pairs = truth.rows.size();
    report->reasons.assign(plan.Size(), std::vector<uint64_t>(kReasons, 0));

    report->agreement.clear();
    for (size_t c = 0; c < comparisons.Size(); ++c) {
        ColumnAgreement entry;
        entry.comparison = comparisons.at(c).spec->name;
        for (size_t f = 0; f < plan.Size() && !entry.blocked; ++f) {
            for (const std::string& column : comparisons.at(c).spec->columns) {
                if (plan.at(f).column == column) {
                    entry.blocked = true;
                    break;
                }
            }
        }
        report->agreement.push_back(std::move(entry));
    }

    std::vector<std::vector<uint64_t>> gaps(plan.Size());
    for (const auto& pair : truth.rows) {
        const uint32_t a = pair.first;
        const uint32_t b = pair.second;
        if (plan.ProducedByAny(a, b)) continue;
        ++report->missed;

        bool cap = false;
        bool window = false;
        for (size_t index = 0; index < plan.Size(); ++index) {
            uint64_t gap = 0;
            const MissReason reason = Classify(plan, index, a, b, &gap);
            ++report->reasons[index][static_cast<size_t>(reason)];
            if (reason == MissReason::kTooCommon) cap = true;
            if (reason == MissReason::kOutsideWindow) {
                gaps[index].push_back(gap);
                report->widest_window_needed =
                    std::max(report->widest_window_needed, gap);
                // Any window can be widened until it covers the file, so this only
                // counts as a fix while the widening stays within reason.
                if (gap <= plan.at(index).window * kPlausibleWindowFactor) window = true;
            }
        }
        // Cheapest fix first, and the three are exclusive so they sum to `missed`.
        if (cap) {
            ++report->fixable_by_cap;
            continue;
        }
        if (window) {
            ++report->fixable_by_window;
            continue;
        }
        ++report->unreachable;

        // Only the genuinely unreachable pairs are worth asking "what is left".
        bool anything = false;
        for (size_t c = 0; c < comparisons.Size(); ++c) {
            const uint8_t level = comparisons.EvaluateOne(c, a, b);
            const LevelType type = comparisons.at(c).spec->levels[level].type;
            if (type == LevelType::kExact) {
                ++report->agreement[c].exact;
                anything = true;
            } else if (type != LevelType::kNull && type != LevelType::kElse) {
                ++report->agreement[c].fuzzy;
                anything = true;
            }
        }
        if (!anything) {
            ++report->agreed_on_nothing;
            if (report->examples.size() < report->example_limit) {
                report->examples.emplace_back(a, b);
            }
        }
    }

    // What each plausible widening would actually buy, priced in candidate pairs.
    for (size_t index = 0; index < plan.Size(); ++index) {
        if (plan.at(index).kind != SourceKind::kSortedNeighbourhood) continue;
        const uint64_t rows = plan.at(index).order.size();
        const uint64_t current = plan.at(index).window;
        if (current == 0 || rows == 0) continue;
        for (const uint64_t factor :
             {uint64_t{2}, uint64_t{5}, uint64_t{10}, uint64_t{100}, uint64_t{1000}}) {
            const uint64_t window = std::min(current * factor, rows - 1);
            WindowGain gain;
            gain.source = plan.at(index).name;
            gain.window = window;
            for (const uint64_t gap : gaps[index]) {
                if (gap <= window) ++gain.recovered;
            }
            // Sum over start positions of min(window, rows - 1 - i).
            gain.candidate_pairs = rows > window
                                       ? rows * window - window * (window + 1) / 2
                                       : rows * (rows - 1) / 2;
            report->window_gains.push_back(std::move(gain));
            if (window >= rows - 1) break;
        }
    }
}

void PrintMissReport(const BlockingPlan& plan, const MissReport& report,
                     std::ostream& out) {
    out << "\nMissed " << report.missed << " of " << report.truth_pairs
        << " known pairs (" << Percent(report.missed, report.truth_pairs) << ")\n";
    if (report.missed == 0) return;

    out << "\nWhy each source missed them\n";
    out << std::left << std::setw(30) << "Source" << std::right << std::setw(12) << "null"
        << std::setw(12) << "disagreed" << std::setw(12) << "too common" << std::setw(16)
        << "outside window" << "\n";
    out << std::string(82, '-') << "\n";
    for (size_t index = 0; index < plan.Size(); ++index) {
        const auto& row = report.reasons[index];
        const bool window = plan.at(index).kind == SourceKind::kSortedNeighbourhood;
        out << std::left << std::setw(30) << Truncate(plan.at(index).name, 29)
            << std::right << std::setw(12) << row[static_cast<size_t>(MissReason::kNull)]
            << std::setw(12)
            << (window ? std::string("-")
                       : std::to_string(row[static_cast<size_t>(MissReason::kDisagreed)]))
            << std::setw(12)
            << (window ? std::string("-")
                       : std::to_string(row[static_cast<size_t>(MissReason::kTooCommon)]))
            << std::setw(16)
            << (window
                    ? std::to_string(row[static_cast<size_t>(MissReason::kOutsideWindow)])
                    : std::string("-"))
            << "\n";
    }
    out << std::string(82, '-') << "\n";

    out << "\nWhat would reach them\n";
    out << "  raising a frequency cap   " << std::setw(10) << report.fixable_by_cap
        << "  (" << Percent(report.fixable_by_cap, report.missed) << ")\n";
    out << "  widening a window         " << std::setw(10) << report.fixable_by_window
        << "  (" << Percent(report.fixable_by_window, report.missed) << ")  within "
        << kPlausibleWindowFactor << "x the current window\n";
    out << "  neither                   " << std::setw(10) << report.unreachable << "  ("
        << Percent(report.unreachable, report.missed)
        << ")  <- needs a signal the plan does not carry\n";

    if (!report.window_gains.empty()) {
        out << "\nWhat widening a window would buy, and cost\n";
        out << std::left << std::setw(30) << "Source" << std::right << std::setw(12)
            << "window" << std::setw(12) << "recovers" << std::setw(20)
            << "candidate pairs" << "\n";
        out << std::string(74, '-') << "\n";
        for (const WindowGain& gain : report.window_gains) {
            out << std::left << std::setw(30) << Truncate(gain.source, 29) << std::right
                << std::setw(12) << gain.window << std::setw(12) << gain.recovered
                << std::setw(20) << gain.candidate_pairs << "\n";
        }
        out << std::string(74, '-') << "\n";
        out << "  the widest gap any missed pair needs is " << report.widest_window_needed
            << "\n";
    }

    if (report.unreachable == 0) return;
    out << "\nOf those " << report.unreachable
        << ", what still agrees (a column agreeing here and not blocked on is "
           "free recall)\n";
    out << std::left << std::setw(22) << "Comparison" << std::right << std::setw(12)
        << "exact" << std::setw(10) << "share" << std::setw(12) << "fuzzy"
        << std::setw(10) << "share" << std::setw(12) << "blocked?" << "\n";
    out << std::string(78, '-') << "\n";
    for (const ColumnAgreement& entry : report.agreement) {
        if (entry.exact == 0 && entry.fuzzy == 0) continue;
        out << std::left << std::setw(22) << Truncate(entry.comparison, 21) << std::right
            << std::setw(12) << entry.exact << std::setw(10)
            << Percent(entry.exact, report.unreachable) << std::setw(12) << entry.fuzzy
            << std::setw(10) << Percent(entry.fuzzy, report.unreachable) << std::setw(12)
            << (entry.blocked ? "yes" : "no") << "\n";
    }
    out << std::string(78, '-') << "\n";
    out << "  agree on nothing at all   " << report.agreed_on_nothing << "  ("
        << Percent(report.agreed_on_nothing, report.unreachable)
        << ") -- no column-wise signal exists for these\n";
    if (!report.examples.empty()) {
        out << "\nSome of them, to check with `explain`:\n";
        for (const auto& pair : report.examples) {
            out << "  rows " << pair.first << "," << pair.second << "\n";
        }
    }
}

}  // namespace cpplink
