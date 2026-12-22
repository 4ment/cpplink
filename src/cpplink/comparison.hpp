// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "cpplink/record_store.hpp"
#include "cpplink/schema.hpp"
#include "cpplink/signature.hpp"

namespace cpplink {

// A comparison bound to a loaded store. Column pointers are resolved once here so
// that evaluating a pair costs no variant lookup and no virtual call: the loop runs
// billions of times and this is where that budget is spent or wasted.
struct BoundComparison {
    const ComparisonSpec* spec = nullptr;
    uint8_t bits = 0;
    uint8_t shift = 0;

    // The first string column the comparison names, which is the one every
    // consumer wanting "the column" -- the term-frequency adjustment, the
    // dictionary self-join, the explain report -- reads.
    const StringColumn* strings = nullptr;
    const DateColumn* dates = nullptr;
    const BooleanColumn* booleans = nullptr;
    const StringListColumn* lists = nullptr;
    const DoubleColumn* numbers = nullptr;   // also latitude for a geo comparison
    const DoubleColumn* numbers2 = nullptr;  // longitude
    // Present only when this comparison has a fuzzy string level, which is the
    // only place the signatures pay for themselves.
    const SignatureTable* signatures = nullptr;
    // The same thing over the list column's own dictionary, for the pairwise
    // levels. It is worth more here than anywhere else: a pairwise level runs
    // |a| x |b| metric evaluations where a scalar level runs one, so the pair of
    // popcounts that rejects an element pair is paid back that many times over.
    const SignatureTable* list_signatures = nullptr;
    // Present only when this comparison has one of the membership levels. Indexed
    // by a
    // value id of `strings`, holding the id the same text has in `lists`'s own
    // dictionary, or kNullId where the list column never saw that text. Dense
    // ids are per column, so "is this first name one of those nicknames" is an
    // integer question only once the two dictionaries have been aligned, and
    // aligning them once at bind time is what keeps the pair path integer-only.
    const uint32_t* alias_ids = nullptr;
    uint32_t alias_size = 0;
    // Present only when this comparison has a partial_date level. Each holds the
    // date parsed once per distinct value of one dictionary: year, month and day
    // packed as `year << 9 | month << 5 | day`, with 0 for a part that is
    // unknown. A year is never unknown, so a packed date is never 0, and 0 marks
    // a value adopted after the bind that is not a date at all. `partial_dates`
    // is indexed by a value id of `strings`, `list_partial_dates` by one of
    // `lists`; a date beside its aliases has both, and a row's dates are then
    // its scalar and its cell together.
    const uint32_t* partial_dates = nullptr;
    const uint32_t* list_partial_dates = nullptr;
    // Every string column the comparison names, in the schema's order, each with
    // its signature table where a fuzzy level reads it. A string level reads the
    // slot its `LevelSpec::column` indexes, so a comparison over an address and
    // its username holds two and every other comparison holds at most one, with
    // `strings` and `signatures` above being the first of them.
    struct StringSlot {
        const StringColumn* strings = nullptr;
        const SignatureTable* signatures = nullptr;
    };
    std::vector<StringSlot> slots;
    // A ladder is a run of consecutive levels of one fuzzy string type over one
    // slot, `jaro_winkler >= 0.92` above `jaro_winkler >= 0.85`, and its rungs
    // are one metric asked several questions. `run_end[i]` is one past the last
    // level of the run that level i starts, which is i + 1 for a level that starts
    // none, and `run_screen[i]` is the loosest threshold in it: the metric is run
    // once, screened there, and every rung is read off the one value.
    std::vector<uint8_t> run_end;
    std::vector<double> run_screen;
};

class ComparisonSet {
   public:
    // Resolves every comparison in the schema against the loaded store.
    //
    // `use_signatures` exists so a test can run the same data with the filter off
    // and compare the patterns: the filter is only admissible if it changes
    // nothing, and that has to be checked rather than argued. `use_ladders` is the
    // same switch for evaluating a run of fuzzy levels with one metric call.
    bool Bind(const Schema& schema, const RecordStore& store, std::string* error,
              bool use_signatures = true, bool use_ladders = true);

    // The packed agreement pattern for a pair. This is the hot path.
    uint32_t Evaluate(uint64_t a, uint64_t b) const;

    // The level index one comparison assigns to a pair.
    uint8_t EvaluateOne(size_t comparison, uint64_t a, uint64_t b) const;

    // Reads a level index back out of a packed pattern.
    uint8_t LevelOf(uint32_t gamma, size_t comparison) const;

    // The level two *values* of a single-column string comparison land on,
    // counting only the levels a pair of present values can reach: the null level
    // is not one of them. This is the same predicate the pair path runs, reached
    // through value ids rather than rows, which is what lets the dictionary be
    // self-joined once instead of the pair stream being walked again.
    uint8_t LevelForValues(size_t comparison, uint32_t left, uint32_t right) const;

    // Whether one string level fires for two values of the column *that level*
    // reads. `LevelForValues` answers for a whole comparison and so cannot serve
    // one whose levels read different columns -- an address against its username
    // is the shape -- because the two ids it is given belong to one dictionary.
    // Asked a level at a time, the question is well posed again, and a search
    // tabulates such a comparison as one table per level. False for the null and
    // else levels, which are not a value's business.
    bool StringLevelForValues(size_t comparison, size_t level, uint32_t left,
                              uint32_t right) const;

    // Whether a level could fire for this pair, decided without evaluating one
    // string metric: exact for the cheap level types, and the signature bounds
    // for the fuzzy ones. False means "certainly not"; true means "maybe".
    //
    // It is never false where `LevelFires` would be true, which is what lets a
    // caller bound the whole pair's weight before comparing any of it.
    bool LevelPossible(size_t comparison, size_t level, uint64_t a, uint64_t b) const;

    // Whether the comparison has no value to read on this row. Estimation counts
    // these once over the data, which makes the null level's u exact rather than
    // sampled.
    bool IsNullValue(size_t comparison, uint64_t row) const;

    // Brings every per-value table this set holds to the size of the dictionary
    // it was built from.
    //
    // A signature table is indexed by value id, so a dictionary that has grown
    // past it would be read off the end. Nothing in a run grows one: this exists
    // for the search path, where a query carries values the store never saw and
    // adopts them into the column's dictionary for the length of the query. The
    // membership levels' alias map needs no such call, because it is consulted
    // only below the `alias_size` it was built at, and a value the map does not
    // reach simply has no alias -- which is what a value the list column never
    // held would get anyway.
    void ResizeTables();

    size_t Size() const { return bound_.size(); }
    const BoundComparison& at(size_t index) const { return bound_[index]; }
    uint8_t Width() const { return width_; }
    // Resident bytes of the per-value signature tables.
    uint64_t SignatureBytes() const;

   private:
    static bool IsNull(const BoundComparison& comparison, uint64_t row);
    bool LevelFires(const BoundComparison& comparison, size_t index, uint64_t a,
                    uint64_t b) const;
    bool LevelMaybe(const BoundComparison& comparison, size_t index, uint64_t a,
                    uint64_t b) const;
    // The string levels, over value ids. LevelFires routes its string cases here
    // so that the pair path and the dictionary self-join cannot drift apart.
    static bool StringLevelFires(const LevelSpec& level, uint32_t left, uint32_t right);
    // The fuzzy string levels [first, end) -- a run of one type over one slot, as
    // Bind recorded it in `run_end` -- over value ids, returning the first that
    // fires or `end` where none does. The metric runs at most once, screened at
    // the run's loosest threshold, and each rung keeps its own signature and
    // length bounds, so the verdict per rung is the one it gives evaluated alone.
    static uint8_t StringRunLevel(const BoundComparison& comparison, size_t first,
                                  size_t end, uint32_t left, uint32_t right);
    // The pairwise levels: whether any element of one row's list is within the
    // level's threshold of any element of the other's.
    //
    // `bounds_only` stops at the signature bound instead of running the metric,
    // which is what `LevelMaybe` needs and is admissible for the same reason the
    // scalar filter is. One walk serves both so the bound and the predicate
    // cannot come to disagree about which element pairs they consider.
    static bool ClosestPairFires(const BoundComparison& comparison,
                                 const LevelSpec& level, uint64_t a, uint64_t b,
                                 bool bounds_only);
    // The fuzzy membership levels, in both directions like the exact one: whether
    // either row's value is within the level's threshold of an element of the
    // other row's list. `bounds_only` means the same thing it does above.
    static bool NearListFires(const BoundComparison& comparison, const LevelSpec& level,
                              uint64_t a, uint64_t b, bool bounds_only);
    // One direction of it: `value`, of the scalar column's dictionary, against
    // every element of `row`'s list.
    static bool NearCell(const BoundComparison& comparison, const LevelSpec& level,
                         uint32_t value, uint64_t row, bool bounds_only);
    // A partial_date level: whether some date of one row and some date of the
    // other answer the level's question, each pair read whole.
    static bool PartialDateFires(const BoundComparison& comparison,
                                 const LevelSpec& level, uint64_t a, uint64_t b);

    std::vector<BoundComparison> bound_;
    // unique_ptr so the tables keep their address as the vector grows, and so a
    // ComparisonSet cannot be copied into one whose comparisons point at another's
    // tables.
    std::vector<std::unique_ptr<SignatureTable>> tables_;
    // The dictionary each table was built from, in the same order, so a table
    // can be brought back to its dictionary's size without asking the caller
    // which one it belongs to.
    std::vector<const Dictionary*> table_dicts_;
    // One per list_contains comparison, addressed through BoundComparison. Held
    // by pointer for the same reason the signature tables are: the vector may
    // grow, and a BoundComparison holds the data() of one of these.
    std::vector<std::unique_ptr<std::vector<uint32_t>>> alias_maps_;
    // One per column of dates a partial_date comparison reads, held by pointer
    // for the same reason, with the dictionary each was parsed from so
    // ResizeTables can extend it.
    std::vector<std::unique_ptr<std::vector<uint32_t>>> date_tables_;
    std::vector<const Dictionary*> date_dicts_;
    // The store's input boundaries, for the one level that reads which side of a
    // link a row is on. Empty for a single input, as in the store.
    std::vector<uint64_t> dataset_starts_;
    size_t DatasetOf(uint64_t row) const {
        if (dataset_starts_.size() < 3) return 0;
        size_t dataset = 0;
        while (row >= dataset_starts_[dataset + 1]) ++dataset;
        return dataset;
    }
    uint8_t width_ = 0;
};

}  // namespace cpplink
