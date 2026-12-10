// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace cpplink {

// How a column is stored, which decides what can be asked of it later.
enum class ColumnType {
    kString,      // interned to a dense uint32 id
    kStringList,  // CSR of interned ids, sorted and deduplicated per row
    kDate,        // days since 1970-01-01
    kDouble,      // stored as-is; neither interned nor counted
    kBoolean,     // one byte per row, counted: two values and a null
};

const char* ColumnTypeName(ColumnType type);
bool ParseColumnType(const std::string& name, ColumnType* type);

// Term frequencies are kept only where exact agreement on a value is a discrete
// event worth counting. Two doubles agreeing to the last bit says nothing useful,
// so kDouble carries no counts and cannot drive rare-value blocking. A boolean is
// the smallest countable column there is: agreeing on the value one row in a
// hundred carries is evidence, agreeing on the other is nearly none, and the two
// counts are what price the difference.
bool HasTermFrequencies(ColumnType type);

// A value transform applied at load to build a derived column. Each has an input
// type and an output type, so a chain of them type-checks like a pipeline and the
// derived column's type is decided by the last one rather than declared.
enum class Transform {
    kNormalize,      // lowercase, and every byte that is not alphanumeric a space
    kSortedTokens,   // whitespace-separated tokens, sorted and rejoined
    kSoundex,        // the four-character American Soundex key
    kYear,           // a date's year
    kMonth,          // its month, zero-padded
    kDay,            // its day of the month, zero-padded
    kYearMonth,      // its year and month, as "1987-03"
    kEmailUsername,  // the part before the first "@", or the whole value without one
    kEmailDomain,    // the part after the last "@"; nothing without one
};

const char* TransformName(Transform transform);
bool ParseTransform(const std::string& name, Transform* transform);
ColumnType TransformInput(Transform transform);
ColumnType TransformOutput(Transform transform);

// A column computed at load from another column rather than read from the file.
//
// Interning is what makes this the cheap end of feature engineering: the
// transform runs once per distinct value of the source dictionary rather than
// once per row, so a phonetic key over 20M records costs one pass over 658k
// surnames and a gather. What it buys is an exact level -- an integer equality --
// sitting between the exact and the fuzzy level of the column it came from, and a
// blocking source that is EM-safe by the same single-column argument every other
// source here is.
//
// A derivation is a functional dependency the schema declares, which is why
// `SameSource` exists. The estimate's tie hold-out and the profile's anchor
// sessions have to treat a derived column and its source as one piece of
// evidence, and here that is knowledge rather than something a pairwise pass must
// rediscover from the rows and may refuse to.
struct DeriveSpec {
    std::string from;
    std::vector<Transform> transforms;  // applied in order

    std::string Describe() const;
};

struct ColumnSpec {
    std::string name;
    ColumnType type = ColumnType::kString;
    // Whether the schema said what the type is. A parquet file already knows,
    // so a column that says nothing takes its type from the file at load, and
    // until then it reads as a string, which is what every in-memory fixture
    // and every file the schema was written against holds.
    bool type_declared = false;
    DeriveSpec derive;  // an empty transform list means the column is read
    // Columns this one was computed from *outside* cpplink: a blocking key
    // written into the file by whatever prepared it, such as a memo prefix or
    // a rounded amount beside its week. The values are read from the file like
    // any column's; what the declaration carries is the functional dependency,
    // so `SameSource` ties the key to what it came from and a session blocked on
    // it holds those comparisons out. Without it the tie has to be found from
    // the rows, and a composite key is exactly the shape that pass cannot see.
    std::vector<std::string> derived_from;

    bool IsDerived() const { return !derive.transforms.empty(); }
    // Every column this one is a function of, declared either way.
    std::vector<std::string> Sources() const {
        std::vector<std::string> sources = derived_from;
        if (IsDerived()) sources.push_back(derive.from);
        return sources;
    }
};

// What a comparison level tests. Levels are evaluated top-down, first hit wins,
// so ordering is the model: put the strongest evidence first.
enum class LevelType {
    kNull,           // any of the comparison's columns is missing on either side
    kExact,          // interned id or value equality
    kLevenshtein,    // edit distance <= threshold
    kJaroWinkler,    // similarity >= threshold
    kDateWithin,     // |difference| <= threshold days
    kNumericWithin,  // |difference| <= threshold
    // |difference| / max(a, b) < threshold: splink's PercentageDifferenceLevel,
    // for an amount whose tolerance scales with its size. Strict, as splink's is.
    kPercentageWithin,
    kGeoWithin,     // great-circle distance <= threshold km
    kListOverlap,   // intersection size >= threshold
    kListJaccard,   // Jaccard similarity >= threshold
    kListContains,  // one row's scalar value is an element of the other's list
    // The two pairwise levels: the closest pair of elements over the cross
    // product of the two rows' lists, rather than the elements they share. A set
    // of email addresses agreeing up to a typo is evidence that an intersection
    // reads as no agreement at all, and the exact levels above are the special
    // case where the closest pair is a shared element.
    kListLevenshtein,  // some element pair is within threshold edits
    kListJaroWinkler,  // some element pair is at least this similar
    // The fuzzy half of kListContains, over the same two columns: one row's
    // scalar value against the elements of the other's list, in both directions.
    // It costs |a| + |b| metric evaluations where the pairwise levels above cost
    // |a| x |b|, because only one side of each comparison is a list.
    kContainsLevenshtein,  // some element is within threshold edits of the value
    kContainsJaroWinkler,  // some element is at least this similar to the value
    // A date of birth written as eight digits, DDMMYYYY, where a day or month of
    // 00 is unknown, over a string column or a list of such dates per record.
    // What it asks is set by `LevelSpec::date_match`, and it is answered by the
    // best single pair of dates, one from each record: the parts of one date are
    // never read against the parts of another, so two lists of aliases cannot
    // agree on a date neither record holds.
    kPartialDate,
    kElse,  // always fires; must be last
};

// What a partial_date level asks of a pair of dates. An unknown part is never a
// disagreement, and two dates that are both partial can only be compatible: two
// records both saying "1978" share a year, not a date.
enum class DateMatch : uint8_t {
    kFull,             // both complete and identical
    kTypo,             // both complete, one digit wrong, two adjacent swapped, or
                       // the day and month swapped
    kCompatibleMonth,  // one partial, every part known on both agrees, and the
                       // month is known on both
    kCompatibleYear,   // one partial and every part known on both agrees
};

const char* DateMatchName(DateMatch match);
bool ParseDateMatch(const std::string& name, DateMatch* match);

const char* LevelTypeName(LevelType type);
bool ParseLevelType(const std::string& name, LevelType* type);

// A level reads the comparison's columns. Where the comparison names several
// string columns, a single-column level reads the one `column` indexes -- the
// first by default -- which is what lets one comparison rank an exact match on a
// field above an exact match on a key derived from it and a fuzzy match on
// either below both, as splink's email comparison does over the address and its
// username. Levels are ordered evidence about one field, so that has to be one
// comparison and not several: split up, "the addresses agree" and "the usernames
// agree" would be counted as independent evidence about the same characters.
struct LevelSpec {
    LevelType type = LevelType::kElse;
    double threshold = 0.0;
    std::string label;          // defaults to a description of type and threshold
    uint8_t column = 0;         // index into the comparison's columns
    bool names_column = false;  // the schema chose `column` rather than defaulting
    // `"direction": "forward"` on a date_within: the later input's date is on or
    // after the earlier input's, within the threshold. A payment arrives after it
    // is sent, so a window either side would admit the half of the near-date
    // non-matches with the dates the wrong way round and halve the level's
    // evidence. The sides are the two inputs of a link, so the level needs two;
    // two rows of one input have no earlier side and read the window either way.
    bool directed = false;
    // `"informative": false` on a null level: score it 0 bits and read the
    // comparison's other levels given the field is present, which is what splink
    // means by `is_null_level`. Only a null level takes it.
    bool informative = true;
    // `"both": true` on a null level: it fires only where both rows lack the
    // field, and a plain null level must follow it to take the pairs where one
    // does. Where missingness belongs to the person (no licence, no email) the
    // two are opposite evidence, common among matches and rare among them, and
    // one level over either side charges a pair missing the field on both the
    // negative average of the two.
    bool both = false;
    // What a partial_date level asks. Only that level reads it.
    DateMatch date_match = DateMatch::kFull;

    std::string Describe() const;
};

// How a blocking source generates candidate pairs.
enum class SourceKind {
    kExactValue,           // every pair sharing a value
    kRareValue,            // pairs sharing a value seen at most max_frequency times
    kMinHash,              // MinHash LSH bands over character n-grams
    kSortedNeighbourhood,  // pairs within a window of a sorted order
    kAllPairs,             // every pair the mode admits: no blocking at all
};

const char* SourceKindName(SourceKind kind);
bool ParseSourceKind(const std::string& name, SourceKind* kind);

// A blocking source. Every source here selects on a single column, which is what
// makes it usable for estimating m: the selection event factors as a condition on
// that column, so the column is held fixed for the session and every other
// comparison stays identifiable. A source selecting on a whole record would not.
//
// `all_pairs` is the degenerate member and names no column: it selects on nothing,
// which factors on the empty column subset, so it holds nothing out and is the one
// source whose session estimates every m at once. It exists because on a small
// input blocking is a cost with no benefit -- in link mode especially, where the
// admissible space is the cross product rather than a triangle -- and because it
// is the reference a plan's pair completeness is measured against.
// What a source is for. Estimation and prediction already run over different
// unions -- a source that is not EM-safe feeds prediction alone -- and this is
// the declared form of the same split: a source blocked on a column to *learn*
// from, as splink's `estimate_parameters_using_expectation_maximisation(block_on(
// "amount"))` is, need not be one the run wants to score, and a source that is
// only worth scoring need not be one that conditions a session.
enum class SourceUse : uint8_t {
    kBoth = 0,
    kEstimate,  // sessions only; left out of the prediction plan
    kPredict,   // prediction only; never a session
};

const char* SourceUseName(SourceUse use);

struct BlockingSpec {
    SourceKind kind = SourceKind::kExactValue;
    std::string name;
    std::string column;
    SourceUse use = SourceUse::kBoth;
    uint32_t max_frequency = 100;  // kRareValue
    uint32_t window = 8;           // kSortedNeighbourhood
    uint32_t bands = 12;           // kMinHash
    uint32_t rows_per_band = 4;
    uint32_t ngram = 3;
    uint64_t seed = 1;

    std::string Describe() const;
};

// One comparison over one logical field, which may span more than one column:
// a coordinate pair is a single comparison over latitude and longitude, not two
// independent ones.
struct ComparisonSpec {
    std::string name;
    std::vector<std::string> columns;
    std::vector<LevelSpec> levels;
    bool term_frequency = false;  // read in a later phase; parsed here

    // Bits needed to hold a level index, and the offset into the packed gamma.
    uint8_t bits = 0;
    uint8_t shift = 0;
};

// The data description: what the columns are and how they are stored. How to
// compare them is a separate concern and is not read here.
struct Schema {
    std::string unique_id;  // optional; empty means the row index is the id
    std::vector<ColumnSpec> columns;
    std::vector<ComparisonSpec> comparisons;  // optional until phase 1 is used
    std::vector<BlockingSpec> blocking;       // optional until phase 2 is used

    const ColumnSpec* Find(const std::string& name) const;
    // The columns a file is actually read for: everything but the derived ones.
    bool IsDerived(const std::string& name) const;
    // Whether a column's type is settled before any file is opened: declared,
    // or derived from a column whose type is.
    bool TypeKnown(const ColumnSpec& spec) const;
    // Total packed width in bits. Must fit in a uint32.
    uint8_t GammaWidth() const;
};

// Whether two columns are one piece of evidence by construction: either derives
// from the other, or both derive from the same column, by a `derive` cpplink runs
// or a `derived_from` the file's preparer declares. Unlike containment or a
// u-side overlap this needs no rows to see and cannot be refused for want of
// them, which matters because a derived column's collision rate with its source
// is exactly the rate a file's own duplicates swamp.
bool SameSource(const Schema& schema, const std::string& a, const std::string& b);

// The schema with the sources one purpose does not use removed: prediction drops
// `"use": "estimate"` sources, estimation drops `"use": "predict"` ones. Every
// command building a plan goes through this, so a session-only source can never
// produce a candidate and a prediction-only source can never condition a session.
Schema SchemaForEstimation(const Schema& schema);
Schema SchemaForPrediction(const Schema& schema);

bool ParseSchema(const std::string& json_text, Schema* schema, std::string* error);

// The checks a column's type decides: which transforms a derivation may chain,
// which levels a comparison may apply, which columns a source may block on.
// ParseSchema runs them wherever the types are known, so a mistyped schema still
// fails before a file is opened; the loader runs them again over every column
// once the file has supplied the types the schema left to it. Also fills in the
// type of every derived column from its source's.
bool CheckTypes(Schema* schema, std::string* error);
bool LoadSchema(const std::string& path, Schema* schema, std::string* error);

}  // namespace cpplink
