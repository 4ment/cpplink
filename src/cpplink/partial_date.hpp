// Copyright 2026 Mathieu Fourment
// SPDX-License-Identifier: MIT

#pragma once

#include <cstdint>

#include "cpplink/schema.hpp"

namespace cpplink {

// A date with unknown parts, packed as `year << 9 | month << 5 | day` with 0 for a
// part that is unknown. A year is never unknown, so 0 is not a date.
constexpr uint32_t DateYear(uint32_t date) { return date >> 9u; }
constexpr uint32_t DateMonth(uint32_t date) { return (date >> 5u) & 15u; }
constexpr uint32_t DateDay(uint32_t date) { return date & 31u; }
constexpr bool DateComplete(uint32_t date) {
    return DateMonth(date) != 0 && DateDay(date) != 0;
}

// The eight digits of DDMMYYYY, four bits each, so that one wrong digit is one
// nonzero nibble of an exclusive or.
constexpr uint32_t DateDigits(uint32_t date) {
    const uint32_t day = DateDay(date);
    const uint32_t month = DateMonth(date);
    const uint32_t year = DateYear(date);
    return ((day / 10) << 28u) | ((day % 10) << 24u) | ((month / 10) << 20u) |
           ((month % 10) << 16u) | ((year / 1000) << 12u) | ((year / 100 % 10) << 8u) |
           ((year / 10 % 10) << 4u) | (year % 10);
}

// Whether two complete, different dates are one keying error apart as they were
// written, DDMMYYYY: one digit wrong, two adjacent digits swapped, or the day and
// month swapped whole. The digits are rebuilt from the parts, which hold exactly
// what the eight characters did.
inline bool OneKeyingError(uint32_t left, uint32_t right) {
    if (DateYear(left) == DateYear(right) && DateDay(left) == DateMonth(right) &&
        DateMonth(left) == DateDay(right)) {
        return true;
    }
    // The day and the year are never side by side, so a keying error cannot have
    // touched both. Nearly every unrelated pair of dates stops here.
    if (DateYear(left) != DateYear(right) && DateDay(left) != DateDay(right)) {
        return false;
    }
    auto digits = [](uint32_t date, char* out) {
        const uint32_t day = DateDay(date);
        const uint32_t month = DateMonth(date);
        const uint32_t year = DateYear(date);
        out[0] = static_cast<char>(day / 10);
        out[1] = static_cast<char>(day % 10);
        out[2] = static_cast<char>(month / 10);
        out[3] = static_cast<char>(month % 10);
        out[4] = static_cast<char>(year / 1000);
        out[5] = static_cast<char>(year / 100 % 10);
        out[6] = static_cast<char>(year / 10 % 10);
        out[7] = static_cast<char>(year % 10);
    };
    char x[8];
    char y[8];
    digits(left, x);
    digits(right, y);
    int first = -1;
    int differing = 0;
    for (int i = 0; i < 8; ++i) {
        if (x[i] != y[i]) {
            if (first < 0) first = i;
            ++differing;
        }
    }
    if (differing == 1) return true;
    return differing == 2 && first < 7 && x[first] != x[first + 1] &&
           x[first] == y[first + 1] && x[first + 1] == y[first];
}

// The partial_date question for one pair of dates. An unknown part never
// disagrees; two dates that are not both complete can only be compatible, so two
// records that both say "1978" share a year and are never a full match.
inline bool PartialDatesMatch(DateMatch match, uint32_t left, uint32_t right) {
    if (left == 0 || right == 0) return false;
    const bool complete = DateComplete(left) && DateComplete(right);
    switch (match) {
        case DateMatch::kFull:
            return complete && left == right;
        case DateMatch::kTypo:
            return complete && left != right && OneKeyingError(left, right);
        case DateMatch::kCompatibleMonth:
        case DateMatch::kCompatibleYear: {
            if (complete || DateYear(left) != DateYear(right)) return false;
            const uint32_t month_l = DateMonth(left);
            const uint32_t month_r = DateMonth(right);
            const uint32_t day_l = DateDay(left);
            const uint32_t day_r = DateDay(right);
            if (month_l != 0 && month_r != 0 && month_l != month_r) return false;
            if (day_l != 0 && day_r != 0 && day_l != day_r) return false;
            if (match == DateMatch::kCompatibleMonth) {
                return month_l != 0 && month_r != 0;
            }
            return true;
        }
    }
    return false;
}

// Every question `PartialDatesMatch` answers about one pair of dates, as a bit per
// `DateMatch`. At most one of `full`, `typo` and the compatible pair is set, and
// `compatible_month` is never set without `compatible_year`.
constexpr uint8_t DateMatchBit(DateMatch match) {
    return static_cast<uint8_t>(1u << static_cast<unsigned>(match));
}

inline uint8_t PartialDateMatches(uint32_t left, uint32_t right) {
    if (left == 0 || right == 0) return 0;
    if (DateComplete(left) && DateComplete(right)) {
        if (left == right) return DateMatchBit(DateMatch::kFull);
        return OneKeyingError(left, right) ? DateMatchBit(DateMatch::kTypo) : 0;
    }
    if (!PartialDatesMatch(DateMatch::kCompatibleYear, left, right)) return 0;
    uint8_t found = DateMatchBit(DateMatch::kCompatibleYear);
    if (DateMonth(left) != 0 && DateMonth(right) != 0) {
        found = static_cast<uint8_t>(found | DateMatchBit(DateMatch::kCompatibleMonth));
    }
    return found;
}

}  // namespace cpplink
