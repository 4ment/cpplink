# Copyright 2026 Mathieu Fourment
# SPDX-License-Identifier: MIT
"""A synthetic population of people known under several names.

Each person has a main identity (first name, surname, date of birth, postcode) and
may have others: the nicknames their first name carries, a second surname (a
maiden or married name), a second date of birth (a day and month swapped, or a
year off by one, which is how a wrong date usually enters a register). A record
is one sighting of a person: it presents *one* of those identities in its main
columns and lists *some* of the others in three alias columns, because the source
that wrote it knew only part of the story. Typos and missing values land on top.

So two records of one person may agree outright, may agree only because one's
main name is in the other's alias list, or may share nothing but a postcode. And
two different people may share a nickname (`ted` is both an `edward` and a
`theodore`), which is the case where membership is right and intersection of
the alias lists is wrong.

Writes into the output directory:

  alias.parquet        unique_id, first_name, surname, dob, postcode and the
                       three alias lists; no entity column
  alias.entities.csv   unique_id,entity, for the scorer
  alias.truth.csv      id_a,id_b, every within-entity pair, for `recall`

With --register it also writes the same sightings as a wider register:

  register.parquet     the names, a DDMMYYYY birth date with unknown parts, sex,
                       driver licence, email and postcode, every one of them
                       beside its own alias list; birth_dates holds the date and
                       its aliases together, which is what partial_date reads

That file has the same ids, so the entities and truth files serve both. It is read
with register_schema.json, and it carries the shapes that are awkward to process:
placeholder values shared by many records, a few people with dozens of names, and
fields that a person does not have at all.

Everything is drawn from one seed, so a run is reproducible to the byte. The
register's extra fields come from a stream of their own, so asking for them does
not change alias.parquet.
"""

import argparse
import csv
import datetime
import itertools
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# Real English nicknames, including the collisions that make the problem hard:
# `ted`, `kit`, `sandy`, `pat` and `al` each belong to more than one name.
NICKNAMES = {
    "william": ["bill", "will", "billy", "liam"],
    "robert": ["bob", "rob", "bobby", "bert"],
    "richard": ["dick", "rick", "rich"],
    "elizabeth": ["liz", "beth", "betty", "eliza"],
    "margaret": ["maggie", "peggy", "meg"],
    "katherine": ["kate", "kathy", "kit"],
    "james": ["jim", "jimmy", "jamie"],
    "john": ["jack", "johnny"],
    "edward": ["ed", "ted", "eddie"],
    "theodore": ["ted", "theo"],
    "thomas": ["tom", "tommy"],
    "charles": ["charlie", "chuck"],
    "michael": ["mike", "mick"],
    "anthony": ["tony"],
    "joseph": ["joe", "joey"],
    "daniel": ["dan", "danny"],
    "alexander": ["alex", "sandy", "al"],
    "alexandra": ["alex", "sandy", "lexi"],
    "albert": ["al", "bert"],
    "christopher": ["chris", "kit"],
    "christine": ["chris", "tina"],
    "patricia": ["pat", "patty", "trish"],
    "patrick": ["pat", "paddy"],
    "susan": ["sue", "susie"],
    "jennifer": ["jen", "jenny"],
    "deborah": ["deb", "debbie"],
    "rebecca": ["becky", "becca"],
    "victoria": ["vicky", "tori"],
    "samuel": ["sam", "sammy"],
    "samantha": ["sam", "sammy"],
    "benjamin": ["ben", "benny"],
    "nicholas": ["nick", "nicky"],
    "matthew": ["matt"],
    "andrew": ["andy", "drew"],
    "jonathan": ["jon", "jonny"],
    "frederick": ["fred", "freddie"],
    "dorothy": ["dot", "dolly"],
    "barbara": ["barb", "babs"],
    "henry": ["harry", "hank"],
    "catherine": ["cathy", "kate"],
}

EMAIL_DOMAINS = [
    "gmail.com",
    "hotmail.com",
    "outlook.com",
    "yahoo.com",
    "icloud.com",
    "live.com",
    "example.org",
    "example.net",
]
# What a form gets when the field is required and the answer is not known. Each is
# one value on many unrelated records, so it is one large block and false evidence.
PLACEHOLDER_EMAIL = "unknown@example.com"
PLACEHOLDER_LICENCE = "00000000"

# Where Australia's delivery postcodes sit, by state, and roughly how many are in
# use. The codes drawn are from these ranges and are not the real list. The Northern
# Territory's start with a zero, which only survives in a text column.
AU_POSTCODE_RANGES = [
    (800, 900),  # NT
    (2000, 3000),  # NSW and ACT
    (3000, 4000),  # VIC
    (4000, 5000),  # QLD
    (5000, 5800),  # SA
    (6000, 6800),  # WA
    (7000, 7800),  # TAS
]
AU_POSTCODES = 2600

REGISTER_FIELDS = [
    "firstname",
    "surname",
    "birth_date",
    "sex_type",
    "driver_licence",
    "email",
    "postcode",
]

CONSONANTS = "bcdfghjklmnprstvwz"
VOWELS = "aeiou"


def zipf_weights(count, exponent):
    weights = 1.0 / np.arange(1, count + 1) ** exponent
    return weights / weights.sum()


def made_up_names(rng, count, syllables):
    """Pronounceable strings, distinct, so the pool has the size it claims."""
    seen = set()
    while len(seen) < count:
        length = rng.integers(syllables[0], syllables[1] + 1)
        seen.add(
            "".join(
                rng.choice(list(CONSONANTS)) + rng.choice(list(VOWELS))
                for _ in range(length)
            )
            + (rng.choice(list(CONSONANTS)) if rng.random() < 0.5 else "")
        )
    names = sorted(seen)
    rng.shuffle(names)
    return names


def au_postcodes(rng, count):
    """`count` four-digit postcodes, of which at most AU_POSTCODES are distinct: the
    rest repeat, so some postcodes hold more people than others."""
    possible = np.concatenate([np.arange(*bounds) for bounds in AU_POSTCODE_RANGES])
    pool = rng.choice(possible, min(count, AU_POSTCODES), replace=False)
    repeats = rng.choice(pool, count - len(pool))
    return [f"{code:04d}" for code in np.concatenate([pool, repeats])]


def typo(rng, value):
    """One edit: a substitution, deletion, insertion or adjacent transposition."""
    if len(value) < 2:
        return value
    i = int(rng.integers(0, len(value) - 1))
    kind = rng.integers(0, 4)
    letter = rng.choice(list("abcdefghijklmnopqrstuvwxyz"))
    if kind == 0:
        return value[:i] + letter + value[i + 1 :]
    if kind == 1:
        return value[:i] + value[i + 1 :]
    if kind == 2:
        return value[:i] + letter + value[i:]
    return value[:i] + value[i + 1] + value[i] + value[i + 2 :]


def wrong_date(rng, date):
    """The second date of birth: day and month swapped where that is a date,
    otherwise the year off by one."""
    if date.day <= 12 and date.day != date.month and rng.random() < 0.6:
        return date.replace(month=date.day, day=date.month)
    year = date.year + (1 if rng.random() < 0.5 else -1)
    try:
        return date.replace(year=year)
    except ValueError:  # the 29th of February
        return date.replace(year=year, day=28)


def make_people(rng, count, args):
    canonical = sorted(NICKNAMES)
    plain_first = made_up_names(rng, args.first_names, (2, 3))
    surnames = made_up_names(rng, args.surnames, (2, 4))
    postcodes = [
        f"{a}{b}{n} {m}{c}{d}"
        for a, b, n, m, c, d in zip(
            rng.choice(list("ABCDEFGHKLMNPRS"), args.postcodes),
            rng.choice(list("ABCDEFGHKLMNPRS"), args.postcodes),
            rng.integers(1, 30, args.postcodes),
            rng.integers(1, 10, args.postcodes),
            rng.choice(list("ABDEFGHJLNPQRSTUWXYZ"), args.postcodes),
            rng.choice(list("ABDEFGHJLNPQRSTUWXYZ"), args.postcodes),
            strict=True,
        )
    ]
    if args.postcode_format == "au":
        # From a stream of its own, and as many of them, so the people and records
        # are the ones the other format gives.
        postcodes = au_postcodes(np.random.default_rng([args.seed, 2]), args.postcodes)
    first_weights = zipf_weights(len(plain_first), 1.0)
    canonical_weights = zipf_weights(len(canonical), 0.6)
    surname_weights = zipf_weights(len(surnames), args.surname_zipf)
    start = datetime.date(1930, 1, 1).toordinal()
    span = datetime.date(2005, 12, 31).toordinal() - start

    # Drawn up front: a weighted choice per person would rebuild the cumulative
    # weights every time.
    is_canonical = rng.random(count) < args.canonical_share
    canonical_draw = rng.choice(len(canonical), count, p=canonical_weights)
    plain_draw = rng.choice(len(plain_first), count, p=first_weights)
    surname_draw = rng.choice(len(surnames), (count, 2), p=surname_weights)

    people = []
    for i in range(count):
        if is_canonical[i]:
            first = canonical[canonical_draw[i]]
        else:
            first = plain_first[plain_draw[i]]
        surname = surnames[surname_draw[i, 0]]
        dob = datetime.date.fromordinal(start + int(rng.integers(0, span)))
        person = {
            "first": [first, *NICKNAMES.get(first, [])],
            "surname": [surname],
            "dob": [dob.isoformat()],
            "postcode": postcodes[int(rng.integers(0, len(postcodes)))],
        }
        if rng.random() < args.alt_surname:
            other = surnames[surname_draw[i, 1]]
            if other != surname:
                person["surname"].append(other)
        if rng.random() < args.alt_dob:
            other = wrong_date(rng, dob).isoformat()
            if other != person["dob"][0]:
                person["dob"].append(other)
        people.append(person)
    return people, postcodes, surnames


def sighting(rng, person, postcodes, args):
    """One record: which identity it presents, which of the others it lists."""

    def present(names, other_share):
        if len(names) > 1 and rng.random() < other_share:
            return int(rng.integers(1, len(names)))
        return 0

    knows_aliases = rng.random() < args.alias_coverage
    record = {}
    for field, other_share in (
        ("first", args.use_nickname),
        ("surname", args.use_alt_surname),
        ("dob", args.use_alt_dob),
    ):
        names = person[field]
        shown = present(names, other_share)
        value = names[shown]
        listed = []
        if knows_aliases:
            listed = [
                name
                for i, name in enumerate(names)
                if i != shown and rng.random() < args.alias_recall
            ]
        if field != "dob" and rng.random() < args.typo:
            value = typo(rng, value)
        record[field] = value
        record[field + "_aliases"] = sorted(set(listed) - {value})
    record["knows_aliases"] = knows_aliases
    postcode = person["postcode"]
    if rng.random() < args.moved:
        postcode = postcodes[int(rng.integers(0, len(postcodes)))]
    record["postcode"] = postcode
    for field, rate in (
        ("first", args.null_first),
        ("surname", args.null_surname),
        ("dob", args.null_dob),
        ("postcode", args.null_postcode),
    ):
        if rng.random() < rate:
            record[field] = None
    return record


def digit_typo(rng, value):
    """One digit replaced by a different one."""
    i = int(rng.integers(0, len(value)))
    digit = (int(value[i]) + int(rng.integers(1, 10))) % 10
    return f"{value[:i]}{digit}{value[i + 1 :]}"


def is_date(value):
    """Whether DDMMYYYY is a complete date `partial_date` accepts."""
    return 1 <= int(value[:2]) <= 31 and 1 <= int(value[2:4]) <= 12 and value[4:] > "0000"


def written_date(rng, iso, args):
    """An ISO date as one source wrote it: DDMMYYYY, with a keying error or with
    the day, or the day and the month, unknown and written as 00."""
    year, month, day = iso.split("-")
    draw = rng.random()
    if draw < args.unknown_day:
        return f"00{month}{year}"
    if draw < args.unknown_day + args.unknown_month:
        return f"0000{year}"
    value = f"{day}{month}{year}"
    if rng.random() < args.typo:
        wrong = digit_typo(rng, value)
        if is_date(wrong):
            return wrong
    return value


def make_register(rng, people, postcodes, surnames, args):
    """What each person has beyond `make_people`: the fields only the register holds.

    Returns a list parallel to `people`. A field is a list of the person's values,
    the current one first, and is empty where the person has none: no licence and
    no email is a fact about the person, so it is missing on all their records."""
    names = sorted({person["first"][0] for person in people})
    name_is_female = dict(zip(names, rng.random(len(names)) < 0.5, strict=True))
    domain_weights = zipf_weights(len(EMAIL_DOMAINS), 1.0)
    count = len(people)
    domains = rng.choice(len(EMAIL_DOMAINS), (count, 2), p=domain_weights)
    # Distinct by construction, and in an order that says nothing about the person.
    licences = 10_000_000 + rng.choice(90_000_000, (count, 2), replace=False)

    register = []
    for i, person in enumerate(people):
        first, surname = person["first"][0], person["surname"][0]
        # A first name mostly decides the sex, which is the dependence real data has.
        female = name_is_female[first] != (rng.random() < 0.03)
        sex = ["F", "M"] if female else ["M", "F"]
        extra = {"sex": sex if rng.random() < args.alt_sex else sex[:1]}

        extra["licence"] = []
        if rng.random() < args.has_licence:
            held = 2 if rng.random() < args.alt_licence else 1
            extra["licence"] = [str(v) for v in licences[i, :held]]

        extra["email"] = []
        if rng.random() < args.has_email:
            number = int(rng.integers(1, 1000))
            local = f"{first}.{surname}{number}"
            extra["email"].append(f"{local}@{EMAIL_DOMAINS[domains[i, 0]]}")
            if rng.random() < args.alt_email:
                other = f"{first[0]}{surname}{number}@{EMAIL_DOMAINS[domains[i, 1]]}"
                extra["email"].append(other)
        # People of one household give one address, and neighbours in this list are
        # unrelated otherwise.
        if i > 0 and register[-1]["email"] and rng.random() < args.shared_email:
            extra["email"] = [register[-1]["email"][0]]

        extra["postcode"] = [person["postcode"]]
        if rng.random() < args.alt_postcode:
            extra["postcode"].append(postcodes[int(rng.integers(0, len(postcodes)))])

        extra["many_surnames"] = []
        if rng.random() < args.many_names:
            chosen = rng.integers(0, len(surnames), int(rng.integers(10, 41)))
            extra["many_surnames"] = [surnames[j] for j in chosen]
        register.append(extra)
    return register


def register_sighting(rng, record, extra, args):
    """The register's version of one `sighting`, with the same id and names."""
    knows_aliases = record["knows_aliases"]

    def listed(values):
        if not knows_aliases:
            return []
        return [v for v in values if rng.random() < args.alias_recall]

    def field(values, use_other, null, spoil):
        """The value shown, after `spoil`, and the others this source lists."""
        if not values:
            return None, []
        shown = 1 if len(values) > 1 and rng.random() < use_other else 0
        others = listed(values[:shown] + values[shown + 1 :])
        if rng.random() < null:
            return None, others
        value = values[shown]
        return (spoil(rng, value) if rng.random() < args.typo else value), others

    def placeholder(value, stand_in):
        return stand_in if rng.random() < args.placeholder else value

    row = {"unique_id": record["unique_id"]}

    def put(name, value, aliases):
        row[name] = value
        row[f"{name}_aliases"] = sorted(set(aliases) - {value})

    put("firstname", record["first"], record["first_aliases"])
    put(
        "surname",
        record["surname"],
        record["surname_aliases"] + listed(extra["many_surnames"]),
    )
    dob = record["dob"]
    put(
        "birth_date",
        None if dob is None else written_date(rng, dob, args),
        [written_date(rng, other, args) for other in record["dob_aliases"]],
    )
    # `partial_date` reads one column, so the date and its aliases are also written
    # together; the alternatives are compared as whole dates either way.
    row["birth_dates"] = sorted(
        {d for d in [row["birth_date"], *row["birth_date_aliases"]] if d}
    )
    put("sex_type", *field(extra["sex"], 0.5, args.null_sex, lambda _, value: value))
    licence, others = field(extra["licence"], 0.3, args.null_licence, digit_typo)
    put("driver_licence", placeholder(licence, PLACEHOLDER_LICENCE), others)
    email, others = field(extra["email"], 0.4, args.null_email, typo)
    put("email", placeholder(email, PLACEHOLDER_EMAIL), others)
    # `sighting` has already decided whether this record shows the person's own
    # postcode, so what is new is the keying error and the list: wherever else the
    # person has lived.
    postcode = record["postcode"]
    if postcode is not None and rng.random() < args.typo:
        if args.postcode_format == "au":
            postcode = digit_typo(rng, postcode)
        else:
            postcode = typo(rng, postcode.lower()).upper()
    put("postcode", postcode, listed(extra["postcode"]))
    return row


def write_register(path, rows):
    string = pa.string()
    strings = pa.list_(pa.string())
    columns = {"unique_id": pa.array([r["unique_id"] for r in rows], string)}
    for name in REGISTER_FIELDS:
        columns[name] = pa.array([r[name] for r in rows], string)
        aliases = f"{name}_aliases"
        columns[aliases] = pa.array([r[aliases] for r in rows], strings)
    columns["birth_dates"] = pa.array([r["birth_dates"] for r in rows], strings)
    pq.write_table(pa.table(columns), path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="directory to write into")
    parser.add_argument("--people", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--first-names", type=int, default=3000)
    parser.add_argument("--surnames", type=int, default=8000)
    parser.add_argument("--surname-zipf", type=float, default=1.05)
    parser.add_argument("--postcodes", type=int, default=4000)
    parser.add_argument(
        "--postcode-format",
        choices=("uk", "au"),
        default="uk",
        help="uk: letters and digits, such as BH2 1GW. au: four digits, with at "
        f"most {AU_POSTCODES:,} distinct however many --postcodes asks for",
    )
    parser.add_argument("--canonical-share", type=float, default=0.45)
    parser.add_argument("--alt-surname", type=float, default=0.3)
    parser.add_argument("--alt-dob", type=float, default=0.1)
    parser.add_argument(
        "--duplicate-rate",
        type=float,
        default=0.8,
        help="mean extra records per person (Poisson)",
    )
    parser.add_argument("--use-nickname", type=float, default=0.4)
    parser.add_argument("--use-alt-surname", type=float, default=0.5)
    parser.add_argument("--use-alt-dob", type=float, default=0.5)
    parser.add_argument(
        "--alias-coverage",
        type=float,
        default=0.7,
        help="share of records whose source lists any aliases",
    )
    parser.add_argument(
        "--alias-recall",
        type=float,
        default=0.6,
        help="share of a person's other names such a source lists",
    )
    parser.add_argument("--typo", type=float, default=0.05)
    parser.add_argument("--moved", type=float, default=0.2)
    parser.add_argument("--null-first", type=float, default=0.02)
    parser.add_argument("--null-surname", type=float, default=0.01)
    parser.add_argument("--null-dob", type=float, default=0.03)
    parser.add_argument("--null-postcode", type=float, default=0.1)
    group = parser.add_argument_group(
        "register", "only read with --register; none of them changes alias.parquet"
    )
    group.add_argument(
        "--register", action="store_true", help="also write register.parquet"
    )
    group.add_argument("--unknown-day", type=float, default=0.04)
    group.add_argument(
        "--unknown-month",
        type=float,
        default=0.03,
        help="share of dates with neither day nor month",
    )
    group.add_argument("--alt-sex", type=float, default=0.01)
    group.add_argument("--has-licence", type=float, default=0.6)
    group.add_argument("--alt-licence", type=float, default=0.1)
    group.add_argument("--has-email", type=float, default=0.5)
    group.add_argument("--alt-email", type=float, default=0.3)
    group.add_argument(
        "--shared-email",
        type=float,
        default=0.03,
        help="share of people giving another person's address",
    )
    group.add_argument("--alt-postcode", type=float, default=0.2)
    group.add_argument(
        "--many-names",
        type=float,
        default=0.001,
        help="share of people with 10 to 40 further surnames",
    )
    group.add_argument(
        "--placeholder",
        type=float,
        default=0.001,
        help="share of records with a placeholder licence, and separately email; "
        "the block it makes grows with the square of the record count",
    )
    group.add_argument("--null-sex", type=float, default=0.02)
    group.add_argument(
        "--null-licence",
        type=float,
        default=0.1,
        help="share of records omitting a licence the person holds",
    )
    group.add_argument("--null-email", type=float, default=0.1)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    people, postcodes, surnames = make_people(rng, args.people, args)
    rows = []
    entities = []
    for index, person in enumerate(people):
        copies = 1 + int(rng.poisson(args.duplicate_rate))
        for copy in range(copies):
            record = sighting(rng, person, postcodes, args)
            record["unique_id"] = f"p{index}-{copy}"
            rows.append(record)
            record["person"] = index
            entities.append((record["unique_id"], f"p{index}"))
    order = rng.permutation(len(rows))
    rows = [rows[i] for i in order]
    entities = [entities[i] for i in order]

    os.makedirs(args.out, exist_ok=True)
    string = pa.string()
    strings = pa.list_(pa.string())
    table = pa.table(
        {
            "unique_id": pa.array([r["unique_id"] for r in rows], string),
            "first_name": pa.array([r["first"] for r in rows], string),
            "surname": pa.array([r["surname"] for r in rows], string),
            "dob": pa.array([r["dob"] for r in rows], string),
            "postcode": pa.array([r["postcode"] for r in rows], string),
            "first_name_aliases": pa.array([r["first_aliases"] for r in rows], strings),
            "surname_aliases": pa.array([r["surname_aliases"] for r in rows], strings),
            "dob_aliases": pa.array([r["dob_aliases"] for r in rows], strings),
        }
    )
    pq.write_table(table, os.path.join(args.out, "alias.parquet"))

    if args.register:
        own = np.random.default_rng([args.seed, 1])
        register = make_register(own, people, postcodes, surnames, args)
        write_register(
            os.path.join(args.out, "register.parquet"),
            [register_sighting(own, r, register[r["person"]], args) for r in rows],
        )

    with open(os.path.join(args.out, "alias.entities.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["unique_id", "entity"])
        writer.writerows(entities)
    members = {}
    for unique_id, entity in entities:
        members.setdefault(entity, []).append(unique_id)
    with open(os.path.join(args.out, "alias.truth.csv"), "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id_a", "id_b"])
        for ids in members.values():
            writer.writerows(itertools.combinations(ids, 2))
    print(
        f"{len(rows):,} records of {args.people:,} people, "
        f"{sum(len(m) * (len(m) - 1) // 2 for m in members.values()):,} true pairs"
    )


if __name__ == "__main__":
    main()
