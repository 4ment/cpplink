# `predict`

**Goal:** score every candidate pair the blocking plan produces and write the ones above a
threshold, as one file or as one shard per thread.

This is where the pipeline spends its time. Nothing holds a row per candidate pair: a pair is
enumerated, compared, scored, then written or dropped, and forgotten.

## Synopsis

```sh
cpplink predict --schema <schema.json> --model <model.json>
                --out <dir|file.csv|file.parquet>
                [--threshold BITS | --probability P] [--format bin|csv]
                [--threads N] [--limit N] [--no-bounds] [--tf-damping F]
                [--no-signatures] [--no-interactions]
                [--uninformative-nulls] [--uninformative-null NAME]
                [--spill <dir>] [--spill-sample R]
                [--mode MODE] <file.parquet>...
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--schema <file>` | — | required; must declare `comparisons` and `blocking` |
| `--model <file>` | — | required; the `model.json` from [`estimate`](estimate.md) |
| `--out <path>` | — | required. A name ending `.csv`, `.parquet` or `.pq` is **one merged file**; anything else is a directory of per-thread shards |
| `--threshold BITS` | — | keep predictions with match weight ≥ this many bits |
| `--probability P` | — | same, expressed as a posterior in (0, 1). Converted to bits internally |
| `--format bin\|csv` | `bin` | the **shard** format: `bin` is what [`cluster`](cluster.md) reads back, `csv` is for reading with your eyes. Refused with a single-file `--out`, where the extension decides |
| `--threads N` | hardware | worker threads; one output shard each |
| `--limit N` | unlimited | stop after N predictions. For sampling the output, not for production |
| `--tf-damping F` | 1.0 | scale the term-frequency adjustment. 0 disables it |
| `--no-bounds` | off | score every pair exactly instead of using the admissible bracket. **Verification only** |
| `--no-signatures` | off | disable the per-value character-mask filter. **Verification only** |
| `--no-ceiling` | off | score every candidate instead of bounding the whole pair first. **Verification only**; 3.2x slower on the 1M sample |
| `--gpu` | off | bound, compare and weigh the candidates on a GPU, for the same predictions. Needs a build with GPU support; see [on a GPU](#on-a-gpu) |
| `--no-interactions` | off | ignore any two-way corrections the model carries and score the plain conditionally-independent model out of the same file. This is how the two are [measured against each other](estimate.md#what-it-is-worth) |
| `--uninformative-null NAME` | none | the same for one comparison; repeat it for several. Adds to what the schema declares with `"informative": false` |
| `--uninformative-nulls` | off | score every `null` level as 0 bits, splink's reading, and read the comparison's other levels given the field is present. See [missing values](../comparisons.md#a-null-level-as-evidence-or-as-nothing) |
| `--fuzzy-tf` | off | term-frequency adjustment on the fuzzy levels too, from neighbourhood mass. Costs a dictionary self-join per column |
| `--ball-budget N` | 4e10 | value pairs the self-join may look at for one column; a larger dictionary is refused and keeps today's behaviour |
| `--spill <dir>` | none | also write `(a, b, γ)` at 12 bytes a pair, so the run can be re-scored by [`rescore`](rescore.md) without comparing again |
| `--spill-sample R` | 0 | additionally spill a uniform fraction R of *every* candidate, not just those above the threshold |
| *(positional)* | — | required; the parquet file |
| `--mode dedup\|link\|link-and-dedup` | link with more than one file, else dedup | which pairs to enumerate; see [linking](../linking.md) |
| `--all-pairs` | off | score every pair the mode admits instead of the schema's candidates. On a small input this is cheaper than it looks and reaches the pairs blocking was losing; see [no blocking at all](../blocking.md#no-blocking-at-all) |

Exactly one of `--threshold` or `--probability` is required. Prefer bits — see
[choosing a threshold](../model.md#choosing-a-threshold).

## Example

```sh
cpplink predict --schema examples/sample_schema.json --model model.json \
                --out predictions/ --threshold 20 examples/sample.parquet
```

```text
Threshold      20.000 bits  (posterior 0.999999)
Threads        8
Candidates     116,939,057
Predictions    169,026  (0.14% of candidates)
Elapsed        5.6 s  (20920301 candidates/s)

Zone           Candidate pairs       Share        Patterns
----------------------------------------------------------
skipped            116,762,308      99.85%               -
drop                     7,723       0.01%          90,019
check                        0       0.00%          10,701
emit                   169,026       0.14%          19,280
----------------------------------------------------------
Comparisons avoided    116,762,308 (99.85% of candidates)
Term-frequency lookups 169,026, avoided 7,723 (0.01%).
The ceiling and the bracket are both admissible, so skipping and
dropping on them emit exactly the predictions scoring every pair would
have.

Shards
  predictions/shard-000.bin
  predictions/shard-001.bin
  ...
  predictions/shard-007.bin
```

## One file, or one shard per thread

Threads write a shard each because a single writer would have eight of them contending on it,
and that is an implementation detail of how the predictions get onto disk rather than
something
anything downstream wants. Give `--out` a file name and the run ends with one file:

```sh
cpplink predict --schema examples/sample_schema.json --model model.json \
                --out predictions.parquet --threshold 20 --threads 4 examples/sample.parquet
```

```text
Edges
  predictions.parquet
  4 shards merged and removed in 0.09 s
```

The shards are staged in `predictions.parquet.shards/` while the run works, merged when it finishes,
and the staging directory is removed. Nothing else changes: the same threads write the same
shards, and the merge is one sequential pass over predictions that have already been paid
for. On
the 1M sample that pass is **0.09 s against 11.7 s for the run**, and the file it writes is
[the merged prediction file](../reference/output-formats.md#the-merged-prediction-file)
that
[`cluster --predictions`](cluster.md) reads directly.

| `--out` | What you get | What `cluster --predictions` gets |
| --- | --- | --- |
| `predictions/` | `shard-000.bin` upward | the directory |
| `predictions.parquet` | one typed file, ids and weights | the file |
| `predictions.csv` | one csv file with a header | the file |

Two consequences worth knowing. The staging directory sits **beside the output**, so a run
that dies mid-merge leaves its shards somewhere obvious. And `--format`, which names the shard
format, is refused with a single-file `--out`: the extension is what picks csv or parquet
there, and the staged shards are an implementation detail.

!!! note "Peak disk is the shards plus the file"
    They exist together for the length of the merge. Binary shards are 20 bytes a prediction
    and
    the parquet is about 25, so budget roughly twice the output.

## Reading the output

### The header

| Field | Meaning |
| --- | --- |
| `Threshold` | in bits, with the posterior it corresponds to. A threshold of 20 bits is a posterior of 0.999999 — which is why bits, not probability, is the usable knob |
| `Threads` | workers, and therefore shard count |
| `Candidates` | the deduplicated union of every source. Should match `explain-blocking --count` exactly |
| `Edges` | pairs written, and their share of candidates |
| `Elapsed` | wall time and candidate throughput |

`Candidates` matching [`explain-blocking`](explain-blocking.md)'s union is a useful check that
the plan you priced is the plan that ran.

### The zone table

This is the [admissible bracket](../model.md#the-admissible-bracket) doing its work. Every
distinct pattern is classified once at bind time from its base weight and the extreme
term-frequency adjustments its comparisons can produce:

| Zone | Meaning |
| --- | --- |
| `drop` | below threshold **even at its rarest possible values** → skipped without any TF lookup |
| `check` | the bracket straddles the threshold → the exact TF-adjusted weight is computed |
| `emit` | above threshold **even at its commonest values** → emitted without any TF lookup |

Two columns, and they mean different things:

- **`Candidate pairs`** — how many actual pairs landed in each zone. 99.88% dropped.
- **`Patterns`** — how many *distinct γ values* fall in each zone, out of the reachable
  pattern space. These do not track each other: `check` covers 14,358 patterns but only 434
  real pairs, because bracket-straddling patterns are rare in the data even though there are
  many of them in principle.

!!! note "The bracket is exact, not a heuristic"
    Both bounds are admissible, so what is emitted is **identical** to scoring every pair
    exactly. `--no-bounds` runs it the slow way, and `tests/predict_test.cpp` compares the two
    the two outputs at five thresholds so the property cannot rot silently.

!!! info "Only `drop` actually saves anything"
    The three-way split is really two: `check` and `emit` both compute the exact weight,
    because the weight is part of the output. `emit` saves the threshold comparison and
    nothing else. Measured, bounded and exhaustive runs differ by ~0.5% of wall time — the
    bracket removes the TF lookup, and the TF lookup was never the expensive part. **The
    comparison is**, at roughly 3.5 µs of CPU per pair.

### The shard list

One file per thread, `shard-000.bin` upward. Binary shards are 20 bytes a row —
`a`, `b`, `gamma` as `u32`, then the weight as `f64` — behind an 8-byte magic. The format
lives in `predict.hpp` as `kEdgeMagic`/`kEdgeBytes` so the writer and the reader in
`cluster.cpp` cannot drift apart. See
[Output formats](../reference/output-formats.md#prediction-shards).

With `--format csv` you get `shard-NNN.csv` instead:

```csv
id_a,id_b,gamma,match_weight,match_probability
r0,r20,174729,106.288416,1.000000000
r1,r119514,174665,108.510385,1.000000000
```

Note the saturated probability: 106 bits of evidence is a posterior of 1 to more decimal places
than a double carries. `cluster` reads only the binary form.

One file per thread is what keeps the threads from contending on a writer, and it is not what
anything outside cpplink wants to open. A single-file `--out` merges them at the end of the
run; [`merge-predictions`](merge-predictions.md) does the same to a shard directory that already exists,
from either shard format.

## Performance notes

- **Throughput is the binding constraint of the whole pipeline.** 3.2M candidates/s on eight
  threads here. Blocking enumeration runs at ~17 ns/pair single-threaded, so candidate
  generation is about 240× cheaper than the comparison it feeds — optimizing blocking is
  effort wasted.
- **Where the time goes:** string metrics, on pairs that end at `else`. That is *every*
  non-matching pair, and non-matches outnumber matches by orders of magnitude in any candidate
  set. The fuzzy path is not the exception; it is the common case.
- **The signature filter recovers 24% of comparison CPU** — a per-value length and 64-bit
  character-presence mask that rejects a pair with two loads and two popcounts. `--no-signatures`
  turns it off, which is only useful for confirming that it changes no γ.
- **Threads scale cleanly.** Work is handed out from an atomic counter over blocking groups,
  oversized groups are split into row ranges, per-thread counters are `alignas(64)`, and the
  record store is `const` and shared.

## Choosing the threshold

Because a prediction carries its weight, **the threshold can be raised later without
re-scoring** —
`cluster --threshold` re-reads the shards in seconds. So write at a low threshold and sweep in
`cluster` rather than re-running `predict`. Sweeping on this data shows nothing above 40 bits
is worth having, and everything from 0 to 40 bits is the same answer.

## Bounding the pair before comparing it

The signature filter rejects one level of one comparison before a character is read.
It is applied per level, per comparison, and the pair is still walked comparison by
comparison, so a pair that could never clear the threshold still pays for every metric the
filter does not catch.

`--no-ceiling` turns off the other half. With the ceiling on, every comparison is granted the
best level the cheap bounds still admit, plus that column's largest term-frequency move where
the exact level survives; if the sum is under the threshold, no string metric can change the
answer and the pattern is never produced.
The bound is admissible, so what is emitted cannot move — `tests/predict_test.cpp` runs both
ways
at five thresholds and compares them.

Measured on the 1.8M sample at 20 bits: 116,939,057 candidates in **5.6 s against 37.9 s**,
a 6.8× wall saving, 99.85% of candidates never compared, and the same 169,026 predictions.
The saving tracks the threshold, so a run at 0 bits pays much closer to full price — which
lands where it is wanted, because 0 to 40 bits select nearly the same pairs anyway.

The ceiling is applied to a run of candidates at a time.
The records of a blocking group are read once into contiguous arrays and each is bounded against up to 256 partners together, which the compiler turns into vector instructions.
The same candidates are counted and the same predictions come out.
A run with `--spill-sample` bounds its candidates one by one, because the sample is drawn per candidate, so it is slower.

### On a GPU

`--gpu` moves the work on the candidates to a GPU: dropping the pairs an earlier source already produced, the ceiling, and then the comparisons and the weight of every pair the ceiling lets through.
It compares strings, lists, dates, numbers and coordinates there, and adds the term-frequency and two-way corrections.
The predictions and the candidate count are the same as without it.

A GPU works in single precision, so it decides only what single precision can settle.
A pair whose similarity or weight lands too close to a threshold is handed to the CPU, and so is one the GPU cannot compare exactly, such as two strings where one is longer than 64 bytes.
The weight written for every prediction is computed by the CPU in double precision.
The report says how many pairs were weighed on the GPU and how many of those were handed back.

It has to be asked for when building, and one build holds one kind:

```sh
cmake -S . -B build -DCPPLINK_GPU=CUDA     # an NVIDIA card; needs the CUDA toolkit and CMake 3.17
cmake -S . -B build -DCPPLINK_GPU=METAL    # an Apple one
```

The kernel is compiled when a run starts, with the model written into it as constants, so the build runs neither `nvcc` nor Xcode.
For the same reason a CUDA build needs the toolkit's run-time compiler library, NVRTC, on the machine it runs on.

Measured on an Apple M1 with 20M `gen-sample` records, 10,090,780,485 candidates and the same 1,858,170 predictions:

| | Eight CPU threads | With `--gpu` |
| --- | ---: | ---: |
| walking the candidates | 64 s | **13 s** |
| the whole command | 120 s | **67 s** |

What is left is mostly loading the file, which a GPU does not help.

How much the weights add depends on how many pairs the ceiling lets through, and so on the threshold.
The table above is at 6.63 bits and was measured with the GPU only bounding; 4 million of the 10 billion pairs pass the ceiling there, and weighing them on the GPU as well changed the time by under a second.
At -20 bits 161 million pass, and the walk took 177 s on eight CPU threads, 88 s with the GPU only bounding, and **56 s** with it weighing too, in one run of each.
The gain is in long blocking groups: at 1M records the same machine saves a few tenths of a second, and groups under 48 records never leave the CPU.
The CUDA path runs the same kernels but has not been run on a card or timed.

Every record takes one packed row on the GPU, 128 bytes for the sample's schema and so 2.6 GB at 20M records; a run whose rows do not fit stops and says how much it wanted.
The texts and tables for the comparisons bring the sample to 5.2 GB.
`--spill-sample` and `--no-ceiling` need every pair compared and are refused with `--gpu`.
If the text and frequency tables the comparisons need do not fit beside the records, or the model holds an infinite weight, the GPU only bounds the candidates, the CPU compares what is left, and the report says why.

!!! warning "A model carrying two-way corrections loosens the ceiling"
    A correction is not separable across comparisons, so the cell a pair lands on is unknown
    until its levels are, and the ceiling has to add each term's *largest* cell to stay
    admissible. On `historical_50k` that takes candidates skipped before any metric runs from
    29.09% to 4.06% at the same threshold, and `predict` from 1.8 s to 2.2 s at each model's own
    operating point. It is the whole cost of
    [`estimate --interactions`](estimate.md#relaxing-conditional-independence); the weight table
    itself is free.

## Term frequency on the fuzzy levels

A term-frequency adjustment needs an exact-match level, here and in splink.
So two records sharing the misspelling "Zolnerowitch" against "Zolnerowich" get the averaged
fuzzy weight, and the rarity that makes the pair convincing is thrown away.

`--fuzzy-tf` replaces the value's own frequency with the mass of its *neighbourhood*: the share of the file that falls inside the ball the level defines.
For a value \(v\) of comparison \(c\) and a level \(\ell\), the ball is every value that would land on \(\ell\) against \(v\), and its mass sums their relative frequencies:

\[
B_\ell(v) \;=\; \{\, w : (v, w) \text{ reaches level } \ell \,\}
\qquad
M_\ell(v) \;=\; \sum_{w \in B_\ell(v)} p_w
\]

The two records of a pair sit in different neighbourhoods, so the adjustment reads the geometric mean of their two masses:

\[
\Delta_{c,\ell}(a, b) \;=\; w_c \cdot \log_2 \frac{u_{c,\ell}}{\sqrt{M_\ell(v_a)\, M_\ell(v_b)}}
\;=\; w_c \left( \log_2 u_{c,\ell} \;-\; \tfrac{1}{2}\bigl(\log_2 M_\ell(v_a) + \log_2 M_\ell(v_b)\bigr) \right)
\]

where \(u_{c,\ell}\) is the level's learned \(u\) and \(w_c\) the damping factor (`--tf-damping`).
When the level is exact, \(B_\ell(v) = \{v\}\), both values are the same, and the formula is the [exact-level adjustment](../model.md#term-frequency-adjustment) with \(M = p_v\).
On a fuzzy level the geometric mean moves half as far as either side would on its own.
A pair where either side has no mass is not adjusted.
The admissible bracket follows from the same formula: \(\Delta_{\max}\) comes from the smallest mass the level holds in the column and \(\Delta_{\min}\) from the largest.
Computing it is a similarity self-join over every distinct value, which is affordable here only
because values are interned: the join is over the 149k distinct surnames of the 1M sample, not
its 1M rows, and it is amortised over every pair the run scores.

Measured on `historical_50k`, same model, same blocking, threshold swept:

| Threshold | F1 without | F1 with | Recall without | Recall with |
| ---: | ---: | ---: | ---: | ---: |
| 10 bits | 0.7452 | **0.7828** | 0.8461 | 0.8662 |
| 20 bits | 0.7716 | **0.8007** | 0.6291 | 0.6691 |
| 30 bits | 0.5074 | **0.5500** | 0.3400 | 0.3794 |

Precision is unchanged to three decimal places at 20 and 30 bits; the gain is recall.
The cost is a one-off 11.1 s for the masses and a scoring pass of 2.4 s against 1.5 s, because
the bracket a fuzzy level admits is much wider than an exact one's — the check zone goes from
7.5% of candidates to 52.4%, and those are the pairs that pay for a lookup.
On the 1M synthetic sample the adjustment moves 47% of the weights, by a median of 0.6 bits
and by more than 5 bits on 1,128 of them, and changes no decision at all: the posterior there
saturates so hard that nothing near the threshold exists to move.

## See also

- [`rescore`](rescore.md) — replay a spill under a new model without comparing again
- [`cluster`](cluster.md) — join the predictions into duplicate clusters
- [`search`](search.md) — the same weight and the same bracket, over one query record instead
  of every candidate pair
- [The model](../model.md) — where the weights, the bracket and the zones come from
