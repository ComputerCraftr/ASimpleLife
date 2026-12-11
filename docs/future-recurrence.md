# HashLife Future Reuse and Recurrence

The engine speeds up repeated work in two ways. When parts of the board have
matching edges and matching next states, it can reuse a previous calculation.
When the entire board repeats, including a pattern that has moved, it can skip
whole periods after checking that the repeat is exact. This page explains what
each shortcut checks and how the performance trials were run.

## Production Behavior

The default Interface8 profile shares completed results across rotations and
reflections. For an 8x8 tile, the signature contains the
current two-cell border and the next state of the central 6x6. Under a common
exterior, the border fixes the updates on and immediately outside the tile,
and the central successor fixes the remaining updates. Replacing one child
at a time under a common exterior proves the ordered parent tuple is a
congruence for synchronous radius-one Conway Life.

The cache reuses only completed positive-time successors in a compatible
relative crop, adapting the result to the caller's orientation. Structural
identity still determines current-state inspection, population, snapshots,
and overlap construction.

Dependency discovery checks the completed future cache before opening more
work. A hit is pinned in the active result table so the caller can use it even
when optional cache publication is denied. A parent with four known, correctly
oriented child classes can compose its class from those immediate records.
Unknown children or comparison ties that require deeper inspection fall back
to ordinary exact work.

Within a scheduler request, the first admitted certified action owns the work.
Later equivalent requests attach to it and receive the result in their own D4
frames. The action includes the contract, class, registry and shape epochs,
level, jump, and admitted symmetry policy. Level fixes the centered crop.
The bounded owner table is shared across discovery waves. Unknown actions and
full tables use the structural scheduler. The experimental packed profiles
use the same owner mechanism with separate contract identities.

The separate recurrence tracker confirms exact normalized whole-universe
equality at two committed generations. Cell and DAG witnesses preserve
orientation and record a world anchor. A certificate can apply whole periods
by checked translation and generation updates, committed together. It does
not assert a minimal period, and component observations alone cannot
authorize a whole-universe skip.

### Packed parent and ordered separator

The packed parent join computes the centered one-tick result of an 8×8
parent from four 4×4 children before opening overlap dependencies. The
ordered separator computes the centered 8×8 crop from four 8×8 children
of a 16×16 parent after one or two ticks, accounting for shared edges and
diagonal corners. Both joins are enabled in builds with no Cargo features.
The scheduler checks each join's supported level and jump before dispatch.
[Production flags](../src/hashlife/scheduler/mod.rs) ·
[Source-linked correctness scope](../proofs/packed_join/README.md)

## Two-tick empty shortcut

Some small patterns vanish without affecting the rest of the board after two
Life ticks. HashLife can skip their centered evolution while keeping the
current cells available to inspect and to advance by one tick.

At level 3, the engine tests the complete Morton-order word against the eight
orientations of the row-major mask `0x1008240000`. The union admits 63 words.
For larger squares, the fact follows from four certified child squares.
It authorizes an empty centered result for `2^step_exp` ticks with
`1 <= step_exp <= level - 2`. The shortcut checks before canonical jump
preparation and before discovery opens child dependencies or builds an H2 table.
GC rebuilds the fact from the live shapes within its ordinary slice budget.
[Source-linked proof and trust boundary](../proofs/packed_join/README.md#two-tick-empty-guard)

The frozen Apple Silicon holdout measured 26 workloads with one excluded
warmup and seven alternating fresh-process pairs per workload. With only the
H2 control added to the existing defaults, the target median fell by 69.5%.
The largest non-target family regression was 0.7%, the conservative
owned-memory ratio was at most 1.018, and the pressure and result-digest
checks passed. Every target hit was at the root and built zero H2 tables.
The first registration used ineligible target words. Its selection is
archived and its holdout stayed closed. The passing registration froze a
separate corpus checked against the eight masks before timing.
[Frozen holdout inputs](../benchmarks/hashlife_h2_guard_v2.json)

The measured engine and harness revisions were `e3af663` and `c3ed712`.
Raw selection, registration, and holdout records are under
`target/future-measurements/h2-qualification/`.

## Shared shape IDs for rotations and reflections

Two copies of a shape can have different orientations on the board. The
`authoritative-d4` build feature gives those copies a shared exact shape ID
and records the orientation separately so seams and returned crops line up.
The feature is opt-in.

A historical frozen Apple Silicon comparison used source revision `5f0cabb` for both
builds. All 112 measured pairs returned matching results. The median time
fell by 13.2% for repeated queries, 9.5% for snapshot open, 14.6% for snapshot
round trips, and 10.3% for the near-pressure family. Cold acquisition rose
by 0.14%. The largest audited candidate owned-memory upper bound was 4.2%
above the corresponding baseline lower bound. Both near-pressure cases
fell short of the registered pressure floor. [Frozen workload corpus](../benchmarks/hashlife_d4_joint_v1.json) ·
[Registration and limits](../benchmarks/hashlife_d4_joint_registration_v1.json)

A separate replay with a 32 MiB cap and 24 MiB pressure floor qualified one
of four cases. In that case, the median fell by 7.1% with matching results
and a conservative owned-memory ratio of 0.9854. Two cases stayed below the
floor and the baseline ran out of memory in the fourth. The feature remains
opt-in. The local raw reports are under
`target/archived-worktree-evidence/d4-joint-integration/`.

Two later independent pressure supplements did not qualify the feature. In
the first, calibration and holdout accidentally shared numbered output
directories, leaving two cases incomplete; four complete cases matched their
result digests but the candidate stayed below the 24 MiB floor. That harness
failure is retained with the results and is not an allocation failure.

The second used fresh, disjoint seeds and separate output directories. A
baseline-only grid selected a 32×32 input and 144 generations before candidate
timing. All six holdouts completed one excluded warmup and seven alternating
pairs with matching digests. Three met the 24 MiB floor in both arms and passed
the pressure timing and owned-memory limits; the other three remained below
the floor in the candidate, including one that also fell below it in the
baseline. The supplement therefore did not pass as a whole. Its raw protocol,
calibration, registration, and results are in the local qualification
worktree under `target/d4-pressure-supplement-v4/`; the first supplement is
under `target/d4-pressure-supplement-v3/`. Neither replaces the frozen corpus
or its original gate.

The independent 40×40 pressure supplement at `8db5a23` used two training
seeds to choose 128 generations, then replayed six disjoint holdouts. Every
arm reached 25,309,364 to 28,772,484 sampled owned bytes under the 32 MiB cap.
All 42 measured pairs matched results. Per-case median time fell by 8.2–9.9%,
and the maximum conservative candidate-to-baseline owned-memory ratio was
0.9882. Raw results are under `target/future-measurements/d4-pressure-holdout-v5/`.

The same four binaries replayed the original native frozen holdout. The
repeated-query family improved 12.1% and the cold family rose 2.8%. Peak
conservative owned memory across complete cases rose at most 4.2%. Three
original pressure cases fell below the floor and the baseline hit its memory
cap in the fourth. The result leaves authoritative D4 opt-in.
[Original corpus](../benchmarks/hashlife_d4_native_v1.json)

After optional-cache reclamation fixed the space denial, the exact `b3d893a`
build completed all 70 measured pairs in the original corpus. Results matched.
The median repeated-query time fell 12.4%, cold acquisition fell 1.3%, and the
largest conservative owned-memory ratio was 1.0423. Three original cases
still missed the registered pressure floor. On the same build, the six
supplemental cases all met the floor, matched their digests, and improved by
8.2–10.4%, with a maximum conservative owned-memory ratio of 0.9882. Both
reports are under `target/future-measurements/d4-post-repair-b3d893a/`.

The unchanged original corpus also completed on `feaf8c2`, with the direct
binary writer and the shared allocation fix active. Repeated queries were
14.2% faster, cold acquisition rose 3.5%, and the conservative owned-memory
ratio was at most 1.0422. All six supplemental cases reached the pressure
floor and improved by 8.6–10.5%. The same three original cases stayed below
the floor, keeping authoritative D4 opt-in. Both replay records are under
`target/future-measurements/final-d4-feaf8c2/`.

## Optional arena reclamation

The `resumable-gc` feature polls one bounded marking slice at a committed
session boundary. A completed mark can filter weak cache references before
dead slots become reusable. Reused slots keep children earlier than parents
and change their generation so an old checkpoint identity cannot match a
different state. The opt-in dead-tail API can release complete trailing arena
segments while keeping live nodes at their original addresses. Its owned
continuation holds the session exclusively between polls and returns it on
completion or cancellation. With the feature enabled, the TUI polls this
continuation at a committed advance boundary and keeps showing the last
published frame. Resize, pause, save, and open can restore the session while
reclamation is pending. Full compaction and slot publication are synchronous.
[Collector implementation](../src/hashlife/gc.rs) ·
[Tail continuation and checks](../src/hashlife/session/collection/tail.rs)

In a paired Apple Silicon diagnostic at `a5a9f4d`, both arms started with
25,305,836 bytes owned under a 32 MiB cap. The continuation released 24 arena
segments, recovering 5,320,704 bytes and preserving the exact board and
snapshot. Median total collection time was 545 μs for the continuation and
358 μs for synchronous compaction. The median longest continuation poll was
5.3 μs. This test measures one collection boundary after load, including the
marking pass. Raw process and memory receipts are under
`target/future-measurements/gc-dead-tail-a5a9f4d/`.

A separate terminal test opened a prepared 25,294,668-byte session under the
32 MiB limit. It checked exact cells after cancellation and binary save,
preserved the world anchor during resize, and observed 5,320,704 bytes of
physical tail release in a fresh run. The test trace made the pending phase
observable. The unthrottled collection timings above use a separate run.

The grouped retaining cursor at `2ecdee9` reduced the median guarded collection
from 529.4 to 412.9 μs across seven fresh pairs in the original near-cap case.
It needed 865 polls instead of 1,051 and released the same 5,320,704 bytes.
The conservative owned peak rose by 32 bytes when both full inline sizes
were included. Exact cells and snapshots matched. The scattered control
improved total time but increased its 95th-percentile poll from 459 to 584 ns.
Raw results are under `target/future-measurements/gc-probe-cross-2ecdee9/`.

The Apple Silicon `c315da8` diagnostic completed seven matching pairs in
one case that reached 24 MiB of a 32 MiB cap. The paired timing ratio was
0.987 and sampled owned peaks were 26,541,844 bytes for the baseline and
26,640,244 bytes for the candidate. The largest individual GC slice took
7.375 and 55.083 microseconds respectively. A separate full-segment test
exercised successful slot reuse at an exact allocation limit. The paired
diagnostic measured overall collection and did not record slot reuse.

## Experimental Status

The `experimental-future` feature exposes packed H1/H2 leaf and parent
measurement profiles. Parent tuples prove substitution; they do not evaluate
a composed transducer. Decision diagrams are a test-only reference. Their
deterministic work and storage regression uses a fixture owned by the test.

The November 2026 M2 selection showed incremental successor reuse for packed
H1. The four general packed profiles still lack complete primitive-work and
allocation-lifetime evidence and a qualifying holdout.

The warm-hit shortcut and seven-mask separator are experimental controls.
The guarded constraint-separator control is also off by default. On its
admitted deep cases it can reuse an exact crop for another source with the
same checked seam and mark, including the supported diagonal transpose.
Public Rust tests exercise source acquisition, publication, and fallback.
The runtime alias has a separate formal obligation, and its timing evidence
is scoped to the guarded fixtures.
[Guarded crop implementation](../src/hashlife/scheduler/packed_parent/deep_constraint.rs)

## Packed tile SIMD

The default `packed-leaf` Cargo feature feeds oriented, complete level-2 shapes
directly to the existing one-tick base kernel. A level-2 tile is 4×4 and the
centered output is 2×2. Four or more lanes use NEON or AVX2 on the
supported hosts. Smaller batches and hosts without the selected SIMD
instructions use the same calculation on packed scalar words. The level-3
8×8 path supplies packed inputs for the existing level-4 separator.
Cache hits and certified higher-level actions retain their early dispatch.

On Apple Silicon at `ada07af`, the 112 measured pairs recovered all
original cases and added two fresh public cold controls. Outputs matched,
the worst conservative owned-memory ratio was 1.0487, and all audits
stayed within the configured caps. The original cold cases improved by
4.2% and the new cold controls by 3.8%. Both cold controls recorded native
base lanes with coordinate leaf reads disabled in Rust tests. A resident
jump reused its result with packed acquisition disabled. The original
pressure suite reached its registered floor in five of six cases.
Receipts are under `target/future-measurements/packed-tile-simd-cutover/`.
[Packed acquisition and tests](../src/hashlife/node/packed_leaf.rs)

The [independent 128-tick campaign](../benchmarks/hashlife_packed_tile_128_v2.json)
qualified this default under the version 2 policy. Cold time fell by 3.52%,
2.63%, and 2.83% in three fresh-process trials. The largest target-family
baseline control variation was 0.94%. All eight workload medians passed
their regression allowances. The pressure case reached at least 29,526,476
bytes and stayed within the 32 MiB cap. The largest conservative owned-memory
ratio was 1.026. All results matched, every target showed native base lanes,
and both resident fixtures skipped base dispatch. The earlier version 2
campaign had a 96-tick case that took the separator path and failed its
native lane requirement. Its receipt is retained separately under
`target/future-measurements/packed-tile-simd-v2/`. The passing campaign is
under `target/future-measurements/packed-tile-simd-v2-native128/`.

The packed-leaf trial acquired complete packed shapes and evaluated all four
center cells together in the base kernel. On Apple Silicon, its 98 measured
pairs matched exactly. Median elapsed time fell by 2.9% in the cold family and
2.1% near pressure. Warm time rose by 0.2% and the conservative owned-memory
ratio was at most 1.0487. The cold improvement fell short of 10%, two cold
fixtures took the separator path without reaching the base kernel, and five
of six pressure fixtures reached the registered memory floor. The production
base path retained its existing dispatch. The archived candidate revision is
`3cacd01`. Receipts are under
`target/archived-worktree-evidence/hashlife-packed-leaf/packed-word-replay-3cacd01/`.

## Historical exact-join qualification

In the Apple Silicon exact-join trial, elapsed-time medians in the completed
cold holdout pairs fell by 36.5% for packed parent, 63.0% for the ordered
separator, and 62.8% for seven-mask. The warm-hit shortcut was 0.5% slower in
warm selection. The frozen tile-pressure case failed mandatory allocation in
the baseline at 500,000 bytes. Its missing pairs leave the exact-join holdout
incomplete. The measured pairs reported sampled owned peaks with incomplete
allocation-lifetime coverage. Isabelle2026 checked the ordered separator,
packed parent, centered result, and D4 transport in the source-linked
acceptance build. [Isabelle proof scope](../proofs/packed_join/README.md)

The [second frozen holdout](../benchmarks/hashlife_cutover_pressure_v2.json)
completed all 54 case and candidate
comparisons. The ordered separator and packed parent combination was 63.8%
faster in the cold family, with the other family medians inside the timing
limits. The pressure tile reached 43.1% of its 3,600,000-byte cap, below
the registered 75% pressure floor. The allocator-overlap memory bound reached
109.2% of the baseline lower bound in the pattern case. All three candidates
failed qualification in that exercise.

The third holdout measured 57 case and candidate comparisons, each with
one excluded warmup and seven alternating pairs. The combined setting used
its compiled defaults and exercised both dispatch paths. Its cold median
fell by 64.6%, every non-target family passed the 5% regression gate, and its
conservative owned-peak ratio was at most 1.018. The two 32,000,000-byte
pressure cases demonstrated at least 28,641,532 and 31,919,036 bytes of
live solver allocations across both sides. All result digests and absolute
allocation checks passed. Receipts are under
`target/future-measurements/qualification-v3/`.

The [frozen promotion corpus](../benchmarks/future_promotion_v1.json) is the
machine-readable source of workload inputs, split digests, run counts, and
approvals. Removing descriptive labels did not change any workload or split
membership. The runner verifies both content digests and keeps the holdout
closed while required evidence is incomplete.

## Warm-hit and seven-mask replay

The ordered separator and packed parent join remain the production defaults.
The warm-hit shortcut and seven-mask replacement each produced the same
boards on the frozen v3 holdout. Both fell short of the required 10%
reduction in elapsed time.

Apple Silicon release binaries from `4d51f48` compared the three settings
with the compiled production defaults. The 57 comparisons used one excluded
warmup and seven alternating fresh-process pairs each. All 399 measured pairs
matched their exact result digests. Warm-hit reduced the warm median by
0.2%, seven-mask reduced the cold median by 0.3%, and enabling both reduced
the cold median by 1.2%. All other timing families stayed within the 5% limit.
The largest conservative owned-memory ratio was 1.018. The two pressure
cases reached at least 28,641,532 and 31,919,036 bytes within their
32,000,000-byte cap. Only a Rust documentation line changed between the
measured runtime and the source-linked proof integration at `babf9fb`.
Receipts are under `target/future-measurements/exact-joins-4d51f48/`.
[Frozen v3 holdout](../benchmarks/hashlife_cutover_pressure_v3.json)

## Closed four-tick actions

Blocks stay still and blinkers alternate between two shapes. For a 16×16
parent whose four 8×8 tiles contain only the admitted centered forms, the
engine checks all four words and jumps straight to the correct phase. The
four-tick centered crop has a four-cell margin from the exterior.

The exact guard accepts empty tiles, a central block, and the two blinker
phases at four central positions. The SAT query enumerates the declared input
family symbolically and asks for a disagreement between the listed phase
exchange and B3/S23, including the one-cell halo. Each admitted phase maps to
another admitted phase. On the two phase coefficients the action is a swap over
GF(2), with minimal polynomial `x² + 1`. Reducing the tick power modulo that
polynomial selects the initial or alternate phase without chronological replay.
The production four-tick dispatch uses packed or forced-scalar comparisons.
The SAT solver runs offline against the guard table.

To regenerate the query from the runtime guard table, run from the repository
root with Cargo and Z3 installed.

```sh
mkdir -p target/future-measurements
ASL_CLOSED_ACTION_SMT_OUTPUT="$PWD/target/future-measurements/closed-action.smt2" \
  cargo test --locked --release --lib \
  hashlife::scheduler::packed_parent::closed_action::tests::export_closed_action_sat_query_when_requested \
  -- --exact
z3 -T:30 target/future-measurements/closed-action.smt2
```

Z3 returned `unsat` for the generated query. The fresh-process Apple M2 holdout
compared the integrated defaults against `53d9496` across 14 workloads, with
one excluded warmup and seven alternating pairs per workload. The cold-family
median fell by 63.8%. The three closed cold cases went from 9–15 scheduler
tasks to zero. All result digests, absolute limits, and timing gates passed.
The largest non-target family timing ratio was 1.031, and the conservative
owned-memory ratio was 1.047 or less. Raw evidence is under
`target/future-measurements/quotient-review/`.

The performance result qualifies the integrated defaults on this holdout.
The ownership regressions exercise cross-wave arbitration and active-result
transport separately. The general packed H1/H2 profiles still require their
own promotion evidence.

## Local Measurements

Keep raw reports, detailed logs, and archived evidence in ignored
`target/future-measurements/`. Historical reports already in `target/`
can stay there. Neither the default build nor the normal tests require a
previously generated report.

Build `future_measure` in release mode with `future-work-audit` and
`experimental-future` separately; retain both executables in ignored storage.
Run the controller with their absolute paths:

```sh
ASIMPLELIFE_FUTURE_PROMOTION_RUN=1 \
ASIMPLELIFE_FUTURE_AUDIT_EXE=/absolute/path/to/audit/future_measure \
ASIMPLELIFE_FUTURE_TIMING_EXE=/absolute/path/to/timing/future_measure \
cargo test --locked --release --features experimental-future --lib \
  hashlife::future::promotion::runner::promotion_pipeline_controller \
  -- --exact --nocapture --test-threads=1
```

The controller uses fresh processes and writes
`target/future-measurements/promotion-report.json`. The isolated profile
controller with `ASIMPLELIFE_FUTURE_ISOLATED_BENCH=1` writes
`target/future-measurements/profile-report.json`. Both refuse to replace
existing reports. To retain another run, set
`ASIMPLELIFE_FUTURE_PROMOTION_OUTPUT` or `ASIMPLELIFE_FUTURE_ISOLATED_OUTPUT`
to a different filename inside ignored storage. Redirect standalone
`future_measure` JSON and diagnostic logs there when collecting them.

## Default promotion from repeatable speedups

New version 2 registrations can qualify a small speedup if it repeats and each
workload stays within its allowed regression. Keep earlier registrations and
their original 10% target, timing, and memory gates when reproducing a receipt.

Freeze the workload inputs, target family, and checks for actual dispatch
before collecting any version 2 timings. Use independent inputs for a new
qualification. The controller pins the clean source revision, campaign,
timing and memory-audit binaries, and shared Rust supervisor. The
[packed-tile campaign](../benchmarks/hashlife_packed_tile_v2.json) is the
first version 2 registration.

Run three trials. Each trial takes one excluded warmup and seven alternating
fresh-process pairs per case, with both candidate-vs-baseline and
baseline-vs-baseline pairs. Alternate which comparison comes first and rotate
the case order between trials. Memory-audit processes use the same requests.

- Within each trial, compute each case median of the paired log time ratios.
  Each of the three target-family medians must beat baseline by more than
  the largest absolute target-family control median or 0.25%, whichever
  is larger. A single unusually fast trial cannot qualify an implementation.
- For every workload, compare its median across the three trials with its own
  baseline-vs-baseline noise. Allow a 1% negligible regression or the
  largest absolute control median, with a hard 3% ceiling. Each workload has
  its own gate, including target workloads, so another case cannot hide a
  regression.
- Require exact outputs, the registered native dispatch and warm bypass, no
  full-grid solver materialization, the absolute memory cap, and a
  conservative owned-memory ratio at most 1.05. Near-pressure cases must
  reach 24 MiB under a 32 MiB cap and exercise collection. Correctness,
  cancellation, and applicable source-linked proof checks are separate
  prerequisites for changing the production default.

Use the [version 2 controller](../benchmarks/hashlife_promotion.py) to
register the recorded executable paths before measurement. Keep registration,
raw pairs and reports under `target/`. The original controller remains
available for historical receipts.

```sh
python3 -B benchmarks/hashlife_promotion.py register \
  --campaign benchmarks/hashlife_packed_tile_v2.json \
  --binary-source-revision COMPILED_REVISION \
  --baseline /path/to/baseline/future_measure --candidate /path/to/candidate/future_measure \
  --baseline-audit /path/to/audit/baseline/future_measure \
  --candidate-audit /path/to/audit/candidate/future_measure \
  --supervisor /path/to/isabelle_watchdog-test --output target/packed-tile-v2
python3 -B benchmarks/hashlife_promotion.py run \
  --registration target/packed-tile-v2/registration.json
```

## Exact Join Cutover Measurements

Build the baseline and candidate `future_measure` binaries with separate Cargo
target directories. Build the shared Rust supervisor with
`cargo test --locked --test isabelle_watchdog --no-run`.
The [cutover controller](../benchmarks/hashlife_cutover.py) can run the
[original registered corpus](../benchmarks/hashlife_cutover_v1.json).

```sh
python3 -B benchmarks/hashlife_cutover.py \
  --supervisor /absolute/path/to/isabelle_watchdog-test \
  --baseline-binary /absolute/path/to/baseline/future_measure \
  --binary /absolute/path/to/candidate/future_measure \
  --split selection --output target/future-measurements/cutover-selection.json
```

The controller sends each launch request to the Rust supervisor. Each paired
sample attests its request hash, process identity and result digest. The
controller excludes one warmup pair and alternates execution order across
seven measured pairs. Use a separate report path for the frozen holdout.

For the holdout, pass `--registration` with the frozen corpus hash, the
controller and supervisor hashes, the baseline and candidate executable
hashes, the preregistered target family for each candidate, and the recorded
pair counts and thresholds. The
`holdoutQualification` field evaluates the family timing ratios, matching
results, tracked memory limits, and the owned-memory bound.
`complete` reports collection status.

Build the baseline and candidate again with `future-memory-audit` for the
separate `--baseline-memory-binary` and `--candidate-memory-binary` arguments.
Register their digests with the ordinary timing binaries. The audited and
timed requests must match and return the same exact result digest. Timed
pairs use the ordinary binaries.

The audit begins after request parsing and input construction and ends before
result extraction and the independent oracle. The measured scope contains
synchronous solver construction and operations, including their Rust scratch
allocations. Foreign allocator threads invalidate the evidence. The baseline
lower bound takes the larger of sampled retained capacity and confirmed live
solver allocations after subtracting all live Rust allocations at scope entry.
The candidate upper bound includes all Rust-owned live allocations in that
scope and the engine's modeled inline storage. The separate hard-cap bound
also charges possible overlap inside the allocator during reallocation.
These measures concern requested allocation bytes.

The [third independent corpus](../benchmarks/hashlife_cutover_pressure_v3.json)
uses two seeded session cases capped at 32,000,000 bytes. Each run must
demonstrate at least 24,000,000 bytes of retained or confirmed live solver
allocations. This pressure floor comes from the original selection
session calibration. The corpus also keeps a high-depth tile case in a
separate family. The earlier frozen corpora and their failed gates remain
part of the qualification record.

The multi-segment reclamation test reports total synchronous collection time,
engine and cache slice counts, maximum units, and maximum observed slice
duration. Total time includes allocator calls and yields. The collector
holds its arena and indexes exclusively until publication.

## Experimental bounded first-hit demand

The opt-in `through-first-hit` measurement request covers exactly two
four-tick intervals of the authenticated 32×32 four-channel glider sector.
It requires the identity physical seam, a nonzero affine prior, and a marked
covector whose coefficients sum to zero modulo the requested power of two.
The two supplied dihedral frames relabel chart coordinates; they do not
rotate the physical Life source. The receipt retains the original source
mask, both ordered residues, both complete 16-state no-hit masks, and the
first-hit interval and tick. The separately published eight-tick centered
crop is checked against scalar Life.

With `throughSector` disabled, this same explicit demand uses independent
literal source validation and scalar evolution of all 16 sector members.
The paired diagnostic compares that demand and full crop with the guarded
sector, including acquisition in both arms. It covers one small family and
does not qualify a general simulator speedup, a pressure limit, a physical
seam transport, or an XOR-complement quotient at higher moduli. The sector
and the separate packed-parity experiment remain disabled by default.

## Experimental marked seam demands

The opt-in `faqMarked` control enables an explicitly requested, bounded
marked observation; ordinary Life advances do not request it. The one-tick
mixed-seam request binds two ordered receivers and six inlet labels to one
physical chart, reads the six remaining fixed cells, and uses bounded
three-coordinate count ranges. The four-tick request evaluates only the
backward cones of those receivers at ticks two and four across 64 Boolean
lanes, retaining the 50 inlet assignments with population two through four.
It records both chronological first-hit directions and never substitutes a
marked observation for a complete successor crop. A common D4 frame carries
the chart and ordered marks together; the admitted physical seam has identity
inlet labels. Other seams, mismatched marks, cancellation and insufficient
work budget refuse or use the exact literal fallback. A one-slot memo is keyed
by source root, arena epoch, generation, source and chart origins, and the
complete demand. The option remains disabled by default.

The independently registered V3 held-out diagnostic compared this explicit
marked demand with its literal baseline, including source acquisition. On the
separately pinned replay commit `d6e6c408ea77bb69ec09e759ee3b90760373f71b`,
the repeated-demand family ratio was 0.10253 and the maximum conservative
requested-heap-plus-inline ratio was 1.02109. Both actual evolved-root
pressure cases exceeded 24 MiB of sampled engine-accounted capacity under a
32 MiB cap in timing and audit arms. The local raw report is
`target/future-measurements/faq-ai-mixed-seam/v3-joint-replay/holdout-report.json`.
The unchanged held-out cases also passed on the combined `feaf8c2` source.
The paired ratios were 0.10316 warm, 0.50034 cold, 0.99752 near pressure,
0.99559 on soups, and 1.02664 for snapshot work. The conservative owned-memory
ratio was at most 1.02106. These timings apply to the explicit bounded request.
The final-source report is under
`target/future-measurements/faq-ai-mixed-seam/v3-final/holdout-report.json`.
