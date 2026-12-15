# HashLife Future Reuse and Recurrence

The engine speeds up repeated work in two ways. When parts of the board have
matching edges and matching next states, it can reuse a previous calculation.
When the entire board repeats, including a pattern that has moved, it can skip
whole periods after checking that the repeat is exact. This page explains what
each shortcut checks and how the performance trials were run.

See [Comparing HashLife tile kernels](portable-hashlife-kernels.md) for hardware dispatch and scalar controls.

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

When a new tile of size 16×16 or larger needs a spatial ID, the
[interner](../src/hashlife/canonical/d4_store.rs) compares its four exact
child orbit IDs and normalized frames. It keeps both square actions that bring
each smallest child orbit to the northwest, then compares the surviving
four-label tuples. Equal tuples retain every stabilizer action. Lookup and
rebuilding use the same order. Orbit IDs are local to the current shape epoch;
they are not stable identifiers across reclamation. Smaller packed tiles keep
their complete-word order. The [source-linked proof](../proofs/subjects/d4/Rust_D4_Uniform.thy)
checks the screen and selection of the first minimum. For stable child labels,
splitting a comparison across polls preserves the winner, including when a
poll ends on the fourth equal label. The proof assumes each active comparison
can consume up to four units. It leaves ownership across collection and the
scheduler's supply of work budgets open.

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
[Source-linked correctness scope](../proofs/README.md)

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
[Source-linked proof and trust boundary](../proofs/README.md#two-tick-empty-guard)

The shortcut is enabled by default after independent checks confirmed that it
returned the same results, avoided H2 table construction on admitted inputs,
and passed the timing and memory gates. The [portable workload inputs](../benchmarks/fixtures/hashlife_h2_guard_v2.json)
and [registration policy](../benchmarks/policies/hashlife_h2_guard_policy_v2.json) reproduce
the comparison.

## Shared shape IDs for rotations and reflections

Two copies of a shape can have different orientations on the board. The
`authoritative-d4` build feature gives those copies a shared exact shape ID
and records the orientation separately so seams and returned crops line up.
The default build enables this feature. A child reference uses four bytes for the orbit
number and one for the frame. The snapshot format is unchanged.

For eligible grouped queries, the scheduler looks up the exact owner
key in the resident and active answer tables before constructing an
oriented representative. A miss still runs the ordinary canonical lookup.
Even an owner hit can require an oriented result for the caller. If the
optional transform cache cannot grow, repeated children of the same
parent share their converted result within that join.

The scheduler checks for a cached answer before building overlaps. On a
miss, ordinary and projected tasks can read the physical quadrants and
carry the frame through the child joins. Publication turns the smaller
answer into the owner's frame. During these jumps the packed identity
cache can serve repeated queries without recording the same lookup again
by node number. Eviction can still require reconstruction. Saving and
other consumers can also request a physical orientation.

The packed reader groups Morton bits into 2×2 pieces and reuses an exact
physical word within a batch. It never treats matching orbit minima as
proof of identical placement. The revised default improved repeated queries
and snapshot open and reload in paired trials. Both cold acquisition cases
passed their regression checks. The compact build used less memory on the
same inputs. A separate capped CLI run forced collection, advanced and
matched the reference after reload. [Portable workload corpus](../benchmarks/fixtures/hashlife_d4_native_v1.json) ·
[Pressure policy](../benchmarks/policies/hashlife_d4_native_registration_v2.json)

## Arena reclamation

The `resumable-gc` feature polls one bounded marking slice at a committed
session boundary. A completed mark can filter weak cache references before
dead slots become reusable. Reused slots keep children earlier than parents
and change their generation so an old checkpoint identity cannot match a
different state. The dead-tail API can release complete trailing arena
segments while keeping live nodes at their original addresses. Its owned
continuation holds the session exclusively between polls and returns it on
completion or cancellation. With the feature enabled, the TUI polls this
continuation at a committed advance boundary and keeps showing the last
published frame. Resize, pause, save, and open can restore the session while
reclamation is pending. Full compaction and slot publication are synchronous.
[Collector implementation](../src/hashlife/gc.rs) ·
[Tail continuation and checks](../src/hashlife/session/collection/tail.rs)

Real tail-release and slot-reuse tests preserved the live board and snapshots.
The tail continuation bounds its work per poll. The separate [reserved-step path](reserved-step.md) can reuse interior slots on prepared boards. Its pressure tests check completed generations and allocation attempts. It remains opt-in while overall scheduler latency and throughput are being qualified.

## Experimental Status

The `experimental-future` feature exposes packed H1/H2 leaf and parent
measurement profiles. Parent tuples prove substitution; they do not evaluate
a composed transducer. Decision diagrams are a test-only reference. Their
deterministic work and storage regression uses a fixture owned by the test.

Packed H1 showed reuse in selection. The general packed profiles still
require complete work and allocation evidence on an independent holdout.

The separate warm-hit shortcut and the direct one- and two-tick seven-mask comparison remain experimental controls.
The [shared-input comparison](research/bounded-shared-miter.md) checks whether two packed inputs can safely reuse one centered result.

The guarded constraint-separator control is also off by default. On its
admitted deep cases it can reuse an exact crop for another source with the
same checked seam and mark, including the supported diagonal transpose.
Public Rust tests exercise source acquisition, publication, and fallback.
The runtime alias has a separate formal obligation, and its timing evidence
is scoped to the guarded fixtures.
[Guarded crop implementation](../src/hashlife/scheduler/packed_parent/deep_constraint.rs)

## Wide boards

The default `spatial-jump` feature lets a region answer a short jump from
four overlapping child results at the same time horizon. It checks the
empty-result guard and resident cache before choosing that path. A recursive
root must be at least level 16. Each participating parent needs a margin
of one cell per tick on all sides of the requested crop. For a parent of
side S the shared horizon is at most S/8 ticks. Longer jumps split time. A four-tick miss
on a 16×16 parent in this path uses the checked seven-mask calculation.

The wide-board improvement repeated across independent paired trials with
matching results. The warm, ordinary and pressure controls passed the timing
and memory limits. This evidence covers the guarded spatial path. See the [separate D4 qualification](#shared-shape-ids-for-rotations-and-reflections)
for the independent orbit and memory checks.
[Compare the schedulers](reserved-step.md#large-compressed-boards) or use
the [portable confirmation cases](../benchmarks/fixtures/hashlife_spatial_confirmation_v2.json).
For the paired runner, build both binaries with `--no-default-features` and
`packed-leaf`. Add `spatial-jump` only to the candidate. Use
`experimental-future` for timing and `future-memory-audit` for allocation checks.

## Packed tile SIMD

The default `packed-leaf` Cargo feature feeds oriented, complete level-2 shapes
directly to the existing one-tick base kernel. A level-2 tile is 4×4 and the
centered output is 2×2. Four or more lanes use NEON or AVX2 on the
supported hosts. Smaller batches and hosts without the selected SIMD
instructions use the same calculation on packed scalar words. The level-3
8×8 path supplies packed inputs for the existing level-4 separator.
Cache hits and certified higher-level actions retain their early dispatch.

The packed tile handoff became default after the cold improvement repeated
across three independently paired trials and exceeded the measured baseline
noise. The workloads passed their timing, memory, correctness, and pressure
gates. Public controls check that cold misses use native base lanes while a
resident lookup skips tile acquisition. [Portable campaign](../benchmarks/fixtures/hashlife_packed_tile_128_v2.json) ·
[Packed acquisition and tests](../src/hashlife/node/packed_leaf.rs)

### Optional one-tick parent kernel

With `--features parent-miss-kernel`, a HashLife miss can update an 8×8
parent in one packed word and return its 4×4 center. For a 16×16 parent,
four overlapping windows supply the complete halos of the four output blocks.
These are word operations. The native vector lanes above belong to the
separate 4×4 base kernel.

The planner can reuse a resident one-tick result when the source, placement,
epochs, reuse revisions and cache entry still match. Fresh sessions keep
the usual backend selection. The measured benefit was clearest on replay.
Cold measurements did not establish a consistent advantage, so this feature
remains opt-in. The new kernel has scalar differential tests. The existing
Isabelle parent proof covers the original implementation only.

## Guarded minimum over a Life seam

The experimental minimum demand finds the lowest weighted cost at two Life
receivers and retains every inlet assignment that attains it. It checks the
current source and ordered seam before using the accelerated path. Requests
outside the certified chart use an exact local evaluation.

The one-tick chart varies ports 0 and 5 along its row axis and ports 1 and 2
along its column axis. Ports 3 and 4 are fixed dead for this demand. Each
axis uses binary order. Two receiver factors represent the 16 assignments
without building a child response table. The engine reads six fixed source
cells, verifies every adjacent ordered cost minor, and uses monotone row
minima only when all nine inequalities pass. The output includes the exact
cost and a 16-bit mask of every tied physical inlet assignment.

This cost-only demand is an opt-in `experimental-future` measurement request.
It has no bearing on ordinary advancement, full response counts, or
chronological first-hit witnesses. An independent local Life oracle checks
the measured result. The existing four-tick continuation owns its separate
ordered observation and first-hit contracts.

In a default build, call
[`HashLifeSession::four_tick_cost`](../src/hashlife/session/monge_cost.rs)
to read a four-tick cost directly from the current universe. Supply the
16×16 chart origin, six ordered inlet coordinates and two ordered mark
coordinates in world space. The engine accepts a common rotation or
reflection. It refuses inconsistent labels, cancellation and insufficient
budget. A valid chart that fails the cost inequality still returns an exact
answer with `certified = false`. Certification alone does not promise a
speedup. Checking the ordering can cost more than a full scan.

For an aligned 16×16 or 32×32 source, the query first checks whether the
stored prefix and framed quadrant identities determine the whole chart.
If they do, it reads the marks without opening child rows. Otherwise the
default build uses packed tiles for an aligned chart and exact cell reads
elsewhere. Ordinary Life advancement never issues a cost query.

For repeated costs on one board, `session.cost_parent()` borrows the
session until the binding is dropped. Its first successful `query` stores
the two marked bit sets at both times. Later calls may change the weights
or the row and column order. They refuse a different placement, frame or
sector. Set the last argument to `false` for a full scan of the stored
factors. A fresh `four_tick_cost_direct` query opens the source every time.
For guarded latent queries, the binding remembers the last requested order
and up to ten weight classes. The first query in a class checks curvature
after minimizing over the latent bit and keeps the winners from either
the guarded search or its exact fallback. Subsequent queries recompute the
numeric minimum with the new weights. The axes, origin and positive ratios
of 1/2, 1 and 2 separate classes because each minor compares sums of two
binary-mark costs. The arithmetic proof covers these comparisons for fixed
factors. The [session tests](../tests/monge/physical_cost.rs) check reuse
and order changes. These marked costs cannot certify an entire evolved tile.

The four-tick sector carries both values of one latent cell across 32 projected
seam assignments. The requested row and column orders are checked as
permutations. The engine checks all nine adjacent Monge minors before its
monotone minima search. Receiver bit factors at ticks two and four preserve
both latent completions, and a two-bit mask records each physical assignment's
minimizing latent value or tie. Natural order for the saved carry fixture fails
the check and uses the exact evaluator.

A separate two-port sector fixes inlets 0 and 5 live and 1 and 4 dead. Inlets
2 and 3 vary, and the source supplies the carry at (6,8). The exact tick-four
cost minor guards the 2×2 contraction. The path records all minimizing input
pairs and the tick-two and tick-four receiver factors. Neither cost-only sector
authorizes a chronological first-hit shortcut.

## Historical exact-join qualification

The ordered separator and packed parent join became defaults after they
qualified together on a [frozen corpus](../benchmarks/fixtures/hashlife_cutover_pressure_v3.json)
with matching outputs, real pressure and audited owned memory. Earlier
campaigns exposed missing pressure cases and incomplete allocation coverage.

Warm-hit and seven-mask produced matching results. Their historical trial
fell short of its registered timing gate, so they remain experimental
controls. [Source-linked proof scope](../proofs/README.md)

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
mkdir -p evidence
ASL_CLOSED_ACTION_SMT_OUTPUT="$PWD/evidence/closed-action.smt2" \
  cargo test --locked --release --lib \
  hashlife::scheduler::packed_parent::closed_action::tests::export_closed_action_sat_query_when_requested \
  -- --exact
z3 -T:30 evidence/closed-action.smt2
```

The generated discrepancy query is unsatisfiable for the declared guard.
The guarded dispatch passed its scoped correctness and performance checks
and is enabled by default. Ownership regressions separately exercise active
result transport and duplicate work across discovery waves.

## Local Measurements

Save generated registrations, raw measurements, and proof output locally
under ignored `evidence/` outside Cargo’s build directory. Before running
`cargo clean`, preserve older receipts and private work outside every Cargo
target directory. Checked-in benchmark definitions and tests
contain portable policy and workload inputs.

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

Both profile measurement controllers use fresh processes and refuse to
replace existing reports. Set `ASIMPLELIFE_FUTURE_PROMOTION_OUTPUT` or
`ASIMPLELIFE_FUTURE_ISOLATED_OUTPUT` to distinct files under the local
evidence directory. The isolated controller is selected with
`ASIMPLELIFE_FUTURE_ISOLATED_BENCH=1`.

## Default promotion from repeatable speedups

New version 2 registrations can qualify a small speedup if it repeats and each
workload stays within its allowed regression. Keep earlier registrations and
their original 10% target, timing, and memory gates when reproducing a receipt.

Freeze the workload inputs, target family, and checks for actual dispatch
before collecting any version 2 timings. Use independent inputs for a new
qualification. The controller pins the clean source revision, campaign,
timing and memory-audit binaries, and shared Rust supervisor. The
[packed-tile campaign](../benchmarks/fixtures/hashlife_packed_tile_v2.json) is the
first version 2 registration.

The [D4 comparison](../benchmarks/fixtures/hashlife_d4_unified_v2.json) measures the
cost of sharing a shape across rotations and reflections. Both sides use
packed leaves, the packed parent, the separator and the certified empty
guard. Only the candidate uses the recursive D4 owner. Repeated queries must
show distinct physical roots sharing an owner with a nonidentity frame.
Cold acquisition, native snapshot open and reload, and four pressure cases
remain separate regression checks. Pressure runs must report bounded GC
slices. This campaign has its own seeds and orbits, disjoint from both
splits of the earlier native comparison. A registration alone says nothing
about whether the candidate is faster.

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
  conservative owned-memory ratio at most 1.05. The original pressure gate
  requires both builds to reach 24 MiB under a 32 MiB cap and collect.
  The [split D4 gate](../benchmarks/drivers/hashlife_d4_split_qualify.py) keeps
  equal-work timing separate when the candidate avoids that pressure.
  A distinct registered CLI case must reach the floor, reclaim memory,
  finish within the cap and match the reference after reload. Correctness,
  cancellation, and applicable source-linked proof checks are separate
  prerequisites for changing the production default.

For new D4 orbit measurements, `d4-joint-v2` records which allocations
overlap the engine itself. The first three audit samples mark solver entry,
the end of engine setup, and the end of the queries. Only the heap peak
between the last two samples can be combined with the inline fields charged
throughout that interval. Subtract the bytes already live at entry first.
Take the largest of this lower bound, the solver heap lower bound and the
sampled retained bytes. The upper bound still counts the whole engine and
the full process heap peak. Session workloads and `d4-joint-v1` receipts
retain the earlier bounds.

Use the [version 2 controller](../benchmarks/drivers/hashlife_promotion.py) to
register the recorded executable paths before measurement. Keep registration,
raw pairs and reports under `evidence/`. The original controller remains
available for historical receipts.

```sh
python3 -B -m benchmarks.drivers.hashlife_promotion register \
  --campaign benchmarks/fixtures/hashlife_packed_tile_v2.json \
  --binary-source-revision COMPILED_REVISION \
  --baseline /path/to/baseline/future_measure --candidate /path/to/candidate/future_measure \
  --baseline-audit /path/to/audit/baseline/future_measure \
  --candidate-audit /path/to/audit/candidate/future_measure \
  --supervisor /path/to/isabelle_watchdog-test --output evidence/packed-tile-v2
python3 -B -m benchmarks.drivers.hashlife_promotion run \
  --registration evidence/packed-tile-v2/registration.json
```

A new version 3 performance registration uses `schemaVersion: 3` and
`qualificationKind: "performance"`. It compares exact outputs, paired elapsed
time, owned memory and observed child peak RSS for each workload. Ordinary
workloads do not need to fill a particular fraction of their memory cap.
Version 2 registrations retain their original pressure requirements.

GC changes also need a separate pressure check. Build the audited candidate
and the shared Rust supervisor from the same clean checkout. Set `SUPERVISOR`
to the executable path printed by Cargo. Use a fresh output directory for
each registration.

```sh
cargo build --release --locked --bin future_measure --features reserved-gc-step,future-memory-audit
cargo test --locked --test isabelle_watchdog --no-run
mkdir -p evidence
python3 -B -m benchmarks.drivers.hashlife_gc_qualification register \
  --candidate target/release/future_measure --supervisor "$SUPERVISOR" \
  --binary-source-revision "$(git rev-parse HEAD)" --output evidence/gc-pressure
python3 -B -m benchmarks.drivers.hashlife_gc_qualification run \
  --registration evidence/gc-pressure/registration.json
```

The controller runs the [wide soup](reserved-step.md#reproduce-the-pressure-audit)
with at least 24 MiB initially retained under a 32 MiB cap. Both advances must
reuse reclaimed slots at that cap. The controller checks the committed cells
and reloaded snapshot against an independent Life simulation. It requires
measured GC slices of at most 4,096 charged units and zero allocation attempts
in the advance window. This bounds measured GC work, not elapsed time. GC
promotion requires both this result and the paired performance result.

## Exact Join Cutover Measurements

Build the baseline and candidate `future_measure` binaries with separate Cargo
target directories. Build the shared Rust supervisor with
`cargo test --locked --test isabelle_watchdog --no-run`.
The [cutover controller](../benchmarks/drivers/hashlife_cutover.py) can run the
[original registered corpus](../benchmarks/fixtures/hashlife_cutover_v1.json).

```sh
python3 -B -m benchmarks.drivers.hashlife_cutover \
  --supervisor /absolute/path/to/isabelle_watchdog-test \
  --baseline-binary /absolute/path/to/baseline/future_measure \
  --binary /absolute/path/to/candidate/future_measure \
  --split selection --output evidence/cutover-selection.json
```

The controller sends each launch request to the Rust supervisor. Each paired
sample attests its request hash, process identity and result digest. The
controller excludes one warmup pair and alternates execution order across
seven measured pairs. Use a separate report path for the frozen holdout.

The [legacy registration generator](../benchmarks/drivers/hashlife_cutover_registration.py)
adds local executable pins to a portable policy. Pass
`--policy`, `--corpus`, the same timing and audit executables, and the
supervisor. Write its `--output` below `evidence/`.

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

The [third portable corpus](../benchmarks/fixtures/hashlife_cutover_pressure_v3.json)
uses two seeded sessions with a 32,000,000-byte hard cap and a 75% pressure
floor. New version 2 runs use their own registered workload, cap, and noise
rules.

The multi-segment reclamation test reports total synchronous collection time,
engine and cache slice counts, maximum units, and maximum observed slice
duration. Total time includes allocator calls and yields. The collector
holds its arena and indexes exclusively until publication.

## Experimental bounded first-hit demand

The opt-in `through-first-hit` measurement request covers exactly two
four-tick intervals of the authenticated 32×32 four-channel glider sector.
It accepts a physical seam that maps the four patch centers by one of the
eight square symmetries, a nonzero affine prior, and a marked covector whose
coefficients sum to zero modulo the requested power of two. The physical
symmetry acts on the whole 32×32 state between the two four-tick intervals.
The two supplied dihedral frames separately relabel chart coordinates. The
receipt retains the original source mask, both ordered residues, both complete
16-state no-hit masks, and the first-hit interval and tick. The reported
eight-tick centered crop includes the physical seam and is checked against
scalar Life with the seam applied between intervals. The caller reads the
first observation at tick four before applying the seam. It reads the
transported channels at tick eight. A different read order can change the
first hit even when the final cells agree.

Rust callers with `experimental-future` can use
`HashLifeSession::through_seam_query` on a loaded board. The result contains
the centered crop and both residues. The first hit uses zero-based interval
indices, so 0 means tick four and 1 means tick eight. The query leaves the
board at its current generation. An unsupported chart, insufficient budget
or cancellation returns `None`. See the [independent Life comparison](../tests/encoded/through_seam_session.rs).

The optional `through-first-hit-masks` feature computes the two no-hit
masks directly for modulus eight and weights `[1, -1, 0, 0]`. It first
authenticates the full source and physical seam. The first mask selects
the inputs that cancel the initial prior. The second keeps only those
inputs whose two marked bits agree after both frame changes. The receipt
records whether this shortcut ran. This packed shortcut currently admits the
identity physical seam; other supported seams use the exact interval path.
Neither route changes the spatial node identity.

For this particular observer the 128 possible input and prior combinations
form 22 classes if observation stops on a hit, 58 for the whole hit stream,
and 120 for exact residues. The [finite classifier tests](../tests/encoded/four_glider_classifier.rs)
check these distinctions. The runtime keeps both exact residues even
when two inputs have the same stopping behavior.

The same explicit demand accepts ordered powers of the 12-cycle
`(0 20 13 17 8 22 3 19 16 15 ∞ 1)` from the checked Golay coordinate
permutation. A frame lists four consecutive labels from this cycle. The
authenticated glider sector acts on four channels, so its chart permutation
is the power modulo four. The receipt also carries both full powers and their
composition modulo twelve. This retains the three lift sectors for subsequent
ordered observations. Both intervals must use the encoded representation.
The complete 32×32 source must match the guarded four-channel sector. The
receipt retains the physical seam separately from the encoded powers; their
sum modulo twelve describes the label component, not a replacement for the
physical transformation. The literal reference derives the cycle independently from the Möbius map over F23 and evolves all 16 channel
states. Public tests cover forward and reverse first hits, a nonzero prior,
wrong seam, malformed chart labels, and marked covector refusal. This
sector does not install a new shared result cache.

The no-hit continuation carries the live channel mask and accumulated prior
through the first interval before evaluating the second interval. It only
continues source assignments whose first residue is zero. A separately
requested second residue is pulled back through the composed frame when the
first interval already hit. The receipt records how many assignments needed
the continuation. An independent bounded mod-25 matrix control checks the
125-class receiving projection for binary increments and a hidden-row
counterexample. The Life
sector currently admits power-of-two moduli.

With `throughSector` disabled, this same explicit demand uses independent
literal source validation and scalar evolution of all 16 sector members.
The paired diagnostic compares that demand and full crop with the guarded
sector, including acquisition in both arms. It covers one small family and
does not qualify a general simulator speedup, a pressure limit, a physical
seam transport, or an XOR-complement quotient at higher moduli. The sector
and the separate packed-parity experiment remain disabled by default.

## Experimental disconnected chart readout

This query lets a caller inspect twelve separated patches once, then reuse the
result with a different order and weights. It does not move cells or advance
the universe. With `experimental-future`, `HashLifeSession::disconnected_atlas`
checks a fixed 4×3 arrangement of twelve 7×7 charts and requires every chart's
outer rim to be dead. It samples the source once and stores each center's
one-tick B3/S23 result. The context keeps an exclusive session borrow until it
is dropped; cancellation, an invalid origin, inadequate budget or a live rim
returns `None` without publishing a partial context.

`readout` virtually cycles those twelve complete chart results and their
weights together. Shifts are 0–11, each weight and the prior are 0–7, and the
forward and reverse first-hit results use the first nonzero accumulated sum
modulo eight in their respective event orders. Reuse reads no source cells.
The [transport proof](../proofs/subjects/encoded/Rust_Disconnected_Atlas_Transport.thy)
tracks arbitrary powers of the twelve-label action. Its square has order six.
Two shifts compose by addition modulo twelve when both the chart marks and
observer weights move together. The forward and reverse traces are evaluated
after placement. Individual mark patterns can repeat sooner than the labels.
An invalid shift, weight or prior, or cancellation, returns `None`; retry is
possible. The cycle is a label operation on this bounded observation, not a
physical seam, a twelve-fold symmetry of Life, a full successor cache, or an
ordinary HashLife advance. See the [public scalar and refusal checks](../tests/encoded/planar_atlas_boundary.rs).

## One-tick joint queries

With `experimental-future`, `HashLifeSession::planar_tick_one` varies four
input cells and reports which of the sixteen assignments satisfy all four
requested outputs together. A zero mask means no assignment works. A refused
query returns `None`, including when the read budget is too small.

Use `planar_tick_context` to bind up to eight groups of outputs on the same
four inputs. Joining the stored masks reads no more cells and preserves
correlations around corners. The context borrows one session and rejects
handles from another context.

For groups with different inputs, `bind_ports` and `project` identify shared
cells by their physical coordinates. Projection reports whether each retained
assignment has a solution. It refuses a missing input inside a dependency
halo or a join that needs more than four variables at an elimination step.
It does not count solutions. This one-tick result cannot justify replacing
a spatial node or predicting later ticks.

## Marked seam queries

A marked query asks what happens at two chosen cells if six nearby inputs
change. Ordinary Life advances skip this work. Rust callers with a loaded
session can ask for both tick two and tick four in one call.

```rust
use a_simple_life::hashlife::MarkedFourTickDemand;

let demand = MarkedFourTickDemand {
    frame: 0,
    seam: [0, 1, 2, 3, 4, 5],
    marks: [(6, 7), (8, 7)],
    weights: [2, 5],
};
let mut query = session.marked_four_tick();
let result = query.query((0, 0), demand, 10_000);
```

The origin locates a 16×16 square. Carry both marks through the same rotation
or reflection as the chart and keep the inlet labels in order. Unsupported
seams, mismatched marks, missing input, coordinate overflow and cancellation
return `None`. An insufficient fast-path budget selects the exact scalar
calculation. Its cost can exceed that budget.

The default build computes only the cells that can affect the two readings.
It packs 64 possible input assignments together. The 50 assignments with
two to four live inputs are valid. For each reading the coefficient is the
number of pairs in the weighted live count, reduced modulo 25. Starting
from (1, 2), a coefficient c updates (a, b) to (ca + b mod 25, a).
The forward and reverse arrays report which reading first reaches a = 3
in each order. Values 1 and 2 identify the first and second reading, 0
means no hit, and 255 marks an excluded assignment. Reversing the readings
does not run Life backwards.

Keep the query alive to reuse its last matching result. For two placements
that you expect to query repeatedly, call
`query.bind_equivalent(other_origin, other_demand, budget)` after a packed
result. It computes the other chart once, charges 256 extra comparison
units and returns the total work on success. Both placements must use the
same weights. Each can have its own checked orientation. Only an exact
match across both coefficients and both hit orders for every assignment
lets subsequent calls to `query.query` reuse the same response. A refusal
leaves the old binding in place. An ordinary cold packed result replaces it.

Dropping the query frees
the memo and lets the session advance again. A marked answer cannot replace
a complete successor crop. The separate one-tick mixed-seam experiment
still requires explicit activation.

Run `cargo test --locked --release --test faq_public_query` for the public
example and snapshot check. To measure the cost of binding two placements,
run `cargo test --locked --release --test faq_public_bench faq_paired_placements -- --exact --ignored --nocapture`.
It times the initial query, certification and subsequent reads, with separate
unbound and baseline control samples. The pressure case requires at least
24 MiB retained under a 32 MiB engine limit when the query begins. Session
setup is outside the timing window. For the full set of benchmarks, run
`cargo test --locked --release --test faq_public_bench -- --ignored --nocapture`
to compare the public query and scalar fallback with fresh sessions. The
output separates setup from query time and reports retained bytes before
and after reclamation. The [diagnostic benchmark](../benchmarks/drivers/hashlife_faq_v4.py)
uses a persistent session memo under `experimental-future`. It compares the
same solver with literal evaluation and checks pressure on unrelated work.
See the [proof scope](../proofs/TYPED_IMPORT_README.md) for the
checked sampler, receiver and fallback obligations.

### Experimental six-tick queries

These library queries ask how changing particular input cells would affect
two marked cells after two, four and six ticks. They leave the current board
alone. Enable `experimental-future` to use them. Ordinary Life evolution
does not request these observations.

* [`marked_six_tick`](../src/hashlife/session/faq_six_demand.rs) works on one
  24×24 chart. It can drop input bits only when they cannot affect any
  reading. The result still indexes all 4,096 assignments. Both modes read
  fixed source cells and reserve space for the worst case.
* [`marked_parent`](../src/hashlife/session/marked_parent.rs) borrows the
  current session. Bind each 15×13 chart once. A pair shares a boundary
  column, including a single variable cell. A 2×2 join also checks the
  supplied vertical boundary bits in physical order. A valid join reads the
  bound responses without reopening the source. Handles expire with the
  borrow. A mismatched placement, short budget or cancellation can return
  `None`. Check that result before using any observation.
  Use `marked_parent_cancellable(&cancelled)` with a cheap, non-panicking
  predicate to interrupt binding or contraction. An interrupted bind
  consumes no slot. Clear the signal before retrying on the same borrow.
* For a pair or grid, each time step contributes one reading per chart in
  row-major order. A hit is a one-based event index in the requested
  observation order. The receiver carries the supplied prior through every
  event modulo 25, even after the first hit.

The [polynomial query](../src/hashlife/session/parent_polynomial.rs) counts
ways to select live tick-six marks over all private and shared inlet choices.
It returns four coefficients modulo 65,537, one per outer bit pair.
`repeated_pair_coefficient` explicitly constructs a periodic strip from a
bound pair. Matching fixed outer columns are required. This says nothing
about whether the rest of the loaded board repeats. Low orders use truncated
convolution. With projection requested, large supported orders can use
finite Cauchy extraction with more sample points than the polynomial degree.
The [coefficient proof](../proofs/subjects/faq/Rust_Parent_Jets.thy)
starts with each child’s 64 tick-six readings. Every live mark contributes
one factor of (1 + Z). The west and east inlet bits choose a matrix entry.
The proof checks the counts, the ordered product across a shared inlet
and the coefficient recovered by projection. The physical board tests
below check how the readings are built.
These residues cannot be substituted into the modulo-25 receiver.

Run the [public checks](../tests/faq/faq_public_query.rs) with
`cargo test --locked --release --features experimental-future --test faq_public_query`.
The [pair oracle](../tests/faq/marked_parent_polynomial.rs) enumerates all
2,048 assignments. It also composes an asymmetric pair 128 times by direct
counting and checks orders 128, 256 and 512 against both Rust paths.
The [grid oracle](../tests/faq/marked_grid.rs) checks
physical placement and ordered readings. These tests do not establish an
unrestricted equivalence between different source boards.
