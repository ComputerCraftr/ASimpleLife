# Reserving packed advances under pressure

A caller can set aside room for the next generation before running short of
memory. The session keeps the last complete board while the next one is being
built. A cancelled step may leave reusable interned rows, but it must leave the
published generation, position and cells unchanged.

The default build enables `pooled-loader-scratch` and `reserved-gc-step`.
For a generation-zero grid, the loader tries to prepare packed tiles within
the engine limit. It can reuse that workspace for joins during advancement.
The headless CLI selects the ordinary loader up front for grids of at most
four occupied chunks and for sources outside bounded admission. Once tile
construction starts, the loader keeps the partial build while requesting a
smaller batch if necessary. If that fails, it reports the refusal and leaves
the destination unchanged. It does not load the same grid a second time.
The budget covers engine storage, scratch and transient reservations. Input
parsing, terminal rendering and process overhead are outside that budget.

The polled scheduler can prepare a single step automatically. A synchronous
one-tick call below both the soft limit and half the hard limit keeps the
ordinary advance so repeat detection can compare successive DAG witnesses.
For longer requests it also checks the whole horizon before preparing a step when pooled join
storage is available and the session retains more than half its limit.
Reclaimed rows can be reused without returning bytes to the operating system.
A completed vacancy probe can survive capacity growth only before shape
lookup starts and while the scheduler, epochs, row counts and index revisions
still match. Otherwise the join probes again. Bounded cleanup clears deleted
entries in a probe group only when the group already has an empty lane.

For explicit reservation, the caller sets the
limits, requests `reserve_step_rows` and `reserve_gc_shape_workspace`, and
checks both results before starting. A current reservation admits the packed
path through `into_polled_advance` or `into_polled_advance_interruptible`,
including supported multi-generation requests. `into_reserved_step` remains
available for an explicit single tick. The reservation counts against the same
hard limit as the session. An unsuccessful reservation may retain capacity.
The ordinary scheduler remains the default when admission is unavailable.

When the caller takes the session back after success or cancellation, a
previously admitted stream can renew its reservation for the last committed
board. It retains the original row limit. Each new request checks the current
root, generation, table revisions, workspace, geometry and memory cap again.
Explicitly requesting a single step cannot create an automatic reservation.

The stream accepts one retained committed root at levels 2 through 12 with
room for its enlarged geometry and continuation. Other geometries use the
ordinary scheduler. The session is exclusively owned while unpublished sibling
nodes are in flight, and GC is excluded until the tick is committed or cancelled.
For multiple ticks, each complete generation is published before reclamation
and the next tick. Cancellation reports the number of committed generations.
A poll visits up to 64 construction stages with a shared 4,096-unit budget.
A stage can stop partway through finding a free slot, probing a table, building
a packed tile or combining siblings. The ordinary shape index and physical
index keep their probe positions across polls. A prepared vacancy is usable
only while its index revision is current. A small table of exact 2×2 results
lives for one exclusive tick. The producer extracts all four 2×2 masks
from a packed crop and consumes consecutive cached children in one stage.
A missing child still goes through the resumable join. An aligned input
uses the grid’s occupied 8×8 chunks when those records take no more scratch
space than individual cells. This avoids a temporary entry per live cell
even without the D4 owner. The stream skips an aligned block of 64 output
tiles only after checking that the source block and its three neighbours
covering the top, left and diagonal boundary are all empty.

These charges do not bound a whole poll when a reservation runs out, an index
must grow or rehash, or the authoritative D4 path needs synchronous
normalization. Those cases retain the exact fallback. The pressure checks
exercise sufficient capacity, cancellation and completed generations. They
do not establish a universal pause guarantee or a repeatable throughput win.
Allocation-free operation depends on sufficient reserved capacity.

A failed reserved build restores the last committed board and remains exclusive.
The next poll invalidates weak owners in a fixed cleanup phase before returning
the original error. Returning the owned session early performs that same cleanup.
Segmented pages may remain reserved and accounted for until later reclamation.

## Reproduce the pressure audit

Use the two original two-state Macrocell files in load order. To reproduce the
inputs, use the writer in `tests/support/gc_macrocell_fixture.rs` at side 2048
with the initial soup and the edited soup from `expected(0)` in
`src/bin/future_measure/gc_pressure.rs`. The original is the soup before the
4,096 edits. Run each mode in a fresh process.

```sh
cargo build --locked --release --bin future_measure --features reserved-gc-step,future-memory-audit
for mode in advance repeat cancel interrupt rollback recover multi partial; do
  target/release/future_measure --gc-pressure-audit "$mode" original.mc edited.mc || exit 1
done
```

A separate, predeclared larger-input supplement uses `--wide-soup` in place of
the two file names. It constructs a 1,728 × 1,728, 37% soup with seed
`0xc48703ab952e61fd`, loads it through `try_load_grid`, toggles 4,096 cells
with the same deterministic edit formula as the original fixture, and loads
the edited board through the same public API. Its row and shape workspaces are
225,280 and 229,376 entries. Run the same modes in fresh processes:

```sh
for mode in advance repeat cancel interrupt rollback recover multi partial; do
  target/release/future_measure --gc-pressure-audit "$mode" --wide-soup || exit 1
done
```

For the larger input, rollback and recovery first cancel after 16 advance
polls. At that point traversal may still be crossing empty space. A second
attempt cancels after 4,096 advance polls and requires actual slot reuse
before any successful retry.

The supplement uses the same 32 MiB hard cap and 24 MiB minimum initial
engine-owned footprint, exact-board and snapshot checks, allocation-attempt
checks, and cancellation/retry gates. As in the original audit, fixture loads
and explicit reservations precede the measured advance window; the hard cap
is installed before reservation and advance. A fixture that does not reach
the minimum or fails loading remains a failed pressure result.

The audit checks a successful step, two successive steps, an ordinary-entry
two-tick continuation, early cancellation, cancellation after one committed
tick, partial construction and retry paths. It counts Rust allocation attempts
from just before reapplying the pressure limits through return of the session.
Fixture loading, explicit reservation, reporting, snapshot round-trip and
the independent Life calculation happen outside that window. The budget covers
owned memory and the inline continuation. Process RSS and end-to-end speed
require separate measurements.

## Checking pressure with compact indexes

The future-profile selection test still runs the original tile pair at its
declared limit. With `reserved-gc-step`, compact indexes can keep the same
work below the pressure floor. This build also runs the pair at a separate
3 MiB limit and requires the same digest, successful requests and at least
75% retained usage there. Only the original registered limit counts for
version-one promotion. The 32 MiB session audits above remain independent.

## Reclaiming cached results during a jump

The default `pressure-result-reclaim` feature lets an active jump free
recomputable result caches when a mandatory allocation would otherwise fail.
Discovery pins resident dependencies in the active result table before
reporting hits. This keeps their answers available if the resident copy goes
away. The engine first checks whether releasing only canonical mappings
would suffice. It releases result storage only if the entire reservation
would then fit, including existing temporary reservations. It stops filling
the optional jump cache for the rest of that active jump.

This is separate from the prepared single-tick traversal. The active table,
live arena and transform rows still have to fit. A large jump can still
return an allocation error. Use `future-memory-audit` with
`ASL_TRACE_HASHLIFE_MEMORY=1` to inspect retained components, sampled peak
attribution, the last denied reservation and D4 reconstruction counts.
These figures measure engine storage. Measure process RSS separately.

With `pressure-sharded-active`, one active result index is split into 64
parts using the high bits of the fingerprint. A lookup still compares the
complete key. Only the affected part grows, reducing the need to hold an
entire old and new table at once. Empty parts allocate no backing storage.
The budget includes the extra inline headers. Skewed fingerprints can still
concentrate requests in one part, and partitioning does not reduce the size
of an individual result.

With `pressure-jump-backoff`, a session can retry a large jump as smaller
jumps after a memory budget refusal. It first rolls back the failed jump.
At a safe boundary with a single retained root, it releases temporary
results and optional caches and invokes the existing collector. That
collection can still pause the caller. Each retry halves the maximum jump
for the rest of the request. Already completed segments stay committed.
Cancellation, allocator failures and a refused single tick remain errors.
This option does not raise the budget or guarantee allocation-free retries.


With `pressure-shape-trim`, a successful arena compaction also releases
shape-row segments wholly beyond the rebuilt registry's
live length. The release uses the existing 4096-unit GC slice accounting and
does not allocate or move live rows. It leaves the mandatory shape and node
indexes in place, and it does not run after a mark-only collection. Allocator
and OS latency are included in measured slice time but are not work units.
This is an independent opt-in candidate; its effect depends on the amount of
dead shape storage and should be measured with exact snapshot comparisons.

When `pressure-dense-active` and `pressure-shape-trim` are both enabled,
the engine can also return memory held by an empty jump-answer table.
It does this at a pressure safepoint after compaction or when dropping
optional caches is enough. Live answers stay in place. One 4,096-unit
slice covers the unused pages and, if there is room, the directory and
shard buffers. Any remaining capacity stays charged and reusable.

## Large compressed boards

For the default overlap rules and the packed four-tick fallback, see
[wide boards](future-recurrence.md#wide-boards). The options below change
how the engine stores pending work and completed results.

With `pressure-reuse-edges`, the scheduler can reuse a waiting-list entry
after it has removed the completed key and notified its waiter. The free
list lives inside the current jump's edge buffer. Live waiters and retained
DAG nodes never enter that list. The allocation limit still applies when
a new entry is needed. A failed jump drops this scratch state.

The default `pressure-compact-active` feature removes a duplicate
fingerprint from the sharded active-result index. Each probe still checks
the exact four child IDs, their occurrence frames when applicable, the
level, jump exponent and symmetry decision. The fingerprint selects a
bucket and never authorizes a match on its own.

To isolate the scheduler change, keep packed leaves enabled in both runs.
Choose an absolute generation later than the saved one and use distinct
output files. The optional waiting-list optimization stays off in both runs.

```sh
cargo run --locked --release --bin a_simple_life \
  --no-default-features --features packed-leaf \
  -- --headless --load start.hldb --target-generation 512 --export-binary ordinary.hldb
cargo run --locked --release --bin a_simple_life \
  -- --headless --load start.hldb --target-generation 512 --export-binary projected.hldb
```

These experiments leave the default memory limits unchanged. The explicit
`--hashlife-memory-mib` limit covers engine allocations. Measure process
memory separately. Successful small jumps do not establish that a larger
request will fit.

### Reusing storage during a jump

Two default features reduce the space needed while one jump is in progress.
`pressure-reuse-tasks` lets a later recursive task use a slot after the
older task has finished notifying its dependents. Slots still referenced
by a buffered first phase stay reserved. `pressure-dense-active` stores
completed answers in shared pages of 4,096 rows. A growing shard rebuilds
its index of row numbers without copying the answers. A lookup still
compares the full key, even when two fingerprints collide.

For a paired check, repeat the command above with both feature names
appended to the feature list. Compare the reloaded boards and generation
before comparing memory or elapsed time. Rows stay pinned during a jump,
so a jump can still exceed the budget. Probe counts do not cover all
insertion and rehash work. Neither feature guarantees a bound on elapsed
time or process memory.

The default `pressure-compact-answer` layout stores the fingerprint
as two 32-bit words to avoid padding each answer. Both halves participate
in lookup. With both `pressure-dense-active` and `pressure-shape-trim`, the engine
can release idle answer pages even when pressure collection only clears
caches or cannot rebuild the mandatory indexes. Live answers prevent
this trim. The owned tail and shape collectors spend at most 64 units per poll
on the active answer index and optional pages. They release at most one
allocated shard per poll and keep its answer rows until the last shard
is gone. This lets a cancelled session use the remaining entries safely.
An empty index costs one unit, leaving 63 for pages. Allocator latency can vary.

### Smaller rows for long jumps

Two layouts reduce the space needed before a jump can commit.

* The optional `pressure-short-prefix` enables `authoritative-d4` and keeps a complete
  Morton word for shapes through 8×8. Larger shapes keep their exact labelled
  children. A request for the first 128 bits follows the leading child to
  level four and reads two oriented 8×8 words. H2 eligibility above level
  three still uses all four child facts.
* The default `pressure-flat-answer` enables `pressure-compact-answer`. It packs the
  four input frames, symmetry admission flag and output frame into 16 bits.
  Levels, jump exponents, child IDs and fingerprints keep their full widths.

To exercise both layouts with real pressure, build `future_measure` with
`reserved-gc-step,future-memory-audit,pressure-flat-answer,pressure-short-prefix,pressure-shape-trim,pressure-reuse-tasks,pressure-reuse-edges,spatial-jump`
and run the wide soup audit above. Check the pressure floor for each build.
Smaller rows do not guarantee that every requested jump fits.

### Eight-tick cache misses

With `packed-eight-crop`, a long jump can use sixteen existing 8×8 words
to compute a missing 16×16 answer. This applies to a 32×32 node at exponent
three when the scheduler root is at least level 16. Eight ticks can only
depend on cells up to eight positions away, so the input square contains
everything needed for the center. The kernel updates 32 columns in a word
at once. It does not require a particular SIMD instruction set.

The feature enables `spatial-jump` and `packed-leaf`. It is off by default.
The proof checks the packed calculation. Runtime tests check physical tile
orientation and exercise a real scheduler miss. Neither test establishes
that this option is faster on every board.

### Keeping the root answer across long jumps

The optional `pressure-root-resident` feature keeps intermediate jump
answers in the active scheduler table. With a finite memory cap and a request of
eight ticks or more, only the requested root is eligible for a second copy in the
resident jump cache. Uncapped runs retain intermediate answers for reuse.
Existing resident entries can still answer probes.
The scheduler captures the root key during its ordinary lookup and clears
it on return, including cancellation.

This can save peak space during a large jump. It can also leave fewer
intermediate hits for the next jump. If a jump avoids crossing the
reclamation threshold, more optional data may remain after it finishes.
Compare both peak and retained bytes with the same input and memory limit.
