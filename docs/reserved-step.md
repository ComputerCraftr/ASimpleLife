# Reserving packed advances under pressure

A caller can set aside room for the next generation before running short of
memory. The session keeps the last complete board while the next one is being
built. A cancelled step may leave reusable interned rows, but it must leave the
published generation, position and cells unchanged.

This experiment requires the `reserved-gc-step` feature. The caller sets the
limits, requests `reserve_step_rows` and `reserve_gc_shape_workspace`, and
checks both results before starting. A current reservation admits the packed
path through `into_polled_advance` or `into_polled_advance_interruptible`,
including supported multi-generation requests. `into_reserved_step` remains
available for an explicit single tick. The reservation counts against the same
hard limit as the session. An unsuccessful reservation may retain capacity.
The ordinary scheduler remains the default when admission is unavailable.

The stream accepts one retained committed root at levels 2 through 12 with
room for its enlarged geometry and continuation. Other geometries use the
ordinary scheduler. The session is exclusively owned while unpublished sibling
nodes are in flight, and GC is excluded until the tick is committed or cancelled.
For multiple ticks, each complete generation is published before reclamation
and the next tick. Cancellation reports the number of committed generations.
It builds up to 64 tiles per poll. Tile work includes tree lookups and joins,
so this count alone gives no 4,096-unit bound on a complete poll or a bound on
wall time. The physical-index and free-slot searches have resumable primitives,
but the join and shape-publication path still needs a persistent continuation.
Allocation-free operation depends on sufficient reserved capacity.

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

The audit checks a successful step, two successive steps, an ordinary-entry
two-tick continuation, early cancellation, cancellation after one committed
tick, partial construction and retry paths. It counts Rust allocation attempts
from just before reapplying the pressure limits through return of the session.
Fixture loading, explicit reservation, reporting, snapshot round-trip and
the independent Life calculation happen outside that window. The budget covers
owned memory and the inline continuation. Process RSS and end-to-end speed
require separate measurements.
