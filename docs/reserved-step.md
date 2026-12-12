# Reserving a one-tick step under pressure

A caller can set aside room for the next generation before running short of
memory. The session keeps the last complete board while the next one is being
built. A cancelled step may leave reusable interned rows, but it must leave the
published generation, position and cells unchanged.

This experiment requires the `reserved-gc-step` feature and an explicit call to
`into_reserved_step`. The caller sets the limits, requests `reserve_step_rows`
and `reserve_gc_shape_workspace`, and checks both results before starting.
The reservation counts against the same hard limit as the session. An unsuccessful
reservation may retain capacity. The ordinary scheduler remains the default.

The stream accepts one retained committed root at levels 2 through 12 with
room for its enlarged geometry and continuation. Other geometries use the
ordinary scheduler. It builds up to 64 tiles per poll. Tile work includes tree
lookups and joins, so this count alone gives no bound on individual probes
or wall time. Allocation-free operation depends on sufficient reserved capacity.

## Reproduce the pressure audit

Use the two original two-state Macrocell files in load order. To reproduce the
inputs, use the writer in `tests/support/gc_macrocell_fixture.rs` at side 2048
with the initial soup and the edited soup from `expected(0)` in
`src/bin/future_measure/gc_pressure.rs`. The original is the soup before the
4,096 edits. Run each mode in a fresh process.

```sh
cargo build --locked --release --bin future_measure --features reserved-gc-step,future-memory-audit
for mode in advance repeat cancel interrupt rollback recover; do
  target/release/future_measure --gc-pressure-audit "$mode" original.mc edited.mc || exit 1
done
```

The audit checks a successful step, two successive steps, early cancellation,
partial construction and both retry paths. It counts Rust allocation attempts
from just before reapplying the pressure limits through return of the session.
Fixture loading, explicit reservation, reporting, snapshot round-trip and
the independent Life calculation happen outside that window. The budget covers
owned memory and the inline continuation. Process RSS and end-to-end speed
require separate measurements.
