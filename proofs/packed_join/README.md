# Packed join proofs

These proofs check that the ordered Rust separator computes the centered 8×8
Life result after one or two steps from four 8×8 input tiles. The centered
result is independent of cells outside the 16×16 input. They also check the
packed one-step parent join. Scheduler behavior and the experimental
seven-mask separator are outside these source-linked correctness theorems.

`Packed_Join`, `Boundary_Context`, `Separator_Circuit`, and
`Separator_Geometry` specify the B3/S23 rule, bit-plane arithmetic,
synchronous evolution, and separator geometry. The direct proof session
links these specifications to typed HOL definitions generated from the scalar
Rust donors.

Run the full source-linked build from the repository root.

```sh
ASL_ISABELLE_PROOF_MODE=typed \
  cargo test --locked --test isabelle_watchdog native_isabelle_proof -- --exact --nocapture
```

The build requires the named parent, separator step, ordered join, and centered
crop contracts, including D4 transport, repeated joins, bounds, and the horizon
guard. The [acceptance theory](Rust_Separator_Acceptance.thy) lists the required
checked results. See the [Rust test driver](../../tests/isabelle_watchdog.rs) and
the [importer and its trusted boundary](TYPED_IMPORT_README.md).

On December 10, 2026, the fresh acceptance build of Git tree
`edd7f436da71dd00a024ac989f95aafb0f7a4e57` passed all three sessions on Apple
Silicon in 50.396 seconds under the Rust watchdog. Isabelle's largest recorded
Poly/ML heap sample was 500 MiB across the three sessions. The source digests,
theorem names, session statistics, and watchdog receipt are recorded under
`target/future-measurements/qualification-v3/`. The scalar H1 source has changed
since this receipt was recorded. Run the command above for a fresh proof of the
current checkout.

The Rust driver defaults to the native Isabelle2026 installation on macOS.
Set `ISABELLE` to select another executable. It creates fresh output and a
fresh Isabelle user directory under `target/packed-join-proof/`. An explicit
`ASL_PROOF_OUTPUT` must be an absolute path to a new output directory.

The same Rust watchdog supervises compiler, generated-C, benchmark, and Isabelle
checks. The Isabelle build uses one job, four threads, a 300-second deadline,
a 1 GiB Java maximum heap, and a 4 GiB Poly/ML maximum heap. The historical
receipt reports individual heap measurements. Aggregate process RSS was unmeasured.
Linux uses a private subreaper and Windows uses a suspended
Job Object. Darwin authenticates the built-in Isabelle helper groups before
forwarding worker PIDs. Native generated-C payloads on Darwin inherit the
owned group and run in a sandbox that denies process creation.
