# Packed join proofs

These proofs check that the ordered Rust separator computes the centered 8×8
Life result after one or two steps from four 8×8 input tiles. The centered
result is independent of cells outside the 16×16 input. They also check the
packed one-step parent join. Scheduler behavior and the experimental
seven-mask separator are outside these source-linked correctness theorems.
The typed import covers the candidate wiring, saturating fold, tile, joined
step, tick loop and crop. Isabelle checks where each individual live source
bit contributes to the neighbor counts and that two source bits cannot merge
in the same contribution at a receiver. It checks that the wiring preserves
unions, that a 64-bit input word is the union of its live source bits, and
that selecting a child commutes with folding these unions. The update and
crop have separate checked lemmas, as does rejection of unsupported horizons.
Whole-step equivalence for arbitrary words remains open. The composition
theorem gives center equivalence once that joined-step result is established.
[Candidate geometry](direct/Rust_Candidate_Geometry.thy) ·
[Candidate counter update](direct/Rust_Candidate_Fold.thy)

`Packed_Join`, `Boundary_Context`, `Separator_Circuit`, and
`Separator_Geometry` specify the B3/S23 rule, bit-plane arithmetic,
synchronous evolution, and separator geometry. The direct proof session
links these specifications to typed HOL definitions generated from the scalar
Rust donors.

The acceptance build also proves the scalar crop's D4 transport and the H2
empty guard. Rust tests separately exercise the dispatcher and SIMD kernels.
The authoritative spatial IDs, guarded deep memo, and scheduler reclamation
and cancellation epochs have separate runtime verification obligations.
[Production and experimental status](../../docs/future-recurrence.md)

The acceptance theory checks the Rust D4 composition table and coordinate
transform against independent integer-coordinate actions. It also checks all
2,048 entries of the source-derived normalization table. Valid masks form
subgroups, the selected frame is the least representative in its class, and
malformed masks are rejected. The imported constructor and accessors pack and
recover every admitted orbit and frame. For constructor-reachable values,
`normalized` selects the least representative and `transform` composes the
requested action before normalization. The acceptance theory checks enum
ordering and fingerprint codes as well. Arena ownership, reclamation epochs,
and scheduler behavior have separate proof obligations.
[Composition theorem](direct/Rust_D4_Composition.thy) ·
[Normalization theorem](direct/Rust_D4_Normalization.thy) ·
[Importer boundary](TYPED_IMPORT_README.md)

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

On December 11, 2026, a fresh Isabelle2026 build checked all three sessions on
Apple Silicon at revision `b3d893a`. The one-job, four-thread build took
75.211 seconds under the watchdog. The largest sampled Poly/ML heap was
2,056,257,536 bytes. The nine Rust source hashes, 44 theorem references, per-session heap
samples, and authenticated cleanup report are recorded in
`target/future-measurements/integrated-b3d893a/isabelle-acceptance.json`.
The fresh combined `feaf8c2` run checked the same 44 theorem references and
nine Rust source pins. The build took 89.992 seconds under the watchdog.
The largest sampled Poly/ML heap was 2,970,615,808 bytes. Its receipt is under
`target/future-measurements/faq-ai-mixed-seam/integration-evidence/faq-feaf8c2-final/`.
The bounded first-hit request has a separate Rust correctness and timing
record. [First-hit scope](../../docs/future-recurrence.md#experimental-bounded-first-hit-demand)

The producer contract includes an independent transition model: a request
installs an owner for an empty action or attaches a consumer without replacing
the owner, and only that owner can publish an immutable result. The theory
proves that an installed owner and a published value remain stable through any
finite sequence of those transitions. Its generic action-transport theorem
assumes an explicit exact result-equivariance contract for the admitted
action relation. Connecting that contract to the Rust Interface8 classes
is a separate proof obligation.

A separate concrete theorem assumes an explicitly identified sole producer,
its completed Rust-derived result, equal level and horizon, and an exact D4
frame relating the two inputs. Under those premises it proves a unique consumer
crop with the corresponding transformed bits. Refining the Rust scheduler to
this model remains open. That includes certificate construction, publication
order, and liveness under GC, cancellation, and allocation failure.

The review acceptance run checked the three sessions, including the new
arbitration and transport theorems, in 61.954 seconds on native Apple Silicon.
It used one build job, four Isabelle threads, and the heap settings below.
The source snapshots, proof log, and authenticated cleanup receipt are under
`target/future-measurements/quotient-review/typed-proof-verified/`.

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

## Two-tick empty guard

The full typed build also checks the H2 shortcut. The Rust importer evaluates
the bounded mask generator from the pinned donor and translates the membership
test to a 64-bit word predicate. Isabelle checks the eight masks against
independent D4 geometry and proves that testing positive makes the decoded
8×8 tile interchangeable with an empty tile after two ticks under any common
exterior. Translated tile certificates compose over four disjoint quadrants.
The centered dependency halo gives the empty crop for each supported power of
two. [Required theorems](direct/Rust_Separator_Proof.thy)

The trusted boundary includes the Rust AST importer, finite mask evaluation,
Rust name resolution, the compiler, and the correspondence between the
runtime semantic prefix and the decoded Morton word. Rust tests exercise
prefix acquisition, cached child facts, bounded GC, snapshot reload,
cancellation, and scheduler dispatch. The Isabelle theorem covers the imported
predicate and mathematical substitution and halo arguments.

The donor can also be exported for an independent packed count and SMT
cross-check of the two-tick discrepancy cones. [Offline guard check](h2/README.md)
