# Source-linked Life proofs

These proofs check that the ordered Rust separator and the
seven-mask scalar separator compute the centered 8×8 Life result after one or
two steps from four 8×8 input tiles. The centered result is independent of
cells outside the 16×16 input. They also check the packed one-step parent
join, crop bounds, unsupported horizons, D4 transport and repeated joins.
The wide-board four-tick path uses the seven-mask code. Replacing the
ordinary one- and two-tick dispatch with that candidate remains experimental.
[Production and experimental status](../docs/future-recurrence.md)

`Packed_Join`, `Boundary_Context`, `Separator_Circuit`, and
`Separator_Geometry` specify the B3/S23 rule, bit-plane arithmetic,
synchronous evolution, and separator geometry. The direct proof session
links these specifications to typed HOL definitions generated from the scalar
Rust donors.

The [scope table](TYPED_IMPORT_README.md) separates the checked results
from their assumptions. The `foundations` directory contains the shared
word and file-import foundations. The `packed_join` directory owns the tile
join and geometry theories, `subjects` groups the other proofs by topic,
and `integration` holds the acceptance theory. The table covers the marked
Life response, bounded SAT tiles, cost minima and ties, encoded first hits, GC
and CPU register reads.
Native SIMD execution and performance need separate tests.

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
The task-frame publication bridge also checks the single-result and phase-two
identity bypass, legacy fallback and D4 adapter, conditional on the producer
having computed the result in the canonical task frame. It does not establish
scheduler production, alias provenance or actual cache transactions.
[Task-frame theorem](subjects/d4/Rust_D4_Task_Frame.thy) ·
[Composition theorem](subjects/d4/Rust_D4_Composition.thy) ·
[Normalization theorem](subjects/d4/Rust_D4_Normalization.thy) ·
[Importer boundary](TYPED_IMPORT_README.md)

Run the full source-linked build from the repository root.

```sh
ASL_ISABELLE_PROOF_MODE=typed \
  cargo test --locked --test isabelle_watchdog native_isabelle_proof -- --exact --nocapture
```

The build requires the named parent, ordered and seven-mask joins, and centered
crop contracts, including D4 transport, repeated joins, bounds, and the horizon
guard. The [acceptance theory](integration/Rust_Separator_Acceptance.thy) lists the required
checked results. See the [Rust test driver](../tests/isabelle_watchdog.rs) and
the [importer and its trusted boundary](TYPED_IMPORT_README.md).

Keep fresh build output and process-cleanup receipts in local ignored
storage.

The bounded first-hit request has a separate Rust correctness and timing
record. [First-hit scope](../docs/future-recurrence.md#experimental-bounded-first-hit-demand)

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

The Rust driver defaults to the native Isabelle2026 installation on macOS.
Set `ISABELLE` to select another executable. It creates fresh output and a
fresh Isabelle user directory under `evidence/packed-join-proof/`. An explicit
`ASL_PROOF_OUTPUT` must be an absolute path to a new output directory.

The driver publishes a compact `receipt.json` with input digests and the
watchdog outcome before retiring the private `scratch/` directory. Set
`ASL_PROOF_KEEP_SCRATCH=1` to retain that build for a subsequent Isabelle
lint pass. Use its `scratch/isabelle-user` as `USER_HOME` and its
`scratch/typed-session` as the additional session directory. Keep failed
publication, changed inputs and uncertain child retirement for review.

After the AFP linter succeeds, check its reports against the actual native
session declarations and import closure. Run this under the shared Isabelle
supervisor, with the same retained proof checkout and typed session:

```sh
python3 -B .github/scripts/afp_coverage.py --isabelle "$ISABELLE" \
  --proof-root "$PROOF_ROOT" --proof-receipt "$PROOF_RECEIPT" \
  --typed-session Typed_Rust_Import \
  --session-dir "$PROOF_ROOT/proofs" --session-dir "$TYPED_SESSION" \
  --session "Packed_Word=$PROOF_ROOT/proofs/foundations" \
  --session "Packed_Join=$PROOF_ROOT/proofs/packed_join" \
  --session "Typed_Rust_Import=$TYPED_SESSION" \
  --report "$AFP_REPORT" --output "$NEW_COVERAGE_RECEIPT"
```

Repeat `--report` when the linter emitted separate reports. Their union must
contain exactly one clean entry for each native theory; duplicate, missing,
unexpected or nonempty findings fail. The check binds the retained typed stage
and native `rust_file` declarations to the successful proof receipt, and
records source and report hashes. The caller must independently require each
linter exit to succeed and bind each report to the same frozen proof run:
AFP report JSON alone does not establish that provenance.

The same Rust watchdog supervises compiler, generated-C, benchmark, and Isabelle
checks. The Isabelle build uses one job, four threads, a 300-second deadline,
a 1 GiB Java maximum heap, and a 4 GiB Poly/ML maximum heap. The heap ceilings govern the separate runtimes.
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
two. [Required theorems](subjects/separator/Rust_Separator_Proof.thy)

The trusted boundary includes the Rust AST importer, finite mask evaluation,
Rust name resolution, the compiler, and the correspondence between the
runtime semantic prefix and the decoded Morton word. Rust tests exercise
prefix acquisition, cached child facts, bounded GC, snapshot reload,
cancellation, and scheduler dispatch. The Isabelle theorem covers the imported
predicate and mathematical substitution and halo arguments.

The donor can also be exported for an independent packed count and SMT
cross-check of the two-tick discrepancy cones. [Offline guard check](h2/README.md)

### Releasing temporary GC storage

A reclamation poll first invalidates temporary lookup tables. Later polls
share a single budget across the transform nodes, packed roots and dense
active rows. Each page removed consumes one unit. The checked Rust projection
covers both cursor entry paths, their page order, the shared budget and the
segmented row loop. Isabelle checks that an unfinished page poll removes
exactly 4,096 pages and that a finished one accounts for its unused budget.
This assumes exclusive session ownership and correct storage accounting.
Cancellation and reuse are exercised by Rust tests. The work count gives
no time bound for the allocator or operating system.
