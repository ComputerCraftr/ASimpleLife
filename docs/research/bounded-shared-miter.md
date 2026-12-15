# Bounded shared-input miter

Two proposed Life actions can share a result only if the particular outputs
being reused agree for every allowed setting of their common boundary. The
miter represents their difference as one Boolean circuit. A zero result is
useful only after the caller has established that the circuit really represents
the source, seam, time horizon and full output it intends to reuse.

The experimental measurement control `miterFullcrop` compares two packed
4×4 inputs in a discovery batch. The four physical corners are shared
variables. All other cells are fixed separately on each side. The solver
checks all four centered output cells for one tick. Reuse requires matching
actual corners and replay of the zero certificate before publication.
It never grants permission to replace the original source or its later
generations. The [public regression](../../tests/faq/sat_simd_public.rs)
compares this mode with the ordinary base kernel.

The backend accepts at most 24 shared input bits and
256 topologically ordered gates. Every non-input gate is determined by earlier
gates; there are no unconstrained auxiliary variables. The caller builds the
circuit in fixed storage, supplies the certificate buffer, sets work and
certificate limits, and treats refusal or cancellation as unknown. A claimed
zero is insufficient. An independent checker must replay the supplied
zero tree against the actual circuit. The tree does not authenticate a source
or make a marked-output result into a full-crop result.

For a discrepancy function `D` on shared inputs `x`, the counter returns exact
integer Hasse coefficients through the requested order at most four:

```text
[Z^k] sum_x D(x) (1 + Z)^popcount(x)
```

A definitely true partial cube with `a` already-set one bits and `r` unassigned
bits contributes `(1 + Z)^a (2 + Z)^r`. A definitely false cube contributes
zero. These contractions need no materialized assignment table. The zeroth
coefficient is the exact discrepancy count, so a positive even count cannot
be confused with zero by a parity computation. Each gate visit, branch and
coefficient calculation consumes the caller's work budget. Unsupported input,
insufficient certificate space, cancellation and exhausted work all return
`Unknown`.

The [October 2026 preprint](https://github.com/openai/math/blob/main/preprints/The-Exponential-Time-Hypothesis-is-False-October-25-2026/build/main_full_version.tex)
uses Hasse derivatives in a larger structured interpolation and counting
construction. This bounded implementation does not implement that whole
construction or establish its asymptotic bound. It does not yet include a
source-linked Isabelle proof of the Life encoder or successor closure; its
executable checks and replayed certificates have that narrower scope.

## Comparing two 8×8 parents

The separate `miterParent` measurement switch compares an 8×8 tile with a
completed tile in the same scheduler wave. It reads the complete packed
prefix for each tile. In the first layout, four positions, at the intersections of rows and
columns 1 and 6 counting from zero, must have the same values in both tiles.
Each position can affect just one corner of the centered 4×4 result after
one tick. The other twelve outputs are fixed. The
[source adapter](../../src/hashlife/scheduler/packed_parent/deep_constraint/wide_miter_source.rs)
checks this correspondence before reuse.

The [packet kernel](../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire.rs)
uses two pairs of wires and twelve coefficients at each of two evaluation
points. It keeps 39 bits before dividing by the scale of 2^34. Five bits
are enough for the resulting count of 0 through 16. A separate check counts
how many assignments agree at each independent receiver and multiplies
those counts. Any fixed disagreement rules out reuse. A zero count of
**disagreements** authorizes only this one centered step. A failed check
or insufficient budget leaves the exact scheduler responsible for the result.

When the first layout fails its position check, a second layout can use
positions (1,1), (2,1), (1,6) and (6,6). The first two bits influence
overlapping receivers. The [joint verifier](../../src/hashlife/scheduler/packed_parent/deep_constraint/compact_miter/hermite_wire/correlated.rs)
compares both outputs together for each of the four local inputs before
combining that count with the other two independent receivers. For example,
two actions that swap the answers for inputs 01 and 10 can have identical
output totals and still disagree on the same input. A disagreement at any
fixed receiver also prevents reuse.

Both switches default to off. The experiment requires packed leaves and
authoritative D4. Run the [session tests](../../tests/faq/sat_simd_public.rs)
with `cargo test --locked --features future-memory-audit --test faq_public_query sat_simd_public`.
Only an audited build measures child-row reads. These checks do not establish
general correlated-seam contraction, unbounded equivalence or a speedup.

## Checking a repeated parent against an empty crop

With the ordered separator and `miterParent` enabled, the scheduler can also
ask whether the middle of a repeated 16×16 or 32×32 tile will be empty after
one tick. It checks the stored child identities **including their frames**.
A 16×16 tile must repeat its upper quadrants below. A 32×32 tile must repeat
one quadrant four times and be invariant under vertical reversal. These
conditions let the [reader](../../src/hashlife/scheduler/packed_parent/parent_extinction/shared_exterior.rs)
recover the needed cells from two packed words before opening child rows.

Two variable inputs share the upper seam. The checker keeps their joint
assignment when combining affected outputs. Each lower corner has a separate
input. The empty result is valid only when all fixed receivers stay dead
and every joint and corner response is dead. This [direct zero check](../../src/hashlife/scheduler/packed_parent/parent_extinction/empty_peer.rs)
covers all 16 legal assignments without computing Hermite coefficients. Refusal leaves the ordinary scheduler in charge. Cancellation
and allocation failure retain their existing error handling.

The [coordinate proof](../../proofs/subjects/sat/Rust_Parent_Extinction_Prefix.thy)
assumes the stored prefix, child frames and stabilizer describe the actual
board. The [receiver proof](../../proofs/subjects/sat/Rust_Parent_Extinction_Verifier.thy)
checks a successful traversal under the stated incidence conditions. Neither
establishes arena lifetime or scheduler publication. The experiment remains
off by default pending independent performance and pressure checks.

Run the [scheduler controls](../../src/hashlife/scheduler/packed_parent/parent_extinction.rs)
and [session regressions](../../src/hashlife/session/measurement.rs) with
`cargo test --locked --release --features future-memory-audit --lib extinction`.
