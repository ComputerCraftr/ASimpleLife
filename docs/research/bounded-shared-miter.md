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
