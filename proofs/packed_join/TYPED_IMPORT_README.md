# Typed Rust import for packed joins

The importer translates a small part of the actual Rust engine into definitions
Isabelle can reason about. The build checks that the proof uses the same source
files that were translated.

The [Rust importer](../../tests/proof_rust_import/) parses the checked-out scalar H1,
packed 8×8 parent join, ordered 16×16 separator, and experimental seven-mask
separator donors with `syn`. It
emits typed HOL words, finite array operations, bounded folds, and explicit
option propagation for the supported constructs. The Rust driver stages
immutable donor snapshots and the Isabelle `rust_file` load command checks
their SHA-256 digests during the theory build. That load command uses
Isabelle's source-dependency mechanism. [Isabelle/C file command](https://isa-afp.org/browser_info/current/AFP/Isabelle_C/C_Command.html)

The full entry point and proof obligations are in the [proof README](README.md).
The `syntax` mode checks source dependency registration and HOL definition
elaboration. The `typed` mode requires the separator correctness results.

The supported Rust target uses 64-bit `usize`, `u64` tile words, `u16` packed
child words, and `u8` ports, counts, and tick horizons. The port index accepts a
coordinate on the 10×10 ring. The inverse accepts indices below 36.
The importer checks concrete finite shift and index domains where it lowers
bounded arithmetic. The HOL acceptance theory checks the remaining arithmetic
and indexing bounds for the supported inputs. Rust importer tests cover
formatting, alpha-renaming, unsupported syntax, and semantic mutations.

The trusted boundary includes `syn`, the typed Rust-to-HOL lowering, the
admitted Rust primitive operations and declaration bindings, and the compiler.
The HOL contracts concern scalar kernels and guarded crops. Rust differential
tests cover scheduler dispatch, allocation, cache publication, and SIMD.

The direct session consumes the generated Rust definitions and the independent
Life and geometry theories. The full acceptance build requires the separator
step, ordered and seven-mask joins, one- and two-tick crops, packed-parent
equivalence, D4 transport, repeated joins, and arithmetic bounds in a fresh
output directory. The seven-mask proof checks the actual scalar wiring,
saturating fold, horizon guard and crop against the ordered Life result. Its
finite source-linked wiring certificates cover all one-bit source and receiver
positions, including contribution injectivity; checked union and counting
lemmas lift those cases to arbitrary words. This does not certify the runtime
dispatcher, SIMD kernels, arena, GC or scheduler.

The typed acceptance session also registers the checked-out `src/symmetry.rs`
and imports the actual 8×8 `then` composition table, the `ALL` ordering,
and the fingerprint mapping from the registered `src/hashlife.rs` donor. It
proves that the table agrees with independent integer-coordinate actions and
that the ordering and fingerprint codes match the enum indices. A separate
source-derived coordinate match agrees with the independent action for bounded
64-bit coordinates. This result does not prove occurrence encoding or
stabilizer normalization, nor does it certify GC epochs or a Life
seam action. Those require additional source-linked obligations.

The D4 normalization-table importer executes the supported bounded Rust AST
with checked boolean, `u8`, and 64-bit `usize` operations and mutable fixed
arrays. It registers the occurrence and canonical-module donors and validates
the module chain to the pinned symmetry implementation. Isabelle compares all
256 masks and eight frames against a separately defined finite closure and
least-representative specification. This exhaustive finite certificate uses
Isabelle's `eval` mechanism, as do existing finite word certificates in this
proof. The bounded AST interpreter and Isabelle finite-evaluation mechanism are
part of this result's trusted boundary. The table theorem alone does not
establish occurrence methods, GC epochs, scheduler, or Life transport.

The source-linked occurrence constructor is lowered separately from its Rust
boolean guard, word conversion, shift, bitwise OR, and `Option` construction.
Its checked contract covers all 32-bit orbit values and valid frame indices,
including rejection of the reserved orbit sentinel. Separate source-derived
method theorems prove valid-mask normalization and ordered action composition,
and rejection of malformed masks, for values reachable from that constructor.
They do not certify arena epochs, scheduler liveness, or Life seam transport.

The imported occurrence accessors model the `orbit` checked conversion and
`frame` array lookup. Their HOL `None` denotes an invariant failure or index
failure in the Rust method, which panics rather than returning an `Option`.
The frame theorem proves its index is in range for every raw word; the orbit
accessor theorem assumes its checked conversion succeeds. The source-linked
constructor-to-accessor round trip discharges that bound for every non-sentinel
orbit and valid frame.

## Bounded checks for experimental actions

The checked source fragments cover the following parts of the experimental
engine. The Rust test suite also exercises the complete runtime paths.

| Source | Checked contract | Remaining runtime obligations |
| --- | --- | --- |
| Physical chart | The eight frame codes act on the 16×16 grid as square rotations and reflections. The chart guard checks an identity-labelled seam and both marked locations. | Authentication of the physical reader and its source epoch. |
| Four-tick FAQ receiver | The six source-derived masks carry the matching bit for each assignment, and the guard accepts exactly two to four live inlets. With supplied masks and a stable physical reader, each lane of the extracted factors agrees with synchronous Life throughout the demanded cone. The optional latent override is checked per cell. The source loops select the six initial ports and read the two marks at ticks two and four. For a supplied weight sum, the degree-two coefficient is the binomial coefficient modulo 25. The two trace orders use the fixed prior `(1, 2)`. | The literal fallback also agrees with Life at both marks on its dependency cone. The branch proof distinguishes optimized, cached, sampled and refused results. Mutable sampling, cache contents and final publication remain external. |
| SAT phase action | For four admitted tile words, the imported scalar phase lookup and crop agree with one to four synchronous Life ticks at the center. Exterior cells may vary outside the parent. Other horizons are rejected. The four-lane model and scalar lookup agree for every input, including refusals. Both branches of the imported crop dispatch give the same result. | Native execution assumes the external `wide` constructors, comparisons, all-lane test, array conversion and bit operations obey their lane contracts. For an admitted four-tick root with population 1–16, either branch passes the exact centered crop to the materializer. A missed guard or unsupported tile passes control to the ordinary continuation. Materialization, cache effects and ordinary discovery remain external. |
| Monge | The lane formula encodes the row, column and latent bit. The adjacent-minor test implies the full Monge inequality and orders the leftmost row minima. The imported scanner finds the leftmost minimum in its supplied range and charges one probe per column. For a certified chart the four-row schedule agrees with scanning every column. The imported two-choice minimum retains both flags on a tie under any supplied row and column labelling. The weighted cost fits in 16 bits. The witness loop records every minimizing carry in physical lane order. Both branches call the exact mode on certificate refusal. The four-row fallback and certified schedules share the checked scanner. | For validated row and column permutations, the guard tests the costs after carry elimination. Both schedules recover the minimum over all 32 lanes. Filtering the per-cell witness bits by this minimum preserves every global tie. The tick-two and tick-four comparison assumes a stable chart reader matching the physical cone. Mutable acquisition and publication remain external. |
| Encoded interval and no-hit branch | The imported interval update extracts source bits, bounds signed coefficients and the positive-modulus remainder, and returns a result for admitted frame indices. The local no-hit branch carries the prior and masks according to the imported Rust branch. The seam comparison rejects mismatches. For a selected source mask, the caller passes the input prior into the first interval, carries the residue through the composed frame, and selects the first responding interval in either observation order. | The selected-mask theorem checks the two observation orders for the bounded chart. Mutable source acquisition, arbitrary exteriors and general accumulated-expression bounds remain external. |
| Opt-in mask shortcut | For four routed channels, prior 1 through 7 and the fixed difference observer modulo eight, the two masks identify exactly the scalar first and cumulative misses. Forward and reverse each start from their own ordered inputs. | Physical routing into these words, final result publication and the complete dispatch decision. |
| Encoded chart | The imported decoder binds each accepted four-channel label array to an order-12 projective cycle. The induced channel permutation has order four. The physical seam guard admits only identity. For bounded interval calls the scalar fold records the first and cumulative misses for each of the sixteen inputs. | For the 16 authenticated inputs, the four channel markers agree with Life at ticks four and eight under the legal composed frames. With successful interval calls, the fixed difference observer and prior 1–7 modulo eight, the selected hit is the first nonzero observation. General seams and arbitrary exteriors remain outside this proof. |
| Segmented GC | The imported mark-clear step advances by one word and decrements the budget. Starting with the Rust slice constant bounds the trace by 4,096 attempted writes. | The reserved-step control proof checks exclusion while pending, identity on resume, unchanged publication on cancellation or failure, and root and epoch publication on success. It assumes a producer preserving the retained root. Reachability, allocator behavior, total poll work and tile semantics remain external. |

The acceptance theory names the required facts and checks their proof
dependencies for admitted proofs. After the native build returns, the driver
also verifies that the live Rust files still match the staged imports.
