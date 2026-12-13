# Typed Rust import for packed joins

The importer translates a small part of the actual Rust engine into definitions
Isabelle can reason about. The build checks that the proof uses the same source
files that were translated.

The [Rust importer](../../tests/proof_rust_import/) parses the checked-out scalar H1,
packed 8×8 parent join, ordered 16×16 separator, and seven-mask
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

For the optional D4 adapter, the pullback lookup gives the same frame as inverting, normalizing the occurrence and inverting back. This requires a valid orbit and stabilizer subgroup.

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

These checks connect selected Rust decisions to their mathematical results.
They assume that a physical reader returns cells from one unchanged board.
The proofs do not cover a whole mutable simulation or compiled machine code.
The table below describes the extent of each connection.

| Source | Checked contract | Remaining runtime obligations |
| --- | --- | --- |
| Task-frame publication | Ordinary and projected tasks retain the frame from the source through slot assignment. The phase-two branch maps the packed result to the owner frame and refuses publication on allocation failure. The transport lemmas cover synchronous Life and the centered crop. | These results assume a correct source-to-owner relation, physical results in the indicated frame, a correct packed transform and live arena entries. They do not prove cache transactions or SIMD execution. |
| Physical D4 reuse | The frame transports each owner stabilizer to a physical action. When the guard succeeds, that action leaves the represented cells unchanged. | The live lookup must resolve to the correct owner and the recorded stabilizers must fix that owner. The fallback may still construct an oriented packed root. |
| Uniform D4 parent | The ordinary insertion shortcut requires four identical complete child occurrences and reuses the child representative, stabilizer and normalized relative frame. The checked quadrant action has the same stabilizer as its repeated child. | The child owner must be live and canonical; exact interning, engine-adapter refinement, allocation failure behavior, scheduler and GC remain separate obligations. No performance qualification follows from these facts. |
| Dense periodic crop | The shortcut follows four equal physical children at each level to an 8×8 tile. The imported wrap masks guarantee at least two live cells in every three consecutive positions of each repeated row. The rows above and below alone give at least four live neighbors, so every cell dies. The checked dependency halo keeps the centered crop empty at the admitted jump even with arbitrary cells outside the parent. | The guard projection includes the population cutoff and rejects areas that overflow. The proof assumes correct framed child reads, a faithful packed tile and successful empty-node allocation. It does not establish that an arbitrary cell population implies periodicity. |
| D4 occurrence bytes | The five-byte encoding preserves the 32-bit orbit number and frame byte. | The caller must supply a live orbit and a valid frame. |
| Grouped D4 lookup | The source projection selects an eligible owner hit or the canonical fallback. The adapter composes the inverse cached frame with the requested output frame and transports synchronous Life. | The grouped lookup must match the checked Rust block, including statement order. Fast-hit refinement requires agreement with the canonical key, frame and payload. The proof assumes correct occurrence metadata, immutable nodes, faithful cache entries and materialization. Deferred prefix reconstruction and the flat active-answer encoding are checked by Rust tests. It does not bound lookup work. |
| Task-slot reuse | The release checks and dependency transitions protect a pending slot under the stated scheduling invariants. | Ready entries must be unique, dependency counts accurate and notifications faithful. Generations in this model are proof bookkeeping. It does not prove scheduler liveness or cancellation. |
| Pressure reclaim | The guarded preflight checks the complete reservation after release. The presence branch under pressure requires an active answer or successful pin. | These projections assume accurate accounting, immutable keys, a transactional active table and a release that only clears resident storage. They do not establish that arbitrary jumps fit. |
| Physical chart | The eight frame codes act on the 16×16 grid as square rotations and reflections. The chart guard checks an identity-labelled seam and both marked locations. | Authentication of the physical reader and its source epoch. |
| Spatial jumps | The imported guard and payload keep the child time unchanged. A separate locality lemma gives the required radius for each projected quarter. The packed four-tick wrapper refines four synchronous steps on the center for any exterior. | The nine overlap selectors and phase windows match the independent quadrant grid, assuming correct node reads, joins and live cache entries. Scheduler completion, SIMD execution and publication remain separate obligations. |
| Shape tail release | Each bounded slice drops at most its budget in surplus segments, preserving the retained prefix and conserving accounted storage. | The source check assumes correct preceding compaction and invalidation, capacity accounting and valid Rust arithmetic. It does not bound allocator latency or prove the edge-reuse scheduler. |
| QFT input placement and register readout | The checked Rust projection routes both copies of each input bit through twelve Macrocell levels to the reader coordinates and selects the marker node for each diagonal mask. It proves byte recovery at initialization. The reader rejects wrong phases and disagreeing pairs and checks byte, READY and halt consistency. | The proof assumes faithful Macrocell serialization, interning and lookup, stable reads, and the sampled pixel values of the 32 pinned marker nodes. A separate executable test checks those pixels. The proof excludes hardware evolution, ROM correctness, asset authenticity and snapshot loading. |
| Bounded QFTASM emitter | The source checks bind the tape and byte instructions, loop patching, output, READY and halt sequence. The seven encoded fields occupy 41 bits and an independent offset decoder recovers the original bit lists at the required widths. For each loop with a positive header address and a closing jump that fits the ROM, the delayed PC model checks both entry choices, the exit and the back edge, including the three padding instructions. The arithmetic lemmas verify 16-bit ALU wraparound on all normalized byte and tape offsets. | These are instruction-level properties. They assume the CPU implements the stated arithmetic and do not establish general loop execution, physical ROM or RAM construction, marker provenance or termination. |
| Four-tick FAQ receiver | The checked no-latent schedule has 99 input positions, six variable ports, 93 fixed reads and 115 Life factors. The inner 7,161-unit preflight refuses an invalid chart or an insufficient budget before reading cells. Every required array write reads the previous tick. For each admitted assignment of two to four live ports, the selected marks at ticks two and four give the degree-two coefficients modulo 25 and both ordered traces from prior (1, 2). | The literal fallback agrees with Life inside its dependency cone. The branch proof separates optimized, cached, sampled and refused results. The session guard debits another 93 units per root level on a cold read and rejects cancellation or a changed epoch before memo publication. For the no-latent chart, the complete 64-entry payload, including rejected lanes, is derived from the physical reader and independent Life specification. The cold call publishes that result. A one-unit repeat with all six key fields equal reads the same payload. Cancellation or a different key prevents reuse. This assumes an immutable source for equal keys and no other writers. The physical reader follows the selected quadrant down the tree and returns dead outside the root. A local zero-population child invariant implies the global shortcut condition, and differences of signed 64-bit coordinates fit in signed 128-bit arithmetic. The proof constructs each chart from that reader and six logical port overrides. The checked origin guard keeps each mapped cell coordinate within signed 64-bit bounds. This assumes valid immutable arena data, sound zero populations and coordinates within Rust arithmetic bounds. The work formula is a source counter, not elapsed time. |
| Symmetric constraint results | When a computed crop is unchanged by a nonidentity frame, the compact D4 path may remember its physical node. The checked Rust code uses that same result as the key source and value. The proof checks the guard and cancellation decisions. | This covers the publication attempt after the pointed solver. Cache admission, liveness, and the solver's result require separate checks. Other frames may still require reconstruction on first access. |
| SAT phase action | For four admitted tile words, the imported scalar phase lookup and crop agree with one to four synchronous Life ticks at the center. Exterior cells may vary outside the parent. Other horizons are rejected. The four-lane model and scalar lookup agree for every input, including refusals. Both branches of the imported crop dispatch give the same result. | Native execution assumes the external `wide` constructors, comparisons, all-lane test, array conversion and bit operations obey their lane contracts. For an admitted four-tick root with population 1–16, either branch passes the exact centered crop to the materializer. A missed guard or unsupported tile passes control to the ordinary continuation. Materialization, cache effects and ordinary discovery remain external. |
| Monge | The imported chart maps each physical inlet and the optional latent cell to a packed lane. Selected tick-two and tick-four observations give the weighted Life cost. The guard tests eliminated costs. Certified and full scans give the same minimum for validated row and column orders. The stored per-cell witness bits include both choices on ties. Filtering them by minimum cost retains every global tie. The carry case checks the signed intermediate bounds, the physical minors at both observation times and all minimizing assignments. | The caller projection checks order and carry restrictions, summary selection and fallback to exact mode. The scheduled caller proofs connect the four-lane carry case and the 32-lane latent case to a stable reader. The ordinary projection returns the checked cost, local witnesses, relabeled row minima and certification flag. The tree specialization uses a single stable reader for all inlet choices and overrides the latent bit only in the ordinary sector. The session checks 93 reads for carry and 92 for ordinary costs, each charged at root level plus one. It rejects overflow, cancellation and stale epochs. For a valid stable chart with enough budget, both session branches now use the scheduled observations and their computed work charge, with each lane cost tied to four Life ticks. It assumes valid physical chart placement and does not establish that mutable cached factors match the board or that arbitrary seams are Monge. |
| Encoded interval and no-hit branch | The imported interval update extracts source bits, bounds signed coefficients and the positive-modulus remainder, and returns a result for admitted frame indices. The local no-hit branch carries the prior and masks according to the imported Rust branch. The seam comparison rejects mismatches. For a selected source mask, the caller passes the input prior into the first interval, carries the residue through the composed frame, and selects the first responding interval in either observation order. | The selected-mask theorem checks the two observation orders for the bounded chart. Mutable source acquisition, arbitrary exteriors and general accumulated-expression bounds remain external. |
| Opt-in mask shortcut | For four routed channels, prior 1 through 7 and the fixed difference observer modulo eight, the two masks identify exactly the scalar first and cumulative misses. Both selected residues match the ordered caller for all sixteen inlets, in both frame orders. The first nonzero value determines the hit. The two encoded powers add modulo twelve. If the shortcut refuses, the caller uses the scalar result when available. | This requires authenticated input words and legal chart frames. The proof does not license unrelated physical seams or establish the underlying tile extraction. |
| Encoded chart | The decoder binds admitted label arrays to an order-12 cycle whose channel action has order four. For all 16 authenticated four-glider inputs with the identity physical seam, both legal chart orders produce defined interval calls. All 256 centered crop bits match Life at ticks four and eight for each admitted mask with dead exterior. The packed solver refuses unmatched sources and other horizons. The first nonzero observation and both no-hit masks agree for the fixed difference observer and incoming priors 1–7 modulo eight. | The outer dispatch checks level five, the read limit, both cancellation points and the arena epoch. The quadrant layout covers the sixteen tile slots exactly once. For packed leaves, all 64 bit positions are proved from the three Rust shuffle stages, assuming the reversed prefix is the complete physical Morton word. For direct dihedral charts and an identity seam, the optimized dispatch proof derives the selected receipt, first hit and both masks from authenticated words. It assumes correct prefix retrieval and portable leaf masks. For the same fixed difference observer, the twelve-sector proof connects decoded pairs to the selected dispatch receipt and rejects mixed frame kinds. For admitted encoded pairs the scalar proof checks the ordered residues, first hit and selected mask bits. The fallback dispatch lemma assumes a successful scalar receipt. Reversing the chart order changes the observations. Life still advances forward. The statement excludes arbitrary physical permutations, exteriors, and unrestricted iteration. |
| Flat active answers | Four input frames, the admission flag and the result symmetry round-trip through the packed fields. Replacing the result preserves the key and fingerprint. | Assumes valid frame codes. Hash table probing, memory allocation and transactional publication are separate obligations. |
| Eight-tick crop | For sixteen packed 8×8 words arranged as a 32×32 square, the four returned words give the central 16×16 after eight synchronous Life ticks. The proof checks the row circuit, both byte layouts and the shrinking dependency region for any common input square, regardless of exterior. | The source check binds the scalar word kernel. The scheduler guard, physical tile acquisition, interning and native compiler are outside this theorem. |
| Smaller jumps after memory denial | On the opt-in retry path, each consecutive retry lowers the exponent cap, even when the tree level limits the actual step. A cancellation observed before or after reclamation blocks that retry. The importer checks the Rust guard, both checks, the reclaim call and the rollback projection. | The checked preflight distinguishes injected failure from budget denial. The published singleton root is walked. A present remap yields the translated singleton and a missing entry yields no root. These facts assume accurate safepoint and root information. Even a successful collection cannot guarantee that the smaller jump will fit or finish within a deadline. |
| Dense compaction | A completed scan maps each marked row to the number of earlier marked rows. The in-place projection preserves unread rows, resolves children from the table available at each copy, and preserves the observed value along every quadrant path from a marked root. | For a completed walk and successful dense retry, the published root is in range and preserves every quadrant observation. The previous root follows the new ID, both samples are invalidated, the checkpoint changes even across a single wrap, and the old mark cursor cannot resume. This requires valid initial roots, child-before-parent references, a nonoverflowing arena epoch and independent column storage. The importer checks the scan and pins the reviewed column operations. The proof assumes faithful Rust indexing, loads and stores. It does not cover interruptions, arbitrary hole reuse or the latency of a collection. |
| Segmented GC | For the reserved producer, the scratch selection and three saved sibling slots preserve the order of the four join inputs under exclusive ownership. The join and the liveness of its inputs remain assumptions. For a fixed valid arena, the completed root walk marks precisely the closure of the retained and empty roots and the two leaves. Mark clearing and traversal share the 4,096-unit budget. A successful claim advances the low 31-bit generation, and marked nodes cannot be claimed. Cursor reuse requires a safe point and matching snapshot including slot revision and retained root generation. A pending reserved tick excludes resumption. With a current free bitmap and faithful summary, the slot search selects the first eligible bit in a segment or reports an exact miss. Each slot search poll charges 32 validation units when available and 64 per segment, allowing at most 63 probes in 4,096 units. | The importer projects the stack onto its pending child and root references. It assumes valid arena reads and mark storage. Stack overflow uses a separate dense fallback. The reserved-step control proof checks cancellation, resume and publication. Allocation-error rollback restores the saved root, origin, generation and centered flag and invalidates both samples. After a completed singleton-root walk and free-slot publication, any sequence of successful nonmoving slot claims preserves the restored root generation and every quadrant-path observation. Each newly claimed row also stays unchanged through later claims. These results assume faithful indexed storage and a fixed claim window without republication, compaction or unrelated writes. They do not prove the producer uses only these operations. The checked 4×4 permutation maps every bit to the correct physical 2×2 quadrant. This does not verify the contents of the producer’s local cache. For a producer slice the imported outer loop permits up to 64 stages and 4,096 charged units, assuming each nested join respects the remaining balance. The optional `gc-between-jumps` path checks the current root, generation overflow and the safe point before starting a mark between committed segments. Error reporting includes earlier progress. These facts do not bound synchronous growth, rehash, D4 normalization or an entire scheduler poll. |

The acceptance theory names the required facts and checks their proof
dependencies for admitted proofs. After the native build returns, the driver
also verifies that the live Rust files still match the staged imports.
