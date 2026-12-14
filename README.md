# ASimpleLife

ASimpleLife lets you watch Conway's Game of Life in your terminal. Each square
is either alive or dead. At each tick, every square updates at the same time
using its eight neighbors. A live square survives with two or three live
neighbors, and a dead square comes alive with exactly three.

Start with a built-in pattern, pause it, and step forward to see how it changes.
You can save the board and reopen it later. For long runs, HashLife remembers
what happened in repeated regions so it can sometimes jump ahead. The optional
classifier describes behavior such as dying out, repeating, or appearing to
grow. The repository also includes Brainfuck tooling that emits C or builds a
native Conway Life CPU snapshot for supported programs.

## Quick start

With stable Rust and Cargo installed, run this from the repository root.

```sh
cargo run --locked --release --bin a_simple_life -- --tui --pattern glider
```

Press `Space` to pause, `.` to advance one tick, `?` for help, or `q` to quit.
See [interactive controls](#interactive-session) for opening and saving files.

## Where to go next

| If you want to | Start here |
| --- | --- |
| Build, run, save, or classify a pattern | [Build and run](#build-and-run), [persistence](#hashlife-and-persistence), and [classification](#optional-classification) |
| Contribute a change or check it locally | [Contributor standards](CONTRIBUTING.md) and [CI coverage](docs/test-build-inventory.md) |
| Understand how and when the engine skips ahead | [Future recurrence and performance checks](docs/future-recurrence.md) |
| See what Isabelle checks against the Rust source | [Packed join proofs](proofs/packed_join/README.md) |
| Build and run a physical Brainfuck CPU | [QFT CPU workflow](docs/bf-qftasm.md) and [bounded circuit assets](assets/bf_life/README.md) |
| Check dependency history | [Dependency validation](docs/dependency-upgrade-status.md) |

## Build and run

The project uses the Rust 2024 edition. Building the Tree-sitter C grammar and
running generated-C tests require a C compiler. Sanitizer tests need ASan/UBSan
support. The Miri checks use nightly Rust.

```sh
cargo build --release --locked
cargo run --release --bin a_simple_life -- --pattern r_pentomino
cargo run --release --bin a_simple_life -- --pattern random --seed 42
```

Attached stdin and stdout with no explicit `--steps` start an unlimited TUI.
`--headless` selects finite mode, as does `--steps` in automatic mode. Explicit
`--tui` overrides automatic mode selection, including an explicit frame count.
Non-TTY automatic execution retains the 200-frame default. `--tui` and `--headless` are
mutually exclusive; `--classify` is a separate noninteractive operation.

```sh
cargo run --release --bin a_simple_life -- --headless --pattern block --steps 2 --delay-ms 0
cargo run --release --bin a_simple_life -- --headless --pattern r_pentomino --target-generation 100000000 --steps 1 --delay-ms 0
cargo run --release --bin a_simple_life -- --tui --load universe.hls
```

`--steps` counts displayed frames, not an absolute generation. The first frame
shows the initial or requested target generation; `--step-generations` controls
the interval between frames. `--target-generation` is an absolute startup target,
including when loading a saved generation. Targets before a loaded generation
are rejected. Finite rendering currently still emits terminal control sequences
for named seeds; it is not a machine-readable event stream.

Use `--hashlife-memory-mib 4096` to give HashLife a 4 GiB allocation
budget for a large board. The engine grows on demand. The standard soft
collection threshold is 1,600 MiB and the hard limit is 2 GiB (2,048 MiB).
An explicit budget scales the soft threshold to the same 25/32 ratio. It applies during
import and advancement, including replacement boards in the TUI. File format
limits remain in effect. Allow additional system memory for the rest of the
process and other applications.

Named seeds include block, blinker, pulsar, glider, diehard, acorn, r_pentomino,
Gosper glider gun, glider-producing switch engine, and blinker puffer. Use
`--help` on each binary for its complete flag list.

## Interactive Session

The simulation worker owns committed state. Exact controls use an ordered queue;
viewport requests and render frames use latest-value mailboxes so a slow terminal
can drop stale frames without dropping exact advance commands.

| Key | Action |
| --- | --- |
| `Space` | Pause, resume, or interrupt a pending exact advance and stay paused |
| `.` | Advance exactly one generation |
| `f` / `g` | Enter a relative delta / absolute generation target |
| `[` / `]` | Halve / double continuous generation quantum, capped at `2^63` |
| `-` / `+` | Slower / faster frame pacing |
| `a` | Toggle automatic viewport tracking |
| Arrows / Shift+Arrows | Pan one / ten display cells and enter manual mode |
| `Home` | Recenter once |
| `Tab` / `Shift+Tab` | Next / previous active group |
| `n` / `o` | Prepare a named seed / open a saved grid or snapshot |
| `b` | Enter BF source or a BF file; currently reports the unavailable Life backend |
| `c` | Choose whole-universe / isolated-region classification, or cancel active analysis |
| `Ctrl-S` | Save a HashLife snapshot |
| `?`, `PgUp`, `PgDn` | Help and status scrolling |
| `q` / `Ctrl-C` | Exit |
| `Esc` | Close a dialog/help or cancel pending preparation; otherwise exit |

Relative and absolute targets are interpreted at worker acceptance, not against
a stale UI frame. An already-passed absolute target reports an error rather than
rewinding. New sources are prepared separately; a failed load or BF compilation
does not replace the current universe. Generation display reflects committed
progress; execution is bounded by `u64` generations, geometry, and resources,
not by a preset interactive horizon.

The TUI restores raw mode, alternate screen, and cursor on normal shutdown and
Rust unwinding. Unix signal exits preserve their cause: SIGINT/Ctrl-C returns
130, SIGTERM 143, and SIGHUP 129. Normal `q` exits with 0. Windows uses the
`ctrlc` termination handler. Restoration is not possible after SIGKILL or abort.

## Viewport Controls

The interactive TUI automatically follows the largest discovered active spatial
group, ignoring still lifes. Population is smoothed across observations and a
sustained lead is required before switching, so oscillator phases do not cause
the camera to alternate between distant patterns.

- `Tab` / `Shift+Tab`: next / previous active group, wrapping around the list.
- In auto mode, navigation pins tracking to the selected group until it becomes
  inactive or disappears. Toggle `a` off and on to return to largest-group tracking.
- In manual mode, navigation moves once without enabling auto tracking.
- Arrows pan manually; Shift+Arrows pan farther. `Home` recenters once.
- `?` shows all controls; `PgUp` / `PgDn` scroll status and help.

Activity discovery is read-only and budgeted. On very large universes the status
reports incomplete discovery, and selection ranks the groups found so far rather
than claiming the globally largest group. A group is a connected region of
occupied or changing 8x8 tiles, not a classifier-assigned organism identity.

Resize retains the world-space center, and stale samples from an old viewport
revision are discarded. HashLife rendering uses clipped region sampling instead
of extracting the whole universe. Manual mode does not recenter each generation.

## HashLife And Persistence

HashLife saves work by storing repeated parts of the board once and reusing
completed advances. The default Interface8 future cache can reuse a result in a
different orientation. The default `authoritative-d4` feature shares exact spatial IDs
for rotations and reflections and records each copy’s placement separately. This made repeated queries and
snapshot loads faster while preserving the physical layout at tile boundaries.
Native and scalar paths have separate work counters.
[HashLife defaults and qualification](docs/future-recurrence.md)

Rust callers can [query two marked cells](docs/future-recurrence.md#marked-seam-queries)
under several possible input patterns at once. Ordinary simulation skips this work.

On very large boards, the default scheduler can advance four overlapping
regions for the whole jump. It does this only when every region contains
all the cells that could affect its result. Short jumps on wide boards
became much faster in paired tests, including the cost of loading the board.
[Spatial jump limits and comparison commands](docs/reserved-step.md#large-compressed-boards)

The base kernel takes a whole 4×4 tile directly from the quadtree's packed
shape. Suitable batches use SIMD to produce the centered 2×2 result.
Existing result-cache hits still skip the kernel. To test without packed leaves, use
`--no-default-features --features spatial-jump,authoritative-d4,pressure-reuse-tasks,pressure-flat-answer,compact-node-index`.
[Packed tile scope](docs/future-recurrence.md#packed-tile-simd)

The engine includes allocation accounting, pressure-driven GC, and fallible
session advancement. Successful segments commit exact progress; resource or
geometry failures must be handled using the reached generation, not the requested
delta. Population APIs distinguish `Exact(u128)` from a saturated lower bound.
Tracked allocation budgets are not process-RSS guarantees, and compressible
patterns do not imply a universal completion-time guarantee for arbitrary seeds.

The default build enables bounded marking. The `resumable-gc` feature polls marking in bounded slices at committed
session boundaries. It can reuse filtered dead slots after checking their
position and generation. The TUI can also release unused
trailing segments one slice at a time. The synchronous collector handles
moving compaction and hard-limit fallback.
[Collector scope and measurements](docs/future-recurrence.md#arena-reclamation)

The application accepts Conway RLE, XRLE, Life 1.06, plaintext, Golly Macrocell,
and three versioned native formats:

- `# life-grid v1` stores explicit live coordinates.
- `# hashlife-snapshot v1` stores generation, origin, root, and topological DAG
  records without expanding the complete state into cells. This legacy format is read-only.
- `# hashlife-binary v1` writes the reachable DAG as binary records and packs
  uniform regions directly. Native saves write this format without expanding
  shared nodes into individual cells.

Use `--load` or the TUI's open command for these formats.
XRLE preserves its `#CXRLE Pos` and `Gen` fields. RLE support covers Conway
B3/S23 and its `23/3` spelling, up to 16 MiB and 8,388,608 live cells. The first
line is limited to 256 bytes. Invalid files leave the current session in place.

Use `--export-rle output.rle` or save to a `.rle` filename in the TUI for XRLE.
Life 1.06 and plaintext can be loaded and exported using `--export-life106`/`.lif`
and `--export-plaintext`/`.cells`. Legacy import accepts at most 16 MiB and
131,072 occupied 8×8 chunks; unsupported Life directives must be converted to
XRLE first. Both legacy formats omit generation, so export requires generation
zero. Plaintext has no origin metadata and exports only nonnegative coordinates
within the bounded output limit; use XRLE or native snapshots for other states.
Use `--export-binary output.hldb` for a native snapshot or `--export-macrocell output.mc` for Golly Macrocell. The TUI saves binary by default and selects Macrocell for `.mc`. Legacy `.hls` files remain readable; text snapshot export has been retired.
XRLE export reads live runs from the shared board. The CLI writes the output
as it walks the board. The TUI hands the bounded, encoded file to its background
save worker. XRLE export is limited to 16 MiB and 8,388,608 live cells. An empty state
is saved as a 1×1 empty box. Two-state Conway `[M2]` Macrocell files open directly as
a shared DAG, with their generation and Golly's centered coordinate
convention. Macrocell and native binary snapshots can represent more than
8,388,608 live cells. Their compressed nodes must fit the HashLife memory
budget and pass the format’s structural checks. Macrocell export preserves shared nodes and can pad a root by whole empty quadrants; roots whose origins cannot be aligned this way are rejected, with native snapshots or XRLE available for those cases. Pass a file path to
`--load` and a named seed to `--pattern`.

TUI saves capture committed state, write to temporary storage in the destination
directory, and rename the completed snapshot into place. Opening a file uses the
same file handle to identify and read it. Life-grid records can contain up to
4,096 bytes, including the line ending. Direct snapshot loads restore HashLife
state after checking geometry, levels, references, and resource limits. Snapshots
preserve the simulation and its generation. Viewport, classifier, and Brainfuck
decoding settings are session data.

## Optional Classification

```sh
cargo run --locked --release --bin a_simple_life -- --pattern pulsar --classify --max-generations 512
cargo run --locked --release --bin classify_bench -- --families mover,ash --cases-per-family 2 --seed 42 --json
```

The report API separates exact outcomes (extinct, still life, oscillator,
spaceship), heuristic growth outcomes (emitter, puffer, expanding), and unresolved
cases. Evidence and observation horizon accompany the result. Heuristic evidence
does not prove an infinite future.

TUI classification captures an exact owned DAG at a committed generation. The
region option freezes the camera rectangle, not terminal pixels or historical
cells; its exterior starts dead and evolves without clipping or wrapping.
Results identify their scope and capture generation and remain historical
evidence while simulation continues. Analysis never controls the camera or clock.
Capture has a 16 MiB / 65,536-visit budget and an 8 ms cooperative deadline.
The subsystem has a 128 MiB aggregate logical budget; replacements wait for
cancelled work to release its storage. Cancellation is cooperative at HashLife
scheduler boundaries. Capture can briefly delay simulation, and independent
analysis still competes for CPU/memory. Bounded grid heuristics run only on the
independent state; resource exhaustion is reported rather than truncating input.
The benchmark checks exact predictions by replaying the original seed one
generation at a time through the claimed event. For unresolved and heuristic
predictions, the reference engine continues from the predictor checkpoint.
Mismatches and inconclusive cases fail the strict benchmark. Use `--diagnostic`
to inspect those cases. The example above runs four seeded cases. The `smallbox`
family enumerates all 4,095 nonempty 4×3 seeds.

## Brainfuck Compilers

Use `bf_life` to inspect Brainfuck instructions or emit C. For supported
programs, `a_simple_life --bf-qft` builds a runnable Conway Life CPU board and
can save it as a native binary snapshot (`.hldb`) with `--export-binary`. It can
advance the board headlessly, and `bf_life --read-qft-ram` reads the CPU
registers. The
[QFT CPU walkthrough](docs/bf-qftasm.md) covers the pinned devkit, program
limits, and which runs have been verified. Golly is an independent reference,
not a dependency of the native build or simulation.

```sh
cargo run --release --bin bf_life -- --emit-ir -- '+++[->+<]>.'
cargo run --release --bin bf_life -- --emit-ir-format json --emit-ir-section optimized -- '+++[->+<]>.'
cargo run --release --bin bf_life -- --emit-c-super -- '++++++++[>++++++++<-]>+.' > /tmp/bf-program.c
cc -O3 /tmp/bf-program.c -o /tmp/bf-program
/tmp/bf-program
```

- Text IR is the default: summary, selected sections, and bounded elision
  (80 lines and depth 8 by default). `--emit-ir-no-elide` requests the full tree.
- JSON IR uses `bf-ir-report/v3`, structured nodes, section counts, and truncation
  metadata. Section selection and explicit line/depth limits also apply.
- Rich reductions include clear-at-offset, affine transfers, shifts, distribute,
  square, multiply-add, and scans. Unsupported proofs retain the original loop.
- Shared modular polynomial analysis supports degree eight, cancellation, common
  products, repeated squares, and bounded lazy powers. Each selected runtime power
  reads the state left by the preceding power; guard proofs remain mandatory.
- Compilation-wide symbolic work and emission limits bound optional analysis.
  Exceeding them preserves fallback execution instead of changing semantics.
- Super C combines proven symbolic regions with bounded memoization and guarded
  runtime reduction. Runtime tracing is not an unrestricted polynomial solver.
- Both C backends dispatch eligible independent operations to scalar, AVX2, or
  NEON kernels. Wrapped aliases and dependencies prohibit unsafe batching.
  Test fuel uses source-ordered fallback to preserve the exact observable prefix.

Cells default to unsigned 8-bit values on a circular 30,000-cell C tape.
`--cell-bits`, `--input-bits`, and `--output-bits` accept 0 through 63; larger widths
are rejected, not clamped. `--signed-cells true` changes signed interpretation,
not raw-bit wrapping arithmetic or logical right-shift behavior. `--io number`
selects numeric I/O. Generated executables append runtime work statistics after
an explicit `=== BF PLAIN RUNTIME STATS ===` or `=== BF SUPER RUNTIME STATS ===`
boundary; those diagnostics are separate from BF payload output.

### BF-to-Life Status

For the [bounded CPU workflow](docs/bf-qftasm.md), use
`a_simple_life --headless --bf-qft ',+.' --qft-input 254 --qft-devkit "$QFT_DEVKIT" --export-binary start.hldb`.
The native compiler builds the shared Conway board and can advance it to an
absolute target generation before saving. Use
`bf_life --read-qft-ram start.hldb` to inspect the initial registers.
The [native checkpoint walkthrough](docs/bf-qftasm.md#follow-one-physical-byte-through-halt)
follows this program from input 254 to output 255, READY and HALT, with
independent Golly comparisons. The longer loop example has not completed
native execution from generation zero.

The experimental `--emit-life-slots` and `--read-life-slots` commands
use persistent physical two-slot registers with a sticky ready cell. The
admitted byte-BF programs use one increment and an optional later
decrement per statically addressed slot, followed by one output. See
[the version 3 contract](assets/bf_life/slots-v3.md).

The experimental `bf_life --emit-life-register -- '+++.'` emits an XRLE
board for a bounded sector containing at most three `+` instructions followed
by one `.`. Each increment places one input cell in each of two Life counting
circuits. The output is available in eight fixed register cells while a separate
ready cell is live at generations 3 through 5. The `--read-life-register` command
reads an evolved XRLE with its `Gen` metadata and prints the byte. This versioned
readout expires after generation 5. The reader observes supplied cells at the
fixed coordinates and does not authenticate their provenance. The board and
ready pulse evolve entirely
under B3/S23, and the standard simulator can open the XRLE.

`--emit-life`, `--emit-life-hashlife`, application `--bf`, and the TUI BF dialog
fail closed with `ExecutableCircuitUnavailable` after supported-option checks.
The historical v1 glider-framed interface is unsupported. See
[the asset README](assets/bf_life/README.md) for the current component scope.

## Verification And Maintenance

```sh
cargo fmt --all -- --check
cargo check --workspace --all-targets --all-features --locked
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked
cargo test --workspace --all-features --release --locked
cargo +nightly miri test --lib bf::coefficient_kernels::tests -- --test-threads=1
cargo run --release --bin hashlife_perf_gate
```

The [CI workflow](.github/workflows/ci.yml) covers macOS, Linux, and Windows, static
musl/MSVC CRT checks, native and forced-scalar kernels, generated-C sanitizers,
AST source policies, strict Clippy, and targeted nightly Miri. Release builds
unwind rather than abort. Cargo config enables MSVC static CRT; musl's target
default is static, and crate guards reject disabling either contract.

The [versioned HashLife performance corpus](benchmarks/hashlife_corpus_v1.json)
checks work and state invariants.
Its five-second / 1-GiB gate applies only on the designated Apple M2 runner, not
all machines or arbitrary inputs. Empty pattern-filter matches fail. Native
coverage counters cannot be satisfied by scalar work.

[Cargo.lock](Cargo.lock) records the versions used for locked builds.
[Dependabot](.github/dependabot.yml) checks Cargo and GitHub Actions weekly,
including major updates for review. See [dependency validation](docs/dependency-upgrade-status.md)
for the dated upgrade record.

Rust source contracts use Syn and C contracts use Tree-sitter, with shared
repository discovery rather than per-module source-path lists. Generated-C tests
query syntax and typed planner decisions; instrumentation edits a unique AST
node, not the first matching comment or string. Malformed C, ambiguous edits,
conditional template defaults, and `cfg_attr` scope have regression fixtures.
Template includes remain owned by the emitters; tests do not depend on the
process working directory to load them. These syntax checks do not replace
generated-C compilation or runtime differential tests.

### Implementation entry points

Use the [simulation session](src/engine.rs) for advancement and state ownership,
the [TUI event loop](src/tui/ui.rs) and [worker](src/tui/worker.rs) for interactive
control, and [persistence](src/persistence.rs) for file formats.
[Classification](src/classify.rs) and [its benchmark](src/benchmark.rs) have
separate entry points.

### Generated-C Test Work

The BF harness caches validated compilation artifacts, never program outputs.
Each test executes a private copy with its original strict, optimized, sanitizer,
scalar/native, and fuel settings. Advisory build locks deduplicate identical
requests; artifact leases protect copying against eviction. Compiler and program
processes share weighted admission limits and own their descendant process trees.
Output limits and timeouts fail tests rather than truncating successful results.

The cache lives under Cargo's actual target directory and is capped at 2 GiB,
including reserved workspaces. It is shared between debug and release tests.
Current persistent discovery supports the closed generated-C argument surface on
sealed macOS installations with an identifiable Apple SDK/toolchain and native
GNU GCC/GNU ld/glibc Linux toolchains, including Linux under Colima. Linux seals
compiler helpers, search inputs, CRT and runtime libraries, then audits actual
assembler/linker/loader dependencies before publication. Other toolchains,
unknown flags (including unresolved `-march=native`), or incomplete dependency
discovery compile afresh. These conservative bypasses do not skip execution.

```sh
ASIMPLELIFE_C_TEST_STATS=1 cargo test --release --lib bf::tests -- --nocapture
ASIMPLELIFE_C_TEST_CACHE_DISABLE=1 cargo test --release --lib bf::tests
ASIMPLELIFE_C_TEST_CACHE_CLEAN=1 cargo test --release --lib bf::tests
```

`ASIMPLELIFE_C_TEST_CACHE_DIR` selects a separate cache directory. The clean
control removes unlocked entries once per process and refuses to destroy active
work. `C_TEST_WORK` records distinguish compilation outcomes and runtime attempts;
warm reuse still includes preprocessing, dependency validation, and execution.
Do not restore executable caches from untrusted CI runs or other users.
