# Using ASimpleLife

This guide explains how to run, control, save and classify a Life universe.
For the shortest startup, see the [README](../README.md).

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
mutually exclusive. `--classify` is a separate noninteractive operation.

```sh
cargo run --release --bin a_simple_life -- --headless --pattern block --steps 2 --delay-ms 0
cargo run --release --bin a_simple_life -- --headless --pattern r_pentomino --target-generation 100000000 --steps 1 --delay-ms 0
cargo run --release --bin a_simple_life -- --tui --load universe.hldb
```

`--steps` counts displayed frames, not an absolute generation. The first frame
shows the initial or requested target generation. `--step-generations` controls
the interval between frames. `--target-generation` is an absolute startup target,
including when loading a saved generation. Targets before a loaded generation
are rejected. Finite rendering currently still emits terminal control sequences
for named seeds. It is not a machine-readable event stream.

Use `--hashlife-memory-mib 4096` to give HashLife a 4 GiB allocation
budget for a large board. The engine grows on demand. The standard soft
collection threshold is 1,600 MiB and the hard limit is 2 GiB (2,048 MiB).
An explicit budget scales the soft threshold to the same 25/32 ratio. It applies during
import and advancement, including replacement boards in the TUI. File format
limits remain in effect. Allow additional system memory for the rest of the
process and other applications.

Named seeds include block, blinker, pulsar, glider, diehard, acorn, r_pentomino,
Gosper glider gun, glider-producing switch engine, and blinker puffer. Use
`--help` on each binary for its complete flag list. For a repeatable random
soup, use `--pattern random --seed 42`. Its seed area can span up to 131,072
8×8 chunks. Reduce `--width` or `--height` if the area exceeds that
limit. The viewport is limited to 65,535 columns or rows and 8,388,608
character positions in total.

## Interactive Session

The simulation worker owns committed state. Exact controls use an ordered queue.
Viewport requests and render frames use latest-value mailboxes so a slow terminal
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
| `c` | Choose whole-universe / isolated-region classification, or cancel active analysis |
| `Ctrl-S` | Save a HashLife snapshot |
| `?`, `PgUp`, `PgDn` | Help and status scrolling |
| `q` / `Ctrl-C` | Exit |
| `Esc` | Close a dialog/help or cancel pending preparation, otherwise exit |

Relative and absolute targets are interpreted at worker acceptance, not against
a stale UI frame. An already-passed absolute target reports an error rather than
rewinding. New sources are prepared separately. A failed load
does not replace the current universe. Generation display reflects committed
progress. Execution is bounded by `u64` generations, geometry, and resources,
not by a preset interactive horizon.

The TUI restores raw mode, alternate screen, and cursor on normal shutdown and
Rust unwinding. Unix signal exits preserve their cause: SIGINT/Ctrl-C returns
130, SIGTERM 143, and SIGHUP 129. Normal `q` exits with 0. Windows uses the
`ctrlc` termination handler. Restoration is not possible after SIGKILL or abort.

## Viewport Controls

Auto tracking starts with the largest active group it finds. It ignores still
lifes. A competing group must lead by more than 25% for six distinct observations
and keep that lead in the smoothed population estimate. Each new generation
observed contributes one eighth of the estimate. Redrawing the same generation
adds no evidence.

Automatic jumps are at least two seconds apart, even if the old target becomes
inactive or disappears. The camera can still follow a moving target between
jumps. Manual controls work immediately.

- `Tab` / `Shift+Tab`: next / previous active group, wrapping around the list.
- In auto mode, navigation pins tracking to the selected group until it becomes
  inactive or disappears. Toggle `a` off and on to return to largest-group tracking.
- In manual mode, navigation moves once without enabling auto tracking.
- Arrows pan manually. Shift+Arrows pan farther. `Home` recenters once.
- `?` shows all controls. `PgUp` / `PgDn` scroll status and help.

Activity discovery is read-only and budgeted. On very large universes the status
reports incomplete discovery, and selection ranks the groups found so far rather
than claiming the globally largest group. A group is a connected region of
occupied or changing 8x8 tiles, not a classifier-assigned organism identity.

Resize retains the world-space center, and stale samples from an old viewport
revision are discarded. HashLife rendering uses clipped region sampling instead
of extracting the whole universe. Manual mode does not recenter each generation.

## HashLife And Persistence

HashLife stores repeated parts of the board once and reuses completed
advances. A jump can stop early if the next step exceeds memory or geometry
limits. Check the generation actually reached before resuming. Large, irregular
boards can still take a long time or exceed the allocation budget.

See [HashLife defaults and limits](future-recurrence.md) for cache behavior,
[reclamation](future-recurrence.md#arena-reclamation) and the separate
[marked-cell queries](future-recurrence.md#marked-seam-queries) for Rust callers.

The application accepts Conway RLE, XRLE, Life 1.06, plaintext, Golly Macrocell,
and three versioned native formats:

- `# life-grid v1` stores explicit live coordinates. The reader accepts up to
  16 MiB, 8,388,608 coordinate records including duplicates, and 131,072
  occupied 8×8 chunks. These limits do not apply to compressed snapshots.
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
131,072 occupied 8×8 chunks. Unsupported Life directives must be converted to
XRLE first. Both legacy formats omit generation, so export requires generation
zero. Plaintext has no origin metadata and exports only nonnegative coordinates
within the bounded output limit. Use XRLE or native snapshots for other states.
Use `--export-binary output.hldb` for a native snapshot or `--export-macrocell output.mc` for Golly Macrocell. The TUI saves binary by default and selects Macrocell for `.mc`. Legacy `.hls` files remain readable. Text snapshot export has been retired.
XRLE export reads live runs from the shared board. The CLI writes the output
as it walks the board. The TUI hands the bounded, encoded file to its background
save worker. XRLE export is limited to 16 MiB and 8,388,608 live cells. An empty state
is saved as a 1×1 empty box. Two-state Conway `[M2]` Macrocell files open directly as
a shared DAG, with their generation and Golly's centered coordinate
convention. Macrocell and native binary snapshots can represent more than
8,388,608 live cells. Their compressed nodes must fit the HashLife memory
budget and pass the format’s structural checks. Macrocell export preserves shared nodes and can pad a root by whole empty quadrants. Roots whose origins cannot be aligned this way are rejected, with native snapshots or XRLE available for those cases. Pass a file path to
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
cells. Its exterior starts dead and evolves without clipping or wrapping.
Results identify their scope and capture generation and remain historical
evidence while simulation continues. Analysis never controls the camera or clock.
Capture has a 16 MiB / 65,536-visit budget and an 8 ms cooperative deadline.
The subsystem has a 128 MiB aggregate logical budget. Replacements wait for
cancelled work to release its storage. Cancellation is cooperative at HashLife
scheduler boundaries. Capture can briefly delay simulation, and independent
analysis still competes for CPU/memory. Bounded grid heuristics run only on the
independent state. Resource exhaustion is reported rather than truncating input.
The benchmark checks exact predictions by replaying the original seed one
generation at a time through the claimed event. For unresolved and heuristic
predictions, the reference engine continues from the predictor checkpoint.
Mismatches and inconclusive cases fail the strict benchmark. Use `--diagnostic`
to inspect those cases. The example above runs four seeded cases. The `smallbox`
family enumerates all 4,095 nonempty 4×3 seeds.
