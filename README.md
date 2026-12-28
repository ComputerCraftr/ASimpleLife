# ASimpleLife

ASimpleLife runs Conway’s Game of Life in your terminal. Cells live or die
according to their eight neighbours, all at the same time. Start with a
built-in pattern, step it forward, or save a universe and continue later.
HashLife can speed up repeated regions of a large board.

## Install and start

For tests and developer tools, run `git submodule update --init --recursive`.

Install stable Rust and a C compiler, then run these commands from the repository root.

```sh
cargo build --locked --release
cargo run --locked --release --bin a_simple_life -- --tui --pattern glider
```

Press `Space` to pause, `.` to step, `?` for help, or `q` to quit. With an
attached terminal and no explicit frame count, the app starts interactively.
Use `--tui` or `--headless` to choose a mode explicitly.

Run two displayed frames without the interactive interface.

```sh
cargo run --locked --release --bin a_simple_life -- --headless --pattern block --steps 2 --delay-ms 0
```

`--steps` counts displayed frames. `--step-generations` sets the interval
between frames. To start at an absolute generation, use `--target-generation`.
Headless rendering writes terminal output. The viewport is limited to 65,535
columns or rows and 8,388,608 character positions in total.

Built-in patterns include `block`, `blinker`, `glider`, `pulsar`, `diehard`,
`acorn`, `r_pentomino`, `gosper_glider_gun`,
`glider_producing_switch_engine`, `blinker_puffer_1`, and `random`. For a
repeatable random soup, use `--pattern random --seed 42`. The seed area can
span up to 131,072 chunks of 8×8 cells. Reduce `--width` or `--height` if
the requested area exceeds this limit. Run
`cargo run --release --bin a_simple_life -- --help` for all flags.

## Open and save

Try these commands in a directory with no existing files of the same names.
The first creates a sample pattern. Quit the TUI to continue.

```sh
cargo run --locked --release --bin a_simple_life -- --headless --pattern glider --export-rle pattern.rle
cargo run --locked --release --bin a_simple_life -- --tui --load pattern.rle
cargo run --locked --release --bin a_simple_life -- --headless --load pattern.rle --export-binary universe.hldb
cargo run --locked --release --bin a_simple_life -- --headless --load universe.hldb --export-rle copy.rle
```

In the TUI, `o` opens a file, `n` chooses a new seed, and `Ctrl-S` saves.
A failed load leaves the current universe in place. Native `.hldb` saves
preserve the shared HashLife board, position, and generation. RLE/XRLE,
Life 1.06, plaintext, and Golly Macrocell are also supported, with format
limits and metadata differences. Legacy native text files remain readable.
See [formats, limits, and export choices](docs/using-asimplelife.md#hashlife-and-persistence).

## TUI controls

| Key | Action |
| --- | --- |
| `Space`, `.` | Pause or resume, advance one generation |
| `f`, `g` | Set a relative advance or absolute generation |
| `[` / `]`, `-` / `+` | Change generations per frame or frame pace |
| Arrows, Shift+Arrows, `Home` | Pan, pan farther, or recenter |
| `a`, `Tab`, Shift+Tab | Toggle tracking or choose an active group |
| `n`, `o`, `Ctrl-S` | Choose a seed, open a file, or save |
| `c` | Classify the universe or a selected region |
| `?`, `PgUp`, `PgDn`, `Esc` | Help, scroll, or close/cancel a dialog |
| `q`, `Ctrl-C` | Quit |

The [user guide](docs/using-asimplelife.md) explains navigation, classification,
resource limits, and file formats.

## Brainfuck and other guides

The [QFT CPU workflow](docs/bf-qftasm.md) builds supported Brainfuck programs
as physical two-state Conway boards and explains the verified execution and
readout scope. The [Brainfuck tools guide](docs/brainfuck.md) also covers C
emission and the bounded physical register demonstrations.

- [HashLife behavior, defaults, and performance](docs/future-recurrence.md)
- [Isabelle proof scope and instructions](proofs/README.md)
- [Contributing and local checks](CONTRIBUTING.md)
- [CI and test inventory](docs/test-build-inventory.md)
