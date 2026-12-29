# ASimpleLife

ASimpleLife runs Conway’s Game of Life in a terminal. Start a pattern, step
or watch it evolve, and save a universe to continue later. HashLife reuses
repeated regions to accelerate suitable large boards.

## Start

Install stable Rust and a C compiler, then run from the repository root:

```sh
cargo build --locked --release
cargo run --locked --release --bin a_simple_life -- --tui --pattern glider
```

Press `Space` to pause, `.` to step, `?` for help, or `q` to quit. With an
attached terminal and no explicit frame count, the app starts interactively.
Use `--tui` or `--headless` to select the mode explicitly.

For two displayed frames without the interactive interface:

```sh
cargo run --locked --release --bin a_simple_life -- --headless --pattern block --steps 2 --delay-ms 0
```

`--steps` counts displayed frames. `--step-generations` controls the interval
between them, and `--target-generation` selects an absolute startup generation.
Headless rendering writes terminal output rather than a machine-readable stream.

To save and reopen a pattern, use `--export-rle pattern.rle` and then
`--load pattern.rle`. Native binary snapshots are also available with
`--export-binary universe.hldb`. See the [user guide](docs/using-asimplelife.md)
for controls, file formats and limits.

## Documentation

Start with the [documentation index](docs/index.md) for usage, Brainfuck tools,
HashLife design, proofs and development checks. For tests and developer tools,
initialize the pinned dependencies with `git submodule update --init --recursive`.
Run `cargo run --locked --release --bin a_simple_life -- --help` for all flags.
