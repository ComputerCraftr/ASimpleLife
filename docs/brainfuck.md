# Brainfuck tools

ASimpleLife can emit C and build supported Brainfuck programs as physical
Conway boards. The [QFT CPU walkthrough](bf-qftasm.md) covers the devkit,
program limits, readout, and verified runs. Golly is an independent reference,
not a dependency of the native build or simulation.

## Inspect programs and emit C

For example, in a POSIX shell:

```sh
cargo run --release --bin bf_life -- --emit-ir -- '+++[->+<]>.'
cargo run --release --bin bf_life -- --emit-ir-format json --emit-ir-section optimized -- '+++[->+<]>.'
cargo run --release --bin bf_life -- --emit-c-super -- '++++++++[>++++++++<-]>+.' > bf-program.c
cc -O3 bf-program.c -o bf-program
./bf-program
```

BF program input is limited to 16 MiB, including standard input and files.
A single-line argument containing a path separator or ending in `.bf` or `.b`
is treated as a file. An unreadable file reports an error. Use `--` before
literal code, including literals that look like paths. Life register input
retains its separate 16 KiB limit.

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

## Physical Life CPU

The [QFT CPU workflow](bf-qftasm.md) explains how to supply the devkit,
compile a supported Brainfuck program to a native Conway snapshot, advance
it, and read the physical RAM and ready state. It separates the verified
runs from longer runs that have not completed.

The v1 Rust asset, macro and circuit APIs have been removed. The old
`--emit-life`, `--emit-life-hashlife`, `--bf` and TUI `b` entry points give
migration instructions. Use `--bf-qft` for the CPU or `--load` for saved boards.

The [circuit asset guide](../assets/bf_life/README.md) documents the separate
bounded register demonstrations and their readout limits.
