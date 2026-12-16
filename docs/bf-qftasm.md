# Run Brainfuck on a physical Life CPU

The compiler supplies instructions for a small computer built from Life
cells. The computer reads one input byte, runs the program and writes one
output byte. With input 254 the example adds four and wraps to 2. That is
the expected answer to compare with the register after the machine halts.

## Build and advance a native snapshot

Supply [QFT-devkit](https://github.com/woodrush/QFT-devkit/tree/8a2789c89e526a593fb56edab508ed56a6321c20)
at revision `8a2789c89e526a593fb56edab508ed56a6321c20`. Set `QFT_DEVKIT` to
its directory. The Rust compiler verifies the blank CPU, ROM pattern source
and metapixel template by SHA-256. It reads the patterns as data. Python and
Golly are unnecessary for this workflow. See the
[devkit notices](../tools/bf_board/QFT-devkit-LICENSE).

```sh
cargo build --release --locked --bin a_simple_life --bin bf_life
target/release/a_simple_life --headless --bf-qft ',>++++[<+>-]<.' \
  --qft-devkit "$QFT_DEVKIT" --qft-input 254 --export-binary start.hldb
target/release/bf_life --read-qft-ram start.hldb
```

This saves generation zero. Add `--target-generation 1` to the build command
to advance before saving. You can reach the same state by reloading the board.

```sh
target/release/a_simple_life --headless --load start.hldb \
  --target-generation 1 --export-binary next.hldb
```

The board builder supports up to 72 instructions including delay slots.
It pads short ROMs after HALT to preserve the known RAM positions. It builds
a sparse eight-state layout and converts it into shared two-state Conway
nodes. Only the two-state board is loaded into the simulator. The optional
`--hashlife-memory-mib` limit covers the engine during import and advancement.
The compiler's temporary maps and the process's other memory are separate.
Use a different destination for each checkpoint. On failure the previous
file stays intact.

Read registers only at generation zero or complete 35,328-generation cycles.
A single Life tick is useful for verifying snapshot advancement, but cannot
demonstrate a CPU instruction.

## Follow one physical byte through HALT

The short program `,+.` reads a byte, increments it and writes the byte back.
A native HashLife run with input 254 reached HALT using only saved native
boards. Golly independently reproduced the cells at the output, READY and
HALT checkpoints. The longer loop example above has a separate Golly
terminal check. Its full native run remains unverified.

This is a long-running check. Use a fresh directory for the checkpoints.
The run used a release build of revision `7e8440b` with the optional features
below and a 2 GiB engine limit. Other builds can use different amounts of
memory. The example keeps the earlier board if any step fails.

```sh
set -e
features=authoritative-d4,pressure-flat-answer,pressure-short-prefix,pressure-reuse-tasks,pressure-shape-trim,packed-eight-crop,pressure-root-resident,pressure-reuse-edges,reserved-gc-step,future-memory-audit
cargo build --release --locked --features "$features" --bin a_simple_life
cargo build --release --locked --bin bf_life
mkdir cpu-check
previous=cpu-check/0.hldb
target/release/a_simple_life --headless --bf-qft ',+.' --qft-input 254 \
  --qft-devkit "$QFT_DEVKIT" --export-binary "$previous"
target/release/bf_life --read-qft-ram "$previous"
for cycle in 7600 15200 22800 30400 38000 45600 53200 56320 63920 71520 79120 86720
do
  next="cpu-check/$cycle.hldb"
  target/release/a_simple_life --headless --load "$previous" \
    --hashlife-memory-mib 2048 --target-generation "$((cycle * 35328))" \
    --export-binary "$next"
  target/release/bf_life --read-qft-ram "$next"
  previous="$next"
done
```

At cycle 56,320 the output and READY are both zero. At 63,920 the output
is 255 while READY is still zero. At 71,520 READY is one. At 86,720 the
program counter is 65535 and the decoder reports `halted=true`. These
are sampled states. The samples do not identify the first tick of each
transition. Compare decoded boards at the same generation, since identical
cells can have different amounts of empty padding in a snapshot.

## Resume the loop before the output instruction

For the longer loop with input 254, Golly computed the prefix and the
native simulator executed the final instructions through HALT. The native
check started with output and READY both clear. This tests a physical
register write, including the delay between output and READY. A complete
native execution from generation zero remains unverified.

Use the loop's generation-zero `start.hldb` above and the same feature list
as the short program. Run in a fresh directory with a 64-bit shell and a
HashLife build of `bgolly`. The handoff generation is a multiple of the
Golly increment. Check the saved generation before proceeding, since an
increment can take Golly past a requested stopping point.

```sh
set -e
mkdir loop-check
target/release/a_simple_life --headless --load start.hldb \
  --export-macrocell loop-check/start.mc
previous=loop-check/prefix.mc
bgolly -a HashLife -M 2048 -i 67108864 -m 35366371328 \
  -o "$previous" loop-check/start.mc
grep -qx '#G 35366371328' "$previous"
for cycle in 1001087 1008687 1016287 1023887 1031487 1039087
do
  next="loop-check/$cycle.hldb"
  target/release/a_simple_life --headless --load "$previous" \
    --target-generation "$((cycle * 35328))" --export-binary "$next"
  target/release/bf_life --read-qft-ram "$next"
  previous="$next"
done
```

The first native step advances 30,208 generations to a readable phase.
At cycle 1,008,687 both output and READY were zero. At 1,016,287 the
output was 2 with READY still zero. At 1,023,887 READY was one. At
1,039,087 the PC was 65535 and the decoder reported HALT. All six
native checkpoints matched independent Golly advances from the same
prefix, comparing the complete compressed boards at equal generations.

### If the loop runs out of memory

Resume from the last complete save. A large jump can run out of space for
new nodes because the scheduler still holds storage for finished requests.
The optional [waiting-list reuse](reserved-step.md#large-compressed-boards)
feature recycles those entries within the jump. It let the following step
reach READY at the default memory limit with the same cells as Golly.
Ordinary workloads showed no consistent speedup, so it remains opt-in.

```sh
cargo build --release --locked --bin a_simple_life --features pressure-reuse-edges
target/release/a_simple_life --headless --load loop-check/1016287.hldb \
  --target-generation 36171879936 --export-binary loop-check/ready-retry.hldb
target/release/bf_life --read-qft-ram loop-check/ready-retry.hldb
```

Expect output 2, READY set and HALT still clear. If a jump still fails,
use a smaller intermediate target and save it separately before continuing.

## Independent Golly workflow

```sh
cargo build --release --locked --bin bf_life
target/release/bf_life --emit-qftasm -- ',>++++[<+>-]<.' > program.qftasm
```

Use the [board generator](../tools/bf_board/README.md) with the pinned
external devkit, the assembly file and byte 254. Keep the starting board.
Evolve the resulting two-state Macrocell in a B3/S23 HashLife simulator.
Save a separate Macrocell checkpoint with generation metadata at an exact
multiple of 35,328 generations. Each multiple represents one metapixel cycle.

```sh
target/release/bf_life --read-qft-ram checkpoint.mc
```

The reader follows the compressed board directly. It checks two physical
markers for each bit in the program counter, input, output and READY words.
It assumes the generator's placement and an intact CPU. It cannot verify a
board's provenance or infer that a missing generation header is accurate.
Check the initial state for the chosen input, zero output and zero READY.
Treat output as final only when `ready=1` and `halted=true`. Large boards
can exhaust memory before reaching this point.

The accepted sector has unsigned eight-bit wrapping cells on a circular tape
of 64 cells, exactly one input and one output instruction, and no input or
output inside a loop. The initial tape and other RAM must be zero. Programs
outside this sector are refused. A circular 64-cell tape is a specific machine
contract. Programs relying on a larger or unbounded tape are not covered.
The input byte is placed in RAM word 3 before starting. The machine writes its
output byte to word 4, then sets word 5 to one for READY and exits with program
counter 65535. Word 0 is the program counter, word 1 the tape address, word 2
scratch, and words 32 through 95 are the tape. The host may initialize input
and inspect completed state. It does not compute or inject the output.

The emitted instructions include a delay slot for QFT's delayed writes. The
compiler limits program length and distinct instructions to fit the 12-bit PC
and 10-bit instruction table used by the referenced hashed-ROM construction.
A successful assembly emission is not evidence that a physical ROM has been
built or a Conway simulation has reached READY.

These checks exercise the compiler and readout.

```sh
cargo test --locked --test bf_qftasm --test bf_rom_import
cargo test --locked --test bf_register_cli public_qftasm
ASL_QFT_DEVKIT="$QFT_DEVKIT" cargo test --locked --lib physical_ram_template_all_diagonals -- --ignored
ASL_QFT_DEVKIT="$QFT_DEVKIT" cargo test --release --locked --test bf_headless native_qft -- --ignored --nocapture --test-threads=1
```

The template test checks all 32 marker variants through the board writer and
Macrocell reader. The [Isabelle proof](../proofs/TYPED_IMPORT_README.md)
uses the sampled pixel values as a premise for reading back the initial byte.
The native register sweep builds each of the 256 input bytes and checks the
saved board for that byte, a zero program counter, zero output and clear READY
and HALT flags before any ticks.

The ROM tests decode all 72 addresses with 1 through 72 distinct instructions,
including repeated words and frequency ties. The [address proof](../proofs/subjects/bf/Rust_Bf_Addresses.thy)
checks that grouping writes each program counter once, the group index fits
ten bits, and the completed address vector selects the original rows. It assumes
the library sorts permute whole groups and omitted leading columns read as zero.
Physical board evolution is checked separately.

The instruction-level tests exercise the loop example across all byte inputs,
including wraparound, and check unsupported cases. They are not a proof of the
physical CPU, ROM construction, or arbitrary BF programs. Physical checks need
an independently sourced compatible QFT CPU, RAM, ROM tooling and a read-only
state decoder. Preserve the upstream notices and verify licenses for every
pattern and template before distributing any borrowed assets. The
[Lisp-in-Life build instructions](https://github.com/woodrush/lisp-in-life/blob/main/build.md)
describe its QFT toolchain and two-state metafication. The experimental emitter
does not vendor or automatically build those assets.

## Reproduce the input-dependent CPU check

Start with `,+.` to read a byte, increment it and write the result. Compile
once and build two boards from that same ROM with inputs 254 and 0. Name the
boards `input254.mc` and `input0.mc`. The generator supplies the inactive
ROM padding needed for the short program.

```sh
target/release/bf_life --emit-qftasm -- ',+.' > increment.qftasm
```

After generating both boards in Golly, use its headless `bgolly` executable
to advance each board. The fixed increment divides the target exactly.
Check the generation printed by the reader before interpreting the result.

```sh
for input in 254 0; do
  target/release/bf_life --read-qft-ram "input$input.mc"
  bgolly -a HashLife -M 2048 -i 67108864 -m 4630511616 \
    -o "result$input.mc" "input$input.mc"
  target/release/bf_life --read-qft-ram "result$input.mc"
done
```

At 131,072 complete cycles the expected PC is 65535 and READY is 1.
Input 254 should produce 255 and input 0 should produce 1. A circuit with
a fixed output cannot pass both checks. The loop with input 254 reached PC 65535, READY 1 and output 2 at
55,566,139,392 Conway generations in Golly. The corresponding boards start
with output and READY clear.

To check the independent initial boards against native compilation, put
the increment boards in `small-254.mc` and `small-0.mc`, and the loop
board in `reference.mc`, all in one directory. Set `ASL_QFT_REFERENCE_DIR`
to it and `ASL_QFT_DEVKIT` to the pinned devkit. Run
`cargo test --release --locked --test bf_headless -- --include-ignored --test-threads=1`.
The comparison uses native snapshot bytes without expanding the board.
