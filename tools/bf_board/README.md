# Generate a bounded Brainfuck Life board

This tool turns an already compiled QFTASM program and one input byte into a
plain B3/S23 Macrocell board. The board contains the program and input; it has
not run yet. The tool does not calculate or inject the Brainfuck result. This
is an experimental, bounded path, not a general Brainfuck-to-Life compiler.

For the native board builder and simulator, which do not require Golly or Python,
see the [QFT CPU workflow](../../docs/bf-qftasm.md). It distinguishes the
one-tick check, short native run through HALT, and long checkpoint-to-HALT
run from the longer program’s unverified full native run from generation zero.

You need:

- A trusted Golly installation with Python scripting and the `numpy` and
  `pyparsing` packages available to **Golly's** Python interpreter.
- A trusted checkout of [QFT-devkit](https://github.com/woodrush/QFT-devkit)
  at revision `8a2789c89e526a593fb56edab508ed56a6321c20`, with its included
  QFT pattern, Varlife rule, and metatemplate. This repository does not bundle
  those files. The tool checks exact SHA-256 pins before running the two devkit
  scripts; pins establish byte identity, not that code is safe or licensed for
  every use. Review and trust the devkit and its dependencies yourself.
- A QFTASM file emitted by this project's bounded compiler. For example, from
  the project root:

  ```sh
  cargo run --release --bin bf_life -- --emit-qftasm -- ',+.' > program.qftasm
  ```

Run `tools/bf_board/generate.py` using Golly's **Run Script** command. Supply the
trusted devkit directory, select the compiled QFTASM file, enter one decimal
input byte from 0 through 255, and choose a new output `.mc` path. The tool
rejects an existing output, malformed or oversized input, out-of-range
operands, more than 4,094 instructions, and more than 1,024 distinct encoded
instructions. It also refuses a different devkit revision or a physical layout
other than the currently verified `[-376, -529, 968, 2314]` rectangle. A
refusal does not mean that another layout is intrinsically invalid; it means
its register alignment has not been qualified for this path.

The reader expects a particular board height. For shorter programs the builder
appends inactive instructions after the compiler's HALT and its delay slot
until the ROM has 72 entries. It leaves live instruction addresses unchanged.
The same rectangle check applies after padding.

The builder uses the devkit's 96-word nonnegative RAM and one-word negative
buffer. It writes the supplied byte to physical input slot 3 only after
checking that the input, output (slot 4), and READY (slot 5) cells are initially
zero. It checks the written byte and that both output slots remain zero, then
metafies the board. It never evaluates the QFTASM or Brainfuck program on the
host. The generated board is a large physical pattern: Golly and the metafier
may need substantial memory, disk space, and time. Run it and decode output
using separately validated simulator/readback support; building a board alone
is not evidence that a program completed correctly.

The tool runs the two pinned Python scripts from temporary copies. It creates
temporary Golly layers, preserves the original layer and rules directory, and
publishes the completed board without overwriting an existing file. Temporary
files are placed beside the destination and removed on normal completion or a
handled error. A forced process termination may leave the hidden temporary
directory; inspect it before removal. The Golly-free validation tests can be
run with:

```sh
python3 -m unittest discover -s tools/bf_board -p 'test_*.py'
```

Those tests do not launch Golly or establish end-to-end board generation.
