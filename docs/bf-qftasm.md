# Experimental Brainfuck to QFTASM

`bf_life --emit-qftasm -- ',>++++[<+>-]<.'` emits QFTASM for a bounded
machine sector. The output is assembly, not a Game of Life pattern or a
complete BF-to-Life backend. ROM construction, physical execution and RAM
readback are separate steps and are not provided by this command.

The accepted sector has unsigned eight-bit wrapping cells on a circular tape
of 64 cells, exactly one input and one output instruction, and no input or
output inside a loop. The initial tape and other RAM must be zero. Programs
outside this sector are refused. A circular 64-cell tape is a specific machine
contract; programs relying on a larger or unbounded tape are not covered.
The input byte is placed in RAM word 3 before starting. The machine writes its
output byte to word 4, then sets word 5 to one for READY and exits with program
counter 65535. Word 0 is the program counter, word 1 the tape address, word 2
scratch, and words 32 through 95 are the tape. The host may initialize input
and inspect completed state; it does not compute or inject the output.

The emitted instructions include a delay slot for QFT's delayed writes. The
compiler limits program length and distinct instructions to fit the 12-bit PC
and 10-bit instruction table used by the referenced hashed-ROM construction.
A successful assembly emission is not evidence that a physical ROM has been
built or a Conway simulation has reached READY.

Run the portable checks with:

```sh
cargo test --locked --test bf_qftasm
cargo test --locked --test bf_register_cli public_qftasm
```

The instruction-level tests exercise the loop example across all byte inputs,
including wraparound, and check unsupported cases. They are not a proof of the
physical CPU, ROM construction, or arbitrary BF programs. Physical checks need
an independently sourced compatible QFT CPU, RAM, ROM tooling and a read-only
state decoder. Preserve the upstream notices and verify licenses for every
pattern and template before distributing any borrowed assets. The
[Lisp-in-Life build instructions](https://github.com/woodrush/lisp-in-life/blob/main/build.md)
describe its QFT toolchain and two-state metafication; the experimental emitter
does not vendor or automatically build those assets.
