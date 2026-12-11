# Bounded physical Life register, version 2

This small circuit turns up to three unary increment signals into a two-bit
binary value. Six higher output cells are empty in the certified time window.
A separate Life pattern provides a ready pulse. The public compiler accepts
only zero to three `+` instructions followed by one `.`. It places one live
cell per instruction in each of the two circuits. The host does not compute
the output byte.

The original 7×7 counting patterns in
[life_register.rs](../../src/bf/life_register.rs) were synthesized for this
repository with Z3 from B3/S23 local transitions. They do not incorporate
third-party pattern assets. The three independently variable input cells are
`(2,1)`, `(3,1)`, and `(4,1)`, and the output cell is `(3,4)` relative
to each circuit. The first circuit produces the low bit of the number of
inputs and the second the next bit. Their fixed cells are recorded directly
in the Rust source. The second is placed 32 cells to the right.

The ready pattern was found by enumerating 4×4 initial patterns with an
independent scalar Life implementation. Its input cells relative to its origin
are `(0,0)`, `(0,2)`, `(1,1)`, `(2,0)`, `(2,1)`, and `(3,0)`.
Its ready cell is at `(2,-1)`. The circuit origin is `(72,0)`.

The readout contract is `asimplelife/bf-life-register/v2`. It observes output
cells `(3,4)` and `(35,4)` for bits 0 and 1. Bits 2 through 7 are sampled
at `(128 + 8*bit, 4)`. It accepts the output only when the ready cell is
live and the XRLE generation is 3, 4, or 5. Before that it reports waiting.
Afterward it rejects the expired readout window. The readout uses the supplied
board and generation, and does not authenticate their provenance. The counting patterns can
continue evolving after the window.

The independent scalar tests enumerate all eight choices of the three input
lanes and compare every cell for the public 0–3 programs after three Life
generations. The tests also check the ready pulse, unsupported programs, and
the public XRLE emitter, simulator and decoder. This fixture establishes a
bounded arithmetic sector. Input, pointer movement, loops, arbitrary-length
arithmetic require further work. The historical v1 glider protocol is unsupported
and is not a requirement of this interface. See [version 3](slots-v3.md) for
the persistent two-slot sector.
