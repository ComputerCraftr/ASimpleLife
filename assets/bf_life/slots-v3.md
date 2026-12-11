# Persistent Life slots, version 3

This circuit stores two binary slots as pairs of complementary 2×2 still-life
blocks. Each slot has a value rail and a zero rail. Two incoming gliders
toggle both rails and leave their resulting blocks unchanged after settling.
A third physical copy receives the pulses for the statically selected output
slot. Seven additional complementary output pairs store the remaining zero bits
of the admitted byte values. A separate pair creates a sticky ready block after the final pulse.

The implementation is in [life_slots.rs](../../src/bf/life_slots.rs). Its
patterns were independently derived for this repository from Conway B3/S23
transitions. No external pattern files were incorporated. An independent
neighbor-count oracle checks both initial states, repeated pulses, zero rails,
the entire final board, and another 100 generations of persistence.

The BF compiler admits two statically addressed slots. Each slot can receive
one increment, optionally followed later by one decrement. A final
output reads the selected slot. This admission keeps byte values in the range
0–1, so the physical toggles implement the admitted unsigned eight-bit BF
operations exactly. The compiler positions pulses according to the program
text and does not precompute the result. Pointer movement selects a physical
slot at compile time. Loops, input, underflow, multiple increments in a slot,
and a dynamic tape head are outside this sector.

The `asimplelife/bf-life-slots/v3` contract reads both complementary rails
and the output copy after the sticky ready block appears with its surrounding ring clear. The ring
check prevents an earlier transient block from reporting readiness. Its reader observes
the supplied board and does not authenticate its origin. The timing is 32
generations per pulse plus 12 generations for the final ready collision.

For example, the following program increments each slot, returns to the first
slot, decrements it, and prints zero after its three physical pulses settle.

```sh
bf_life --emit-life-slots -- '+>+<-.' > initial.rle
a_simple_life --headless --load initial.rle --target-generation 108 --export-rle settled.rle
bf_life --read-life-slots settled.rle
```
