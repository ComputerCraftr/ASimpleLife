# Brainfuck-to-Life physical components

The bounded Life backends emit Conway B3/S23 boards that compute their
admitted programs through Life evolution. Version 2 uses a timed readout.
[Version 3](slots-v3.md) adds two persistent physical slots, complementary
zero rails, a physical output copy, and a sticky ready block. Both sectors
accept only the documented bounded operations.

The old v1 registry in [manifest.json](manifest.json) records a historical,
unsupported glider-framed interface. Its listed component kinds and output
protocol describe that abandoned interface. They are not dependencies or
release gates for the current register-cell interfaces. The old `--emit-life`,
`--emit-life-hashlife`, application `--bf` and TUI BF dialog remain
unavailable. The existing Rust macro library is test scaffolding.

Current circuits are original Life patterns. Tests evolve their initial boards
with an independent neighbor-count implementation and through the public
HashLife simulator. Broader tape operations, arbitrary byte arithmetic, input,
loops, and conditional execution require additional physical components.
