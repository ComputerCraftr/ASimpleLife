# Generated C polynomial fixture

`polynomial.bf` is a public Brainfuck source fixture whose optimized IR includes
square and multiply-add operations. The `bf_headless` public CLI test exercises
both `--emit-c` and `--emit-c-super` with signed 63-bit numeric cells, verifies
those IR operations and checks deterministic emitted C.

The shared `verified_tooling.build_policy.cargo_producer_controller` can stage a
clean source checkout, supervise a locked offline Cargo build and seal a
supervised emission. It requires the caller to supply a complete source,
dependency and toolchain input inventory and to reserve private scratch with a
disk budget. Life does not yet have an authenticated complete inventory of its
Cargo registry, build-script and toolchain dependencies, so this fixture does
not produce a qualified producer receipt or count as clang-tidy coverage. Do
not use a partial inventory to claim that coverage.
