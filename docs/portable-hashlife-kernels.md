# Comparing HashLife tile kernels

HashLife normally selects AVX2 on capable x86-64 processors and NEON on
AArch64. Other targets, including SSE4.1-only machines, use the scalar
fallback. Batches smaller than four lanes stay scalar for presence and H1.

Set `ASIMPLELIFE_HASHLIFE_KERNEL=portable` to compare the safe `wide`
implementation of output presence and experimental H1. D4 transforms and
base transitions keep their usual dispatch. Use `ASIMPLELIFE_HASHLIFE_KERNEL=scalar`
for the scalar control. The measurement field `packedPortableLanes` counts
H1 lanes routed through this implementation.

The build target determines how the compiler lowers `wide`. An AVX-512 CPU
can run the AVX2 backend without making a baseline build use 512-bit vectors.
The portable selector makes no promise of native RISC-V vector execution.

Run the differential tests first, then the packed-tile microbenchmark.

```sh
cargo test --locked --release --lib hashlife::kernels::
cargo test --locked --release --lib benchmark_portable_and_scalar_h1_tiles -- --ignored --nocapture
```

The benchmark times the kernel and checks its results. Measure the entire
caller separately before changing defaults.
