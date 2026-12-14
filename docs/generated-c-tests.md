# Generated-C test work


The BF harness caches validated compilation artifacts, never program outputs.
Each test executes a private copy with its original strict, optimized, sanitizer,
scalar/native, and fuel settings. Advisory build locks deduplicate identical
requests; artifact leases protect copying against eviction. Compiler and program
processes share weighted admission limits and own their descendant process trees.
Output limits and timeouts fail tests rather than truncating successful results.

The cache lives under Cargo's actual target directory and is capped at 2 GiB,
including reserved workspaces. It is shared between debug and release tests.
Current persistent discovery supports the closed generated-C argument surface on
sealed macOS installations with an identifiable Apple SDK/toolchain and native
GNU GCC/GNU ld/glibc Linux toolchains, including Linux under Colima. Linux seals
compiler helpers, search inputs, CRT and runtime libraries, then audits actual
assembler/linker/loader dependencies before publication. Other toolchains,
unknown flags (including unresolved `-march=native`), or incomplete dependency
discovery compile afresh. These conservative bypasses do not skip execution.

```sh
ASIMPLELIFE_C_TEST_STATS=1 cargo test --release --lib bf::tests -- --nocapture
ASIMPLELIFE_C_TEST_CACHE_DISABLE=1 cargo test --release --lib bf::tests
ASIMPLELIFE_C_TEST_CACHE_CLEAN=1 cargo test --release --lib bf::tests
```

`ASIMPLELIFE_C_TEST_CACHE_DIR` selects a separate cache directory. The clean
control removes unlocked entries once per process and refuses to destroy active
work. `C_TEST_WORK` records distinguish compilation outcomes and runtime attempts;
warm reuse still includes preprocessing, dependency validation, and execution.
Do not restore executable caches from untrusted CI runs or other users.
