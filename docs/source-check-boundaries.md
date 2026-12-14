# How source and CI checks read code

These checks inspect the program's syntax and run the real tools. A passing
check covers the specific behavior named by its test or theorem; it does not
prove the whole engine.

Rust policy checks share the `syn` repository index and visit Rust items,
including nested and configured modules. The Isabelle importers in
`tests/proof_rust_import` parse the donor Rust with `syn`, reject unsupported
forms, and emit definitions for the checked proof session. Declaration and
path checks use typed syntax where implemented. Some importers deliberately
pin a normalized token digest for entire reviewed bodies: `bf/bf_ram.rs`,
`gc/gc_retry_identity.rs`, and `gc/gc_shape_tail.rs`. These pins detect changes;
they do not explain those bodies or replace a Rust-to-HOL refinement. Replacing
them requires typed lowering of the complete covered behavior and its proof,
not just deleting the pins or copying the code into a theory.

The workflow policy parses YAML and uses `shlex` for the small shell argv
boundary after checking the expected GitHub expression. The FreeBSD preparation
commands remain an exact credential-free bootstrap guard. Python CI tests check
the real command plans and artifact verifier. Cargo JSON supplies Clippy
diagnostics. Stable libtest has no stable structured listing or result stream,
so `ci.py` keeps a narrow compatibility reader and rejects missing, duplicate,
or zero-pass results. The pressure benchmark likewise has a legacy CLI trace
adapter; it rejects duplicate and empty fields, but the trace is not yet a
versioned typed receipt. The current Rust CLI emits separate target memory,
reclamation, reuse and dispatch diagnostics, plus ordered denial and recovery
events. A replacement must encode all of those observations, preserve their
ordering and the candidate/reference distinctions, and avoid allocating in
the pressure audit hook. Existing registrations pin the old driver, so the
typed receipt also needs a new version and actual CLI compatibility tests before
it can replace the explicitly recognized legacy format.

Other textual readers are not Rust source parsers. The compiled-C toolchain
checks inspect platform linker scripts and dependency files; Cargo metadata,
benchmark registrations, and supervisor receipts use their published machine
formats. Documentation checks scan prose for forbidden local evidence paths.
Their scopes and assumptions are separate from Isabelle's source-linked
claims.
