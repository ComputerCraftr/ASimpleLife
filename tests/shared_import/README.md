# Life tile-layout shared import fixture

This is a bounded experiment for the actual `src/hashlife/tile_layout.rs::bit`
function. The source SHA, selected callable, source fragment, source-stage
receipt, semantic output and Isabelle template are pinned in `life_tile.py`.
The selected v4 syn report explicitly reports one unresolved call and one opaque
callable elsewhere in the file; neither is claimed to be checked. Other syn
versions or changed source are refused until separately qualified.

The semantic projection must come from Life's existing
`asl_proof_import::tile_layout::translate` source-linked syn check. Its small
exporter can be built in a scheduled Cargo turn:

```sh
cargo build --locked -p asl-proof-import --example export_tile_layout
```

The caller must authenticate the built exporter and syn adapter binaries, then
pass their exact SHA-256 digests to the adapter. The checked source and semantic
projection are stitched into a private output directory that must not exist yet:

```sh
python3 -B tests/shared_import/life_tile.py \
  --syn "$SYN_BINARY" --syn-sha256 "$SYN_SHA256" \
  --lowerer "$TILE_EXPORTER" --lowerer-sha256 "$TILE_EXPORTER_SHA256" \
  --output "$PRIVATE_OUTPUT"
```

The producer digests and both staging receipts are written alongside the theory;
they do not assert proof success. The tracked theory in `fixtures/` is the exact
expected staged output. The always-run `test_fixture_source_and_semantic_contract` validates the portable
captured v4 syn report and expected lowering bytes; it does not execute either
producer. `test_real_syn_report_matches_portable_fixture` requires
`VERIFIED_TOOLING_RUST_CLONE_BIN`, and `test_actual_existing_syn_lowerer` requires
`ASL_TILE_LOWERER`. These producer checks and native Isabelle remain explicit
qualification gates, separate from ordinary Python quality setup.

A native proof check belongs in the shared scheduler, for example:

```sh
isabelle build -d tests/shared_import/fixtures Life_Tile_Shared_Fixture
```

The fixture checks only this bounded tile bit formula and range. It does not prove
an arbitrary Rust program, Life evolution, or correctness of the toolchain.
