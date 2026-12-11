# Offline H2 guard check

This check asks whether two admitted tiles can produce different cells after
two Life ticks when the rest of the board is the same. One of the admitted
tiles is empty. A zero discrepancy count therefore supports clearing an
admitted tile for a two-tick prediction.

The Rust test exports the masks from the same AST import used by Isabelle. The
checker verifies the donor digest and compares the eight imported masks with
its own Morton encoding of the geometric images. It tries exact packed
Boolean evaluation for cones with at most 16 variables and uses a bounded
Z3 query for larger cones. The optional cross-check runs Z3 on the packed
cases too. It also checks that one tick and an enlarged mask can produce
disagreements. The separately checked contextual equivalence and centered
crop proof remains the promotion requirement. [Isabelle proof](../README.md#two-tick-empty-guard)

Run from the repository root with Cargo and the Python `z3` package installed.
Choose new output paths for each run.

```sh
mkdir -p target/future-measurements/h2-qualification
ASL_H2_SAT_INPUT="$PWD/target/future-measurements/h2-qualification/h2-source-input.json" \
  cargo test --locked --test proof_rust_import export_h2_sat_input_when_requested -- --exact
python3 -B proofs/packed_join/h2/verify_cones.py \
  target/future-measurements/h2-qualification/h2-source-input.json \
  target/future-measurements/h2-qualification/h2-offline-counts.json --cross-check
```
