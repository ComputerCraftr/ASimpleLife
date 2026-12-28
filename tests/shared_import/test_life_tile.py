"""Bounded source-linked staging controls; the real lowerer is separately gated."""

from pathlib import Path
import os
import tempfile
import unittest

from verified_tooling.process import python_process as process
import life_tile

ROOT = Path(__file__).resolve().parents[2]
SOURCE = (ROOT / life_tile.SOURCE).read_bytes()
# Mirrors the bounded expected HOL bytes; executing the Rust lowerer is a separate test.
EXPECTED_HOL = b"""\nabbreviation rust_tile_slot :: "nat \\<Rightarrow> nat \\<Rightarrow> nat \\<Rightarrow> nat" where
  "rust_tile_slot side x y \\<equiv> (y div 8) * side + x div 8"
abbreviation rust_tile_bit :: "nat \\<Rightarrow> nat \\<Rightarrow> nat" where
  "rust_tile_bit x y \\<equiv> (y mod 8) * 8 + x mod 8"
"""


class LifeTileSharedTests(unittest.TestCase):
    def fixture_report(self) -> bytes:
        return (
            ROOT / "tests/shared_import/fixtures/tile_layout.syn-v5.json"
        ).read_bytes()

    def test_fixture_source_and_semantic_contract(self) -> None:
        report = self.fixture_report()
        with self.assertRaises(ValueError):
            life_tile.assemble(
                SOURCE,
                report.replace(b'"adapter_version":"5"', b'"adapter_version":"4"'),
                EXPECTED_HOL,
            )
        source, result = life_tile.assemble(SOURCE, report, EXPECTED_HOL)
        self.assertIn(b"rust_tile_bit x y", result.theory)
        self.assertIn(b'"proofChecked":false', result.receipt)
        self.assertIn(b'"proofChecked":false', source.receipt)
        self.assertEqual(
            result.theory,
            (ROOT / "tests/shared_import/fixtures/Life_Tile_Shared.thy").read_bytes(),
        )
        with self.assertRaises(ValueError):
            life_tile.assemble(
                SOURCE.replace(b"(y % 8) * 8", b"(y % 7) * 8"), report, EXPECTED_HOL
            )
        with self.assertRaises(ValueError):
            life_tile.assemble(
                SOURCE, report, EXPECTED_HOL.replace(b"x mod 8", b"x mod 7")
            )

    def test_real_syn_report_matches_portable_fixture(self) -> None:
        binary = os.environ.get("VERIFIED_TOOLING_RUST_CLONE_BIN")
        if not binary:
            self.skipTest("set VERIFIED_TOOLING_RUST_CLONE_BIN")
        result: bytes = process.check_output(
            [binary, life_tile.SOURCE, "fixture"], input=SOURCE, timeout=30
        )
        self.assertEqual(result, self.fixture_report())

    def test_actual_existing_syn_lowerer(self) -> None:
        lowerer = os.environ.get("ASL_TILE_LOWERER")
        if not lowerer:
            self.skipTest("set ASL_TILE_LOWERER to the compiled Life exporter")
        report = self.fixture_report()
        lowering: bytes = process.check_output([lowerer], timeout=30)
        self.assertEqual(lowering, EXPECTED_HOL)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tile_layout.rs"
            path.write_bytes(SOURCE.replace(b"(y % 8) * 8", b"(y % 7) * 8"))
            rejected = process.run(
                [lowerer, "--verify-source", str(path)], capture_output=True, timeout=30
            )
            self.assertNotEqual(rejected.returncode, 0)
            self.assertEqual(rejected.stdout, b"")
        _source, result = life_tile.assemble(SOURCE, report, lowering)
        self.assertEqual(
            result.theory,
            (ROOT / "tests/shared_import/fixtures/Life_Tile_Shared.thy").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
