"""Check both locked Rust producers against the bounded staging fixture."""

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
        result: bytes = process.check_output(
            [
                "cargo",
                "run",
                "--quiet",
                "--locked",
                "--manifest-path",
                "verified_tooling/source_ast/rust_syn/Cargo.toml",
                "--target-dir",
                os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target")),
                "--",
                life_tile.SOURCE,
                "fixture",
            ],
            cwd=ROOT,
            input=SOURCE,
            timeout=300,
        )
        self.assertEqual(result, self.fixture_report())

    def test_actual_existing_syn_lowerer(self) -> None:
        lowerer = [
            "cargo",
            "run",
            "--quiet",
            "--locked",
            "-p",
            "asl-proof-import",
            "--example",
            "export_tile_layout",
            "--",
        ]
        report = self.fixture_report()
        lowering: bytes = process.check_output(lowerer, cwd=ROOT, timeout=300)
        self.assertEqual(lowering, EXPECTED_HOL)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tile_layout.rs"
            path.write_bytes(SOURCE.replace(b"(y % 8) * 8", b"(y % 7) * 8"))
            rejected = process.run(
                [*lowerer, "--verify-source", str(path)],
                cwd=ROOT,
                capture_output=True,
                timeout=30,
            )
            self.assertEqual(rejected.returncode, 1)
            self.assertIn(
                b"staged tile layout differs from compiled donor", rejected.stderr
            )
            self.assertEqual(rejected.stdout, b"")
        _source, result = life_tile.assemble(SOURCE, report, lowering)
        self.assertEqual(
            result.theory,
            (ROOT / "tests/shared_import/fixtures/Life_Tile_Shared.thy").read_bytes(),
        )


if __name__ == "__main__":
    unittest.main()
