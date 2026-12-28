# SPDX-License-Identifier: BSD-3-Clause
"""Fail-closed input controls for the Life typed-session adapter."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    "life_typed_syntax", Path(__file__).with_name("typed_syntax.py")
)
assert spec and spec.loader
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class TypedSyntaxTests(unittest.TestCase):
    def test_mapping_rejects_missing_changed_and_colliding_theories(self) -> None:
        name = "proofs/subjects/a/One.thy"
        files = {name: (b"one", ())}
        retained = {"ROOT": b"root", "Rust_Import.thy": b"generated", "One.thy": b"one"}
        self.assertEqual(
            adapter.map_theories([name], files, retained), {"One.thy": name}
        )
        for changed in ({**retained, "One.thy": b"changed"}, {"ROOT": b"root"}):
            with self.assertRaises(ValueError):
                adapter.map_theories([name], files, changed)
        other = "proofs/subjects/b/One.thy"
        with self.assertRaises(ValueError):
            adapter.map_theories(
                [name, other], {**files, other: (b"one", ())}, retained
            )

    def test_receipt_digest_refuses_changed_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            receipt = Path(tmp) / "receipt.json"
            receipt.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "receipt digest mismatch"):
                adapter.check(Path.cwd(), "HEAD", receipt, "0" * 64, "isabelle")

    def test_symlinked_receipt_and_source_refused(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "target").write_bytes(b"{}")
            (root / "link").symlink_to(root / "target")
            with self.assertRaisesRegex(ValueError, "invalid receipt"):
                adapter.check(Path.cwd(), "HEAD", root / "link", "0" * 64, "isabelle")
            with self.assertRaises(ValueError):
                adapter.read_regular(root, "link")


if __name__ == "__main__":
    unittest.main()
