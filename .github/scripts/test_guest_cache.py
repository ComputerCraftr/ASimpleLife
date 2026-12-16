"""Exercise real dependency selection in both transfer directions."""

import hashlib
from pathlib import Path
import tempfile
import unittest

from guest_cache import REGISTRY, transfer


class GuestCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.lock = self.root / "Cargo.lock"
        self.lock.write_text(
            f'''[[package]]
name = "demo"
version = "1"
source = "{REGISTRY}"
checksum = "{hashlib.sha256(b"test").hexdigest()}"
[[package]]
name = "local"
version = "1"
''',
            encoding="utf-8",
        )
        self.archive = (
            self.root
            / "cargo/registry/cache/index.crates.io-1234567890abcdef/demo-1.crate"
        )
        self.archive.parent.mkdir(parents=True)
        self.archive.write_bytes(b"test")

    def test_locked_only_and_complete_library_groups(self) -> None:
        self.archive.with_name("other-1.crate").write_bytes(b"other")
        (self.root / "cargo/credentials.toml").touch()
        release = self.root / "target/release"
        (release / "deps").mkdir(parents=True)
        for name in ("local", "demo"):
            stem = name + "-0123456789abcdef"
            fingerprint = release / ".fingerprint" / stem
            fingerprint.mkdir(parents=True)
            for filename in (
                "invoked.timestamp",
                f"dep-lib-{name}",
                f"lib-{name}",
                f"lib-{name}.json",
            ):
                (fingerprint / filename).write_bytes(b"x")
            for filename in (
                f"{stem}.d",
                f"lib{stem}.rlib",
                f"lib{stem}.rmeta",
                f"lib{stem}.so",
            ):
                (release / "deps" / filename).write_bytes(b"x")
        staged = self.root / "outgoing"
        restored = self.root / "restored"
        self.assertEqual(transfer(self.lock, self.root, staged), (8, 11))
        self.assertEqual(transfer(self.lock, staged, restored), (8, 11))
        names = {p.name for p in restored.rglob("*") if p.is_file()}
        self.assertIn("libdemo-0123456789abcdef.rlib", names)
        self.assertEqual(len(names), 8)
        self.assertEqual(
            transfer(self.lock, self.root, self.root / "small", 10), (1, 4)
        )

    def test_per_unit_outputs_and_fingerprints_stay_together(self) -> None:
        unit = self.root / "target/release/build/demo/0123456789abcdef"
        (unit / "fingerprint").mkdir(parents=True)
        (unit / "out").mkdir()
        for name in ("invoked.timestamp", "lib-demo", "lib-demo.json", "dep-lib-demo"):
            (unit / "fingerprint" / name).write_bytes(b"x")
        for name in ("libdemo-0123456789abcdef.rmeta", "demo-0123456789abcdef.d"):
            (unit / "out" / name).write_bytes(b"x")
        self.assertEqual(transfer(self.lock, self.root, self.root / "partial"), (1, 4))
        (unit / "out/libdemo-0123456789abcdef.rlib").write_bytes(b"x")
        complete = self.root / "complete"
        self.assertEqual(transfer(self.lock, self.root, complete), (8, 11))
        self.assertEqual(transfer(self.lock, complete, self.root / "again"), (8, 11))

    def test_corrupt_archive_fails_and_links_are_excluded(self) -> None:
        self.archive.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "invalid locked archive"):
            transfer(self.lock, self.root, self.root / "bad")
        other = self.archive.rename(self.root / "other")
        self.archive.symlink_to(other)
        self.assertEqual(transfer(self.lock, self.root, self.root / "links"), (0, 0))
