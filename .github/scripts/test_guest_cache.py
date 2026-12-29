"""Exercise real dependency selection in both transfer directions."""

from dataclasses import replace
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import guest_cache

from verified_tooling.ci_plan import guest_cache_session
from verified_tooling.ci_plan.guest_cache import REGISTRY, create_bundle, restore_bundle
from verified_tooling.ci_plan.guest_identity import GuestIdentity, lock_digest


class GuestCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.parent = Path(work.name).resolve()
        self.root = self.parent / "build"
        self.root.mkdir()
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

    def test_life_archive_round_trip_and_scope_fence(self) -> None:
        source = self.parent / "source"
        (source / ".git").mkdir(parents=True)
        (source / "Cargo.lock").write_bytes(self.lock.read_bytes())
        scope = source / ".git/asl-cache-input"
        scope.write_text("main\n" + "a" * 64)
        self.root.rename(self.parent / "work")
        identity = GuestIdentity(
            "FreeBSD",
            "15.1-RELEASE-p1",
            "amd64",
            "x86_64-unknown-freebsd",
            "rustc",
            "cargo",
            "cc",
            "3.12.10",
            "release",
            "a" * 64,
            lock_digest(source / "Cargo.lock"),
        )
        with (
            patch.object(
                guest_cache_session,
                "observe_guest",
                return_value=replace(identity, python="3.13.1"),
            ),
            self.assertRaisesRegex(ValueError, "guest identity mismatch"),
        ):
            guest_cache.transfer(source, "identify")
        self.assertFalse((self.parent / "archive-key").exists())
        with patch.object(guest_cache_session, "observe_guest", return_value=identity):
            guest_cache.transfer(source, "identify")
            guest_cache.transfer(source, "stage")
            (self.parent / "outgoing").rename(self.parent / "incoming")
            (self.parent / "work").rename(self.root)
            scope.write_text("validation\n" + "a" * 64)
            with self.assertRaisesRegex(ValueError, "identity changed"):
                guest_cache.transfer(source, "restore")
            scope.write_text("main\n" + "a" * 64)
            guest_cache.transfer(source, "restore")
        restored = self.parent / "work"
        self.assertEqual(
            (restored / self.archive.relative_to(self.root)).read_bytes(), b"test"
        )
        self.assertFalse((restored / "target").exists())

    @unittest.skipIf(os.name == "nt", "symlink creation may require privileges")
    def test_life_scope_marker_refuses_symlink(self) -> None:
        source = self.parent / "source"
        (source / ".git").mkdir(parents=True)
        (source / "Cargo.lock").write_bytes(self.lock.read_bytes())
        outside = self.parent / "outside"
        outside.write_text("main\n" + "a" * 64)
        (source / ".git/asl-cache-input").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "unsafe guest cache input"):
            guest_cache.transfer(source, "identify")

    def transfer(
        self, source: Path, destination: Path, limit: int = 256 * 1024 * 1024
    ) -> tuple[int, int]:
        identity = GuestIdentity(
            "FreeBSD",
            "15",
            "amd64",
            "x86_64-unknown-freebsd",
            "rustc",
            "cargo",
            "cc",
            "python",
            "release",
            "a" * 64,
            lock_digest(self.lock),
        )
        action = (
            restore_bundle if (source / "manifest.json").exists() else create_bundle
        )
        return action(
            self.lock, source, destination, identity, trusted_compiled=True, limit=limit
        )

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
        staged = self.parent / "outgoing"
        restored = self.parent / "restored"
        self.assertEqual(self.transfer(self.root, staged), (8, 11))
        self.assertEqual(self.transfer(staged, restored), (8, 11))
        names = {
            p.name
            for p in restored.rglob("*")
            if p.is_file() and p.name != "manifest.json"
        }
        self.assertIn("libdemo-0123456789abcdef.rlib", names)
        self.assertEqual(len(names), 8)
        self.assertEqual(self.transfer(self.root, self.parent / "small", 10), (1, 4))

    def test_per_unit_outputs_and_fingerprints_stay_together(self) -> None:
        unit = self.root / "target/release/build/demo/0123456789abcdef"
        (unit / "fingerprint").mkdir(parents=True)
        (unit / "out").mkdir()
        for name in ("invoked.timestamp", "lib-demo", "lib-demo.json", "dep-lib-demo"):
            (unit / "fingerprint" / name).write_bytes(b"x")
        for name in ("libdemo-0123456789abcdef.rmeta", "demo-0123456789abcdef.d"):
            (unit / "out" / name).write_bytes(b"x")
        self.assertEqual(self.transfer(self.root, self.parent / "partial"), (1, 4))
        (unit / "out/libdemo-0123456789abcdef.rlib").write_bytes(b"x")
        complete = self.parent / "complete"
        self.assertEqual(self.transfer(self.root, complete), (8, 11))
        self.assertEqual(self.transfer(complete, self.parent / "again"), (8, 11))

    def test_corrupt_archive_fails_and_links_are_excluded(self) -> None:
        self.archive.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "invalid locked archive"):
            self.transfer(self.root, self.parent / "bad")
        other = self.archive.rename(self.root / "other")
        self.archive.symlink_to(other)
        with self.assertRaises(ValueError):
            self.transfer(self.root, self.parent / "links")
