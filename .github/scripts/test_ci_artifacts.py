"""Real cross-linked artifact controls for the CI binary gates."""

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import verify_ci_binaries as verify
from verified_tooling.build_policy.elf import ArtifactError
from verified_tooling.build_policy.tests.real_fixtures import build_elf, build_pe


@unittest.skipUnless(
    shutil.which("cargo") and (os.name != "nt" or shutil.which("llvm-readobj")),
    "Cargo and the platform's binary inspection tools are required",
)
class CargoInventory(unittest.TestCase):
    def test_real_workspace_build_enumerates_all_binaries(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ci-cargo-") as temporary:
            root = Path(temporary)
            (root / "Cargo.toml").write_text(
                '[package]\nname = "inventory_fixture"\nversion = "0.1.0"\n'
                'edition = "2021"\n[lib]\npath = "lib.rs"\n[[bin]]\nname = "first"\npath = "first.rs"\n'
                '[[bin]]\nname = "second"\npath = "second.rs"\n'
            )
            (root / "Cargo.lock").write_text(
                'version = 4\n[[package]]\nname = "inventory_fixture"\nversion = "0.1.0"\n'
            )
            # The Windows gate also runs cargo rustc --lib to check CRT selection.
            (root / "lib.rs").write_text("pub const VALUE: u32 = 1;\n")
            for name in ("first", "second"):
                (root / f"{name}.rs").write_text("fn main() {}\n")
            env = os.environ | {
                "CARGO_TARGET_DIR": str(root / "target"),
                "CARGO_NET_OFFLINE": "true",
            }
            if os.name == "nt":
                env["RUSTFLAGS"] = "-C target-feature=+crt-static"
            script = Path(verify.__file__).resolve()
            result = subprocess.run(
                subprocess.python_argv("source", str(script)),
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            published = [json.loads(line) for line in result.stdout.splitlines()]
            self.assertEqual(
                {entry["target"] for entry in published}, {"first", "second"}
            )
            metadata = json.loads(
                subprocess.check_output(
                    [
                        "cargo",
                        "metadata",
                        "--locked",
                        "--no-deps",
                        "--format-version",
                        "1",
                    ],
                    cwd=root,
                    env=env,
                    text=True,
                )
            )
            output = subprocess.check_output(
                [
                    "cargo",
                    "build",
                    "--locked",
                    "--workspace",
                    "--bins",
                    "--all-features",
                    "--release",
                    "--message-format=json",
                ],
                cwd=root,
                env=env,
                text=True,
            )
            expected = verify.binary_targets(metadata)
            artifacts: dict[
                tuple[str, str], tuple[str, list[str], dict[str, object]]
            ] = {}
            for line in output.splitlines():
                verify.record_binary_receipt(json.loads(line), expected, artifacts)
            verify.require_complete_inventory(expected, artifacts)
            self.assertEqual({name for _, name in artifacts}, {"first", "second"})
            artifacts.pop(next(iter(artifacts)))
            with self.assertRaisesRegex(
                RuntimeError, "missing compiled binary targets"
            ):
                verify.require_complete_inventory(expected, artifacts)


@unittest.skipUnless(
    shutil.which("clang") and shutil.which("ld.lld"), "clang and ld.lld required"
)
class MuslArtifacts(unittest.TestCase):
    def test_static_interpreter_needed_and_wrong_machine(self) -> None:
        clang, lld = shutil.which("clang"), shutil.which("ld.lld")
        assert clang is not None and lld is not None
        with tempfile.TemporaryDirectory(prefix="ci-elf-") as temporary:
            root = Path(temporary)
            x86, arm = root / "x86", root / "arm"
            x86.mkdir()
            arm.mkdir()
            fixtures = build_elf(x86, clang, lld, "x86_64")
            other = build_elf(arm, clang, lld, "aarch64")
            verify.verify_musl_artifacts({("pkg", "app"): fixtures.static})
            for binary, error in (
                (fixtures.interpreter, "PT_INTERP"),
                (fixtures.needed, "DT_NEEDED"),
                (other.static, "machine"),
            ):
                with (
                    self.subTest(binary=binary.name),
                    self.assertRaisesRegex(ArtifactError, error),
                ):
                    verify.verify_musl_artifacts({("pkg", "app"): binary})
            with self.assertRaisesRegex(RuntimeError, "no musl"):
                verify.verify_musl_artifacts({})


@unittest.skipUnless(
    shutil.which("clang") and shutil.which("lld-link") and shutil.which("llvm-readobj"),
    "clang, lld-link and llvm-readobj required",
)
class MsvcArtifacts(unittest.TestCase):
    def test_static_and_dynamic_crt_import(self) -> None:
        clang, linker = shutil.which("clang"), shutil.which("lld-link")
        assert clang is not None and linker is not None
        with tempfile.TemporaryDirectory(prefix="ci-pe-") as temporary:
            root = Path(temporary)
            x86, arm = root / "x86", root / "arm"
            x86.mkdir()
            arm.mkdir()
            fixtures = build_pe(x86, clang, linker, "x86_64")
            other = build_pe(arm, clang, linker, "aarch64")
            verify.verify_msvc_artifact(fixtures.static)
            with self.assertRaisesRegex(ArtifactError, "wrong PE machine"):
                verify.verify_msvc_artifact(other.static)
            with self.assertRaisesRegex(RuntimeError, "dynamic MSVC CRT"):
                verify.verify_msvc_artifact(fixtures.dynamic)


if __name__ == "__main__":
    unittest.main()
