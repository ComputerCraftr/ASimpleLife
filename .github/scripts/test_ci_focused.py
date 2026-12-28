"""Real Cargo/Git controls for the shared focused CI plan."""

from contextlib import chdir
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import _python_bootstrap as _python_bootstrap
import python_process as subprocess
from verified_tooling.ci_plan import focused

import ci


def commit_fixture(root: Path) -> None:
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "-c",
            f"core.hooksPath={root / 'no-hooks'}",
            "commit",
            "-qm",
            "fixture",
        ],
        cwd=root,
        check=True,
    )


@unittest.skipUnless(
    shutil.which("cargo") and shutil.which("git"), "Cargo and Git required"
)
class FocusedPlanIntegration(unittest.TestCase):
    def test_real_git_cargo_execution_and_fail_closed_selection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ci-focused-") as temporary:
            base = Path(temporary)
            root, dependency = base / "source", base / "dependency"
            root.mkdir()
            dependency.mkdir()
            (dependency / "tool.txt").write_text("pinned tool\n")
            subprocess.run(["git", "init", "-q"], cwd=dependency, check=True)
            subprocess.run(["git", "add", "tool.txt"], cwd=dependency, check=True)
            commit_fixture(dependency)
            (root / "src").mkdir()
            (root / "Cargo.toml").write_text(
                '[package]\nname = "focused_fixture"\nversion = "0.1.0"\nedition = "2021"\n'
            )
            (root / "Cargo.lock").write_text(
                'version = 4\n[[package]]\nname = "focused_fixture"\nversion = "0.1.0"\n'
            )
            (root / ".gitignore").write_text("/target/\n")
            (root / "src/lib.rs").write_text(
                "#[cfg(test)] mod alpha { #[test] fn good() {} }\n"
                "#[cfg(test)] mod beta { #[test] fn good() {} }\n"
                '#[cfg(test)] mod broken { #[test] fn fails() { panic!("negative control") } }\n'
                '#[cfg(test)] mod mutation { #[test] fn writes() { std::fs::write("created-by-test", "x").expect("write"); } }\n'
            )
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(
                [
                    "git",
                    "-c",
                    "protocol.file.allow=always",
                    "submodule",
                    "add",
                    "-q",
                    str(dependency),
                    "verified_tooling",
                ],
                cwd=root,
                check=True,
            )
            subprocess.run(
                [
                    "git",
                    "add",
                    "Cargo.toml",
                    "Cargo.lock",
                    ".gitignore",
                    "src/lib.rs",
                    ".gitmodules",
                    "verified_tooling",
                ],
                cwd=root,
                check=True,
            )
            commit_fixture(root)
            if os.name != "nt":
                rsync = shutil.which("rsync")
                if rsync is None:
                    self.skipTest("rsync required for the staged checkout control")
                staged = base / "staged-source"
                staged.mkdir()
                subprocess.run(
                    [rsync, "-rtp", str(root) + "/", str(staged) + "/"],
                    check=True,
                )
                root = staged
            old_cwd = Path.cwd()
            keys = ("CARGO_TARGET_DIR", "CARGO_NET_OFFLINE", "CARGO_INCREMENTAL")
            previous = {key: os.environ.get(key) for key in keys}
            try:
                os.chdir(root)
                os.environ["CARGO_TARGET_DIR"] = str(root / "target")
                os.environ["CARGO_NET_OFFLINE"] = "true"
                os.environ["CARGO_INCREMENTAL"] = "0"
                links = frozenset({"verified_tooling"})
                alpha, beta = (
                    ci.cargo_test("alpha::", "--nocapture"),
                    ci.cargo_test("beta::", "--nocapture"),
                )
                outcomes = focused.run_focused([alpha, beta], links=links, run=ci.run)
                self.assertEqual(
                    [result.status for result in outcomes], ["passed", "passed"]
                )
                for invalid in (
                    [alpha, ci.cargo_test("good", "--nocapture")],
                    [ci.cargo_test("missing::", "--nocapture")],
                ):
                    with self.assertRaises(ValueError):
                        focused.run_focused(invalid, links=links, run=ci.run)
                with self.assertRaises(ValueError):
                    focused.run_focused([alpha], links=frozenset(), run=ci.run)
                with self.assertRaisesRegex(ValueError, "clean checkout"):
                    focused.run_focused(
                        [ci.cargo_test("mutation::", "--nocapture")],
                        links=links,
                        run=ci.run,
                    )
                (root / "created-by-test").unlink()
                with self.assertRaisesRegex(
                    ValueError,
                    r"^Cargo test execution failed: 101 \(test broken::fails\)$",
                ):
                    focused.run_focused(
                        [ci.cargo_test("broken::", "--nocapture")],
                        links=links,
                        run=ci.run,
                    )
                tool_dirty = root / "verified_tooling" / "dirty.txt"
                tool_dirty.write_text("untracked\n")
                with self.assertRaisesRegex(ValueError, "clean checkout"):
                    focused.run_focused([alpha], links=links, run=ci.run)
                tool_dirty.unlink()
                (root / "dirty.txt").write_text("untracked\n")
                with self.assertRaisesRegex(ValueError, "clean checkout"):
                    focused.run_focused([alpha], links=links, run=ci.run)
            finally:
                os.chdir(old_cwd)
                for key, value in previous.items():
                    if value is None:
                        os.environ.pop(key, None)
                    else:
                        os.environ[key] = value


@unittest.skipUnless(shutil.which("cargo"), "Cargo required")
class WorkspaceIntegration(unittest.TestCase):
    def test_cross_requires_a_nonignored_library_case(self) -> None:
        with tempfile.TemporaryDirectory(prefix="ci-workspace-") as temporary:
            root = Path(temporary)
            source = root / "src"
            source.mkdir()
            (root / "Cargo.toml").write_text(
                '[package]\nname = "workspace_control"\nversion = "0.1.0"\nedition = "2021"\n'
            )
            library = source / "lib.rs"
            library.write_text("")
            (source / "main.rs").write_text("fn main() {}\n")
            with (
                chdir(root),
                patch.dict(os.environ, {"CARGO_TARGET_DIR": str(root / "target")}),
            ):
                subprocess.run(["cargo", "generate-lockfile", "--offline"], check=True)
                command = ci.commands("cross")[1]
                with self.assertRaises(ValueError):
                    ci.run(command)
                library.write_text("#[test] #[ignore] fn skipped() {}\n")
                with self.assertRaises(ValueError):
                    ci.run(command)
                library.write_text("#[test] fn executed() {}\n")
                self.assertEqual(ci.run(command).returncode, 0)


if __name__ == "__main__":
    unittest.main()
