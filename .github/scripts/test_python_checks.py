"""Controls for tracked-file discovery and fail-closed tool execution."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
import unittest
from unittest.mock import patch

import python_checks


class PythonChecksTest(unittest.TestCase):
    def test_nested_and_spaced_names_exclude_untracked_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "tools" / "bf_board").mkdir(parents=True)
            (root / "tools" / "bf_board" / "test file.py").write_text("pass\n")
            (root / "untracked.py").write_text("pass\n")
            subprocess.run(["git", "add", "tools"], cwd=root, check=True)
            self.assertEqual(
                python_checks.tracked_python(root), ["tools/bf_board/test file.py"]
            )
            (root / "tools" / "bf_board" / "test file.py").unlink()
            with self.assertRaises(ValueError):
                python_checks.tracked_python(root)

    def test_empty_discovery_and_tool_failure_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            with self.assertRaises(ValueError):
                python_checks.tracked_python(root)
        with patch(
            "python_checks.subprocess.run",
            side_effect=subprocess.CalledProcessError(1, "ruff"),
        ) as run:
            with self.assertRaises(subprocess.CalledProcessError):
                python_checks.check(Path("."), ["one.py"])
            self.assertEqual(run.call_count, 1)

    def test_discovery_roots_cover_each_tracked_module(self) -> None:
        files = [
            ".github/scripts/test_ci.py",
            "benchmarks/tests/test_gate.py",
            "tools/bf_board/test_generate.py",
            "tools/bf_board/generate.py",
        ]
        self.assertEqual(
            python_checks.test_directories(files),
            [".github/scripts", "benchmarks/tests", "tools/bf_board"],
        )
        with self.assertRaises(ValueError):
            python_checks.test_directories(files[:-2])
        with self.assertRaises(ValueError):
            python_checks.test_directories([*files, "other/test_missing.py"])
        with self.assertRaises(ValueError):
            python_checks.test_directories([*files, "tools/bf_board/test_ci.py"])

    def test_duplicate_test_ids_fail_closed(self) -> None:
        duplicate = unittest.FunctionTestCase(lambda: None)
        suite = unittest.TestSuite([duplicate, duplicate])
        files = [
            ".github/scripts/test_ci.py",
            "benchmarks/tests/test_gate.py",
            "tools/bf_board/test_generate.py",
        ]
        ids = ["test_ci.A.t", "test_gate.A.t", "test_generate.A.t", "test_ci.A.t"]
        with (
            patch("python_checks.unittest.TestLoader.discover", return_value=suite),
            patch("python_checks.test_ids", return_value=ids),
        ):
            with self.assertRaises(ValueError):
                python_checks.run_tests(Path("."), files)

    def test_hidden_source_fails_each_real_tool_with_expected_diagnostic(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            hidden = root / ".hidden"
            hidden.mkdir()
            config_root = Path(__file__).resolve().parents[2]
            for config in ("pyrightconfig.json", "mypy.ini", "ruff.toml"):
                (root / config).write_text((config_root / config).read_text())
            bad = hidden / "bad.py"
            bad.write_text("import os\n\ndef identity(x):\n    return x\n")
            for command, diagnostic in [
                (["ruff", "check"], "F401"),
                (["ruff", "format", "--check"], "Would reformat"),
                (["mypy"], "no-untyped-def"),
                (["pyright"], "reportUnknownParameterType"),
            ]:
                with self.subTest(tool=command):
                    result = subprocess.run(
                        subprocess.python_argv("source", "-m", *command, str(bad)),
                        cwd=root,
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        diagnostic, result.stdout, result.stdout + result.stderr
                    )

    def test_actual_policy_binds_bytes_and_rejects_unparsed_input(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "python_process.py"

            def receipt() -> str:
                return python_checks.check_interpreter_policy(root, [path.name])

            path.write_bytes("x = 'é'\r\n".encode())
            before = receipt()
            self.assertEqual(before, receipt())
            path.write_bytes("x = 'é'\n".encode())
            self.assertNotEqual(before, receipt())
            path.write_bytes(b"import subprocess as p\np.run(['true'])")
            with self.assertRaisesRegex(ValueError, "raw subprocess"):
                receipt()
            path.write_bytes(b"x = (")
            with self.assertRaises(SyntaxError):
                receipt()

    def test_interpreter_policy_checks_argv_not_fixture_strings(self) -> None:
        source = """
subprocess.run([sys.executable, '-I', '-c', 'pass'])
subprocess.run(['python3', '-B', 'app.py'])
argv = [sys.executable, '-B', 'app.py']
subprocess.run(['cc', '-I', 'include', 'a.c'])
fixture = 'subprocess.run([sys.executable, \"-B\"])'
subprocess.run(python_argv('isolated', '-c', 'pass'))
"""
        self.assertEqual(python_checks.raw_interpreter_flags(source), [2, 3, 4])

    def test_process_policy_rejects_raw_aliases_but_not_fixtures(self) -> None:
        source = """
import subprocess as native
from subprocess import check_output as launch
native.run(['echo', 'x'])
launch(['echo', 'x'])
fixture = "native.Popen(['x'])"
saved = native.Popen
process.run(['echo', 'x'])
"""
        self.assertEqual(python_checks.raw_subprocess_calls(source), [3, 4, 5, 7])
        self.assertEqual(
            python_checks.raw_subprocess_calls(
                "import subprocess\nx = subprocess.PIPE\n"
            ),
            [],
        )

    def test_each_tool_receives_identical_file_list(self) -> None:
        files = ["nested/a.py", "nested/b b.py"]
        with patch("python_checks.subprocess.run") as run:
            python_checks.check(Path("."), files)
        self.assertEqual(run.call_count, 4)
        self.assertEqual(
            run.call_args_list[0].args[0][1:-2],
            ["-B", "-m", "ruff", "format", "--check"],
        )
        mypy = run.call_args_list[2].args[0]
        self.assertIn("--config-file", mypy)
        self.assertEqual(mypy[mypy.index("--config-file") + 1], "mypy.ini")
        self.assertNotIn("--strict", mypy)
        for call in run.call_args_list:
            self.assertEqual(call.args[0][-2:], files)
            self.assertTrue(call.kwargs["check"])


if __name__ == "__main__":
    unittest.main()
