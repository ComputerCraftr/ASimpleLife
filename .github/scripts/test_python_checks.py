"""Controls for tracked-file discovery and fail-closed tool execution."""

import ast
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
import unittest
from unittest.mock import patch

import python_checks
from verified_tooling.quality import python_quality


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
                python_quality.tracked_python(root), ["tools/bf_board/test file.py"]
            )
            (root / "tools" / "bf_board" / "test file.py").unlink()
            with self.assertRaises(ValueError):
                python_quality.tracked_python(root)

    def test_empty_discovery_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            with self.assertRaises(ValueError):
                python_quality.tracked_python(root)

    def test_discovery_roots_cover_each_tracked_module(self) -> None:
        files = [
            ".github/scripts/test_ci.py",
            "benchmarks/tests/test_gate.py",
            "tools/bf_board/test_generate.py",
            "tools/bf_board/generate.py",
            "tools/isabelle_format/test_typed_syntax.py",
        ]
        self.assertEqual(
            python_checks.test_directories(files),
            [
                ".github/scripts",
                "benchmarks/tests",
                "tools/bf_board",
                "tools/isabelle_format",
            ],
        )
        with self.assertRaises(ValueError):
            python_checks.test_directories(files[:-1])
        with self.assertRaises(ValueError):
            python_checks.test_directories([*files, "other/test_missing.py"])
        with self.assertRaises(ValueError):
            python_checks.test_directories([*files, "tools/bf_board/test_ci.py"])

    def test_nested_suite_order(self) -> None:
        left = unittest.FunctionTestCase(lambda: None)
        right = unittest.FunctionTestCase(str)
        suite = unittest.TestSuite([left])
        for _ in range(2000):
            suite = unittest.TestSuite([suite])
        suite.addTest(right)
        self.assertEqual(python_checks.test_ids(suite), [left.id(), right.id()])

    def test_resolved_cycle_rejected(self) -> None:
        for body in ("def f(): f()", "def f(): g()\ndef g(): f()"):
            with self.assertRaisesRegex(ValueError, "recursive Python call group"):
                python_checks.check_callables(
                    {"sample.py": (body.encode(), ast.parse(body))}
                )
        acyclic = b"def f(): g()\ndef g(): pass"
        python_checks.check_callables({"sample.py": (acyclic, ast.parse(acyclic))})

    def test_duplicate_implementation_rejected(self) -> None:
        data = b"def f(a,/): return a-1\ndef g(b,/): return b-1"
        with self.assertRaisesRegex(ValueError, "duplicate Python implementations"):
            python_checks.check_callables({"sample.py": (data, ast.parse(data))})

    def test_duplicate_test_ids_fail_closed(self) -> None:
        duplicate = unittest.FunctionTestCase(lambda: None)
        suite = unittest.TestSuite([duplicate, duplicate])
        files = [
            ".github/scripts/test_ci.py",
            "benchmarks/tests/test_gate.py",
            "tools/bf_board/test_generate.py",
            "tools/isabelle_format/test_typed_syntax.py",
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
                return python_quality.parse_inventory(
                    root, [path.name], python_checks.check_interpreter_policy
                )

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


if __name__ == "__main__":
    unittest.main()
