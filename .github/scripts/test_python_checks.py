"""Controls for tracked-file discovery and fail-closed tool execution."""

import ast
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import python_checks
from verified_tooling.quality import entry, python_quality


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
            "tests/shared_import/test_life_tile.py",
            "tools/bf_board/test_generate.py",
            "tools/bf_board/generate.py",
            "tools/isabelle_format/test_typed_syntax.py",
        ]
        self.assertEqual(
            python_checks.test_directories(files),
            [
                ".github/scripts",
                "benchmarks/tests",
                "tests/shared_import",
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

    def test_shared_gate_rejects_cycles_and_duplicate_implementations(self) -> None:
        for body, expected in (
            ("def f(): f()", "recursive Python call group"),
            ("def f(): g()\ndef g(): f()", "recursive Python call group"),
            (
                "def f(a,/): return a-1\ndef g(b,/): return b-1",
                "duplicate Python implementations",
            ),
        ):
            item = SimpleNamespace(
                entry=SimpleNamespace(path="sample.py"), data=body.encode()
            )
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, expected):
                entry.parse_selection(
                    (item,), set(), python_checks.check_interpreter_policy
                )

    def test_shared_gate_parses_each_file_once_and_visits_same_tree(self) -> None:
        items = tuple(
            SimpleNamespace(entry=SimpleNamespace(path=name), data=data)
            for name, data in (("one.py", b"x = 1\n"), ("two.py", b"y = 2\n"))
        )
        seen: list[tuple[str, ast.Module]] = []
        with patch.object(
            python_quality.source,
            "parse_source",
            wraps=python_quality.source.parse_source,
        ) as parse:
            names, _ = entry.parse_selection(
                items, set(), lambda name, tree: seen.append((name, tree))
            )
        self.assertEqual(names, ["one.py", "two.py"])
        self.assertEqual(parse.call_count, 2)
        self.assertEqual([name for name, _ in seen], names)

    def test_main_invokes_shared_entry_and_discovery(self) -> None:
        with (
            patch.object(entry, "run", return_value=["a.py"]) as run,
            patch.object(python_checks, "run_tests") as tests,
        ):
            python_checks.main()
        root = Path(python_checks.__file__).resolve().parents[2]
        run.assert_called_once_with(
            root,
            links=frozenset({"verified_tooling"}),
            visit=python_checks.check_interpreter_policy,
        )
        tests.assert_called_once_with(root, ["a.py"])

    def test_duplicate_test_ids_fail_closed(self) -> None:
        duplicate = unittest.FunctionTestCase(lambda: None)
        suite = unittest.TestSuite([duplicate, duplicate])
        files = [
            ".github/scripts/test_ci.py",
            "benchmarks/tests/test_gate.py",
            "tests/shared_import/test_life_tile.py",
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

    def test_only_actual_outcomes_satisfy_the_selected_suite(self) -> None:
        def noisy() -> None:
            print("missing ... ok")

        real = unittest.FunctionTestCase(noisy)
        python_checks.verify_suite(unittest.TestSuite([real]), {real.id()})
        with self.assertRaises(SystemExit):
            python_checks.verify_suite(
                unittest.TestSuite([real]), {real.id(), "missing"}
            )
        with self.assertRaises(RuntimeError):
            python_checks.verify_suite(unittest.TestSuite(), set())
        skipped = unittest.FunctionTestCase(unittest.skip("unavailable")(noisy))
        with self.assertRaisesRegex(RuntimeError, "No selected"):
            python_checks.verify_suite(unittest.TestSuite([skipped]), {skipped.id()})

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
