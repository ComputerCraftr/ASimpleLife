import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import python_process as process


class PythonProcessTests(unittest.TestCase):
    def test_source_and_isolated_do_not_write_bytecode(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "local_probe.py").write_text("value = 1\n")
            script = root / "probe.py"
            script.write_text(
                "import sys\nsys.path.insert(0, sys.argv[1])\nimport local_probe\n"
            )
            for mode in ("source", "isolated"):
                process.run(
                    process.python_argv(mode, str(script), directory),
                    cwd=root,
                    env=dict(os.environ),
                    check=True,
                )
                self.assertFalse((root / "__pycache__").exists())

    def test_native_wrappers_preserve_output_status_and_explicit_environment(
        self,
    ) -> None:
        script = (
            "import os,sys; print(os.environ['PYTHONDONTWRITEBYTECODE']); sys.exit(3)"
        )
        command = process.python_argv("source", "-c", script)
        environment = dict(os.environ)
        environment.pop("PYTHONDONTWRITEBYTECODE", None)
        result = process.run(
            command, env=environment, capture_output=True, text=True, check=False
        )
        self.assertEqual((result.returncode, result.stdout), (3, "1\n"))
        with self.assertRaises(subprocess.CalledProcessError):
            process.check_call(command, env=environment, stdout=process.DEVNULL)
        output = process.check_output(
            process.python_argv("source", "-c", "print(7)"), text=True
        )
        self.assertEqual(output, "7\n")
        with process.Popen(
            process.python_argv("source", "-c", "print(9)"),
            stdout=process.PIPE,
            text=True,
        ) as child:
            self.assertEqual(child.communicate()[0], "9\n")
            self.assertEqual(child.returncode, 0)

    def test_pip_environment_policy(self) -> None:
        original = {"PIP_NO_COMPILE": "1", "OTHER": "kept"}
        normal = process.python_env(original)
        self.assertNotIn("PIP_NO_COMPILE", normal)
        self.assertEqual(normal["OTHER"], "kept")
        self.assertEqual(original["PIP_NO_COMPILE"], "1")
        control = process.python_env(original, mode="pip-regression")
        self.assertEqual(control["PIP_NO_COMPILE"], "1")
        command = process.python_argv(
            "source", "-c", "import os; print(os.getenv('PIP_NO_COMPILE'))"
        )
        child = process.run(
            command, env=control, capture_output=True, text=True, check=True
        )
        self.assertEqual(child.stdout, "None\n")
        regression = process.run_pip_regression(command, env=control)
        self.assertEqual(regression.stdout, "1\n")

    def test_invalid_timeout_fails_before_launch(self) -> None:
        for timeout in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                process.run(["this-command-must-not-exist"], timeout=timeout)

    def test_modes_keep_isolation_explicit(self) -> None:
        isolated = process.python_argv("isolated", "-c", "pass")
        source = process.python_argv("source", "-c", "pass")
        self.assertEqual(isolated[0], sys.executable)
        self.assertEqual(isolated[1:3], ["-I", "-B"])
        self.assertEqual(source[0], sys.executable)
        self.assertEqual(source[1], "-B")
        self.assertEqual(process.python_argv("remote", "-c", "pass")[1], "-B")
        self.assertEqual(process.python_argv("control", "-c", "pass")[1], "-c")
        with self.assertRaises(ValueError):
            process.python_env(mode="invalid")  # type: ignore[arg-type]
