"""Verify the consumer delegates to the pinned checkout and executes the shared process contract."""

from pathlib import Path
import unittest

import python_process as process
from verified_tooling.process import python_process as donor


class SharedToolingTests(unittest.TestCase):
    def test_checkout_and_process_contract(self) -> None:
        root = Path(__file__).resolve().parents[2]
        tools = root / "verified_tooling"
        self.assertEqual(
            Path(donor.__file__).resolve(), tools / "process/python_process.py"
        )
        self.assertIs(process.run, donor.run)
        pin = process.check_output(["git", "rev-parse", ":verified_tooling"], cwd=root)
        self.assertEqual(
            pin, process.check_output(["git", "rev-parse", "HEAD"], cwd=tools)
        )
        flags = process.check_output(
            process.python_argv(
                "source", "-c", "import sys; print(sys.dont_write_bytecode)"
            ),
            cwd=tools,
            text=True,
        )
        self.assertEqual(flags.strip(), "True")
