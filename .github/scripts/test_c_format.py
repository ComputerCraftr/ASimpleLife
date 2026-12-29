"""Real shared formatter and tracked Life template controls."""

from pathlib import Path
from dataclasses import replace
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import shutil
import tempfile
import unittest
from unittest.mock import patch

import c_format
from verified_tooling.build_policy import clang_format


class CFormatTests(unittest.TestCase):
    def test_real_formatter_and_negative_control(self) -> None:
        binary = shutil.which("clang-format")
        self.assertIsNotNone(binary)
        executable = Path(str(binary))
        source = b"#if defined(_WIN32)\n#include <z.h>\n#include <a.h>\n#endif\n/* @BF_CONFIG */\nint f(void){return 0;}\n"
        result = clang_format.format_source(
            "src/example.c.in", source, clang_format=executable, profile="llvm80"
        )
        self.assertNotEqual(source, result)
        self.assertIn(
            b"#if defined(_WIN32)\n#include <a.h>\n#include <z.h>\n#endif\n/* @BF_CONFIG */",
            result,
        )
        self.assertEqual(
            clang_format.format_source(
                "src/example.c.in", result, clang_format=executable, profile="llvm80"
            ),
            result,
        )

    def test_actual_tracked_templates_and_pin(self) -> None:
        root = Path(__file__).resolve().parents[2]
        with patch.object(
            clang_format, "check_snapshot", wraps=clang_format.check_snapshot
        ) as snapshot:
            c_format.check(root)
        self.assertEqual(snapshot.call_args.kwargs["profile"], "llvm80")
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory)
            subprocess.run(["git", "init", "-q", str(checkout)], check=True)
            # A checkout with no committed version pin cannot pass.
            with self.assertRaises((ValueError, subprocess.SubprocessError)):
                c_format.check(checkout)

    def test_rejects_mismatched_donor_checkout(self) -> None:
        root = Path(__file__).resolve().parents[2]
        parent, donor, _ = c_format.authenticated_pin(root)
        changed = replace(donor, revision="0" * len(donor.revision))
        with patch("c_format.snapshot_git", side_effect=[parent, donor, changed]):
            with self.assertRaisesRegex(ValueError, "version pin changed"):
                c_format.authenticated_pin(root)

    def test_rejects_wrong_version(self) -> None:
        root = Path(__file__).resolve().parents[2]
        executable = shutil.which("clang-format")
        self.assertIsNotNone(executable)
        with self.assertRaisesRegex(ValueError, "expected clang-format"):
            clang_format.check_snapshot(
                root,
                revision="HEAD",
                excluded_gitlinks=frozenset({"verified_tooling"}),
                clang_format=Path(str(executable)),
                expected_version="clang-format version 0",
            )


if __name__ == "__main__":
    unittest.main()
