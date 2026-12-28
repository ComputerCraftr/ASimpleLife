"""Controls for C template formatting and conditional include preservation."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import tempfile
import unittest
from unittest.mock import patch

import c_format


class CFormatTests(unittest.TestCase):
    def test_inventory_uses_only_tracked_templates(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "a.c.in").write_text("int x;\n", encoding="utf-8")
            (root / "ignored.c.in").write_text("int y;\n", encoding="utf-8")
            subprocess.run(["git", "add", "a.c.in"], cwd=root, check=True)
            self.assertEqual(c_format.tracked_c(root), ["a.c.in"])
            (root / "a.c.in").unlink()
            with self.assertRaises(ValueError):
                c_format.tracked_c(root)

    def test_real_formatter_and_negative_control(self) -> None:
        root = Path(__file__).resolve().parents[2]
        source = "#if defined(_WIN32)\n#include <z.h>\n#include <a.h>\n#endif\n/* @BF_CONFIG */\nint f(void){return 0;}\n"
        result = c_format.formatted(root, source)
        self.assertNotEqual(source, result)
        self.assertIn(
            "#if defined(_WIN32)\n#include <a.h>\n#include <z.h>\n#endif\n/* @BF_CONFIG */",
            result,
        )
        self.assertEqual(c_format.formatted(root, result), result)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            (target / ".clang-format").write_text((root / ".clang-format").read_text())
            (target / "bad.c.in").write_text(source)
            with self.assertRaisesRegex(ValueError, "C formatting differs"):
                c_format.check(target, ["bad.c.in"])

    def test_rejects_wrong_version(self) -> None:
        with patch(
            "c_format.subprocess.check_output", return_value="clang-format version 0\n"
        ):
            with self.assertRaisesRegex(ValueError, "expected clang-format"):
                c_format.check(Path("."), [])


if __name__ == "__main__":
    unittest.main()
