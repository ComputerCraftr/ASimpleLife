"""Lightweight, Golly-free tests for the portable board builder."""

import hashlib
import tempfile
from pathlib import Path
import unittest
from unittest.mock import call, patch

import generate


class FakeGolly:
    def __init__(self) -> None:
        self.cells = {
            (337 + 16 * bit + dx, 239 + 16 * slot): 6
            for bit in range(16)
            for dx in range(2)
            for slot in (3, 4, 5)
        }

    def getcell(self, x: int, y: int) -> int:
        return self.cells.get((x, y), 0)

    def setcell(self, x: int, y: int, value: int) -> None:
        self.cells[(x, y)] = value


class FakeLayers:
    def __init__(self) -> None:
        self.layers = ["first original", "second original"]
        self.current = 0
        self.rules = "scratch"
        self.deletion_rules: list[str] = []

    def getlayer(self) -> int:
        return self.current

    def getdir(self, name: str) -> str:
        assert name == "rules"
        return self.rules

    def setdir(self, name: str, path: str) -> None:
        assert name == "rules"
        self.rules = path

    def setlayer(self, index: int) -> None:
        self.current = index

    def numlayers(self) -> int:
        return len(self.layers)

    def addlayer(self) -> int:
        self.current += 1
        self.layers.insert(self.current, "private")
        return self.current

    def dellayer(self) -> None:
        self.deletion_rules.append(self.rules)
        self.layers.pop(self.current)
        self.current = min(self.current, len(self.layers) - 1)


class LayoutTests(unittest.TestCase):
    def test_only_pad_after_halt(self) -> None:
        source = b"0. MNZ 128 65534 0\n1. MNZ 0 0 0\n"
        padded = generate.layout_rom(source)
        self.assertTrue(padded.startswith(source))
        self.assertEqual(len(padded.splitlines()), 72)
        self.assertEqual(padded.splitlines()[-1], b"71. MNZ 0 0 0")
        self.assertEqual(generate.layout_rom(padded), padded)
        for broken in (
            source.replace(b"65534", b"32"),
            source.replace(b"0 0 0", b"1 0 0"),
        ):
            with self.assertRaises(ValueError):
                generate.layout_rom(broken)


class BoardToolTests(unittest.TestCase):
    def test_reference_dependencies_are_checked_at_runtime(self) -> None:
        with patch.object(generate, "import_module") as load:
            generate.load_devkit_dependencies()
            self.assertEqual(load.call_args_list, [call("numpy"), call("pyparsing")])
        with patch.object(
            generate, "import_module", side_effect=ModuleNotFoundError("numpy")
        ):
            with self.assertRaises(ModuleNotFoundError):
                generate.load_devkit_dependencies()

    def test_metafier_opens_only_the_temporary_board(self) -> None:
        opened: list[str] = []
        root = Path("/private/scratch")
        generate.open_metafied(opened.append, root, "output.mc")
        self.assertEqual(opened, ["/private/scratch/output.mc"])
        with self.assertRaises(ValueError):
            generate.open_metafied(opened.append, root, "../other.mc")

    def test_cleanup_keeps_later_original_layer_on_success_and_failure(self) -> None:
        for fail in (False, True):
            with self.subTest(fail=fail):
                g = FakeLayers()
                old_count, old_layer = g.numlayers(), g.current
                try:
                    generate.append_private_layer(g, old_count)
                    g.addlayer()  # The metafier creates a second temporary layer.
                    if fail:
                        raise RuntimeError("simulated generator failure")
                except RuntimeError:
                    pass
                finally:
                    generate.restore_layers(g, old_count, old_layer, "original")
                self.assertEqual(g.layers, ["first original", "second original"])
                self.assertEqual(g.current, 0)
                self.assertEqual(g.deletion_rules, ["scratch", "original"])

    def test_assembler_is_bounded_and_fully_parsed(self) -> None:
        source = b"0. MNZ 128 A3 A1\n1. MNZ 0 0 0\n"
        self.assertEqual(generate.validate_rom(source), source.decode("ascii"))
        for invalid in (
            b"",
            b"1. MNZ 0 0 0\n",
            b"0. MNZ 0 0 0\ntrailing garbage\n",
            b"0. MNZ 256 0 0\n",
            b"0. MNZ 0 65536 0\n",
            b"0. MNZ 0 0 256\n",
            b"0. MNZ -1 0 0\n",
            b"\xff",
            b"x" * (generate.ROM_MAX_BYTES + 1),
        ):
            with self.subTest(invalid=invalid[:32]), self.assertRaises(ValueError):
                generate.validate_rom(invalid)
        distinct = "".join(f"{i}. ADD 0 {i} 0\n" for i in range(1025)).encode()
        with self.assertRaises(ValueError):
            generate.validate_rom(distinct)

    def test_input_is_injected_without_prefilling_outputs(self) -> None:
        for byte in (0, 3, 254, 255):
            g = FakeGolly()
            generate.set_input(g, byte)
            self.assertEqual(generate.ram_word(g, 3), byte)
            self.assertEqual(generate.ram_word(g, 4), 0)
            self.assertEqual(generate.ram_word(g, 5), 0)
        g = FakeGolly()
        g.setcell(337, 239 + 4 * 16, 7)
        with self.assertRaises(ValueError):
            generate.set_input(g, 3)
        with self.assertRaises(ValueError):
            generate.set_input(FakeGolly(), 256)

    def test_devkit_copy_checks_bytes_before_use(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, destination = root / "source", root / "destination"
            source.mkdir()
            destination.mkdir()
            (source / "checked.py").write_bytes(b"safe\n")
            digest = hashlib.sha256(b"safe\n").hexdigest()
            with patch.dict(generate.PINS, {"checked.py": digest}, clear=True):
                generate.copy_pinned_devkit(source, destination)
                self.assertEqual((destination / "checked.py").read_bytes(), b"safe\n")
                (source / "checked.py").write_bytes(b"changed\n")
                with self.assertRaises(ValueError):
                    generate.copy_pinned_devkit(source, destination)


if __name__ == "__main__":
    unittest.main()
