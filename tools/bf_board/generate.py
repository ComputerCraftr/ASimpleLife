"""Run from Golly to generate a two-state QFT board; see README.md."""

from collections.abc import Callable
import hashlib
from importlib import import_module
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Protocol, cast

# These pins identify the inspected QFT-devkit revision. They do not replace
# trusting Golly, its Python environment, or the devkit's upstream provenance.
PINS = {
    "QFT_prep_rom_ram_hashedrom.py": "53803eabdf12b71f4cd1b13cf9d7767472c3504e4c364501d0b8c8666124d1ba",
    "MetafierV3.py": "7a20fa300b58ed5347635230ffd9df94234b3fb168a6067bbb0814f73a5849af",
    "QFT_hashedrom_v11.mc": "80fdbb2d5fa974f2eed3261aa68d6e5083df39d25e06a85e093fb86fa07809b4",
    "Varlife.rule": "c8b06a09a862924dcef42ea31f08994dd403237f618a66b02607f62c1f649650",
    "metatemplate11.mc": "3acbe63004c7e4114c16278edca9303154732b879d56ca98f3d487b8611eda64",
}
ROM_MAX_BYTES = 512 * 1024
ROM_MAX_INSTRUCTIONS = 4094
LINE = re.compile(
    r"\s*(\d+)\.\s+(MNZ|MLZ|ADD|SUB|SRU|SRE|XOR|ANT)\s+"
    r"([ABC]?)(\d+)\s+([ABC]?)(\d+)\s+([ABC]?)(\d+)\s*(?:;[^\r\n]*)?"
)


class GollyCells(Protocol):
    def getcell(self, x: int, y: int, /) -> int: ...
    def setcell(self, x: int, y: int, value: int, /) -> None: ...


class GollyLayers(Protocol):
    def getlayer(self) -> int: ...
    def numlayers(self) -> int: ...
    def addlayer(self) -> int: ...
    def dellayer(self) -> None: ...
    def setlayer(self, index: int, /) -> None: ...
    def getdir(self, name: str, /) -> str: ...
    def setdir(self, name: str, path: str, /) -> None: ...


class GollyApi(GollyCells, GollyLayers, Protocol):
    # The devkit temporarily replaces these three module attributes.
    open: Callable[[str], None]
    opendialog: Callable[..., str]
    getstring: Callable[..., str]

    def getrect(self) -> list[int]: ...
    def select(self, rect: list[int], /) -> None: ...
    def note(self, text: str, /) -> None: ...


def validate_rom(raw: bytes) -> str:
    """Reject ambiguous or truncated assembler input before invoking the devkit."""
    if len(raw) > ROM_MAX_BYTES:
        raise ValueError("QFTASM exceeds the 512 KiB input limit")
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError("QFTASM must be ASCII") from exc
    lines = text.splitlines()
    if not lines or len(lines) > ROM_MAX_INSTRUCTIONS:
        raise ValueError("QFTASM must contain 1 to 4094 instructions")
    distinct: set[tuple[str, str, int, str, int, str, int]] = set()
    for index, line in enumerate(lines):
        match = LINE.fullmatch(line)
        if match is None or int(match[1]) != index:
            raise ValueError(
                f"invalid or noncontiguous QFTASM instruction at line {index + 1}"
            )
        if any(
            int(match[group]) > limit
            for group, limit in ((4, 255), (6, 65535), (8, 255))
        ):
            raise ValueError(f"QFTASM operand out of range at line {index + 1}")
        distinct.add(
            (
                match[2],
                match[3],
                int(match[4]),
                match[5],
                int(match[6]),
                match[7],
                int(match[8]),
            )
        )
    if len(distinct) > 1024:
        raise ValueError("QFTASM exceeds the devkit's 10-bit distinct-instruction hash")
    return text


def layout_rom(data: bytes) -> bytes:
    """Keep the ROM height used to calibrate the fixed RAM reader."""
    lines = validate_rom(data).splitlines()
    size = len(lines)
    if size >= 72:
        return data
    # Pad only after the compiler's HALT and its delay slot. All existing
    # program addresses stay fixed, including the loop branch targets.
    if size < 2 or lines[-2:] != [
        f"{size - 2}. MNZ 128 65534 0",
        f"{size - 1}. MNZ 0 0 0",
    ]:
        raise ValueError("short ROM requires the compiler HALT and delay slot")
    lines.extend(f"{i}. MNZ 0 0 0" for i in range(size, 72))
    padded = ("\n".join(lines) + "\n").encode("ascii")
    validate_rom(padded)
    return padded


def copy_pinned_devkit(devkit: Path, scratch: Path) -> None:
    """Copy bytes after verifying each required devkit file, then execute only copies."""
    for name, digest in PINS.items():
        source = devkit / name
        with source.open("rb") as handle:
            data = handle.read(2 * 1024 * 1024 + 1)
        if len(data) > 2 * 1024 * 1024:
            raise ValueError(f"devkit file exceeds the size limit: {name}")
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"devkit file does not match supported revision: {name}")
        (scratch / name).write_bytes(data)


def ram_word(g: GollyCells, slot: int) -> int:
    bits: list[str] = []
    for index in range(16):
        x, y = 337 + 16 * index, 239 + 16 * slot
        pair = (g.getcell(x, y), g.getcell(x + 1, y))
        if pair not in ((6, 6), (7, 7)):
            raise ValueError(
                f"unexpected QFT register layout at slot {slot}, bit {index}"
            )
        bits.append("1" if pair[0] == 7 else "0")
    return int("".join(bits), 2)


def set_input(g: GollyCells, byte: int) -> None:
    if not 0 <= byte <= 255:
        raise ValueError("input must be one byte, from 0 to 255")
    if any(ram_word(g, slot) != 0 for slot in (3, 4, 5)):
        raise ValueError("expected initially zero input, output, and READY registers")
    for index, bit in enumerate(f"{byte:016b}"):
        for dx in range(2):
            g.setcell(337 + 16 * index + dx, 239 + 3 * 16, 7 if bit == "1" else 6)
    if ram_word(g, 3) != byte or ram_word(g, 4) != 0 or ram_word(g, 5) != 0:
        raise ValueError("QFT register initialization did not round-trip")


def append_private_layer(g: GollyLayers, original_count: int) -> None:
    # Golly inserts a layer after the current one, not necessarily at the end.
    # Append after all existing layers so cleanup cannot delete a user's layer.
    g.setlayer(original_count - 1)
    g.addlayer()


def restore_layers(
    g: GollyLayers,
    original_count: int,
    original_layer: int,
    original_rules: str,
) -> None:
    # Removing the metafied layer can reactivate the Varlife layer, whose rule
    # lives in scratch. Keep scratch rules until only that last layer remains.
    try:
        while g.numlayers() > original_count + 1:
            g.setlayer(g.numlayers() - 1)
            g.dellayer()
    finally:
        g.setdir("rules", original_rules)
    # Removing the last private layer activates an original layer, which may
    # itself require a custom rule from the user's original rules directory.
    while g.numlayers() > original_count:
        g.setlayer(g.numlayers() - 1)
        g.dellayer()
    g.setlayer(original_layer)


def open_metafied(open_file: Callable[[str], None], scratch: Path, path: str) -> None:
    # Golly resolves relative paths against its own app directory, not the
    # Python working directory used by the pinned metafier's file writes.
    if path != "output.mc":
        raise ValueError("unexpected metafier open path")
    return open_file(str(scratch / path))


def load_devkit_dependencies() -> None:
    # The pinned scripts, not this adapter, call NumPy and pyparsing.
    for name in ("numpy", "pyparsing"):
        import_module(name)


def generate(
    g: GollyApi,
    devkit_path: str,
    rom_path: str,
    output_path: str,
    byte: int,
) -> None:
    """Generate into a private temp directory, publishing only a completed board."""
    devkit, rom, output = (
        Path(value).expanduser().resolve()
        for value in (devkit_path, rom_path, output_path)
    )
    if output.exists():
        raise FileExistsError("output already exists; choose a new path")
    if not output.parent.is_dir():
        raise ValueError("output directory does not exist")
    with rom.open("rb") as handle:
        data = handle.read(ROM_MAX_BYTES + 1)
    data = layout_rom(data)
    # Confirm trusted Python dependencies before changing the user's Golly state.
    load_devkit_dependencies()

    old_layer, old_count = g.getlayer(), g.numlayers()
    old_rules, old_cwd, old_path = g.getdir("rules"), os.getcwd(), sys.path[:]
    original_dialog, original_string, original_open = g.opendialog, g.getstring, g.open
    # The scratch directory is on the output filesystem so link() can
    # publish without overwriting an existing board, even after a race.
    with tempfile.TemporaryDirectory(prefix=".asl-qft-", dir=output.parent) as temp:
        scratch = Path(temp)
        try:
            copy_pinned_devkit(devkit, scratch)
            program = scratch / "program.qftasm"
            program.write_bytes(data)
            os.chdir(scratch)
            g.setdir("rules", str(scratch) + os.sep)
            append_private_layer(g, old_count)
            g.open(str(scratch / "QFT_hashedrom_v11.mc"))
            g.opendialog = lambda *args: str(program)
            sizes = iter(("95", "1"))
            g.getstring = lambda *args: next(sizes)
            builder = scratch / "QFT_prep_rom_ram_hashedrom.py"
            exec(
                compile(builder.read_bytes(), str(builder), "exec"),
                {"__name__": "__main__"},
            )
            g.opendialog, g.getstring = original_dialog, original_string
            set_input(g, byte)
            rect = g.getrect()
            if rect != [-376, -529, 968, 2314]:
                raise ValueError(
                    "board bounds do not match the verified QFT readback layout"
                )
            g.select(rect)
            metafier = scratch / "MetafierV3.py"
            g.open = lambda path: open_metafied(original_open, scratch, path)
            exec(
                compile(metafier.read_bytes(), str(metafier), "exec"),
                {"__name__": "__main__"},
            )
            g.open = original_open
            candidate = scratch / "output.mc"
            if not candidate.is_file() or candidate.stat().st_size == 0:
                raise ValueError("metafier did not produce a board")
        finally:
            g.opendialog, g.getstring, g.open = (
                original_dialog,
                original_string,
                original_open,
            )
            try:
                restore_layers(g, old_count, old_layer, old_rules)
            finally:
                os.chdir(old_cwd)
                sys.path[:] = old_path
        # Publication is deliberately after successful state restoration.
        os.link(candidate, output)
    g.note(f"Created {output}. The input is initialized; no Life generations were run.")


def main() -> None:
    # Golly injects this extension into its embedded Python, not system Python.
    g = cast(GollyApi, import_module("golly"))

    devkit = g.getstring("Trusted QFT-devkit directory (supported revision only):", "")
    if not devkit:
        return
    rom = g.opendialog("Open compiled QFTASM ROM", "QFTASM files (*.qftasm)|*.qftasm")
    if not rom:
        return
    value = g.getstring("Initial input byte (0 to 255):", "0")
    if not value:
        return
    if not value.isascii() or not value.isdecimal() or len(value) > 3:
        raise ValueError("input must be a decimal byte from 0 to 255")
    byte = int(value)
    if byte > 255:
        raise ValueError("input must be a decimal byte from 0 to 255")
    output = g.getstring("New output Macrocell path (.mc):", "")
    if not output:
        return
    generate(g, devkit, rom, output, byte)


if __name__ == "__main__":
    main()
