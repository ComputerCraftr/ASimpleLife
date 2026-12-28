"""Check the tracked C sources and generator templates using one pinned format."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys

PIN = Path(__file__).resolve().parents[2] / "requirements-c-format-ci.txt"
VERSION = "clang-format version " + PIN.read_text(
    encoding="utf-8"
).strip().removeprefix("clang-format==")


def tracked_c(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--", "*.c", "*.h", "*.c.in", "*.h.in"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    )
    raw = result.stdout.split(b"\0")
    if raw[-1] != b"":
        raise ValueError("git returned an unterminated C inventory")
    names = [entry.decode("utf-8", errors="strict") for entry in raw[:-1]]
    if not names or len(names) != len(set(names)):
        raise ValueError("C inventory is empty or duplicated")
    for name in names:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or symlinked tracked C source: {name}")
    return names


def formatted(root: Path, source: str) -> str:
    result = subprocess.run(
        [
            "clang-format",
            f"--style=file:{root / '.clang-format'}",
            "--assume-filename=template.c",
        ],
        input=source,
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout


def check(root: Path, files: list[str]) -> None:
    version = subprocess.check_output(["clang-format", "--version"], text=True).strip()
    if version != VERSION:
        raise ValueError(f"expected {VERSION}; found {version}")
    for name in files:
        source = (root / name).read_text(encoding="utf-8")
        if formatted(root, source) != source:
            raise ValueError(f"C formatting differs: {name}")
    print(
        f"Checked {len(files)} tracked C files and templates with {version}", flush=True
    )


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    check(root, tracked_c(root))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"C format check failed: {error}", file=sys.stderr)
        sys.exit(1)
