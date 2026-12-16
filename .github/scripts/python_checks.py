"""Run every Python quality tool on the same tracked source files."""

from pathlib import Path
import subprocess
import sys
import unittest


def tracked_python(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--", "*.py"],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
    )
    entries = result.stdout.split(b"\0")
    if entries[-1] != b"":
        raise ValueError("git returned an unterminated file list")
    files = [entry.decode("utf-8", errors="strict") for entry in entries[:-1]]
    if not files or len(set(files)) != len(files):
        raise ValueError("tracked Python list is empty or contains duplicates")
    for name in files:
        path = root / name
        if not name.endswith(".py") or not path.is_file():
            raise ValueError(f"missing tracked Python file: {name}")
    return files


def check(root: Path, files: list[str]) -> None:
    for tool in ("ruff-format", "ruff", "mypy", "pyright"):
        command = {
            "ruff-format": [sys.executable, "-m", "ruff", "format", "--check"],
            "ruff": [sys.executable, "-m", "ruff", "check"],
            "mypy": [
                sys.executable,
                "-m",
                "mypy",
                "--config-file",
                str(root / "mypy.ini"),
            ],
            "pyright": [sys.executable, "-m", "pyright"],
        }[tool]
        print(f"Checking {len(files)} tracked Python files with {tool}", flush=True)
        subprocess.run([*command, *files], cwd=root, check=True)


def test_directories(files: list[str]) -> list[str]:
    """Fail if a new tracked test is not assigned exactly one discovery root."""
    roots = (".github/scripts", "benchmarks/tests", "tools/bf_board")
    tests = [name for name in files if Path(name).name.startswith("test_")]
    planned = [
        name for root in roots for name in tests if Path(name).parent.as_posix() == root
    ]
    if (
        len(planned) != len(tests)
        or len({Path(name).stem for name in tests}) != len(tests)
        or any(
            not any(Path(name).parent.as_posix() == root for name in tests)
            for root in roots
        )
    ):
        raise ValueError("unassigned or ambiguous tracked Python test module")
    return list(roots)


def test_ids(suite: unittest.TestSuite) -> list[str]:
    found: list[str] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            found.extend(test_ids(item))
        else:
            found.append(item.id())
    return found


def run_tests(root: Path, files: list[str]) -> None:
    expected = {
        Path(name).stem for name in files if Path(name).name.startswith("test_")
    }
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    suites = [
        unittest.TestLoader().discover(str(root / directory), pattern="test_*.py")
        for directory in test_directories(files)
    ]
    suite = unittest.TestSuite(suites)
    loaded = test_ids(suite)
    modules = {item.split(".", 1)[0] for item in loaded}
    if modules != expected or len(loaded) != len(set(loaded)):
        raise ValueError(
            f"test discovery mismatch or duplicate test IDs: expected {expected}, got {modules}"
        )
    if not unittest.TextTestRunner(verbosity=1).run(suite).wasSuccessful():
        raise RuntimeError("Python test suite failed")


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    files = tracked_python(root)
    check(root, files)
    run_tests(root, files)


if __name__ == "__main__":
    main()
