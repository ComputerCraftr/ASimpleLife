"""Run every Python quality tool on the same tracked source files."""

import ast
import hashlib
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
import unittest
from verified_tooling.source_ast.python_source import parse_source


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


def raw_interpreter_flags(source: str | ast.Module) -> list[int]:
    """Find raw Python isolation flags in process argv, not strings or compiler flags."""
    violations: list[int] = []
    for node in ast.walk((ast.parse(source) if isinstance(source, str) else source)):
        if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
            continue
        argv = node
        first = argv.elts[0]
        interpreter = (
            isinstance(first, ast.Attribute)
            and isinstance(first.value, ast.Name)
            and first.value.id == "sys"
            and first.attr == "executable"
        ) or (
            isinstance(first, ast.Constant)
            and isinstance(first.value, str)
            and Path(first.value).name.startswith("python")
        )
        if interpreter and any(
            isinstance(item, ast.Constant) and item.value in ("-B", "-I")
            for item in argv.elts[1:]
        ):
            violations.append(node.lineno)
    return sorted(violations)


def raw_subprocess_calls(source: str | ast.Module) -> list[int]:
    """Reject process launches through imported stdlib subprocess aliases."""
    tree = ast.parse(source) if isinstance(source, str) else source
    modules: set[str] = set()
    functions: set[str] = set()
    launches = {
        "run",
        "Popen",
        "call",
        "check_call",
        "check_output",
        "getoutput",
        "getstatusoutput",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "subprocess"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            functions.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name in launches or alias.name == "*"
            )
    violations: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "subprocess":
            if any(alias.name in launches or alias.name == "*" for alias in node.names):
                violations.append(node.lineno)
        elif (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in modules
            and node.attr in launches
        ):
            violations.append(node.lineno)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in functions:
                violations.append(node.lineno)
    return sorted(set(violations))


def check_interpreter_policy(root: Path, files: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(files):
        tree, receipt = parse_source(name, (root / name).read_bytes())
        digest.update(receipt.json_bytes())
        violations = raw_interpreter_flags(tree)
        if violations:
            raise ValueError(f"raw Python interpreter flags in {name}: {violations}")
        violations = raw_subprocess_calls(tree)
        if violations:
            raise ValueError(f"raw subprocess launch in {name}: {violations}")
    return digest.hexdigest()


def check(root: Path, files: list[str]) -> None:
    for tool in ("ruff-format", "ruff", "mypy", "pyright"):
        command = {
            "ruff-format": subprocess.python_argv(
                "source", "-m", "ruff", "format", "--check"
            ),
            "ruff": subprocess.python_argv("source", "-m", "ruff", "check"),
            "mypy": subprocess.python_argv(
                "source", "-m", "mypy", "--config-file", str(root / "mypy.ini")
            ),
            "pyright": subprocess.python_argv("source", "-m", "pyright"),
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
    print("Python AST inventory SHA-256", check_interpreter_policy(root, files))
    check(root, files)
    run_tests(root, files)


if __name__ == "__main__":
    main()
