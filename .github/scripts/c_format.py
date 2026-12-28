"""Check tracked C sources and generator templates with the shared preset."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import shutil
import sys

from verified_tooling.build_policy import clang_format
from verified_tooling.source_ast.git_inventory import snapshot_git

PIN = "requirements-c-format-ci.txt"


def check(root: Path) -> None:
    root = root.resolve(strict=True)
    pin = snapshot_git(
        root,
        "HEAD",
        targets=frozenset({PIN}),
        excluded_gitlinks=frozenset({"verified_tooling"}),
    )
    version_file = root / PIN
    if (
        version_file.resolve(strict=True) != version_file
        or version_file.read_bytes() != pin.files[0].data
    ):
        raise ValueError("C formatter version pin changed")
    text = pin.files[0].data.decode("utf-8").strip()
    if not text.startswith("clang-format==") or not text.removeprefix("clang-format=="):
        raise ValueError("invalid C formatter version pin")
    executable = shutil.which("clang-format")
    if executable is None:
        raise ValueError("clang-format is unavailable")
    receipt = clang_format.check_snapshot(
        root,
        revision=pin.revision,
        excluded_gitlinks=frozenset({"verified_tooling"}),
        clang_format=Path(executable),
        expected_version="clang-format version " + text.removeprefix("clang-format=="),
    )
    after = snapshot_git(
        root,
        "HEAD",
        targets=frozenset({PIN}),
        excluded_gitlinks=frozenset({"verified_tooling"}),
    )
    if (
        after != pin
        or version_file.resolve(strict=True) != version_file
        or version_file.read_bytes() != pin.files[0].data
    ):
        raise ValueError("C formatter version pin changed during checking")
    print(
        f"Checked {len(receipt.paths)} tracked C files and templates; source sha256={receipt.source_sha256}",
        flush=True,
    )


def main() -> None:
    check(Path(__file__).resolve().parents[2])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        print(f"C format check failed: {error}", file=sys.stderr)
        sys.exit(1)
