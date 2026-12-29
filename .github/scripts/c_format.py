"""Check tracked C sources and generator templates with the shared preset."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import shutil
import sys

from verified_tooling.build_policy import clang_format
from verified_tooling.source_ast.git_inventory import GitInventory, snapshot_git

PIN = "requirements-quality.txt"


def authenticated_pin(root: Path) -> tuple[GitInventory, GitInventory, bytes]:
    parent = snapshot_git(
        root,
        "HEAD",
        targets=frozenset({"requirements-python-ci.txt"}),
        excluded_gitlinks=frozenset({"verified_tooling"}),
    )
    requirements = root / "requirements-python-ci.txt"
    if (
        requirements.resolve(strict=True) != requirements
        or requirements.read_bytes() != parent.files[0].data
    ):
        raise ValueError("Python requirements changed")
    if (
        b"-r verified_tooling/requirements-quality.txt"
        not in requirements.read_bytes().splitlines()
    ):
        raise ValueError("shared quality requirements missing")
    links = [
        link for link in parent.excluded_gitlinks if link.path == "verified_tooling"
    ]
    if len(links) != 1:
        raise ValueError("shared quality gitlink missing")
    donor = root / "verified_tooling"
    if donor.resolve(strict=True) != donor:
        raise ValueError("shared quality gitlink is not canonical")
    pin = snapshot_git(donor, links[0].oid, targets=frozenset({PIN}))
    head = snapshot_git(donor, "HEAD", targets=frozenset({PIN}))
    version_file = donor / PIN
    if (
        pin != head
        or version_file.resolve(strict=True) != version_file
        or version_file.read_bytes() != pin.files[0].data
    ):
        raise ValueError("C formatter version pin changed")
    lines = [
        line
        for line in pin.files[0].data.splitlines()
        if line.startswith(b"clang-format==")
    ]
    if len(lines) != 1 or not lines[0].removeprefix(b"clang-format=="):
        raise ValueError("invalid C formatter version pin")
    return parent, pin, lines[0].removeprefix(b"clang-format==")


def check(root: Path) -> None:
    root = root.resolve(strict=True)
    parent, pin, version = authenticated_pin(root)
    executable = shutil.which("clang-format")
    if executable is None:
        raise ValueError("clang-format is unavailable")
    receipt = clang_format.check_snapshot(
        root,
        revision=parent.revision,
        excluded_gitlinks=frozenset({"verified_tooling"}),
        clang_format=Path(executable),
        expected_version="clang-format version " + version.decode("ascii"),
        profile="llvm80",
    )
    if authenticated_pin(root) != (parent, pin, version):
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
