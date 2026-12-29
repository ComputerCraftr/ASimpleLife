"""Bind the shared platform and archive policy to Life's staged checkout."""

from pathlib import Path
from typing import Literal, cast
import _python_bootstrap as _python_bootstrap

from verified_tooling.ci_plan import guest_cache_session
from verified_tooling.ci_plan.platform_matrix import (
    Platform,
    matrix,
)

FREEBSD = Platform("freebsd", "15.1", "3.12", "pkg", "cross")


def validate_matrix() -> None:
    from verified_tooling.git_support.workflow_preflight import workflow_document
    from typing import Any, cast

    workflow = workflow_document(Path(".github/workflows/ci.yml").read_bytes())
    jobs = cast(dict[str, Any], workflow["jobs"])
    native = tuple(
        Platform(system, "host", python, "1.101.0", "cross")
        for system, python in (
            ("linux", "3.12"),
            ("macos", "3.14"),
            ("windows", "3.12"),
        )
    )
    if jobs["cross-platform"]["strategy"]["matrix"] != {
        "include": matrix((*native, FREEBSD))
    }:
        raise ValueError("unexpected cross-platform selection")


def main(mode: str) -> None:
    source = Path.cwd()
    if source != Path("/tmp/asl-ci/source"):
        raise ValueError(
            "dependency transport requires the private FreeBSD staging directory"
        )
    transfer(source, mode)


def transfer(source: Path, mode: str) -> None:
    root = source.parent
    lock = source / "Cargo.lock"
    marker = source / ".git/asl-cache-input"
    if marker.is_symlink() or not marker.is_file() or marker.stat().st_size > 256:
        raise ValueError("missing or unsafe guest cache input")
    scope, digest = marker.read_text().splitlines()
    if mode not in ("identify", "stage", "restore"):
        raise ValueError("invalid guest cache operation")
    receipt = guest_cache_session.transfer(
        FREEBSD,
        lock,
        root / "archive-key",
        root / "work",
        root / "incoming",
        root / "outgoing",
        mode=cast(Literal["identify", "stage", "restore"], mode),
        target="x86_64-unknown-freebsd",
        profile="release",
        scope=scope,
        dependency_sha256=digest,
    )
    if isinstance(receipt, str):
        print(receipt)
    else:
        print(
            f"FreeBSD dependency {receipt.operation} {receipt.key}: {receipt.files} archives, {receipt.size} bytes",
            flush=True,
        )


if __name__ == "__main__":
    validate_matrix()
