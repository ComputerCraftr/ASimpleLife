"""Bind the shared platform and archive policy to Life's staged checkout."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap

from verified_tooling.ci_plan.guest_identity import observe_guest
from verified_tooling.ci_plan.platform_matrix import (
    Platform,
    archive_key,
    matrix,
    transfer_archives,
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


def regular(root: Path, path: Path) -> bool:
    return (
        path.is_relative_to(root)
        and path.is_file()
        and path.resolve(strict=True) == path
    )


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
    scope, digest = (source / ".git/asl-cache-input").read_text().splitlines()
    identity = observe_guest(
        lock, "x86_64-unknown-freebsd", "release", build_flags_sha256=digest
    )
    key = archive_key(FREEBSD, identity, scope, digest)
    marker = root / "archive-key"
    if mode == "identify":
        with marker.open("x") as stream:
            stream.write(key)
        print(key)
        return
    if (
        mode not in ("stage", "restore")
        or not regular(root, marker)
        or marker.read_text() != key
    ):
        raise ValueError("guest dependency identity changed")
    collect = mode == "stage"
    receipt = transfer_archives(
        FREEBSD,
        identity,
        lock,
        root / ("work" if collect else "incoming"),
        root / ("outgoing" if collect else "work"),
        scope=scope,
        dependency_sha256=digest,
        matched_key=None if collect else key,
        trusted_success=collect,
    )
    print(
        f"FreeBSD dependency {receipt.operation} {receipt.key}: {receipt.files} archives, {receipt.size} bytes",
        flush=True,
    )


if __name__ == "__main__":
    validate_matrix()
