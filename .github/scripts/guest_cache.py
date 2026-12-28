"""FreeBSD adapter for the shared source-free dependency bundle."""

import hashlib
import json
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap

from verified_tooling.ci_plan.guest_cache import create_bundle, restore_bundle
from verified_tooling.ci_plan.guest_identity import observe_guest


def regular(root: Path, path: Path) -> bool:
    return (
        path.is_relative_to(root)
        and path.is_file()
        and not any(
            parent.is_symlink()
            for parent in (path, *path.parents)
            if parent.is_relative_to(root)
        )
    )


def main(mode: str, config_digest: str) -> None:
    lock = Path.cwd() / "Cargo.lock"
    root = lock.parent.parent
    if lock.parent != Path("/tmp/asl-ci/source"):
        raise ValueError(
            "dependency transport requires the private FreeBSD staging directory"
        )
    identity = observe_guest(
        lock, "x86_64-unknown-freebsd", "release", build_flags_sha256=config_digest
    )
    if mode == "stage":
        count, size = create_bundle(
            lock, root / "work", root / "outgoing", identity, trusted_compiled=True
        )
    elif mode == "restore":
        count, size = restore_bundle(
            lock, root / "incoming", root / "work", identity, trusted_compiled=True
        )
    else:
        raise ValueError(mode)
    print(f"FreeBSD dependency transfer: {count} files, {size} bytes")


def config_digest(key: str) -> str:
    names = {
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
        "CC",
        "CFLAGS",
        "CXX",
        "CXXFLAGS",
        "AR",
        "RANLIB",
        "CARGO_BUILD_TARGET",
    }
    flags = {
        name: value
        for name, value in os.environ.items()
        if name in names
        or name.startswith(("CARGO_PROFILE_", "CARGO_TARGET_"))
        and name != "CARGO_TARGET_DIR"
    }
    return hashlib.sha256(
        json.dumps([key, flags], sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
