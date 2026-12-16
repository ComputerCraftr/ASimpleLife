"""Bounded FreeBSD dependency transport. Cargo decides artifact freshness."""

import hashlib
from pathlib import Path
import re
import shutil
import sys
import tomllib

LIMIT = 256 * 1024 * 1024
REGISTRY = "registry+https://github.com/rust-lang/crates.io-index"


def regular(root: Path, path: Path) -> bool:
    return (
        path.is_file()
        and not path.is_symlink()
        and not any(
            parent.is_symlink()
            for parent in path.parents
            if parent.is_relative_to(root)
        )
    )


def transfer(
    lock: Path, source: Path, destination: Path, limit: int = LIMIT
) -> tuple[int, int]:
    with lock.open("rb") as stream:
        packages = tomllib.load(stream)["package"]
    archives = {
        f"{item['name']}-{item['version']}.crate": str(item["checksum"])
        for item in packages
        if item.get("source") == REGISTRY
    }
    libraries = {
        str(item["name"]) for item in packages if item.get("source") == REGISTRY
    }
    used = 0
    count = 0

    def copy_group(files: list[Path]) -> None:
        nonlocal used, count
        if not all(regular(source, f) for f in files):
            return
        size = sum(f.stat().st_size for f in files)
        if size > limit - used:
            return
        for f in files:
            output = destination / f.relative_to(source)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, output)
        used += size
        count += len(files)

    cache = source / "cargo/registry/cache"
    for path in sorted(cache.glob("index.crates.io-*/*.crate")):
        if not re.fullmatch(r"index\.crates\.io-[a-f0-9]{16}", path.parent.name):
            continue
        if (
            path.name not in archives
            or not regular(source, path)
            or path.stat().st_size > limit - used
        ):
            continue
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != archives[path.name]:
                raise ValueError(f"invalid locked archive: {path.name}")
        copy_group([path])

    # Only immutable, trusted-branch caches supply compiled artifacts. Never
    # transport workspace crates, build scripts, dynamic libraries or executables.
    release = source / "target/release"
    # Cargo versions differ in whether build units share a deps directory.
    flat = release / ".fingerprint"
    folders = [*flat.glob("*"), *(release / "build").glob("*/*/fingerprint")]
    for folder in sorted(folders):
        if folder.parent == flat:
            name, _, suffix = folder.name.rpartition("-")
            outputs = release / "deps"
        else:
            name, suffix = folder.parent.parent.name, folder.parent.name
            outputs = folder.parent / "out"
        if name not in libraries or not re.fullmatch("[a-f0-9]{16}", suffix):
            continue
        lib = name.replace("-", "_")
        stem = f"{lib}-{suffix}"
        files = [
            folder / item
            for item in (
                "invoked.timestamp",
                f"dep-lib-{lib}",
                f"lib-{lib}",
                f"lib-{lib}.json",
            )
        ]
        files.extend(
            outputs / item
            for item in (f"lib{stem}.rlib", f"lib{stem}.rmeta", f"{stem}.d")
        )
        copy_group(files)
    print(f"FreeBSD dependency transfer: {count} files, {used} bytes")
    return count, used


def main(mode: str) -> None:
    lock = Path.cwd() / "Cargo.lock"
    root = lock.parent.parent
    if lock.parent != Path("/tmp/asl-ci/source"):
        raise ValueError(
            "dependency transport requires the private FreeBSD staging directory"
        )
    if mode == "stage":
        source, destination = root, root / "outgoing"
        destination.mkdir()
    elif mode == "restore":
        source, destination = root / "incoming", root
        if any((root / name).exists() for name in ("target", "cargo")):
            raise ValueError("restore requires an empty guest build directory")
    else:
        raise ValueError(mode)
    if not transfer(lock, source, destination)[0]:
        raise RuntimeError("empty guest dependency cache")


if __name__ == "__main__":
    main(sys.argv[1])
