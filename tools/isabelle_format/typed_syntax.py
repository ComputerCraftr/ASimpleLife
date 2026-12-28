#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Check Life's exact retained typed-session syntax, without building proofs.

Requires an externally pinned receipt, a clean authenticated Git baseline and
exclusive source/Isabelle access. The receipt authenticates inputs, not a proof.
"""

import argparse
from collections import Counter
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import tempfile
from typing import Any, cast

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from verified_tooling.git_support import git_snapshot  # noqa: E402
from verified_tooling.process import python_process as process  # noqa: E402

common: Any = importlib.import_module("verified_tooling.isabelle_format.check")
multi_check: Any = importlib.import_module(
    "verified_tooling.isabelle_format.multi_check"
)

ROOT = b"session Typed_Rust_Import = Packed_Join +\n  theories\n    Rust_Separator_Acceptance\n"


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_regular(root: Path, name: str) -> bytes:
    return cast(bytes, common.read_source(root, name, "100644")[0])


def string_map(value: object) -> dict[str, str]:
    if not isinstance(value, dict):
        raise ValueError("invalid receipt inventory")
    entries = cast(dict[object, object], value)
    if any(
        not isinstance(k, str) or not isinstance(v, str) for k, v in entries.items()
    ):
        raise ValueError("invalid receipt inventory")
    return cast(dict[str, str], entries)


def map_theories(
    theories: list[str],
    snapshots: dict[str, tuple[bytes, tuple[int, ...]]],
    retained: dict[str, bytes],
) -> dict[str, str]:
    staged_map: dict[str, str] = {}
    for name in theories:
        if name == "proofs/foundations/Rust_Source_Files.thy" or name.startswith(
            ("proofs/subjects/", "proofs/packed_join/typed/", "proofs/integration/")
        ):
            short = Path(name).name
            if short in staged_map or retained.get(short) != snapshots[name][0]:
                raise ValueError("staged theory collision or mismatch: " + name)
            staged_map[short] = name
    if set(retained) != set(staged_map) | {"ROOT", "Rust_Import.thy"}:
        raise ValueError("retained theory inventory mismatch")
    return staged_map


def check(
    repo: Path, base: str, receipt_path: Path, expected: str, isabelle: str
) -> None:
    repo = repo.resolve(strict=True)
    receipt_path = receipt_path.absolute()
    if not receipt_path.is_file() or receipt_path.is_symlink():
        raise ValueError("invalid receipt")
    receipt_bytes = receipt_path.read_bytes()
    if digest(receipt_bytes) != expected:
        raise ValueError("receipt digest mismatch")
    receipt = json.loads(receipt_bytes)
    if (
        receipt.get("version") != 2
        or receipt.get("mode") != "typed"
        or not receipt.get("donorsVerified")
    ):
        raise ValueError("receipt does not describe authenticated typed inputs")
    staged = string_map(receipt["stagedFileSha256"])
    donors = string_map(receipt["donorSha256"])
    if receipt.get("donorCount") != len(donors):
        raise ValueError("invalid receipt inventory")
    stage = receipt_path.parent / "scratch/typed-session"
    if stage.is_symlink() or not stage.is_dir():
        raise ValueError("invalid retained session")
    if process.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=repo, text=True
    ).strip() != str(repo):
        raise ValueError("repository must be the Git root")
    env = os.environ | {"GIT_NO_REPLACE_OBJECTS": "1"}
    revision = process.check_output(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}"],
        cwd=repo,
        env=env,
        text=True,
    ).strip()
    index = cast(
        dict[str, tuple[str, str]],
        common.inventory(repo, allow_gitlink=True, all_files=True),
    )
    tree = cast(
        dict[str, tuple[str, str]],
        common.records(
            process.check_output(
                ["git", "ls-tree", "-r", "-z", revision], cwd=repo, env=env
            ),
            tree=True,
            allow_gitlink=True,
            all_files=True,
        ),
    )
    paths = sorted(
        name
        for name in index
        if common.source(name) or name in donors or name == ".gitmodules"
    )
    if any(index.get(name) != tree.get(name) for name in paths) or any(
        name not in index for name in donors
    ):
        raise ValueError("tracked sources or donors differ from baseline")
    if {n for n in index if common.source(n)} != {n for n in tree if common.source(n)}:
        raise ValueError("tracked source inventory differs from baseline")
    blobs = git_snapshot.read_objects(
        repo,
        [tree[n][1] for n in paths],
        "blob",
        max_object_bytes=16 * 1024 * 1024,
        max_total_bytes=256 * 1024 * 1024,
    )
    snapshots = {
        n: cast(tuple[bytes, tuple[int, ...]], common.read_source(repo, n, index[n][0]))
        for n in paths
    }
    if any(snapshots[n][0] != b for n, b in zip(paths, blobs, strict=True)):
        raise ValueError("worktree source differs from baseline")
    if any(digest(snapshots[n][0]) != h for n, h in donors.items()):
        raise ValueError("receipt donors differ from source")
    retained = {n: read_regular(stage, n) for n in staged}
    if (
        any(digest(retained[n]) != h for n, h in staged.items())
        or retained.get("ROOT") != ROOT
    ):
        raise ValueError("retained typed inputs differ from receipt or expected ROOT")
    source_dir = stage / "sources"
    if source_dir.is_symlink() or not source_dir.is_dir():
        raise ValueError("invalid retained donor directory")
    donor_names = sorted(p.name for p in source_dir.iterdir())
    retained_donors = {n: read_regular(source_dir, n) for n in donor_names}
    if Counter(digest(data) for data in retained_donors.values()) != Counter(
        donors.values()
    ):
        raise ValueError("retained donor contents differ from receipt")
    theories = [n for n in paths if n.startswith("proofs/") and n.endswith(".thy")]
    if any(n.endswith(".thy") and n not in theories for n in paths):
        raise ValueError("theory outside the Life proof inventory")
    if any(Path(n).name in {"ROOT", "ROOTS"} and n != "proofs/ROOT" for n in paths):
        raise ValueError("unexpected session root")
    staged_map = map_theories(theories, snapshots, retained)
    if (
        index.get("verified_tooling") != tree.get("verified_tooling")
        or ".gitmodules" not in snapshots
    ):
        raise ValueError("unmatched tooling pin")
    with tempfile.TemporaryDirectory(prefix="life-typed-syntax-") as tmp:
        work = Path(tmp)
        old = work / "old"
        new = work / "new"
        lex = work / "lex"
        old.mkdir()
        new.mkdir()
        lex.mkdir()
        jobs: list[str] = []
        report, modules, child = common.check_dependency(
            repo,
            index["verified_tooling"][1],
            snapshots[".gitmodules"][0],
            index[".gitmodules"][0],
            lex,
            jobs,
        )
        for name in paths:
            if not common.source(name):
                continue
            data = snapshots[name][0]
            i = len(jobs)
            (lex / f"{i}.old").write_bytes(data)
            (lex / f"{i}.new").write_bytes(data)
            jobs.append(f"{i} {'ml' if name.endswith('.ML') else 'outer'}")
            if name == "proofs/ROOT" or (
                name in theories and name not in staged_map.values()
            ):
                for dest in (old, new):
                    target = dest / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
        for dest in (old, new):
            session = dest / "typed-session"
            session.mkdir()
            for name, data in retained.items():
                (session / name).write_bytes(data)
            source_copy = session / "sources"
            source_copy.mkdir()
            for name, data in retained_donors.items():
                (source_copy / name).write_bytes(data)
        (lex / "jobs").write_text("\n".join(jobs) + "\n", encoding="ascii")
        common.run_lexer(isabelle, repo, lex)
        multi_check._run_dynamic(
            isabelle,
            repo,
            old,
            new,
            ["proofs", "typed-session"],
            ["Packed_Word", "Packed_Join", "Typed_Rust_Import"],
        )
        if common.inventory(repo, allow_gitlink=True, all_files=True) != index or any(
            common.read_source(repo, n, index[n][0]) != snapshots[n] for n in paths
        ):
            raise ValueError("source changed during check")
        common.check_dependency_stable(
            repo, report, modules, index[".gitmodules"][0], child
        )
        if (
            receipt_path.read_bytes() != receipt_bytes
            or any(read_regular(stage, n) != data for n, data in retained.items())
            or sorted(p.name for p in source_dir.iterdir()) != donor_names
            or any(
                read_regular(source_dir, n) != data
                for n, data in retained_donors.items()
            )
        ):
            raise ValueError("receipt or retained session changed during check")
    print(
        f"Authenticated {len(theories)} tracked theories and generated session against {revision}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--isabelle", default="isabelle")
    args = parser.parse_args()
    check(args.repo, args.base, args.receipt, args.receipt_sha256, args.isabelle)


if __name__ == "__main__":
    main()
