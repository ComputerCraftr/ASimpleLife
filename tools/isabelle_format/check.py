#!/usr/bin/env python3
"""Compare tracked Isabelle sources with a Git revision using native lexers."""

# SPDX-License-Identifier: BSD-3-Clause
import argparse
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import python_process as process  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="HEAD")
    parser.add_argument(
        "--isabelle", default="/Applications/Isabelle2026.app/bin/isabelle"
    )
    args = parser.parse_args()
    names = process.check_output(
        [
            "git",
            "ls-files",
            "-z",
            "--",
            "*.thy",
            "*.ML",
            "ROOT",
            "ROOTS",
            "*/ROOT",
            "*/ROOTS",
        ],
        cwd=ROOT,
    ).split(b"\0")
    paths = [os.fsdecode(name) for name in names if name]
    if not paths:
        raise SystemExit("empty Isabelle source inventory")
    revision = process.check_output(
        ["git", "rev-parse", "--verify", f"{args.base}^{{commit}}"], cwd=ROOT, text=True
    ).strip()
    baseline = process.check_output(
        ["git", "ls-tree", "-r", "-z", "--name-only", revision], cwd=ROOT
    ).split(b"\0")

    def is_source(name: str) -> bool:
        return name.endswith((".thy", ".ML")) or name.rsplit("/", 1)[-1] in (
            "ROOT",
            "ROOTS",
        )

    missing = [
        os.fsdecode(name)
        for name in baseline
        if name and is_source(os.fsdecode(name)) and os.fsdecode(name) not in paths
    ]
    if missing:
        raise SystemExit(
            "tracked baseline Isabelle sources missing: " + ", ".join(missing)
        )
    added: list[str] = []
    with tempfile.TemporaryDirectory(prefix="life-isabelle-compare-") as temp:
        directory = Path(temp)
        jobs: list[str] = []
        for i, name in enumerate(paths):
            path = ROOT / name
            if path.is_symlink() or not path.is_file():
                raise SystemExit(f"missing regular tracked source: {name}")
            new = path.read_bytes()
            found = process.run(
                ["git", "cat-file", "-e", f"{revision}:{name}"],
                cwd=ROOT,
                stderr=process.DEVNULL,
                check=False,
            )
            if found.returncode == 0:
                old = process.check_output(
                    ["git", "show", f"{revision}:{name}"], cwd=ROOT
                )
            else:
                old = new
                added.append(name)
            (directory / f"{i}.old").write_bytes(old)
            (directory / f"{i}.new").write_bytes(new)
            jobs.append(f"{i} {'ml' if name.endswith('.ML') else 'outer'}")
        (directory / "jobs").write_text("\n".join(jobs) + "\n", encoding="ascii")
        env = os.environ.copy()
        env["LIFE_ISABELLE_COMPARE"] = temp
        env["USER_HOME"] = str(directory / "home")
        process.run(
            [
                args.isabelle,
                "ML_process",
                "-l",
                "Pure",
                "-f",
                str(ROOT / "tools/isabelle_format/compare.ML"),
            ],
            cwd=ROOT,
            env=env,
            check=True,
            timeout=180,
        )
        for i, name in enumerate(paths):
            if (ROOT / name).read_bytes() != (directory / f"{i}.new").read_bytes():
                raise SystemExit(f"source changed during comparison: {name}")
    print(
        f"Compared {len(paths) - len(added)} tracked Isabelle sources against {revision}; checked {len(added)} new sources for lexical round-trip."
    )
    for name in added:
        print(f"New source (no baseline): {name}")


if __name__ == "__main__":
    main()
