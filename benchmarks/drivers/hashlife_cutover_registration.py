#!/usr/bin/env python3
"""Pin a local execution of a portable legacy cutover policy."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import platform
from python_process import check_output

from . import hashlife_cutover as cutover

PINS = {
    "baseline_binary": "baselineBinarySha256",
    "binary": "binarySha256",
    "baseline_memory_binary": "baselineMemoryBinarySha256",
    "candidate_memory_binary": "candidateMemoryBinarySha256",
    "supervisor": "supervisorSha256",
}


def register(
    policy_path: Path,
    corpus_path: Path,
    artifacts: Mapping[str, Path],
    output: Path,
    selection_report: Path | None = None,
) -> None:
    policy: dict[str, object] = json.loads(policy_path.read_text())
    if cutover.digest(corpus_path) != policy["corpusSha256"]:
        raise ValueError("corpus does not match the portable policy")
    overlap = set(policy) & set(PINS.values())
    if overlap:
        raise ValueError("start with a portable policy without executable pins")
    policy.update({key: cutover.digest(artifacts[name]) for name, key in PINS.items()})
    policy.update(
        controllerSha256=cutover.digest(Path(cutover.__file__)),
        preregisteredPlatform=platform.platform(),
        machine=platform.machine(),
        sourceRevision=check_output(
            ["git", "rev-parse", "HEAD"], cwd=cutover.ROOT, text=True
        ).strip(),
    )
    if selection_report is not None:
        policy["selectionReportSha256"] = cutover.digest(selection_report)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as result:
        json.dump(policy, result, indent=2)
        result.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection-report", type=Path)
    for name in PINS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    args = parser.parse_args()
    register(
        args.policy,
        args.corpus,
        {name: getattr(args, name) for name in PINS},
        args.output,
        args.selection_report,
    )


if __name__ == "__main__":
    main()
