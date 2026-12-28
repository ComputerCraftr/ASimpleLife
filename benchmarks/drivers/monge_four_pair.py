#!/usr/bin/env python3
"""Paired public four-tick requests; use a release build without audit features.

Build `future_measure` with `experimental-future` and use the repository's
`isabelle_watchdog` test executable as supervisor. The measurement includes
source acquisition and the solve; whole-request wall time also includes the
independent literal check and supervisor startup. This is a diagnostic, not a
default-promotion gate.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

from python_process import run
import tempfile
import time
from typing import Any, TypedDict

ROOT = Path(__file__).resolve().parents[2]


class Result(TypedDict):
    elapsedNanos: int
    wallNanos: int
    digest: str
    receipt: dict[str, Any]


class Record(Result):
    pair: int
    certified: bool


def request_for(certified: bool) -> dict[str, object]:
    live = [0, 8, 13, 21, 22, 23, 27, 31, 35, 37, 43, 56, 60, 76]
    words = [0] * 4
    for index in live:
        x, y = 3 + index % 9, 3 + index // 9
        words[(y // 8) * 2 + x // 8] |= 1 << ((y % 8) * 8 + x % 8)
    return {
        "schemaVersion": 1,
        "profile": "interface8",
        "warmPrefix": False,
        "case": {
            "name": "monge-four-pair",
            "family": "experimental",
            "seed": 0,
            "workload": {
                "kind": "monge-four-tick",
                "words": words,
                "frame": 0,
                "seam": [0, 1, 2, 3, 4, 5],
                "marks": [[6, 7], [8, 7]],
                "weights": [3, 5],
                "rows": [1, 0, 2, 3] if certified else [0, 1, 2, 3],
                "columns": [1, 3, 2, 0] if certified else [0, 1, 2, 3],
                "work_budget": 10000,
            },
        },
        "controls": {
            "warmHit": False,
            "packedParent": False,
            "separator": False,
            "separatorCandidate": False,
            "directCanonical": False,
            "exhaustiveOrientations": False,
            "h2EmptyGuard": False,
            "mongeMarked": True,
        },
    }


def run_one(
    binary: Path, supervisor: Path, directory: Path, ordinal: int, certified: bool
) -> Result:
    work = directory / str(ordinal)
    work.mkdir()
    request = work / "request.json"
    report = work / "report.json"
    request.write_text(json.dumps(request_for(certified), separators=(",", ":")))
    launch = work / "launch.json"
    launch.write_text(
        json.dumps(
            {
                "program": str(binary),
                "args": ["--request", str(request), "--report", str(report)],
                "cwd": str(ROOT),
                "outputDirectory": str(work),
                "timeoutMillis": 30000,
                "stdoutLimit": 4 * 1024 * 1024,
            }
        )
    )
    start = time.monotonic_ns()
    run(
        [
            str(supervisor),
            "--exact",
            "supervise_requested_command",
            "--quiet",
            "--nocapture",
            "--test-threads=1",
        ],
        env=os.environ | {"ASL_WATCHDOG_REQUEST": str(launch)},
        stdout=subprocess.DEVNULL,
        check=True,
        timeout=40,
    )
    wall = time.monotonic_ns() - start
    status = json.loads((work / "supervised.status.json").read_text())
    value = json.loads(report.read_text())
    if (
        not status["success"]
        or not value["zeroStartState"]
        or value["warmPrefixComplete"]
    ):
        raise ValueError("supervision or fresh-session check failed")
    expected_hash = hashlib.sha256(request.read_bytes()).hexdigest()
    if value["requestSha256"] != expected_hash:
        raise ValueError("request attestation mismatch")
    measurement = value["measurement"]
    receipt = measurement["work"]["mongeFourTick"]
    if (
        receipt["optimized"] != certified
        or receipt["factorFallback"] == certified
        or receipt["witnesses"] != 0x9EEDBEBA
        or receipt["cost"] != 0
    ):
        raise ValueError("wrong guarded path or witness result")
    return {
        "elapsedNanos": measurement["elapsedNanos"],
        "wallNanos": wall,
        "digest": measurement["exactDigest"],
        "receipt": receipt,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--supervisor", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=9)
    args = parser.parse_args()
    if not 2 <= args.pairs <= 100:
        parser.error("--pairs must be between 2 and 100")
    binary, supervisor = (
        args.binary.resolve(strict=True),
        args.supervisor.resolve(strict=True),
    )
    if binary.name != "future_measure":
        parser.error(
            "--binary must be the uninstrumented future_measure release binary"
        )
    target = ROOT / "target"
    target.mkdir(exist_ok=True)
    records: list[Record] = []
    with tempfile.TemporaryDirectory(prefix="monge-four-pair-", dir=target) as temp:
        workspace = Path(temp).resolve()
        ordinal = 0
        for pair in range(args.pairs + 1):
            order = (True, False) if pair % 2 == 0 else (False, True)
            for certified in order:
                ordinal += 1
                result = run_one(binary, supervisor, workspace, ordinal, certified)
                records.append({"pair": pair, "certified": certified, **result})
    if len({record["digest"] for record in records}) != 1:
        raise ValueError("the two orders returned different exact results")
    measured = [record for record in records if record["pair"] != 0]
    output = {
        "binarySha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "excludedWarmupPairs": 1,
        "measuredPairs": args.pairs,
        "records": records,
        "medianElapsedNanos": {
            str(certified).lower(): statistics.median(
                row["elapsedNanos"] for row in measured if row["certified"] == certified
            )
            for certified in (True, False)
        },
    }
    with args.output.open("x") as file:
        json.dump(output, file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
