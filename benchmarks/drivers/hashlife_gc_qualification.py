#!/usr/bin/env python3
"""Preregister and execute the bounded wide-soup GC pressure qualification.

This is a GC correctness gate, not a performance promotion by itself. The
candidate and supervisor are pinned at registration and executed afresh.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess

from python_process import run as process_run
from typing import cast

from . import hashlife_cutover as cutover
from . import hashlife_promotion as promotion

CAP = 33554432
FLOOR = 25165824
SLICE_LIMIT = 4096
POLICY = {
    "fixture": "wide-soup",
    "mode": "repeat",
    "capBytes": CAP,
    "minimumInitialBytes": FLOOR,
    "maxSliceUnits": SLICE_LIMIT,
    "timeoutMillis": 300000,
}
RECEIPT_KEYS = {
    "schema",
    "fixture",
    "mode",
    "capBytes",
    "retryCapBytes",
    "initialBytes",
    "peakBytes",
    "firstGeneration",
    "generation",
    "snapshotGeneration",
    "snapshotExact",
    "boardExact",
    "firstReuses",
    "secondReuses",
    "gcSlices",
    "maxSliceUnits",
    "allocations",
    "reservedStream",
}


def _number(value: object, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def validate_receipt(receipt: object) -> None:
    if not isinstance(receipt, dict):
        raise ValueError("invalid GC receipt")
    receipt = cast(dict[str, object], receipt)
    if set(receipt) != RECEIPT_KEYS:
        raise ValueError("missing or unexpected GC receipt fields")
    if (
        receipt["schema"] != "asl-gc-pressure-v2"
        or receipt["fixture"] != POLICY["fixture"]
        or receipt["mode"] != POLICY["mode"]
    ):
        raise ValueError("wrong GC fixture or receipt schema")
    cap = CAP
    for key in ("capBytes", "retryCapBytes"):
        if type(receipt[key]) is not int or receipt[key] != cap:
            raise ValueError("GC cap changed")
    initial, peak = receipt["initialBytes"], receipt["peakBytes"]
    if (
        type(initial) is not int
        or not _number(initial, FLOOR, cap)
        or not _number(peak, initial, cap)
    ):
        raise ValueError("pressure floor or memory cap not met")
    for key, expected in (
        ("firstGeneration", 1),
        ("generation", 2),
        ("snapshotGeneration", 2),
    ):
        if type(receipt[key]) is not int or receipt[key] != expected:
            raise ValueError("GC did not complete the required generations")
    if any(
        receipt[key] is not True
        for key in ("snapshotExact", "boardExact", "reservedStream")
    ):
        raise ValueError("GC result, snapshot or reservation failed")
    for key in ("firstReuses", "secondReuses", "gcSlices"):
        if not _number(receipt[key], 1, 2**64 - 1):
            raise ValueError("GC did not reclaim and make progress in both advances")
    if not _number(receipt["maxSliceUnits"], 1, SLICE_LIMIT):
        raise ValueError("GC slice budget exceeded")
    _verify_allocation_window(receipt["allocations"])


def _verify_allocation_window(allocations: object) -> None:
    if not isinstance(allocations, list):
        raise ValueError("invalid allocation counters")
    allocations = cast(list[object], allocations)
    if len(allocations) != 3 or any(
        type(value) is not int or value != 0 for value in allocations
    ):
        raise ValueError("allocation attempt during pressure window")


def _object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def read_receipt(path: Path) -> object:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 1048576:
        raise ValueError("missing or oversized supervised output")
    lines = path.read_text(encoding="utf-8").splitlines()
    nonempty = [line for line in lines if line.strip()]
    if not nonempty:
        raise ValueError("empty supervised output")
    if sum(line.lstrip().startswith("{") for line in nonempty) != 1:
        raise ValueError("ambiguous supervised output")
    receipt = json.loads(nonempty[-1], object_pairs_hook=_object)
    validate_receipt(receipt)
    return receipt


def _artifact(path: Path) -> dict[str, str]:
    if path.is_symlink() or not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("artifact must be a regular executable")
    return {"path": str(path.resolve(strict=True)), "sha256": cutover.digest(path)}


def register(args: argparse.Namespace) -> None:
    revision = promotion.source_revision()
    if args.candidate.name != "future_measure":
        raise ValueError("GC candidate must be future_measure")
    registration = {
        "schemaVersion": 1,
        "qualificationKind": "gc-pressure",
        "revision": revision,
        "binarySourceRevision": promotion.validate_binary_source(
            args.binary_source_revision
        ),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "policy": POLICY,
        "driverSha256": cutover.digest(Path(__file__)),
        "candidate": _artifact(args.candidate),
        "supervisor": _artifact(args.supervisor),
    }
    args.output.mkdir()
    promotion.write_json(args.output / "registration.json", registration)


def validate_registration(registration: dict[str, object]) -> tuple[Path, Path]:
    if (
        registration.get("schemaVersion") != 1
        or registration.get("qualificationKind") != "gc-pressure"
        or registration.get("policy") != POLICY
        or registration.get("driverSha256") != cutover.digest(Path(__file__))
        or registration.get("platform") != platform.platform()
        or registration.get("machine") != platform.machine()
        or registration.get("revision") != promotion.source_revision()
    ):
        raise ValueError("GC registration no longer matches policy, host or source")
    source = registration.get("binarySourceRevision")
    if (
        not isinstance(source, str)
        or promotion.validate_binary_source(source) != source
    ):
        raise ValueError("GC binary source changed")
    artifacts: list[Path] = []
    for name in ("candidate", "supervisor"):
        item = registration.get(name)
        if not isinstance(item, dict):
            raise ValueError("invalid artifact registration")
        item = cast(dict[str, object], item)
        raw_path = item.get("path")
        if not isinstance(raw_path, str):
            raise ValueError("invalid artifact path")
        path = Path(raw_path)
        if name == "candidate" and path.name != "future_measure":
            raise ValueError("GC candidate must be future_measure")
        if _artifact(path) != item:
            raise ValueError("GC artifact changed")
        artifacts.append(path)
    return artifacts[0], artifacts[1]


def run(args: argparse.Namespace) -> None:
    registration_path = args.registration.resolve(strict=True)
    registration_hash = cutover.digest(registration_path)
    raw_registration: object = json.loads(
        registration_path.read_text(encoding="utf-8"), object_pairs_hook=_object
    )
    if not isinstance(raw_registration, dict):
        raise ValueError("invalid GC registration")
    registration = cast(dict[str, object], raw_registration)
    candidate, supervisor = validate_registration(registration)
    workspace = registration_path.parent / "gc-pressure-run"
    workspace.mkdir()
    launch = workspace / "launch-request.json"
    promotion.write_json(
        launch,
        {
            "program": str(candidate),
            "programSha256": cutover.digest(candidate),
            "args": ["--gc-pressure-audit", "repeat", "--wide-soup"],
            "cwd": str(cutover.ROOT),
            "outputDirectory": str(workspace),
            "timeoutMillis": POLICY["timeoutMillis"],
            "stdoutLimit": 1048576,
        },
    )
    result = process_run(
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
        check=False,
    )
    status_path = workspace / "supervised.status.json"
    if result.returncode != 0 or status_path.is_symlink() or not status_path.is_file():
        raise ValueError("supervised GC run failed")
    raw_status: object = json.loads(
        status_path.read_text(encoding="utf-8"), object_pairs_hook=_object
    )
    if not isinstance(raw_status, dict):
        raise ValueError("invalid supervisor status")
    status = cast(dict[str, object], raw_status)
    exit_status = status.get("status")
    if (
        status.get("success") is not True
        or type(exit_status) is not int
        or exit_status != 0
    ):
        raise ValueError("supervised GC run failed")
    receipt_path = workspace / "supervised.stdout"
    receipt = read_receipt(receipt_path)
    if cutover.digest(registration_path) != registration_hash:
        raise ValueError("registration changed during GC run")
    validate_registration(registration)
    promotion.write_json(
        workspace / "gc-report.json",
        {
            "schemaVersion": 1,
            "qualificationKind": "gc-pressure",
            "gcGatePassed": True,
            "registrationSha256": registration_hash,
            "candidate": registration["candidate"],
            "binarySourceRevision": registration["binarySourceRevision"],
            "receipt": receipt,
            "stdoutSha256": cutover.digest(receipt_path),
            "statusSha256": cutover.digest(status_path),
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("register")
    create.add_argument("--candidate", type=Path, required=True)
    create.add_argument("--supervisor", type=Path, required=True)
    create.add_argument("--binary-source-revision", required=True)
    create.add_argument("--output", type=Path, required=True)
    create.set_defaults(action=register)
    measure = commands.add_parser("run")
    measure.add_argument("--registration", type=Path, required=True)
    measure.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
