#!/usr/bin/env python3
"""Register and run the public-CLI pressure component of D4 split v3.

This receipt is only one component of qualification; it never promotes defaults.
"""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

from python_process import run as process_run
from collections.abc import Mapping, Sequence
from typing import NotRequired, TypedDict, cast

from . import hashlife_cutover as cutover
from . import hashlife_promotion as promotion
from . import hashlife_pressure_receipt as receipt

FLAT_TRACE = (
    "pressure_flat_answer",
    "pressure_compact_answer",
    "pressure_dense_active",
    "pressure_compact_active",
    "pressure_sharded_active",
    "pressure_result_reclaim",
    "resumable_gc",
    "compact_shape_index",
)


class PressurePlan(TypedDict):
    schemaVersion: int
    name: str
    seed: int
    width: int
    height: int
    targetGeneration: int
    candidateLimitMiB: int
    referenceLimitMiB: int
    minimumSampledOwnedBytes: int
    comparisonKind: NotRequired[str]


class Artifact(TypedDict):
    path: str
    sha256: str


class Registration(TypedDict):
    schemaVersion: int
    revision: str
    binarySourceRevision: str
    plan: str
    planSha256: str
    driverSha256: str
    artifacts: dict[str, Artifact]
    receiptFormat: NotRequired[str]
    receiptSha256: NotRequired[str]


class PressureResult(TypedDict):
    sampledOwnedPeakBytes: int
    gcRuns: int
    compacted: bool
    segmentCompacted: bool
    reused: bool


def validate_plan(plan: Mapping[str, object]) -> None:
    keys = {
        "schemaVersion",
        "name",
        "seed",
        "width",
        "height",
        "targetGeneration",
        "candidateLimitMiB",
        "referenceLimitMiB",
        "minimumSampledOwnedBytes",
    }
    if set(plan) not in (keys, keys | {"comparisonKind"}) or plan["schemaVersion"] != 3:
        raise ValueError("invalid split pressure plan")
    if "comparisonKind" in plan and plan["comparisonKind"] not in tuple(
        promotion.D4_PROFILES
    ):
        raise ValueError("invalid joint comparison kind")
    seed = plan["seed"]
    reference_limit = plan["referenceLimitMiB"]
    if (
        type(seed) is not int
        or not 0 <= seed < 2**64
        or any(
            type(plan[k]) is not int
            or not isinstance(plan[k], int)
            or cast(int, plan[k]) <= 0
            for k in ("width", "height", "targetGeneration", "referenceLimitMiB")
        )
        or plan["candidateLimitMiB"] != 32
        or not isinstance(reference_limit, int)
        or reference_limit <= 32
        or plan["minimumSampledOwnedBytes"] != 24 * 1024 * 1024
    ):
        raise ValueError("invalid split pressure limits or fixture")


def trace_fields(line: str) -> dict[str, str]:
    """Read the legacy diagnostic protocol until the CLI exposes typed receipts.

    Debug-valued segment fields may contain spaces. Duplicate or empty keys
    cannot be interpreted safely as qualification evidence.
    """
    label, separator, fields = line.strip().partition(" ")
    if not separator or not label.startswith("hashlife_"):
        raise ValueError("malformed HashLife trace")
    matches = list(re.finditer(r"(?:^|\s)([a-z_]+)=", fields))
    if not matches or matches[0].start() != 0:
        raise ValueError("malformed HashLife trace fields")
    result: dict[str, str] = {}
    for index, match in enumerate(matches):
        key = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(fields)
        value = fields[match.end() : end].strip()
        if key in result or not value:
            raise ValueError("duplicate or empty HashLife trace field")
        result[key] = value
    return result


def segment_compacted(lines: Sequence[str]) -> bool:
    denied = None
    for line in lines:
        if not line.startswith("hashlife_segment "):
            continue
        event = trace_fields(line)
        if event.get("phase") == "denied":
            denied = event
        elif event.get("phase") == "reclaimed":
            if (
                denied is not None
                and event.get("gc_reason") == "compacted"
                and event.get("generation") == denied.get("generation")
                and event.get("start") == denied.get("start")
                and int(event["gc_runs_total"]) > int(denied["gc_runs_total"])
                and int(event["nodes"]) < int(denied["nodes"])
            ):
                return True
            denied = None
        else:
            denied = None
    return False


def check_candidate(stderr: str, generation: int) -> PressureResult:
    lines = stderr.splitlines()
    memory = [
        trace_fields(line)
        for line in lines
        if line.startswith("hashlife_memory phase=target ")
    ]
    gc = [
        trace_fields(line)
        for line in lines
        if line.startswith("hashlife_reclamation phase=target ")
    ]
    reuse = [
        trace_fields(line)
        for line in lines
        if line.startswith("hashlife_reuse phase=target ")
    ]
    if len(memory) != 1 or len(gc) != 1 or len(reuse) > 1:
        raise ValueError("missing or ambiguous target memory/reclamation trace")
    m, g = memory[0], gc[0]
    if (
        int(m["generation"]) != generation
        or int(m["hard_bytes"]) != 32 * 1024 * 1024
        or not 24 * 1024 * 1024 <= int(m["sampled_peak_bytes"]) <= int(m["hard_bytes"])
        or int(g["gc_runs"]) <= 0
    ):
        raise ValueError("candidate did not complete under required pressure")
    compact = int(g["nodes_before_compact"]) > int(g["nodes_after_compact"])
    segment_compact = segment_compacted(lines)
    reused = len(reuse) == 1 and int(reuse[0]["reclaimed_slot_reuses"]) > 0
    if not (compact or segment_compact or reused):
        raise ValueError("no physical reclaimed-node or reused-slot witness")
    return {
        "sampledOwnedPeakBytes": int(m["sampled_peak_bytes"]),
        "gcRuns": int(g["gc_runs"]),
        "compacted": compact,
        "segmentCompacted": segment_compact,
        "reused": reused,
    }


def check_profile(
    stderr: str,
    enabled: bool,
    backoff: bool | None = None,
    task_reuse: bool | None = None,
    flat: bool | None = None,
    compact_node: bool = False,
) -> None:
    lines = [
        trace_fields(line)
        for line in stderr.splitlines()
        if line.startswith("hashlife_d4 phase=target ")
    ]
    if len(lines) != 1 or lines[0].get("authoritative") != str(enabled).lower():
        raise ValueError("public CLI did not use the registered D4 path")
    if (
        backoff is not None
        and lines[0].get("pressure_jump_backoff") != str(backoff).lower()
    ):
        raise ValueError("public CLI did not use the registered backoff path")
    if (
        task_reuse is not None
        and lines[0].get("pressure_reuse_tasks") != str(task_reuse).lower()
    ):
        raise ValueError("public CLI did not use the registered task reuse path")
    if flat is not None and (
        any(lines[0].get(key) != str(flat).lower() for key in FLAT_TRACE)
        or lines[0].get("compact_node_index") != str(compact_node).lower()
        or lines[0].get("compact_transform_index") != "false"
    ):
        raise ValueError("public CLI did not use the registered flat-answer profile")


def check_registered_profile(stderr: str, plan: PressurePlan, candidate: bool) -> None:
    profile = promotion.d4_profile(plan)
    check_profile(
        stderr,
        candidate,
        None if profile.backoff is None else candidate and profile.backoff,
        None if profile.reuse is None else candidate and profile.reuse,
        None if profile.flat is None else candidate and profile.flat,
        candidate and profile.compact_node,
    )


def check_typed_candidate(stderr: str, generation: int) -> PressureResult:
    records = receipt.parse(stderr)
    target = receipt.target(records)
    if (
        target["generation"] != generation
        or target["hard_bytes"] != 32 * 1024 * 1024
        or not 24 * 1024 * 1024 <= target["sampled_peak_bytes"] <= target["hard_bytes"]
        or target["gc_runs"] <= 0
    ):
        raise ValueError("candidate did not complete under required pressure")
    compact = target["nodes_before_compact"] > target["nodes_after_compact"]
    segment = receipt.segment_compacted(records)
    reused = target["reuse_available"] and target["reclaimed_slot_reuses"] > 0
    if not (compact or segment or reused):
        raise ValueError("no physical reclaimed-node or reused-slot witness")
    return {
        "sampledOwnedPeakBytes": target["sampled_peak_bytes"],
        "gcRuns": target["gc_runs"],
        "compacted": compact,
        "segmentCompacted": segment,
        "reused": reused,
    }


def check_typed_profile(stderr: str, plan: PressurePlan, candidate: bool) -> None:
    target = receipt.target(receipt.parse(stderr))
    profile = promotion.d4_profile(plan)
    expected: dict[str, bool | None] = {
        "authoritative": candidate,
        "pressure_jump_backoff": None
        if profile.backoff is None
        else candidate and profile.backoff,
        "pressure_reuse_tasks": None
        if profile.reuse is None
        else candidate and profile.reuse,
    }
    if profile.flat is not None:
        expected.update({name: candidate and profile.flat for name in FLAT_TRACE})
        expected["compact_node_index"] = candidate and profile.compact_node
        expected["compact_transform_index"] = False
    if any(
        value is not None and target[name] is not value
        for name, value in expected.items()
    ):
        raise ValueError("public CLI did not use the registered typed profile")


def registered_receipt_format(registration: Mapping[str, object]) -> str:
    version = registration.get("schemaVersion")
    if type(version) is int and version == 3:
        if "receiptFormat" in registration or "receiptSha256" in registration:
            raise ValueError("legacy pressure registration has receipt fields")
        return "legacy-v1"
    if (
        type(version) is int
        and version == 4
        and registration.get("receiptFormat") == "json-v1"
        and registration.get("receiptSha256") == cutover.digest(Path(receipt.__file__))
    ):
        return "json-v1"
    raise ValueError("unsupported pressure receipt registration")


def staged_variant(expected: Path, revision: str, kind: str) -> Path:
    if kind not in promotion.STAGED_VARIANTS:
        raise ValueError("unsupported separately staged candidate")
    path = expected / revision / "candidate" / kind / "a_simple_life"
    if path.resolve() != path:
        raise ValueError("candidate variant path contains a symlink")
    return path


def supervise(
    supervisor: Path,
    binary: Path,
    argv: list[str],
    directory: Path,
    receipt_format: str = "legacy-v1",
) -> str:
    directory.mkdir()
    request = directory / "launch.json"
    request.write_text(
        json.dumps(
            {
                "program": str(binary),
                "args": argv,
                "cwd": str(cutover.ROOT),
                "outputDirectory": str(directory),
                "timeoutMillis": 300000,
                "stdoutLimit": 4 * 1024 * 1024,
                "programSha256": cutover.digest(binary),
            }
        )
    )
    env = os.environ.copy()
    env.pop("ASL_TRACE_HASHLIFE_MEMORY", None)
    env.pop("ASL_TRACE_HASHLIFE_RECEIPT", None)
    env["ASL_WATCHDOG_REQUEST"] = str(request)
    if receipt_format == "legacy-v1":
        env["ASL_TRACE_HASHLIFE_MEMORY"] = "1"
    elif receipt_format == "json-v1":
        env["ASL_TRACE_HASHLIFE_RECEIPT"] = "1"
    else:
        raise ValueError("unsupported pressure receipt format")
    status = process_run(
        [
            str(supervisor),
            "--exact",
            "supervise_requested_command",
            "--quiet",
            "--nocapture",
            "--test-threads=1",
        ],
        env=env,
        check=False,
        stdout=subprocess.DEVNULL,
    ).returncode
    record = json.loads((directory / "supervised.status.json").read_text())
    if status or not record["success"]:
        raise ValueError("public CLI pressure process failed or timed out")
    return (directory / "supervised.stderr").read_text()


def register(args: argparse.Namespace) -> None:
    plan_path = args.plan.resolve(strict=True)
    plan = cast(PressurePlan, json.loads(plan_path.read_text()))
    validate_plan(plan)
    artifacts = {
        name: cast(Path, getattr(args, name)).resolve(strict=True)
        for name in ("candidate", "reference", "supervisor")
    }
    revision = promotion.source_revision()
    binary_revision = promotion.validate_binary_source(args.binary_source_revision)
    expected = cutover.ROOT / "target" / "d4-split-v3"
    for name in ("candidate", "reference"):
        allowed = {
            (expected / name / "a_simple_life").resolve(),
            (expected / binary_revision / name / "a_simple_life").resolve(),
        }
        if (
            name == "candidate"
            and (kind := plan.get("comparisonKind")) in promotion.STAGED_VARIANTS
        ):
            allowed.add(staged_variant(expected, binary_revision, kind))
        if artifacts[name] not in allowed:
            raise ValueError(
                "public CLI executable is outside its approved staged path"
            )
    if artifacts["candidate"] == artifacts["reference"]:
        raise ValueError("candidate and independent reference must be distinct")
    args.output.mkdir()
    promotion.write_json(
        args.output / "registration.json",
        {
            "schemaVersion": 4 if args.receipt_format == "json-v1" else 3,
            **(
                {
                    "receiptFormat": "json-v1",
                    "receiptSha256": cutover.digest(Path(receipt.__file__)),
                }
                if args.receipt_format == "json-v1"
                else {}
            ),
            "revision": revision,
            "binarySourceRevision": binary_revision,
            "plan": str(plan_path),
            "planSha256": cutover.digest(plan_path),
            "driverSha256": cutover.digest(Path(__file__)),
            "artifacts": {
                name: {"path": str(path), "sha256": cutover.digest(path)}
                for name, path in artifacts.items()
            },
        },
    )


def run(args: argparse.Namespace) -> None:
    reg_path = args.registration.resolve(strict=True)
    reg = cast(Registration, json.loads(reg_path.read_text()))
    reg_hash = cutover.digest(reg_path)
    if promotion.source_revision() != reg["revision"]:
        raise ValueError("registered source differs")
    receipt_format = registered_receipt_format(reg)
    promotion.validate_binary_source(reg["binarySourceRevision"])
    plan_path = Path(reg["plan"])
    if (
        cutover.digest(plan_path) != reg["planSha256"]
        or cutover.digest(Path(__file__)) != reg["driverSha256"]
    ):
        raise ValueError("registered pressure plan or driver changed")
    plan = cast(PressurePlan, json.loads(plan_path.read_text()))
    validate_plan(plan)
    paths = {k: Path(v["path"]) for k, v in reg["artifacts"].items()}
    if any(cutover.digest(paths[k]) != reg["artifacts"][k]["sha256"] for k in paths):
        raise ValueError("registered pressure executable changed")
    out = reg_path.parent
    work = cutover.ROOT / "target" / "d4-split-cli-pressure" / reg_hash
    work.mkdir(parents=True, exist_ok=False)
    common = [
        "--headless",
        "--pattern",
        "random",
        "--width",
        str(plan["width"]),
        "--height",
        str(plan["height"]),
        "--seed",
        str(plan["seed"]),
        "--target-generation",
        str(plan["targetGeneration"]),
    ]
    files = {
        name: (work / (name + ".rle")).resolve()
        for name in ("candidate", "reference", "reloaded")
    }
    for path in files.values():
        if path.exists():
            raise ValueError("refusing to overwrite a checkpoint")
    stderr = supervise(
        paths["supervisor"],
        paths["candidate"],
        common
        + ["--hashlife-memory-mib", "32", "--export-rle", str(files["candidate"])],
        work / "candidate",
        receipt_format,
    )
    pressure = (
        check_typed_candidate(stderr, plan["targetGeneration"])
        if receipt_format == "json-v1"
        else check_candidate(stderr, plan["targetGeneration"])
    )
    (check_typed_profile if receipt_format == "json-v1" else check_registered_profile)(
        stderr, plan, True
    )
    reference_stderr = supervise(
        paths["supervisor"],
        paths["reference"],
        common
        + [
            "--hashlife-memory-mib",
            str(plan["referenceLimitMiB"]),
            "--export-rle",
            str(files["reference"]),
        ],
        work / "reference",
        receipt_format,
    )
    (check_typed_profile if receipt_format == "json-v1" else check_registered_profile)(
        reference_stderr, plan, False
    )
    supervise(
        paths["supervisor"],
        paths["candidate"],
        [
            "--headless",
            "--load",
            str(files["candidate"]),
            "--hashlife-memory-mib",
            str(plan["referenceLimitMiB"]),
            "--export-rle",
            str(files["reloaded"]),
        ],
        work / "reload",
        receipt_format,
    )
    digests = {name: cutover.digest(path) for name, path in files.items()}
    if len(set(digests.values())) != 1:
        raise ValueError("public checkpoint differs from reference or reload")
    if cutover.digest(reg_path) != reg_hash:
        raise ValueError("registration changed during run")
    for name in (
        "candidate",
        "reference",
        "reload",
        "candidate.rle",
        "reference.rle",
        "reloaded.rle",
    ):
        source = work / name
        if source.is_dir():
            shutil.copytree(source, out / name)
        else:
            shutil.copyfile(source, out / name)
    promotion.write_json(
        out / "pressure-report.json",
        {
            "schemaVersion": 3,
            "registrationSha256": reg_hash,
            "pressure": pressure,
            "checkpointSha256": digests["candidate"],
            "passed": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("register")
    create.add_argument("--plan", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--binary-source-revision", required=True)
    create.add_argument(
        "--receipt-format", choices=("legacy-v1", "json-v1"), default="json-v1"
    )
    for name in ("candidate", "reference", "supervisor"):
        create.add_argument("--" + name, type=Path, required=True)
    create.set_defaults(action=register)
    measure = commands.add_parser("run")
    measure.add_argument("--registration", type=Path, required=True)
    measure.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
