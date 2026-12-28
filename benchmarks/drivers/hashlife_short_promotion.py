#!/usr/bin/env python3
"""Frozen, supervised CLI qualification for short pressure continuations."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import statistics
from python_process import check_output, run
import tempfile
import tomllib
from typing import Any, TextIO, cast

from . import hashlife_cutover as cutover
from . import hashlife_d4_cli_pressure as pressure
from . import hashlife_promotion as promotion

SHAPES = {
    "target-a": (1728, 128, 3, 32, "short-pressure"),
    "target-b": (1728, 192, 3, 32, "short-pressure"),
    "small": (512, 384, 3, 2048, "control"),
    "large": (1536, 1024, 3, 2048, "control"),
    "pressure": (1728, 1024, 2, 32, "control"),
}
ROLES = ("stock", "candidate", "stock-audit", "candidate-audit")


def build_specs(root: Path) -> dict[str, list[str]]:
    features = tomllib.loads((root / "Cargo.toml").read_text())["features"]
    raw_defaults: object = features["default"]
    if not isinstance(raw_defaults, list):
        raise ValueError("default must be an array")
    defaults = cast(list[str], raw_defaults)
    target = "bounded-stream-continuation"
    if type(defaults) is not list or defaults.count(target) != 1:
        raise ValueError(
            "default must directly include bounded-stream-continuation once"
        )
    if any(
        type(item) is not str or item.startswith("dep:") or "/" in item
        for item in defaults
    ):
        raise ValueError("unsupported default feature root")
    stock = [x for x in defaults if x != target]
    specs = {
        "stock": ["--no-default-features", "--features", ",".join(stock)],
        "candidate": [],
        "stock-audit": [
            "--no-default-features",
            "--features",
            ",".join([*stock, "future-memory-audit"]),
        ],
        "candidate-audit": ["--features", "future-memory-audit"],
    }
    closures: dict[str, set[str]] = {}
    for role, args in specs.items():
        cmd = [
            "cargo",
            "metadata",
            "--locked",
            "--offline",
            "--format-version",
            "1",
            *args,
        ]
        data: dict[str, Any] = json.loads(check_output(cmd, cwd=root, text=True))
        root_id = data["resolve"]["root"]
        roots = [n for n in data["resolve"]["nodes"] if n["id"] == root_id]
        if len(roots) != 1:
            raise ValueError("metadata missing unique root")
        closures[role] = set(roots[0]["features"]) - {"default"}
    if (
        closures["candidate"] - closures["stock"] != {target}
        or closures["stock"] - closures["candidate"]
    ):
        raise ValueError("stock and candidate differ by more than the target feature")
    audit_delta = closures["stock-audit"] - closures["stock"]
    if (
        "future-memory-audit" not in audit_delta
        or target in audit_delta
        or closures["stock"] - closures["stock-audit"]
        or closures["candidate"] - closures["candidate-audit"]
        or closures["candidate-audit"] - closures["candidate"] != audit_delta
        or closures["candidate-audit"] - closures["stock-audit"] != {target}
        or closures["stock-audit"] - closures["candidate-audit"]
    ):
        raise ValueError("audit arm feature closures differ")
    return specs


def build() -> None:
    """Build all arms and the watchdog from the same clean checkout."""
    revision = promotion.source_revision()
    for key in (
        "CARGO_TARGET_DIR",
        "RUSTFLAGS",
        "CARGO_ENCODED_RUSTFLAGS",
        "RUSTC_WRAPPER",
        "RUSTC_WORKSPACE_WRAPPER",
    ):
        if os.environ.get(key):
            raise ValueError(f"unset {key} before building registered artifacts")
    parent = cutover.ROOT / "target" / "short-continuation-v2"
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / revision
    if destination.exists():
        raise ValueError("versioned artifact directory already exists")
    staging = Path(tempfile.mkdtemp(prefix=".building-", dir=parent))
    artifacts: dict[str, str] = {}
    features = build_specs(cutover.ROOT)
    for role, feature in features.items():
        command = ["cargo", "build", "--locked", "--release", "--bin", "a_simple_life"]
        command += feature
        run(command, cwd=cutover.ROOT, check=True)
        binary = staging / role / "a_simple_life"
        binary.parent.mkdir()
        shutil.copy2(cutover.ROOT / "target" / "release" / "a_simple_life", binary)
        artifacts[role] = cutover.digest(binary)
    completed = run(
        [
            "cargo",
            "test",
            "--locked",
            "--test",
            "isabelle_watchdog",
            "--no-run",
            "--message-format=json",
        ],
        cwd=cutover.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    messages: list[dict[str, Any]] = [
        json.loads(line) for line in completed.stdout.splitlines()
    ]
    executables = [
        m["executable"]
        for m in messages
        if m.get("reason") == "compiler-artifact"
        and m.get("target", {}).get("name") == "isabelle_watchdog"
        and m.get("executable")
    ]
    if len(executables) != 1:
        raise ValueError("watchdog build did not produce exactly one executable")
    supervisor = staging / "supervisor" / "isabelle_watchdog"
    supervisor.parent.mkdir()
    shutil.copy2(executables[0], supervisor)
    if promotion.source_revision() != revision:
        raise ValueError("source changed during build")
    manifest = {
        "schemaVersion": 1,
        "revision": revision,
        "driverSha256": cutover.digest(Path(__file__)),
        "features": features,
        "artifacts": artifacts,
        "supervisorSha256": cutover.digest(supervisor),
        "rustc": check_output(["rustc", "-vV"], text=True),
        "cargo": check_output(["cargo", "--version"], text=True),
    }
    (staging / "build.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    staging.rename(destination)


def scalar_three(case: dict[str, Any]) -> set[tuple[int, int]]:
    """Independent literal Life reference for the two bounded random targets."""
    state = case["seed"]
    mask = (1 << 64) - 1
    live: set[tuple[int, int]] = set()
    width = case["width"] - (case["width"] + 2) // 3
    for y in range(case["height"]):
        for x in range(width):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = state
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
            z ^= z >> 31
            if (z >> 32) % 100 < 37:
                live.add((x, y))
    for _ in range(case["ticks"]):
        neighbors: Counter[tuple[int, int]] = Counter(
            (x + dx, y + dy)
            for x, y in live
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            if dx or dy
        )
        live = {
            cell
            for cell, count in neighbors.items()
            if count == 3 or (count == 2 and cell in live)
        }
    return live


def _read_xrle_body(
    body: str, ox: int, oy: int, width: int, height: int
) -> set[tuple[int, int]]:
    x = y = 0
    digits = ""
    cells: set[tuple[int, int]] = set()
    ended = False

    def advance_run(ch: str, run: int) -> None:
        nonlocal x, y, ended
        if ch in "bo":
            if y >= height or x + run > width:
                raise ValueError("XRLE run exceeds bounds")
            if ch == "o":
                cells.update((ox + x + i, oy + y) for i in range(run))
            x += run
        elif ch == "$":
            y += run
            x = 0
            if y >= height:
                raise ValueError("XRLE row exceeds bounds")
        elif ch == "!" and not digits:
            ended = True
        else:
            raise ValueError("invalid XRLE token")

    for ch in body:
        if ended:
            raise ValueError("trailing XRLE content")
        if ch.isascii() and ch.isdigit():
            digits += ch
            if len(digits) > 8:
                raise ValueError("XRLE run overflow")
            continue
        run = int(digits or "1")
        if run == 0:
            raise ValueError("zero XRLE run")
        advance_run(ch, run)
        digits = ""
    if not ended:
        raise ValueError("unterminated XRLE")
    return cells


def read_bounded_xrle(path: Path, generation: int) -> set[tuple[int, int]]:
    """Read the bounded XRLE emitted by this campaign; reject malformed data."""
    data = path.read_bytes()
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("XRLE exceeds the campaign limit")
    lines = data.decode("ascii").splitlines()
    if len(lines) < 3:
        raise ValueError("incomplete XRLE")
    origin = re.fullmatch(r"#CXRLE Pos=(-?\d+),(-?\d+) Gen=(\d+)", lines[0])
    header = re.fullmatch(r"x = (\d+), y = (\d+), rule = B3/S23", lines[1])
    if origin is None or header is None or int(origin[3]) != generation:
        raise ValueError("invalid XRLE header or generation")
    ox, oy = int(origin[1]), int(origin[2])
    width, height = int(header[1]), int(header[2])
    if width > 4096 or height > 4096 or width * height > 512_000:
        raise ValueError("XRLE dimensions exceed the campaign limit")
    body = "".join(lines[2:])
    return _read_xrle_body(body, ox, oy, width, height)


def case_list(value: Any) -> list[Any]:
    return cast(list[Any], value)


def validate_plan(plan: dict[str, Any]) -> None:
    if (
        set(plan) != {"schemaVersion", "cases"}
        or type(plan["schemaVersion"]) is not int
        or plan["schemaVersion"] != 1
    ):
        raise ValueError("invalid short-continuation plan")
    if type(plan["cases"]) is not list:
        raise ValueError("wrong case count")
    cases = case_list(plan["cases"])
    if len(cases) != len(SHAPES):
        raise ValueError("wrong case count")
    found: set[str] = set()
    seeds: set[int] = set()
    for raw_case in cases:
        if not isinstance(raw_case, dict):
            raise ValueError("invalid case")
        case = cast(dict[str, Any], raw_case)
        if set(case) != {
            "name",
            "width",
            "height",
            "ticks",
            "cap",
            "seed",
        }:
            raise ValueError("invalid case")
        name = case["name"]
        if not isinstance(name, str) or name not in SHAPES or name in found:
            raise ValueError("duplicate or unsupported case")
        if any(
            type(case[k]) is not int
            for k in ("width", "height", "ticks", "cap", "seed")
        ):
            raise ValueError("case values must be integers")
        if (case["width"], case["height"], case["ticks"], case["cap"]) != SHAPES[name][
            :4
        ]:
            raise ValueError("unregistered workload")
        seed = cast(int, case["seed"])
        if not 0 <= seed <= (1 << 64) - 1 or seed in seeds:
            raise ValueError("seeds must be distinct unsigned integers")
        seeds.add(seed)
        found.add(name)
    if found != set(SHAPES):
        raise ValueError("missing workload")


def checked_status(status: dict[str, Any]) -> tuple[int, int]:
    if (
        status.get("success") is not True
        or type(status.get("status")) is not int
        or status["status"] != 0
    ):
        raise ValueError("supervised command failed")
    elapsed = status.get("elapsedNanos")
    rss = status.get("observedChildPeakRssBytes")
    if type(elapsed) is not int or elapsed <= 0 or type(rss) is not int or rss <= 0:
        raise ValueError("missing supervised timing or RSS")
    return elapsed, rss


def _validate_window_receipt(
    window: dict[str, Any],
    audit: dict[str, Any],
    case: dict[str, Any],
    target: bool,
    candidate: bool,
) -> None:
    for key in (
        "stream_polls",
        "ordinary_polls",
        "engine_scoped_peak",
        "staging_peak",
        "gc_max_units",
        "sync_fallbacks",
        "join_restarts",
        "mark_restarts",
    ):
        if type(window.get(key)) is not int or window[key] < 0:
            raise ValueError("invalid window receipt")
    if (
        target
        and candidate
        and (
            window["stream_polls"] <= 0
            or window["ordinary_polls"] != 0
            or any(audit[k] != 0 for k in ("alloc", "alloc_zeroed", "realloc"))
        )
    ):
        raise ValueError("candidate target did not use allocation-free stream")
    if (
        target
        and candidate
        and (
            not 0 < window["gc_max_units"] <= 4096
            or any(
                window[k] != 0
                for k in ("sync_fallbacks", "join_restarts", "mark_restarts")
            )
        )
    ):
        raise ValueError("candidate target did not keep bounded collection")
    if target and (window["engine_scoped_peak"] == 0 or window["staging_peak"] == 0):
        raise ValueError("missing target memory accounting")
    if target and not candidate and window["ordinary_polls"] <= 0:
        raise ValueError("baseline target did not use ordinary dispatch")
    if any(
        window[key] > case["cap"] * 1024 * 1024
        for key in ("staging_peak", "engine_scoped_peak")
    ):
        raise ValueError("engine exceeded cap")


def audit_receipts(
    text: str, case: dict[str, Any], target: bool, candidate: bool
) -> dict[str, Any]:
    records = [
        json.loads(line.removeprefix("hashlife_receipt "))
        for line in text.splitlines()
        if line.startswith("hashlife_receipt ")
    ]
    if not all(isinstance(record, dict) for record in records):
        raise ValueError("invalid typed receipt")

    def unique(kind: str) -> dict[str, Any]:
        selected = [r for r in records if r.get("kind") == kind]
        if (
            len(selected) != 1
            or type(selected[0].get("version")) is not int
            or selected[0]["version"] != 1
        ):
            raise ValueError("missing or duplicate receipt")
        return cast(dict[str, Any], selected[0])

    audit, window = unique("advance_allocator"), unique("advance_window")
    targets = [
        r for r in records if r.get("kind") == "snapshot" and r.get("phase") == "target"
    ]
    if (
        len(targets) != 1
        or type(targets[0].get("version")) is not int
        or targets[0]["version"] != 1
        or type(targets[0].get("generation")) is not int
        or targets[0].get("generation") != case["ticks"]
        or type(targets[0].get("hard_bytes")) is not int
        or targets[0].get("hard_bytes") != case["cap"] * 1024 * 1024
    ):
        raise ValueError("wrong final generation or cap")
    if audit.get("valid") is not True or any(
        type(audit.get(k)) is not int or audit[k] < 0
        for k in ("alloc", "alloc_zeroed", "realloc")
    ):
        raise ValueError("invalid allocation audit")
    _validate_window_receipt(window, audit, case, target, candidate)
    return window


def register(plan_path: Path, supervisor: Path, output: Path) -> None:
    revision = promotion.source_revision()
    plan_path = plan_path.resolve(strict=True)
    plan = cast(dict[str, Any], json.loads(plan_path.read_text()))
    validate_plan(plan)
    root = (cutover.ROOT / "target" / "short-continuation-v2" / revision).resolve(
        strict=True
    )
    supervisor = supervisor.resolve(strict=True)
    if (
        supervisor != root / "supervisor" / "isabelle_watchdog"
        or not supervisor.is_file()
    ):
        raise ValueError("supervisor must be the versioned watchdog artifact")
    build_path = root / "build.json"
    if build_path.is_symlink() or not build_path.is_file():
        raise ValueError("missing build manifest")
    manifest = cast(dict[str, Any], json.loads(build_path.read_text()))
    if (
        type(manifest.get("schemaVersion")) is not int
        or manifest.get("schemaVersion") != 1
        or manifest.get("revision") != revision
        or manifest.get("features") != build_specs(cutover.ROOT)
        or manifest.get("driverSha256") != cutover.digest(Path(__file__))
        or manifest.get("supervisorSha256") != cutover.digest(supervisor)
    ):
        raise ValueError("build manifest differs from source or watchdog")
    artifacts: dict[str, dict[str, str]] = {}
    for role in ROLES:
        binary = (root / role / "a_simple_life").resolve(strict=True)
        if binary.parent != root / role or not binary.is_file():
            raise ValueError("invalid artifact path")
        artifacts[role] = {"path": str(binary), "sha256": cutover.digest(binary)}
    if manifest.get("artifacts") != {role: artifacts[role]["sha256"] for role in ROLES}:
        raise ValueError("build artifact digest differs from manifest")
    output = output.resolve()
    if not output.is_relative_to(root) or output.exists():
        raise ValueError("registration must be a new path under the versioned root")
    output.mkdir(parents=True)
    record = {
        "schemaVersion": 1,
        "revision": revision,
        "plan": str(plan_path),
        "planSha256": cutover.digest(plan_path),
        "buildSha256": cutover.digest(build_path),
        "driverSha256": cutover.digest(Path(__file__)),
        "policySha256": cutover.digest(Path(promotion.__file__)),
        "supervisor": str(supervisor),
        "supervisorSha256": cutover.digest(supervisor),
        "artifacts": artifacts,
        "trials": promotion.TRIALS,
        "warmups": promotion.WARMUPS,
        "pairs": promotion.PAIRS,
    }
    record["pressureDriverSha256"] = cutover.digest(Path(pressure.__file__))
    record["cutoverDriverSha256"] = cutover.digest(Path(cutover.__file__))
    (output / "registration.json").write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )


def verify(registration: Path) -> tuple[dict[str, Any], dict[str, Any], Path]:
    registration = registration.resolve(strict=True)
    record = cast(dict[str, Any], json.loads(registration.read_text()))
    revision = promotion.source_revision()
    if (
        type(record.get("schemaVersion")) is not int
        or record.get("schemaVersion") != 1
        or record.get("revision") != revision
        or any(
            type(record.get(key)) is not int for key in ("trials", "warmups", "pairs")
        )
        or (record.get("trials"), record.get("warmups"), record.get("pairs"))
        != (promotion.TRIALS, promotion.WARMUPS, promotion.PAIRS)
    ):
        raise ValueError("stale registration")
    root = (cutover.ROOT / "target" / "short-continuation-v2" / revision).resolve(
        strict=True
    )
    if not registration.is_relative_to(root):
        raise ValueError("registration outside versioned root")
    if (
        Path(record["supervisor"]).resolve(strict=True)
        != root / "supervisor" / "isabelle_watchdog"
    ):
        raise ValueError("supervisor moved")
    files = [
        (Path(record["plan"]), record["planSha256"]),
        (root / "build.json", record["buildSha256"]),
        (Path(__file__), record["driverSha256"]),
        (Path(promotion.__file__), record["policySha256"]),
        (Path(pressure.__file__), record["pressureDriverSha256"]),
        (Path(cutover.__file__), record["cutoverDriverSha256"]),
        (Path(record["supervisor"]), record["supervisorSha256"]),
    ]
    if set(record["artifacts"]) != set(ROLES):
        raise ValueError("missing artifact")
    for role in ROLES:
        artifact = record["artifacts"][role]
        binary = Path(artifact["path"]).resolve(strict=True)
        if binary != root / role / "a_simple_life":
            raise ValueError("artifact moved")
        files.append((binary, artifact["sha256"]))
    if any(cutover.digest(path) != expected for path, expected in files):
        raise ValueError("registered file changed")
    plan = cast(dict[str, Any], json.loads(Path(record["plan"]).read_text()))
    validate_plan(plan)
    return record, plan, root


def sample_arguments(case: dict[str, Any], result_file: Path) -> list[str]:
    return [
        "--headless",
        "--pattern",
        "random",
        "--width",
        str(case["width"]),
        "--height",
        str(case["height"]),
        "--seed",
        str(case["seed"]),
        "--target-generation",
        str(case["ticks"]),
        "--hashlife-memory-mib",
        str(case["cap"]),
        "--export-rle",
        str(result_file),
    ]


def checked_sample(
    directory: Path, role: str, case: dict[str, Any], record: dict[str, Any]
) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError("unknown measurement role")
    request_path = directory / "launch.json"
    status_path = directory / "supervised.status.json"
    stderr_path = directory / "supervised.stderr"
    result_file = directory / "result.rle"
    for path in (request_path, status_path, stderr_path, result_file):
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing or non-regular supervised output")
    request = cast(dict[str, Any], json.loads(request_path.read_text()))
    expected = {
        "program": record["artifacts"][role]["path"],
        "args": sample_arguments(case, result_file),
        "cwd": str(cutover.ROOT),
        "outputDirectory": str(directory),
        "timeoutMillis": 300_000,
        "stdoutLimit": 4 * 1024 * 1024,
        "programSha256": record["artifacts"][role]["sha256"],
    }
    if request != expected:
        raise ValueError("supervised launch differs from registration")
    elapsed, peak = checked_status(
        cast(dict[str, Any], json.loads(status_path.read_text()))
    )
    sample: dict[str, Any] = {
        "elapsed": elapsed,
        "rss": peak,
        "digest": cutover.digest(result_file),
        "requestSha256": cutover.digest(request_path),
        "statusSha256": cutover.digest(status_path),
        "stderrSha256": cutover.digest(stderr_path),
    }
    if role.endswith("-audit"):
        sample["window"] = audit_receipts(
            stderr_path.read_text(),
            case,
            SHAPES[case["name"]][4] == "short-pressure",
            role == "candidate-audit",
        )
    return sample


def _run_case_sample(
    case_raw: Path,
    ordinal: int,
    record: dict[str, Any],
    role: str,
    case: dict[str, Any],
    scalar: set[tuple[int, int]] | None,
    trial: int,
    pair: int,
) -> dict[str, Any]:
    directory = case_raw / str(ordinal)
    result_file = directory / "result.rle"
    artifact = record["artifacts"][role]
    if cutover.digest(Path(artifact["path"])) != artifact["sha256"]:
        raise ValueError("registered binary changed during measurement")
    old = os.environ.pop("ASL_AUDIT_HEADLESS_ADVANCE", None)
    if role.endswith("-audit"):
        os.environ["ASL_AUDIT_HEADLESS_ADVANCE"] = "1"
    try:
        pressure.supervise(
            Path(record["supervisor"]),
            Path(artifact["path"]),
            sample_arguments(case, result_file),
            directory,
            "json-v1",
        )
    finally:
        os.environ.pop("ASL_AUDIT_HEADLESS_ADVANCE", None)
        if old is not None:
            os.environ["ASL_AUDIT_HEADLESS_ADVANCE"] = old
    sample = checked_sample(directory, role, case, record)
    sample["ordinal"] = ordinal
    check_scalar = scalar is not None and trial == pair == 0 and role == "candidate"
    if check_scalar and read_bounded_xrle(result_file, case["ticks"]) != scalar:
        raise ValueError("candidate differs from independent scalar Life")
    return sample


def _run_case_pair(
    trial: int,
    pair: int,
    case_raw: Path,
    ordinal: int,
    record: dict[str, Any],
    case: dict[str, Any],
    scalar: set[tuple[int, int]] | None,
    selected: str,
    expected: str | None,
    log: TextIO,
) -> tuple[int, str | None]:
    groups = [
        [("baseline", "stock"), ("candidate", "candidate")],
        [("control_left", "stock"), ("control_right", "stock")],
        [
            ("baseline_audit", "stock-audit"),
            ("candidate_audit", "candidate-audit"),
        ],
    ]
    reverse = (trial + pair) % 2
    if reverse:
        groups[0], groups[1] = groups[1], groups[0]
    samples: dict[str, dict[str, Any]] = {}
    for group in groups:
        for label, role in reversed(group) if reverse else group:
            ordinal += 1
            sample = _run_case_sample(
                case_raw,
                ordinal,
                record,
                role,
                case,
                scalar,
                trial,
                pair,
            )
            samples[label] = sample
    digests = {s["digest"] for s in samples.values()}
    if len(digests) != 1 or (expected is not None and next(iter(digests)) != expected):
        raise ValueError("exact output mismatch")
    expected = next(iter(digests))
    baseline, candidate = (
        samples["baseline_audit"]["window"],
        samples["candidate_audit"]["window"],
    )
    if (
        candidate["engine_scoped_peak"]
        > baseline["engine_scoped_peak"] * promotion.MAX_OWNED_RATIO
        or candidate["staging_peak"]
        > baseline["staging_peak"] * promotion.MAX_OWNED_RATIO
    ):
        raise ValueError("owned or staged memory regression")
    log.write(
        json.dumps(
            {
                "trial": trial,
                "case": selected,
                "pair": pair,
                "samples": samples,
            },
            sort_keys=True,
        )
        + "\n"
    )
    log.flush()
    return ordinal, expected


def run_case(registration: Path, selected: str) -> None:
    record, plan, _ = verify(registration)
    if selected not in SHAPES:
        raise ValueError("unsupported case")
    case = next(c for c in plan["cases"] if c["name"] == selected)
    output = registration.resolve().parent
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError("invalid raw directory")
    case_raw = raw / selected
    case_raw.mkdir()
    scalar = scalar_three(case) if SHAPES[selected][4] == "short-pressure" else None
    expected: str | None = None
    ordinal = 0
    with (output / f"pairs-{selected}.jsonl").open("x") as log:
        for trial in range(promotion.TRIALS):
            verify(registration)
            for pair in range(promotion.WARMUPS + promotion.PAIRS):
                ordinal, expected = _run_case_pair(
                    trial,
                    pair,
                    case_raw,
                    ordinal,
                    record,
                    case,
                    scalar,
                    selected,
                    expected,
                    log,
                )
            print(f"{selected} trial {trial} complete", flush=True)


def _verify_stored_samples(
    samples: dict[str, Any],
    labels: dict[str, str],
    seen_ordinals: set[int],
    case_raw: Path,
    case: dict[str, Any],
    record: dict[str, Any],
    scalar: set[tuple[int, int]] | None,
    scalar_checked: bool,
) -> tuple[dict[str, dict[str, Any]], bool]:
    actual: dict[str, dict[str, Any]] = {}
    for label, role in labels.items():
        stored = samples[label]
        if not isinstance(stored, dict):
            raise ValueError("invalid sample ordinal")
        stored = cast(dict[str, Any], stored)
        if type(stored.get("ordinal")) is not int:
            raise ValueError("invalid sample ordinal")
        ordinal = cast(int, stored["ordinal"])
        if ordinal < 1 or ordinal in seen_ordinals:
            raise ValueError("duplicate sample ordinal")
        seen_ordinals.add(ordinal)
        directory = case_raw / str(ordinal)
        if directory.is_symlink() or not directory.is_dir():
            raise ValueError("missing or invalid sample directory")
        sample = checked_sample(directory, role, case, record)
        sample["ordinal"] = ordinal
        if sample != stored:
            raise ValueError("stored sample differs from supervised evidence")
        if scalar is not None and not scalar_checked and role == "candidate":
            if read_bounded_xrle(directory / "result.rle", case["ticks"]) != scalar:
                raise ValueError("candidate differs from independent scalar Life")
            scalar_checked = True
        actual[label] = sample
    return actual, scalar_checked


def _verify_pair_row(
    row: Any,
    name: str,
    case: dict[str, Any],
    case_raw: Path,
    record: dict[str, Any],
    labels: dict[str, str],
    seen_pairs: set[tuple[int, int]],
    seen_ordinals: set[int],
    scalar: set[tuple[int, int]] | None,
    scalar_checked: bool,
    exact: dict[str, str],
    trials: list[dict[str, dict[str, list[float]]]],
    rss: dict[str, list[float]],
) -> bool:
    if not isinstance(row, dict):
        raise ValueError("invalid pair row")
    row = cast(dict[str, Any], row)
    if set(row) != {
        "trial",
        "case",
        "pair",
        "samples",
    }:
        raise ValueError("invalid pair row")
    trial, pair = row["trial"], row["pair"]
    if (
        type(trial) is not int
        or trial not in range(promotion.TRIALS)
        or type(pair) is not int
        or pair not in range(promotion.WARMUPS + promotion.PAIRS)
        or row["case"] != name
        or (trial, pair) in seen_pairs
    ):
        raise ValueError("duplicate or invalid pair")
    seen_pairs.add((trial, pair))
    samples = row["samples"]
    if not isinstance(samples, dict):
        raise ValueError("missing sample roles")
    samples = cast(dict[str, Any], samples)
    if set(samples) != set(labels):
        raise ValueError("missing sample roles")
    actual, scalar_checked = _verify_stored_samples(
        samples,
        labels,
        seen_ordinals,
        case_raw,
        case,
        record,
        scalar,
        scalar_checked,
    )
    digests = {s["digest"] for s in actual.values()}
    if len(digests) != 1 or (name in exact and next(iter(digests)) != exact[name]):
        raise ValueError("exact output mismatch")
    exact[name] = next(iter(digests))
    baseline, candidate = (
        actual["baseline_audit"]["window"],
        actual["candidate_audit"]["window"],
    )
    if (
        candidate["engine_scoped_peak"]
        > baseline["engine_scoped_peak"] * promotion.MAX_OWNED_RATIO
        or candidate["staging_peak"]
        > baseline["staging_peak"] * promotion.MAX_OWNED_RATIO
    ):
        raise ValueError("owned or staged memory regression")
    if pair >= promotion.WARMUPS:
        trials[trial][name]["candidate"].append(
            actual["candidate"]["elapsed"] / actual["baseline"]["elapsed"]
        )
        trials[trial][name]["control"].append(
            actual["control_right"]["elapsed"] / actual["control_left"]["elapsed"]
        )
        rss[name].append(actual["candidate"]["rss"] / actual["baseline"]["rss"])
    return scalar_checked


def finish(registration: Path) -> None:
    record, plan, _ = verify(registration)
    output = registration.resolve().parent
    raw = output / "raw"
    if raw.is_symlink() or not raw.is_dir():
        raise ValueError("missing raw directory")
    labels = {
        "baseline": "stock",
        "candidate": "candidate",
        "control_left": "stock",
        "control_right": "stock",
        "baseline_audit": "stock-audit",
        "candidate_audit": "candidate-audit",
    }
    trials: list[dict[str, dict[str, list[float]]]] = [
        {case["name"]: {"candidate": [], "control": []} for case in plan["cases"]}
        for _ in range(promotion.TRIALS)
    ]
    rss: dict[str, list[float]] = {case["name"]: [] for case in plan["cases"]}
    exact: dict[str, str] = {}
    for case in plan["cases"]:
        verify(registration)
        name = case["name"]
        pair_file = output / f"pairs-{name}.jsonl"
        case_raw = raw / name
        if (
            pair_file.is_symlink()
            or not pair_file.is_file()
            or pair_file.stat().st_size > 16 * 1024 * 1024
            or case_raw.is_symlink()
            or not case_raw.is_dir()
        ):
            raise ValueError("missing or invalid case evidence")
        rows: list[Any] = [
            json.loads(line) for line in pair_file.read_text().splitlines()
        ]
        seen_pairs: set[tuple[int, int]] = set()
        seen_ordinals: set[int] = set()
        scalar = scalar_three(case) if SHAPES[name][4] == "short-pressure" else None
        scalar_checked = False
        for row in rows:
            scalar_checked = _verify_pair_row(
                row,
                name,
                case,
                case_raw,
                record,
                labels,
                seen_pairs,
                seen_ordinals,
                scalar,
                scalar_checked,
                exact,
                trials,
                rss,
            )
        count = promotion.TRIALS * (promotion.WARMUPS + promotion.PAIRS)
        if (
            len(seen_pairs) != count
            or seen_ordinals != set(range(1, count * len(labels) + 1))
            or (scalar is not None and not scalar_checked)
        ):
            raise ValueError("incomplete supervised case evidence")
    campaign: promotion.TimingCampaign = {
        "cases": [
            {"case": {"name": c["name"], "family": SHAPES[c["name"]][4]}}
            for c in plan["cases"]
        ],
        "targetFamily": "short-pressure",
    }
    timing = promotion.qualify_timing(campaign, trials)
    rss_medians = {name: statistics.median(values) for name, values in rss.items()}
    report = {
        "registrationSha256": cutover.digest(registration),
        "timing": timing,
        "rssMedianRatios": rss_medians,
        "rssGatePassed": all(
            value <= promotion.MAX_OWNED_RATIO for value in rss_medians.values()
        ),
        "exactDigests": exact,
    }
    report["timingAndMemoryQualified"] = timing["qualified"] and report["rssGatePassed"]
    report["defaultDecision"] = (
        "requires separate proof, cancellation, and platform evidence"
    )
    with (output / "report.json").open("x") as file:
        json.dump(report, file, indent=2, sort_keys=True)
        file.write("\n")
    if not report["timingAndMemoryQualified"]:
        raise ValueError("timing or RSS qualification failed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build")
    make_plan = sub.add_parser("plan")
    make_plan.add_argument("--output", type=Path, required=True)
    make_plan.add_argument("--seeds", type=int, nargs=5, required=True)
    reg = sub.add_parser("register")
    reg.add_argument("--plan", type=Path, required=True)
    reg.add_argument("--supervisor", type=Path, required=True)
    reg.add_argument("--output", type=Path, required=True)
    measure = sub.add_parser("run")
    measure.add_argument("--registration", type=Path, required=True)
    measure.add_argument("--case", choices=tuple(SHAPES), required=True)
    final = sub.add_parser("finish")
    final.add_argument("--registration", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "build":
        build()
    elif args.command == "plan":
        cases = [
            {
                "name": name,
                "width": shape[0],
                "height": shape[1],
                "ticks": shape[2],
                "cap": shape[3],
                "seed": seed,
            }
            for (name, shape), seed in zip(SHAPES.items(), args.seeds, strict=True)
        ]
        plan = {"schemaVersion": 1, "cases": cases}
        validate_plan(plan)
        with args.output.open("x") as file:
            json.dump(plan, file, indent=2, sort_keys=True)
            file.write("\n")
    elif args.command == "register":
        register(args.plan, args.supervisor, args.output)
    elif args.command == "run":
        run_case(args.registration, args.case)
    else:
        finish(args.registration)


if __name__ == "__main__":
    main()
