#!/usr/bin/env python3
"""Run preregistered paired cutover workloads with a fresh child per measurement."""

import argparse
from collections.abc import Mapping
import contextlib
import copy
import hashlib
import json
import os
import platform
import statistics
import subprocess

from python_process import run as process_run
import tempfile
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from .hashlife_cutover_pairs import (
    HoldoutPair,
    _check_holdout_modes,
    _check_holdout_platform,
    _check_holdout_pressure,
    _holdout_records,
    _holdout_registration_limits,
)
from .hashlife_cutover_validation import (
    D4Case as D4Case,
    D4Corpus as D4Corpus,
    FaqDemand as FaqDemand,
    H2_BASE_MASK as H2_BASE_MASK,
    H2Case as H2Case,
    H2Corpus as H2Corpus,
    H2Workload as H2Workload,
    KEYS as KEYS,
    MODES as MODES,
    object_map as object_map,
    aligned_session_lower as aligned_session_lower,
    control_overlay as control_overlay,
    d4_receipt as d4_receipt,
    d4_tile_orbit as d4_tile_orbit,
    faq_activity as faq_activity,
    h2_guard_masks as h2_guard_masks,
    validate_d4_corpus as validate_d4_corpus,
    validate_faq_corpus as validate_faq_corpus,
    validate_h2_targets as validate_h2_targets,
)

_object_map = object_map

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "benchmarks/fixtures/hashlife_cutover_v1.json"


class HoldoutModeResult(TypedDict):
    qualified: bool
    targetFamily: str
    familyMedianRatios: dict[str, float]
    sampledOwnedPeakRatioMax: float | None
    lifetimeCoverageComplete: bool
    rustPlusInlineUpperOverBaselineOwnedLowerMax: float | None
    errors: list[str]


class HoldoutResult(TypedDict):
    qualified: bool
    modes: dict[str, HoldoutModeResult]
    errors: list[str]
    limits: NotRequired[dict[str, float]]


class HoldoutCase(TypedDict):
    name: str
    family: str
    allocationHardLimitBytes: NotRequired[int]
    workload: NotRequired[dict[str, object]]


class HoldoutCorpus(TypedDict):
    warmups: int
    measuredPairs: int
    holdout: list[HoldoutCase]
    selection: NotRequired[list[HoldoutCase]]


class HoldoutRecord(TypedDict):
    name: str
    family: str
    mode: str
    pairs: list[HoldoutPair]


class HoldoutReport(TypedDict):
    split: str
    corpusSha256: str
    measuredPairs: int
    warmups: int
    modes: list[str]
    cases: list[HoldoutRecord]
    complete: bool
    unavailableCases: list[object]
    machine: NotRequired[str]
    platform: NotRequired[str]
    defaultCandidateMode: NotRequired[str | None]


class HoldoutRegistration(TypedDict):
    corpusSha256: str
    familyRatio: str
    targetTimingLimit: float
    otherTimingLimit: float
    ownedPeakLimit: float
    excludedWarmups: int
    measuredPairs: int
    targetFamily: dict[str, str]
    ownedPeakBoundScope: NotRequired[str]
    pressurePredicate: NotRequired[str]
    pressureHardLimitBytes: NotRequired[int]
    pressureFloorBytes: NotRequired[int]
    fixtureScope: NotRequired[str]
    defaultCandidateMode: NotRequired[str | None]
    defaultDispatchCounters: NotRequired[dict[str, str]]
    d4CorpusProfile: NotRequired[str]
    modes: NotRequired[list[str]]


class ProcessBenchmarkError(ValueError):
    pass


def artifact_workspace(path: Path | None) -> contextlib.AbstractContextManager[str]:
    if path is None:
        return tempfile.TemporaryDirectory(prefix="hashlife-cutover-")
    artifact_path = path.resolve()
    artifact_path.mkdir(parents=True, exist_ok=False)
    return contextlib.nullcontext(str(artifact_path))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _evaluate_holdout_mode(
    mode: str,
    targets: dict[str, str],
    registration: HoldoutRegistration,
    result: HoldoutResult,
    expected: dict[str, str],
    records: dict[tuple[str, str], HoldoutRecord],
    warmups: int,
    measured: int,
    default_mode: str | None,
    dispatch_checks: Mapping[str, str],
    expected_cases: dict[str, HoldoutCase],
    expected_limits: dict[str, int],
    solver_pressure: bool,
    engine_pressure: bool,
    logical_owned: bool,
    aligned_scope: bool,
    limits: dict[str, float],
) -> None:
    if mode not in targets or registration["targetFamily"][mode] != targets[mode]:
        raise ValueError("missing or changed preregistered target family")
    mode_result: HoldoutModeResult = {
        "qualified": False,
        "targetFamily": registration["targetFamily"][mode],
        "familyMedianRatios": {},
        "sampledOwnedPeakRatioMax": None,
        "lifetimeCoverageComplete": True,
        "rustPlusInlineUpperOverBaselineOwnedLowerMax": None,
        "errors": [],
    }
    result["modes"][mode] = mode_result
    problems = mode_result["errors"]
    families: dict[str, list[float]] = {}
    peaks: list[float] = []
    conservative_bounds: list[float] = []
    for name, family in expected.items():
        held_case = records.get((mode, name))
        if held_case is None:
            problems.append(f"missing case: {name}")
            continue
        pairs = held_case["pairs"]
        if len(pairs) != warmups + measured:
            problems.append(f"missing pairs: {name}")
            continue
        from .hashlife_cutover_pairs import evaluate_case_pairs

        ratios = evaluate_case_pairs(
            pairs,
            name,
            mode,
            family,
            warmups,
            default_mode,
            dispatch_checks,
            expected_cases[name],
            expected_limits[name],
            solver_pressure,
            engine_pressure,
            logical_owned,
            aligned_scope,
            mode_result,
            problems,
            peaks,
            conservative_bounds,
        )
        families.setdefault(family, []).append(statistics.median(ratios))
    for family, values in families.items():
        result_ratio = statistics.median(values)
        mode_result["familyMedianRatios"][family] = result_ratio
        limit = (
            limits["targetTimingLimit"]
            if family == mode_result["targetFamily"]
            else limits["otherTimingLimit"]
        )
        if result_ratio > limit:
            problems.append(f"timing limit exceeded: {family}")
    if mode_result["targetFamily"] not in families:
        problems.append("target family missing")
    if peaks:
        mode_result["sampledOwnedPeakRatioMax"] = max(peaks)
        if not logical_owned and max(peaks) > limits["ownedPeakLimit"]:
            problems.append("owned peak limit exceeded")
    else:
        problems.append("owned peak missing")
    if conservative_bounds:
        mode_result["rustPlusInlineUpperOverBaselineOwnedLowerMax"] = max(
            conservative_bounds
        )
        if max(conservative_bounds) > limits["ownedPeakLimit"]:
            problems.append("conservative owned peak bound exceeds limit")
    else:
        problems.append("conservative owned peak bound missing")
    mode_result["qualified"] = not problems
    mode_result["errors"] = list(dict.fromkeys(problems))


def evaluate_holdout(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    corpus: HoldoutCorpus,
    corpus_sha256: str,
) -> HoldoutResult:
    """Evaluate collected pairs without modifying their preregistered thresholds.

    Timing is from ordinary binaries. Separate instrumented runs supply a
    process-wide Rust requested-allocation upper plus an attested inline
    bound, compared with the larger of the baseline's retained and
    solver-scoped confirmed allocation lower bounds from that audit.
    """
    result: HoldoutResult = {"qualified": False, "modes": {}, "errors": []}
    errors = result["errors"]
    try:
        limits, warmups, measured = _holdout_registration_limits(
            report, registration, corpus, corpus_sha256
        )
        result["limits"] = limits
        memory_scope = registration.get("ownedPeakBoundScope")
        aligned_scope = (
            memory_scope == "faq-four-aligned-logical-heap-plus-accounted-inline"
        )
        logical_owned = memory_scope in (
            "interface8-logical-rust-heap-plus-engine-inline",
            "d4-joint-logical-rust-heap-plus-full-inline",
            "faq-four-aligned-logical-heap-plus-accounted-inline",
        )
        if (
            not logical_owned
            and memory_scope != "interface8-rust-heap-plus-engine-inline"
        ):
            errors.append("missing or unsupported owned peak bound scope")
        _check_holdout_platform(report, registration, errors)
        expected = {case["name"]: case["family"] for case in corpus["holdout"]}
        expected_cases = {case["name"]: case for case in corpus["holdout"]}
        expected_limits = {
            case["name"]: case.get("allocationHardLimitBytes", 896 * 1024 * 1024)
            for case in corpus["holdout"]
        }
        if len(expected) != len(corpus["holdout"]) or not expected:
            raise ValueError("empty or duplicate holdout cases")
        pressure_predicate, solver_pressure, engine_pressure, d4_profile = (
            _check_holdout_pressure(
                report, registration, expected, expected_limits, errors
            )
        )
        modes, default_mode, dispatch_checks = _check_holdout_modes(
            report,
            registration,
            corpus,
            expected,
            memory_scope,
            aligned_scope,
            pressure_predicate,
            d4_profile,
            errors,
        )
        records = _holdout_records(report, expected, modes)
        targets = {
            mode: (
                "warm"
                if mode in ("warm", "direct-canonical", "exhaustive-orientations")
                else "cold"
            )
            for mode in MODES
            if mode != "baseline"
        }
        targets["h2-guard"] = "h2-empty"
        targets["d4-joint"] = "d4-repeat"
        targets["faq-four"] = "faq-warm"
        for mode in modes:
            _evaluate_holdout_mode(
                mode,
                targets,
                registration,
                result,
                expected,
                records,
                warmups,
                measured,
                default_mode,
                dispatch_checks,
                expected_cases,
                expected_limits,
                solver_pressure,
                engine_pressure,
                logical_owned,
                aligned_scope,
                limits,
            )
        if report["complete"] is not True or report["unavailableCases"]:
            errors.append("collection incomplete")
        result["qualified"] = not errors and all(
            m["qualified"] for m in result["modes"].values()
        )
    except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as error:
        errors.append(f"invalid qualification evidence: {error}")
    return result


def evaluate_d4_selection(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    corpus: HoldoutCorpus,
    corpus_sha256: str,
) -> HoldoutResult:
    if report.get("split") != "selection":
        return {
            "qualified": False,
            "modes": {},
            "errors": ["selection report split mismatch"],
        }
    if "selection" not in corpus:
        raise ValueError("selection corpus is missing")
    selection = copy.deepcopy(report)
    selection["split"] = "holdout"
    selected_corpus = copy.deepcopy(corpus)
    selected_corpus["selection"], selected_corpus["holdout"] = (
        corpus["holdout"],
        corpus["selection"],
    )
    selected_registration = copy.deepcopy(registration)
    selected_registration["defaultDispatchCounters"] = {
        case["name"]: "authoritativeD4OrbitRecords"
        for case in corpus["selection"]
        if case["family"] == "d4-repeat"
    }
    return evaluate_holdout(
        selection, selected_registration, selected_corpus, corpus_sha256
    )


def evaluate_faq_selection(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    corpus: HoldoutCorpus,
    corpus_sha256: str,
) -> HoldoutResult:
    if report.get("split") != "selection":
        return {
            "qualified": False,
            "modes": {},
            "errors": ["selection report split mismatch"],
        }
    if "selection" not in corpus:
        raise ValueError("selection corpus is missing")
    selection = copy.deepcopy(report)
    selection["split"] = "holdout"
    selected_corpus = copy.deepcopy(corpus)
    selected_corpus["selection"], selected_corpus["holdout"] = (
        corpus["holdout"],
        corpus["selection"],
    )
    return evaluate_holdout(selection, registration, selected_corpus, corpus_sha256)


def run(
    supervisor: Path,
    binary: Path,
    case: Mapping[str, object],
    mode: str,
    directory: Path,
    ordinal: int,
    omit_controls: bool = False,
    audit_scope: str | None = None,
    faq_baseline: bool = False,
) -> dict[str, object]:
    request: dict[str, object] = {
        "schemaVersion": 1,
        "profile": "interface8",
        "case": dict(case),
        "warmPrefix": False,
    }
    if audit_scope is not None:
        request["allocationAuditScope"] = audit_scope
    if faq_baseline or not omit_controls:
        request["controls"] = control_overlay(mode, faq_baseline)
    workspace = directory / str(ordinal)
    workspace.mkdir()
    request_path = workspace / "request.json"
    report_path = workspace / "report.json"
    request_path.write_text(json.dumps(request, separators=(",", ":")))
    launch_request = workspace / "launch-request.json"
    launch_request.write_text(
        json.dumps(
            {
                "program": str(binary),
                "args": ["--request", str(request_path), "--report", str(report_path)],
                "cwd": str(ROOT),
                "outputDirectory": str(workspace),
                "timeoutMillis": 300_000,
                "stdoutLimit": 4 * 1024 * 1024,
            }
        )
    )
    command = [
        str(supervisor),
        "--exact",
        "supervise_requested_command",
        "--quiet",
        "--nocapture",
        "--test-threads=1",
    ]
    status = process_run(
        command,
        env=os.environ | {"ASL_WATCHDOG_REQUEST": str(launch_request)},
        stdout=subprocess.DEVNULL,
        check=False,
    ).returncode
    status_path = workspace / "supervised.status.json"
    if (
        status != 0
        or not status_path.is_file()
        or not json.loads(status_path.read_text())["success"]
    ):
        stderr_path = workspace / "supervised.stderr"
        stderr = (
            stderr_path.read_bytes()[-8192:].decode(errors="replace")
            if stderr_path.is_file()
            else ""
        )
        raise ProcessBenchmarkError(
            f"supervised benchmark failed for {case['name']} ({mode}): {stderr}"
        )
    if (
        report_path.is_symlink()
        or not report_path.is_file()
        or report_path.stat().st_size > 1024 * 1024
    ):
        raise ValueError("benchmark report is missing, non-regular or oversized")
    result = cast(dict[str, object], json.loads(report_path.read_text()))
    if result["requestSha256"] != digest(request_path):
        raise ValueError("child did not attest its request")
    if not result["zeroStartState"] or result["warmPrefixComplete"]:
        raise ValueError("unexpected child state")
    result["observedChildPeakRssBytes"] = json.loads(status_path.read_text()).get(
        "observedChildPeakRssBytes"
    )
    return result


class CliMeasurement(TypedDict):
    elapsedNanos: int
    exactDigest: str


class CliReading(TypedDict):
    measurement: CliMeasurement
    processId: int
    processNonce: str
    requestSha256: str


class CliPair(TypedDict):
    excluded: bool
    baselineFirst: bool
    baseline: CliReading
    candidate: CliReading
    baselineMemory: NotRequired[CliReading]
    candidateMemory: NotRequired[CliReading]


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--candidate-memory-binary", type=Path)
    parser.add_argument("--baseline-memory-binary", type=Path)
    parser.add_argument(
        "--supervisor",
        type=Path,
        required=True,
        help="built isabelle_watchdog test executable",
    )
    parser.add_argument(
        "--baseline-binary",
        type=Path,
        help="staged baseline executable without experimental controls",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--registration",
        type=Path,
        help="preregistered holdout limits for separate qualification",
    )
    parser.add_argument(
        "--selection-report", type=Path, help="sealed qualifying D4 selection report"
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        help="new directory to retain per-child raw artifacts",
    )
    parser.add_argument("--split", choices=["selection", "holdout"], required=True)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=[m for m in MODES if m != "baseline"],
        default=[
            m
            for m in MODES
            if m not in ("baseline", "h2-guard", "d4-joint", "faq-four")
        ],
    )
    parser.add_argument(
        "--default-mode",
        choices=[m for m in MODES if m != "baseline"],
        help="measure the indicated candidate using its compiled defaults",
    )
    return parser


def _collect_measurements(
    args: argparse.Namespace,
    case: Mapping[str, object],
    mode: str,
    supervisor: Path,
    baseline: Path,
    candidate: Path,
    directory: Path,
    order: tuple[str, str],
    ordinal: int,
    unavailable: list[dict[str, str]],
    memory: bool,
) -> tuple[int, dict[str, CliReading]]:
    readings: dict[str, CliReading] = {}
    for current in order:
        ordinal += 1
        executable = baseline if current == "baseline" else candidate
        try:
            readings[current] = cast(
                CliReading,
                run(
                    supervisor,
                    executable,
                    case,
                    current,
                    directory,
                    ordinal,
                    (
                        current == "baseline"
                        and (args.baseline_binary is not None or mode == "faq-four")
                    )
                    or current == args.default_mode,
                    "d4-joint-v1"
                    if mode == "d4-joint"
                    else ("faq-four-v1" if mode == "faq-four" else None),
                    faq_baseline=(mode == "faq-four" and current == "baseline"),
                ),
            )
        except ProcessBenchmarkError as error:
            unavailable.append(
                {
                    "name": cast(str, case["name"]),
                    "family": cast(str, case["family"]),
                    "mode": mode,
                    "failedProcess": f"{current}-memory" if memory else current,
                    "reason": str(error),
                }
            )
            if not memory:
                print(str(error).strip(), flush=True)
            break
    return ordinal, readings


def _remember_processes(
    readings: Mapping[str, CliReading], seen: set[tuple[int, str]]
) -> None:
    for reading in readings.values():
        identity = (reading["processId"], reading["processNonce"])
        if identity in seen:
            raise ValueError("child process identity reused")
        seen.add(identity)


def _verify_memory_readings(
    case: Mapping[str, object],
    audits: Mapping[str, CliReading],
    readings: Mapping[str, CliReading],
    seen: set[tuple[int, str]],
) -> None:
    for current, audit in audits.items():
        identity = (audit["processId"], audit["processNonce"])
        if identity in seen:
            raise ValueError("child process identity reused")
        seen.add(identity)
        if (
            audit["requestSha256"] != readings[current]["requestSha256"]
            or audit["measurement"]["exactDigest"]
            != readings[current]["measurement"]["exactDigest"]
        ):
            raise ValueError(f"memory audit mismatch for {case['name']} {current}")


def _collect_pairs(
    args: argparse.Namespace,
    case: Mapping[str, object],
    mode: str,
    warmups: int,
    measured_pairs: int,
    supervisor: Path,
    binary: Path,
    baseline_binary: Path,
    baseline_memory_binary: Path | None,
    candidate_memory_binary: Path | None,
    directory: Path,
    ordinal: int,
    unavailable: list[dict[str, str]],
    seen: set[tuple[int, str]],
) -> tuple[int, list[CliPair]]:
    pairs: list[CliPair] = []
    for iteration in range(warmups + measured_pairs):
        order = ("baseline", mode) if iteration % 2 == 0 else (mode, "baseline")
        ordinal, readings = _collect_measurements(
            args,
            case,
            mode,
            supervisor,
            baseline_binary,
            binary,
            directory,
            order,
            ordinal,
            unavailable,
            False,
        )
        if len(readings) != 2:
            break
        _remember_processes(readings, seen)
        if (
            readings["baseline"]["measurement"]["exactDigest"]
            != readings[mode]["measurement"]["exactDigest"]
        ):
            raise ValueError(f"digest mismatch for {case['name']} {mode}")
        audits: dict[str, CliReading] = {}
        if baseline_memory_binary is not None and candidate_memory_binary is not None:
            ordinal, audits = _collect_measurements(
                args,
                case,
                mode,
                supervisor,
                baseline_memory_binary,
                candidate_memory_binary,
                directory,
                order,
                ordinal,
                unavailable,
                True,
            )
            if len(audits) != 2:
                break
            _verify_memory_readings(case, audits, readings, seen)
        pair: CliPair = {
            "excluded": iteration < warmups,
            "baselineFirst": order[0] == "baseline",
            "baseline": readings["baseline"],
            "candidate": readings[mode],
        }
        if audits:
            pair["baselineMemory"] = audits["baseline"]
            pair["candidateMemory"] = audits[mode]
        pairs.append(pair)
    return ordinal, pairs


def _collect_benchmarks(
    args: argparse.Namespace,
    corpus: HoldoutCorpus,
    supervisor: Path,
    binary: Path,
    baseline_binary: Path,
    baseline_memory_binary: Path | None,
    candidate_memory_binary: Path | None,
    completed: list[dict[str, object]],
    unavailable: list[dict[str, str]],
) -> None:
    seen: set[tuple[int, str]] = set()
    with artifact_workspace(args.artifacts_dir) as temp:
        directory = Path(temp)
        ordinal = 0
        if args.split == "selection":
            if "selection" not in corpus:
                raise KeyError("selection")
            cases = corpus["selection"]
        else:
            cases = corpus["holdout"]
        for case in cases:
            for mode in args.modes:
                planned = corpus["warmups"] + corpus["measuredPairs"]
                ordinal, pairs = _collect_pairs(
                    args,
                    case,
                    mode,
                    corpus["warmups"],
                    corpus["measuredPairs"],
                    supervisor,
                    binary,
                    baseline_binary,
                    baseline_memory_binary,
                    candidate_memory_binary,
                    directory,
                    ordinal,
                    unavailable,
                    seen,
                )
                if len(pairs) != planned:
                    continue
                included = [pair for pair in pairs if not pair["excluded"]]
                ratios = [
                    pair["candidate"]["measurement"]["elapsedNanos"]
                    / pair["baseline"]["measurement"]["elapsedNanos"]
                    for pair in included
                ]
                completed.append(
                    {
                        "name": case["name"],
                        "family": case["family"],
                        "mode": mode,
                        "medianRatio": statistics.median(ratios),
                        "pairs": pairs,
                    }
                )
                print(
                    f"{case['name']} {mode} median={statistics.median(ratios):.4f}",
                    flush=True,
                )


def _preflight_inputs(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> tuple[Path, Path, Path, Path, HoldoutCorpus, Path | None, Path | None]:
    if args.default_mode is not None and args.default_mode not in args.modes:
        parser.error("default mode must be among the measured modes")
    if "d4-joint" in args.modes and (
        args.modes != ["d4-joint"]
        or args.default_mode != "d4-joint"
        or args.baseline_binary is None
    ):
        parser.error(
            "d4-joint requires a separate production baseline and candidate defaults"
        )
    binary = args.binary.resolve(strict=True)
    supervisor = args.supervisor.resolve(strict=True)
    baseline_binary = (
        args.baseline_binary.resolve(strict=True) if args.baseline_binary else binary
    )
    corpus_path = args.corpus.resolve(strict=True)
    corpus = json.loads(corpus_path.read_text())
    if "h2-guard" in args.modes:
        validate_h2_targets(corpus)
    if "faq-four" in args.modes:
        validate_faq_corpus(corpus)
    if "d4-joint" in args.modes:
        profile = (
            json.loads(args.registration.read_text()).get("d4CorpusProfile", "legacy")
            if args.registration
            else "legacy"
        )
        validate_d4_corpus(corpus, profile)
    if "d4-joint" in args.modes and (
        args.candidate_memory_binary is None or args.baseline_memory_binary is None
    ):
        parser.error("d4-joint requires separate timing and memory-audit binaries")
    if (
        "d4-joint" in args.modes
        and args.split == "holdout"
        and args.registration is None
    ):
        parser.error("d4-joint holdout requires preregistration")
    if "faq-four" in args.modes and (
        args.modes != ["faq-four"]
        or args.default_mode is not None
        or args.candidate_memory_binary is None
        or args.baseline_memory_binary is None
        or args.registration is None
    ):
        parser.error(
            "faq-four requires opt-in mode, separate memory audit and preregistration"
        )
    if (args.candidate_memory_binary is None) != (args.baseline_memory_binary is None):
        parser.error("both memory binaries are required together")
    candidate_memory_binary = (
        args.candidate_memory_binary.resolve(strict=True)
        if args.candidate_memory_binary
        else None
    )
    baseline_memory_binary = (
        args.baseline_memory_binary.resolve(strict=True)
        if args.baseline_memory_binary
        else None
    )
    if "faq-four" in args.modes and (
        candidate_memory_binary is None
        or baseline_memory_binary is None
        or digest(binary) != digest(baseline_binary)
        or digest(candidate_memory_binary) != digest(baseline_memory_binary)
    ):
        parser.error(
            "faq-four baseline and candidate binaries must match within each build"
        )
    return (
        binary,
        supervisor,
        baseline_binary,
        corpus_path,
        corpus,
        candidate_memory_binary,
        baseline_memory_binary,
    )


def _check_registered_inputs(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    baseline_memory_binary: Path | None,
    pins: dict[str, str],
    corpus: HoldoutCorpus,
    report: dict[str, object],
) -> None:
    if baseline_memory_binary and (args.split == "holdout" or "faq-four" in args.modes):
        if args.registration is None:
            parser.error("registered binary pins are required before memory holdout")
        registration = json.loads(args.registration.read_text())
        if (
            any(registration.get(key) != value for key, value in pins.items())
            or registration.get("modes") != args.modes
            or registration.get("defaultCandidateMode") != args.default_mode
        ):
            parser.error("preregistration pins or modes do not match current inputs")
    if (
        args.split == "holdout"
        and "d4-joint" in args.modes
        and args.selection_report is not None
    ):
        if args.registration is None:
            parser.error("D4 selection reference requires preregistration")
        selection_path = args.selection_report.resolve(strict=True)
        registration = json.loads(args.registration.read_text())
        selection_digest = digest(selection_path)
        if registration.get("selectionReportSha256") != selection_digest:
            parser.error("D4 selection report digest differs from preregistration")
        selection = json.loads(selection_path.read_text())
        selection_result = evaluate_d4_selection(
            selection, registration, corpus, pins["corpusSha256"]
        )
        if digest(selection_path) != selection_digest:
            parser.error("D4 selection report changed during validation")
        report["selectionReportSha256"] = selection_digest
        report["selectionQualification"] = selection_result


def main() -> int:
    parser = _argument_parser()
    args = parser.parse_args()
    (
        binary,
        supervisor,
        baseline_binary,
        corpus_path,
        corpus,
        candidate_memory_binary,
        baseline_memory_binary,
    ) = _preflight_inputs(parser, args)
    artifacts: dict[str, Path] = {
        "corpusSha256": corpus_path,
        "controllerSha256": Path(__file__).resolve(),
        "supervisorSha256": supervisor,
        "binarySha256": binary,
        "baselineBinarySha256": baseline_binary,
    }
    if baseline_memory_binary is not None and candidate_memory_binary is not None:
        artifacts["baselineMemoryBinarySha256"] = baseline_memory_binary
        artifacts["candidateMemoryBinarySha256"] = candidate_memory_binary
    pins = {key: digest(path) for key, path in artifacts.items()}
    completed: list[dict[str, object]] = []
    unavailable: list[dict[str, str]] = []
    report: dict[str, object] = {
        "schemaVersion": 1,
        **pins,
        "split": args.split,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "warmups": corpus["warmups"],
        "measuredPairs": corpus["measuredPairs"],
        "modes": args.modes,
        "defaultCandidateMode": args.default_mode,
        "cases": completed,
        "unavailableCases": unavailable,
    }
    registration_sha = (
        digest(args.registration) if args.registration is not None else None
    )
    if registration_sha is not None:
        report["registrationSha256"] = registration_sha
    _check_registered_inputs(parser, args, baseline_memory_binary, pins, corpus, report)
    _collect_benchmarks(
        args,
        corpus,
        supervisor,
        binary,
        baseline_binary,
        baseline_memory_binary,
        candidate_memory_binary,
        completed,
        unavailable,
    )
    report["complete"] = not unavailable
    for key, path in artifacts.items():
        report[key + "After"] = digest(path)
    report["holdoutQualification"] = None
    if args.registration is not None:
        if digest(args.registration) != registration_sha:
            raise ValueError("preregistration changed during collection")
        registration = json.loads(args.registration.read_text())
        collected = cast(HoldoutReport, report)
        if args.split == "selection" and args.modes == ["faq-four"]:
            report["selectionQualification"] = evaluate_faq_selection(
                collected, registration, corpus, digest(corpus_path)
            )
        else:
            report["holdoutQualification"] = evaluate_holdout(
                collected, registration, corpus, digest(corpus_path)
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as output:
        json.dump(report, output, indent=2)
        output.write("\n")
    return int(not report["complete"])


if __name__ == "__main__":
    raise SystemExit(main())
