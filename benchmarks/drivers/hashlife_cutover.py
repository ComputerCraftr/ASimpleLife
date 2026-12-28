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
import re
import statistics
import subprocess

from python_process import run as process_run
import tempfile
from pathlib import Path
from typing import NotRequired, TypedDict, cast

from .hashlife_cutover_pairs import HoldoutPair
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
        if report["split"] != "holdout":
            raise ValueError("qualification requires holdout")
        if (
            report["corpusSha256"] != corpus_sha256
            or registration["corpusSha256"] != corpus_sha256
        ):
            raise ValueError("corpus does not match registration and report")
        if (
            registration["familyRatio"]
            != "median of the per-case median paired timing ratios"
        ):
            raise ValueError("unsupported preregistered family ratio")
        limits = {
            key: registration[key]
            for key in ("targetTimingLimit", "otherTimingLimit", "ownedPeakLimit")
        }
        if limits != {
            "targetTimingLimit": 0.9,
            "otherTimingLimit": 1.05,
            "ownedPeakLimit": 1.05,
        }:
            raise ValueError("missing or changed preregistered limits")
        warmups, measured = (
            registration["excludedWarmups"],
            registration["measuredPairs"],
        )
        counts = (
            warmups,
            measured,
            report["warmups"],
            report["measuredPairs"],
            corpus["warmups"],
            corpus["measuredPairs"],
        )
        if (
            any(type(value) is not int for value in counts)
            or warmups != 1
            or measured != 7
            or report["warmups"] != warmups
            or report["measuredPairs"] != measured
            or corpus["warmups"] != warmups
            or corpus["measuredPairs"] != measured
        ):
            raise ValueError("missing or changed preregistered pair counts")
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
        platform_name = report.get("platform")
        if (
            report.get("machine") != "arm64"
            or not isinstance(platform_name, str)
            or not platform_name.startswith("macOS-")
            or "-arm64-" not in platform_name
        ):
            errors.append("registered platform requires macOS arm64")
        for key in (
            "baselineBinarySha256",
            "binarySha256",
            "baselineMemoryBinarySha256",
            "candidateMemoryBinarySha256",
            "controllerSha256",
            "supervisorSha256",
        ):
            pin = registration.get(key)
            observed = report.get(key)
            if (
                not isinstance(pin, str)
                or not re.fullmatch(r"[0-9a-f]{64}", pin)
                or pin != observed
                or report.get(key + "After") != pin
            ):
                errors.append(f"missing or mismatched registered binary pin: {key}")
        expected = {case["name"]: case["family"] for case in corpus["holdout"]}
        expected_cases = {case["name"]: case for case in corpus["holdout"]}
        expected_limits = {
            case["name"]: case.get("allocationHardLimitBytes", 896 * 1024 * 1024)
            for case in corpus["holdout"]
        }
        if len(expected) != len(corpus["holdout"]) or not expected:
            raise ValueError("empty or duplicate holdout cases")
        pressure_predicate = registration.get("pressurePredicate")
        solver_pressure = (
            pressure_predicate == "solver-owned-lower-bound-at-least-75-percent"
        )
        engine_pressure = (
            pressure_predicate == "engine-sampled-owned-highwater-at-least-75-percent"
        )
        d4_profile = registration.get("d4CorpusProfile", "legacy")
        pressure_limit = 33_554_432 if d4_profile == "native-32mib-v1" else 32_000_000
        if d4_profile == "native-32mib-v1" and (
            registration.get("pressureHardLimitBytes") != pressure_limit
            or registration.get("pressureFloorBytes") != 25_165_824
        ):
            errors.append("native D4 pressure registration changed")
        if "d4-joint" in report["modes"] and any(
            family == "near-pressure" and expected_limits[name] != pressure_limit
            for name, family in expected.items()
        ):
            errors.append("D4 pressure hard cap changed")
        if (
            "near-pressure" in expected.values()
            and not solver_pressure
            and not engine_pressure
            and pressure_predicate != "retained-high-water-at-least-75-percent"
        ):
            errors.append("missing or changed registered pressure predicate")
        modes = report["modes"]
        if aligned_scope and modes != ["faq-four"]:
            errors.append(
                "aligned session bound is restricted to the registered FAQ scope"
            )
        if "h2-guard" in modes:
            validate_h2_targets(cast(H2Corpus, corpus))
        if "d4-joint" in modes:
            validate_d4_corpus(cast(D4Corpus, corpus), d4_profile)
        if "faq-four" in modes:
            validate_faq_corpus(cast(D4Corpus, corpus))
            fixture_scope = registration.get("fixtureScope")
            scope_matches = fixture_scope == "faq-four-v3" and aligned_scope
            if (
                modes != ["faq-four"]
                or not scope_matches
                or pressure_predicate
                != "engine-sampled-owned-highwater-at-least-75-percent"
                or registration.get("pressureHardLimitBytes") != 33_554_432
                or registration.get("defaultCandidateMode") is not None
                or registration.get("baselineBinarySha256")
                != registration.get("binarySha256")
                or registration.get("baselineMemoryBinarySha256")
                != registration.get("candidateMemoryBinarySha256")
            ):
                errors.append(
                    "missing FAQ scope, memory bound or pressure registration"
                )
        if not modes or len(set(modes)) != len(modes):
            raise ValueError("missing or duplicate modes")
        if "d4-joint" in modes and (
            modes != ["d4-joint"]
            or registration.get("fixtureScope") != "d4-joint-v1"
            or memory_scope != "d4-joint-logical-rust-heap-plus-full-inline"
            or pressure_predicate
            != "engine-sampled-owned-highwater-at-least-75-percent"
        ):
            errors.append("missing D4 scope, memory bound or pressure registration")
        if registration.get("modes") != modes:
            errors.append("modes differ from registration")
        default_mode = registration.get("defaultCandidateMode")
        if default_mode != report.get("defaultCandidateMode"):
            errors.append("default candidate mode differs from registration")
        dispatch_checks = registration.get("defaultDispatchCounters", {})
        if default_mode is not None and (
            not dispatch_checks or any(name not in expected for name in dispatch_checks)
        ):
            errors.append("missing or invalid default dispatch checks")
        records: dict[tuple[str, str], HoldoutRecord] = {}
        for case in report["cases"]:
            case_key = (case["mode"], case["name"])
            if (
                case_key in records
                or case["mode"] not in modes
                or case["name"] not in expected
            ):
                raise ValueError("duplicate or unexpected case")
            if case["family"] != expected[case["name"]]:
                raise ValueError("case family mismatch")
            records[case_key] = case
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
            if (
                mode not in targets
                or registration["targetFamily"][mode] != targets[mode]
            ):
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


def main() -> int:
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
    args = parser.parse_args()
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
    seen_processes: set[tuple[int, str]] = set()
    with artifact_workspace(args.artifacts_dir) as temp:
        directory = Path(temp)
        ordinal = 0
        for case in corpus[args.split]:
            for mode in args.modes:
                pairs: list[CliPair] = []
                planned = corpus["warmups"] + corpus["measuredPairs"]
                for iteration in range(planned):
                    order = (
                        ("baseline", mode) if iteration % 2 == 0 else (mode, "baseline")
                    )
                    measurements: dict[str, CliReading] = {}
                    for current in order:
                        ordinal += 1
                        executable = (
                            baseline_binary if current == "baseline" else binary
                        )
                        try:
                            measurements[current] = cast(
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
                                        and (
                                            args.baseline_binary is not None
                                            or mode == "faq-four"
                                        )
                                    )
                                    or current == args.default_mode,
                                    "d4-joint-v1"
                                    if mode == "d4-joint"
                                    else (
                                        "faq-four-v1" if mode == "faq-four" else None
                                    ),
                                    faq_baseline=(
                                        mode == "faq-four" and current == "baseline"
                                    ),
                                ),
                            )
                        except ProcessBenchmarkError as error:
                            unavailable.append(
                                {
                                    "name": case["name"],
                                    "family": case["family"],
                                    "mode": mode,
                                    "failedProcess": current,
                                    "reason": str(error),
                                }
                            )
                            print(str(error).strip(), flush=True)
                            break
                    if len(measurements) != 2:
                        break
                    for measured in measurements.values():
                        identity = (measured["processId"], measured["processNonce"])
                        if identity in seen_processes:
                            raise ValueError("child process identity reused")
                        seen_processes.add(identity)
                    left = measurements["baseline"]["measurement"]
                    right = measurements[mode]["measurement"]
                    if left["exactDigest"] != right["exactDigest"]:
                        raise ValueError(f"digest mismatch for {case['name']} {mode}")
                    memory_measurements: dict[str, CliReading] = {}
                    if (
                        baseline_memory_binary is not None
                        and candidate_memory_binary is not None
                    ):
                        for current in order:
                            ordinal += 1
                            executable = (
                                baseline_memory_binary
                                if current == "baseline"
                                else candidate_memory_binary
                            )
                            try:
                                memory_measurements[current] = cast(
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
                                            and (
                                                args.baseline_binary is not None
                                                or mode == "faq-four"
                                            )
                                        )
                                        or current == args.default_mode,
                                        "d4-joint-v1"
                                        if mode == "d4-joint"
                                        else (
                                            "faq-four-v1"
                                            if mode == "faq-four"
                                            else None
                                        ),
                                        faq_baseline=(
                                            mode == "faq-four" and current == "baseline"
                                        ),
                                    ),
                                )
                            except ProcessBenchmarkError as error:
                                unavailable.append(
                                    {
                                        "name": case["name"],
                                        "family": case["family"],
                                        "mode": mode,
                                        "failedProcess": f"{current}-memory",
                                        "reason": str(error),
                                    }
                                )
                                break
                        if len(memory_measurements) != 2:
                            break
                        for current, audit in memory_measurements.items():
                            identity = (audit["processId"], audit["processNonce"])
                            if identity in seen_processes:
                                raise ValueError("child process identity reused")
                            seen_processes.add(identity)
                            if (
                                audit["requestSha256"]
                                != measurements[current]["requestSha256"]
                                or audit["measurement"]["exactDigest"]
                                != measurements[current]["measurement"]["exactDigest"]
                            ):
                                raise ValueError(
                                    f"memory audit mismatch for {case['name']} {current}"
                                )
                    pair: CliPair = {
                        "excluded": iteration < corpus["warmups"],
                        "baselineFirst": order[0] == "baseline",
                        "baseline": measurements["baseline"],
                        "candidate": measurements[mode],
                    }
                    if memory_measurements:
                        pair["baselineMemory"] = memory_measurements["baseline"]
                        pair["candidateMemory"] = memory_measurements[mode]
                    pairs.append(pair)
                if len(pairs) != planned:
                    continue
                included = [p for p in pairs if not p["excluded"]]
                ratios = [
                    p["candidate"]["measurement"]["elapsedNanos"]
                    / p["baseline"]["measurement"]["elapsedNanos"]
                    for p in included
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
