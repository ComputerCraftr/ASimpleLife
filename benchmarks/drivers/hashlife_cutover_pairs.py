"""Pair-level checks for the frozen HashLife holdout evaluator."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

from .hashlife_cutover_validation import (
    D4Corpus,
    H2Corpus,
    validate_d4_corpus,
    validate_faq_corpus,
    validate_h2_targets,
)

if TYPE_CHECKING:
    from .hashlife_promotion import Campaign, Sample, WorkloadCase
    from .hashlife_cutover import (
        HoldoutModeResult,
        HoldoutCorpus,
        HoldoutReport,
        HoldoutRegistration,
        HoldoutRecord,
    )


class HoldoutMemory(TypedDict):
    lifetimeCoverageComplete: bool
    sampledOwnedPeakBytes: int


class HoldoutMeasurement(TypedDict):
    exactDigest: str
    elapsedNanos: float
    memoryEvidence: HoldoutMemory
    profile: NotRequired[str]


class HoldoutSample(TypedDict):
    measurement: HoldoutMeasurement
    trackedMemoryLimitBytes: int
    observedRetainedHighWaterBytes: int
    requestSha256: NotRequired[str]
    allocationAuditScope: NotRequired[str]
    processRustAllocationPeakUpperBoundBytes: NotRequired[int]
    processRustLogicalPeakUpperBoundBytes: NotRequired[int]
    engineAccountedInlineUpperBoundBytes: NotRequired[int]
    solverLogicalAllocationPeakLowerBoundBytes: NotRequired[int]


class HoldoutPair(TypedDict):
    excluded: bool
    baselineFirst: bool
    baseline: HoldoutSample
    candidate: HoldoutSample
    baselineMemory: NotRequired[object]
    candidateMemory: NotRequired[object]


def _holdout_registration_limits(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    corpus: HoldoutCorpus,
    corpus_sha256: str,
) -> tuple[dict[str, float], int, int]:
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
    return limits, warmups, measured


def _check_holdout_platform(
    report: HoldoutReport, registration: HoldoutRegistration, errors: list[str]
) -> None:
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


def _check_holdout_pressure(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    expected: dict[str, str],
    expected_limits: dict[str, int],
    errors: list[str],
) -> tuple[str | None, bool, bool, str]:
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
    return pressure_predicate, solver_pressure, engine_pressure, d4_profile


def _check_holdout_modes(
    report: HoldoutReport,
    registration: HoldoutRegistration,
    corpus: HoldoutCorpus,
    expected: dict[str, str],
    memory_scope: str | None,
    aligned_scope: bool,
    pressure_predicate: str | None,
    d4_profile: str,
    errors: list[str],
) -> tuple[list[str], str | None, dict[str, str]]:
    modes = report["modes"]
    if aligned_scope and modes != ["faq-four"]:
        errors.append("aligned session bound is restricted to the registered FAQ scope")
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
            errors.append("missing FAQ scope, memory bound or pressure registration")
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("missing or duplicate modes")
    if "d4-joint" in modes and (
        modes != ["d4-joint"]
        or registration.get("fixtureScope") != "d4-joint-v1"
        or memory_scope != "d4-joint-logical-rust-heap-plus-full-inline"
        or pressure_predicate != "engine-sampled-owned-highwater-at-least-75-percent"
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
    return modes, default_mode, dispatch_checks


def _holdout_records(
    report: HoldoutReport, expected: dict[str, str], modes: list[str]
) -> dict[tuple[str, str], HoldoutRecord]:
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
    return records


def _check_audits(
    pair: HoldoutPair,
    name: str,
    mode: str,
    family: str,
    left: HoldoutSample,
    right: HoldoutSample,
    expected_case: Mapping[str, object],
    expected_limit: int,
    solver_pressure: bool,
    engine_pressure: bool,
    logical_owned: bool,
    aligned_scope: bool,
    problems: list[str],
    conservative_bounds: list[float],
) -> None:
    from .hashlife_cutover import aligned_session_lower, d4_receipt, faq_activity

    audit_left = pair.get("baselineMemory")
    audit_right = pair.get("candidateMemory")
    if not isinstance(audit_left, dict) or not isinstance(audit_right, dict):
        problems.append(f"missing separate memory audit: {name}")
    else:
        audit_left = cast(HoldoutSample, audit_left)
        audit_right = cast(HoldoutSample, audit_right)
        for audit, timed in ((audit_left, left), (audit_right, right)):
            sampled = (
                audit.get("measurement", {})
                .get("memoryEvidence", {})
                .get("sampledOwnedPeakBytes")
            )

            def check_faq_audit() -> None:
                if mode == "faq-four" and (
                    audit.get("allocationAuditScope") != "faq-four-v1"
                    or audit.get("measurement", {}).get("profile") != "interface8"
                    or any(
                        d4_receipt(audit.get("measurement", {})).get(key) is not True
                        for key in (
                            "h2EmptyGuardEnabled",
                            "packedParentEnabled",
                            "separatorEnabled",
                        )
                    )
                ):
                    problems.append(f"FAQ audit scope not attested: {name}")
                if mode == "faq-four" and family in (
                    "faq-cold",
                    "faq-warm",
                    "near-pressure",
                ):
                    if not faq_activity(audit, expected_case, timed is right):
                        problems.append(
                            f"FAQ audit execution or memo activity not attested: {name}"
                        )

            check_faq_audit()

            def check_d4_audit() -> None:
                if mode == "d4-joint":
                    audit_measurement = audit.get("measurement", {})
                    am = d4_receipt(audit_measurement)
                    expected_enabled = timed is right
                    if (
                        audit.get("allocationAuditScope") != "d4-joint-v1"
                        or audit_measurement.get("profile") != "interface8"
                        or am.get("authoritativeD4Enabled") is not expected_enabled
                        or any(
                            am.get(key) is not True
                            for key in (
                                "h2EmptyGuardEnabled",
                                "packedParentEnabled",
                                "separatorEnabled",
                            )
                        )
                    ):
                        problems.append(f"D4 audit mode not attested: {name}")
                    if expected_enabled and family == "d4-repeat":
                        for key in (
                            "authoritativeD4OrbitRecords",
                            "authoritativeD4Transforms",
                        ):
                            if type(am.get(key)) is not int or am[key] <= 0:
                                problems.append(
                                    f"D4 audit activity missing: {name}: {key}"
                                )
                    if family == "near-pressure":
                        runs = am.get("gcRuns")
                        slices = am.get("gcEngineSliceCount")
                        maximum = am.get("gcEngineSliceMaxUnits")
                        if (
                            type(runs) is not int
                            or runs <= 0
                            or type(slices) is not int
                            or slices <= 0
                            or type(maximum) is not int
                            or not 0 < maximum <= 4096
                        ):
                            problems.append(f"D4 audit sliced GC missing: {name}")

            check_d4_audit()
            request_hash = timed.get("requestSha256")
            if (
                not isinstance(request_hash, str)
                or not re.fullmatch(r"[0-9a-f]{64}", request_hash)
                or audit.get("requestSha256") != request_hash
                or audit.get("measurement", {}).get("exactDigest")
                != timed["measurement"]["exactDigest"]
            ):
                problems.append(f"memory audit request or digest mismatch: {name}")
            alimit = audit.get("trackedMemoryLimitBytes")
            aretained = audit.get("observedRetainedHighWaterBytes")
            upper = audit.get("processRustAllocationPeakUpperBoundBytes")
            inline = audit.get("engineAccountedInlineUpperBoundBytes")
            solver_lower = audit.get("solverLogicalAllocationPeakLowerBoundBytes")
            logical_upper = audit.get("processRustLogicalPeakUpperBoundBytes")

            def check_audit_bounds() -> None:
                nonlocal sampled
                if (
                    type(alimit) is not int
                    or alimit != expected_limit
                    or type(aretained) is not int
                    or aretained <= 0
                    or aretained > alimit
                    or type(upper) is not int
                    or upper <= 0
                    or type(inline) is not int
                    or inline <= 0
                    or type(solver_lower) is not int
                    or not 0 < solver_lower <= upper
                    or upper + inline < aretained
                    or upper + inline > alimit
                ):
                    problems.append(f"invalid memory audit bounds or cap: {name}")
                if logical_owned and (
                    type(logical_upper) is not int
                    or type(upper) is not int
                    or type(solver_lower) is not int
                    or type(inline) is not int
                    or type(aretained) is not int
                    or not solver_lower <= logical_upper <= upper
                    or logical_upper + inline < aretained
                ):
                    problems.append(f"invalid logical memory audit bounds: {name}")
                if mode in ("d4-joint", "faq-four"):
                    sampled = (
                        audit.get("measurement", {})
                        .get("memoryEvidence", {})
                        .get("sampledOwnedPeakBytes")
                    )
                    timed_sampled = (
                        timed.get("measurement", {})
                        .get("memoryEvidence", {})
                        .get("sampledOwnedPeakBytes")
                    )
                    if (
                        type(sampled) is not int
                        or type(alimit) is not int
                        or not 0 < sampled <= alimit
                        or type(logical_upper) is not int
                        or type(inline) is not int
                        or sampled > logical_upper + inline
                        or type(timed_sampled) is not int
                        or timed_sampled > logical_upper + inline
                    ):
                        problems.append(f"invalid D4 audit owned sample: {name}")
                if family == "near-pressure":
                    audit_lower = (
                        max(aretained, sampled)
                        if engine_pressure
                        and type(aretained) is int
                        and type(sampled) is int
                        else aretained
                    )
                    if (
                        solver_pressure
                        and type(aretained) is int
                        and type(solver_lower) is int
                    ):
                        audit_lower = max(aretained, solver_lower)
                    if (
                        type(audit_lower) is not int
                        or type(alimit) is not int
                        or audit_lower * 4 < alimit * 3
                    ):
                        problems.append(
                            f"memory audit pressure predicate failed: {name}"
                        )

            check_audit_bounds()

        def record_conservative_bound() -> None:
            upper_field = (
                "processRustLogicalPeakUpperBoundBytes"
                if logical_owned
                else "processRustAllocationPeakUpperBoundBytes"
            )
            upper_value = audit_right.get(upper_field)
            inline = audit_right.get("engineAccountedInlineUpperBoundBytes")
            retained_lower = audit_left.get("observedRetainedHighWaterBytes")
            solver_lower = audit_left.get("solverLogicalAllocationPeakLowerBoundBytes")
            if (
                type(upper_value) is int
                and upper_value > 0
                and type(inline) is int
                and inline > 0
                and type(retained_lower) is int
                and retained_lower > 0
                and type(solver_lower) is int
                and solver_lower > 0
            ):
                lower = max(retained_lower, solver_lower)
                if aligned_scope:
                    aligned = aligned_session_lower(audit_left, expected_case)
                    needs_aligned = cast(
                        Mapping[str, object], expected_case["workload"]
                    )["kind"] in ("faq-four-tick", "d4-session")
                    if needs_aligned and aligned is None:
                        problems.append(f"missing aligned session lower bound: {name}")
                    if aligned is not None:
                        lower = max(lower, aligned)
                conservative_bounds.append((upper_value + inline) / lower)

        record_conservative_bound()


def evaluate_case_pairs(
    pairs: list[HoldoutPair],
    name: str,
    mode: str,
    family: str,
    warmups: int,
    default_mode: str | None,
    dispatch_checks: Mapping[str, str],
    expected_case: Mapping[str, object],
    expected_limit: int,
    solver_pressure: bool,
    engine_pressure: bool,
    logical_owned: bool,
    aligned_scope: bool,
    mode_result: HoldoutModeResult,
    problems: list[str],
    peaks: list[float],
    conservative_bounds: list[float],
) -> list[float]:
    from .hashlife_cutover import d4_receipt, faq_activity

    ratios: list[float] = []
    for index, pair in enumerate(pairs):
        if (
            type(pair["excluded"]) is not bool
            or type(pair["baselineFirst"]) is not bool
            or pair["excluded"] != (index < warmups)
            or pair["baselineFirst"] != (index % 2 == 0)
        ):
            raise ValueError(f"bad pair order/exclusion: {name}")
        left, right = pair["baseline"], pair["candidate"]
        lm, rm = left["measurement"], right["measurement"]
        if not lm["exactDigest"] or lm["exactDigest"] != rm["exactDigest"]:
            raise ValueError(f"digest mismatch: {name}")

        def check_faq_timing() -> None:
            if mode == "faq-four" and any(
                sample.get("allocationAuditScope") != "faq-four-v1"
                or sample.get("measurement", {}).get("profile") != "interface8"
                or any(
                    d4_receipt(sample.get("measurement", {})).get(key) is not True
                    for key in (
                        "h2EmptyGuardEnabled",
                        "packedParentEnabled",
                        "separatorEnabled",
                    )
                )
                for sample in (left, right)
            ):
                problems.append(f"FAQ timing scope not attested: {name}")
            if mode == "faq-four" and family in (
                "faq-cold",
                "faq-warm",
                "near-pressure",
            ):
                if not faq_activity(left, expected_case, False) or not faq_activity(
                    right, expected_case, True
                ):
                    problems.append(
                        f"FAQ execution or memo activity not attested: {name}"
                    )

        check_faq_timing()

        def check_d4_timing() -> None:
            if mode == "d4-joint":
                for sample, enabled in ((left, False), (right, True)):
                    measurement = sample.get("measurement", {})
                    dm = d4_receipt(measurement)
                    if (
                        sample.get("allocationAuditScope") != "d4-joint-v1"
                        or measurement.get("profile") != "interface8"
                        or any(
                            dm.get(key) is not True
                            for key in (
                                "h2EmptyGuardEnabled",
                                "packedParentEnabled",
                                "separatorEnabled",
                            )
                        )
                        or dm.get("authoritativeD4Enabled") is not enabled
                    ):
                        problems.append(
                            f"D4 mode or production defaults not attested: {name}"
                        )
                    if family == "near-pressure":
                        runs = dm.get("gcRuns")
                        slices = dm.get("gcEngineSliceCount")
                        maximum = dm.get("gcEngineSliceMaxUnits")
                        if (
                            type(runs) is not int
                            or runs <= 0
                            or type(slices) is not int
                            or slices <= 0
                            or type(maximum) is not int
                            or not 0 < maximum <= 4096
                        ):
                            problems.append(f"sliced GC not attested: {name}")

                def check_d4_repeat() -> None:
                    if family == "d4-repeat":
                        for key in (
                            "authoritativeD4OrbitRecords",
                            "authoritativeD4Transforms",
                        ):
                            if (
                                type(d4_receipt(rm).get(key)) is not int
                                or d4_receipt(rm)[key] <= 0
                            ):
                                problems.append(
                                    f"D4 target activity missing: {name}: {key}"
                                )

                check_d4_repeat()

        check_d4_timing()

        def check_dispatch() -> None:
            if mode == "h2-guard" and family == "h2-empty":
                for counter in (
                    "h2EmptyGuardAttempts",
                    "h2EmptyGuardHits",
                    "h2EmptyGuardShapeChecks",
                ):
                    value = rm.get(counter)
                    if type(value) is not int or value <= 0:
                        problems.append(f"H2 guard activity missing: {name}: {counter}")
                for counter in ("h2EmptyGuardWaveHits", "h2TableBuilds"):
                    value = rm.get(counter)
                    if type(value) is not int or value < 0:
                        problems.append(f"H2 guard counter missing: {name}: {counter}")
                if rm.get("h2TableBuilds") != 0:
                    problems.append(f"H2 target built a table: {name}")
            if mode == default_mode and name in dispatch_checks:
                dispatches = (
                    d4_receipt(rm).get(dispatch_checks[name])
                    if mode == "d4-joint"
                    else rm.get(dispatch_checks[name])
                )
                if type(dispatches) is not int or dispatches <= 0:
                    problems.append(f"default dispatch not observed: {name}")

        check_dispatch()

        def check_timed_memory() -> None:
            for sample in (left, right):
                limit = sample["trackedMemoryLimitBytes"]
                retained = sample["observedRetainedHighWaterBytes"]
                if (
                    type(limit) is not int
                    or type(retained) is not int
                    or type(expected_limit) is not int
                    or limit != expected_limit
                    or retained < 0
                    or retained > limit
                ):
                    problems.append(f"unproved tracked memory limit: {name}")
            left_memory, right_memory = lm["memoryEvidence"], rm["memoryEvidence"]
            if (
                left_memory["lifetimeCoverageComplete"] is not True
                or right_memory["lifetimeCoverageComplete"] is not True
            ):
                mode_result["lifetimeCoverageComplete"] = False
            lp, rp = (
                left_memory["sampledOwnedPeakBytes"],
                right_memory["sampledOwnedPeakBytes"],
            )
            if type(lp) is not int or type(rp) is not int or lp <= 0 or rp <= 0:
                problems.append(f"unproved owned peak: {name}")
            else:
                peaks.append(rp / lp)
            if mode in ("d4-joint", "faq-four"):
                for sample in (left, right):
                    peak = (
                        sample.get("measurement", {})
                        .get("memoryEvidence", {})
                        .get("sampledOwnedPeakBytes")
                    )
                    limit = sample.get("trackedMemoryLimitBytes")
                    if (
                        type(peak) is not int
                        or type(limit) is not int
                        or not 0 < peak <= limit
                    ):
                        problems.append(f"invalid D4 engine owned sample: {name}")

            def check_timed_pressure() -> None:
                if family == "near-pressure" and not solver_pressure:
                    for sample in (left, right):
                        retained = sample["observedRetainedHighWaterBytes"]
                        cap = expected_limit
                        peak = sample["measurement"]["memoryEvidence"][
                            "sampledOwnedPeakBytes"
                        ]
                        lower = (
                            max(retained, peak)
                            if engine_pressure and type(peak) is int
                            else retained
                        )
                        if (
                            type(lower) is not int
                            or type(cap) is not int
                            or cap <= 0
                            or lower * 4 < cap * 3
                        ):
                            problems.append(f"pressure predicate failed: {name}")

            check_timed_pressure()

        check_timed_memory()
        _check_audits(
            pair,
            name,
            mode,
            family,
            left,
            right,
            expected_case,
            expected_limit,
            solver_pressure,
            engine_pressure,
            logical_owned,
            aligned_scope,
            problems,
            conservative_bounds,
        )
        if index < warmups:
            continue
        lt, rt = lm["elapsedNanos"], rm["elapsedNanos"]
        if (
            type(lt) not in (int, float)
            or type(rt) not in (int, float)
            or not math.isfinite(lt)
            or not math.isfinite(rt)
            or lt <= 0
            or rt <= 0
        ):
            raise ValueError(f"invalid timing: {name}")
        ratios.append(rt / lt)
    return ratios


def _run_sample_groups(
    groups: list[list[tuple[str, str]]],
    reverse: int,
    ordinal: int,
    artifacts: dict[str, Path],
    case: WorkloadCase,
    raw: Path,
    campaign: Campaign,
    seen: set[tuple[int, str]],
) -> tuple[int, dict[str, Sample]]:
    from . import hashlife_cutover as cutover

    samples: dict[str, Sample] = {}
    for group in groups:
        for role, binary in reversed(group) if reverse else group:
            ordinal += 1
            sample = cast(
                Sample,
                cutover.run(
                    artifacts["supervisor"],
                    artifacts[binary],
                    dict(case),
                    "baseline",
                    raw,
                    ordinal,
                    omit_controls=True,
                    audit_scope=campaign["auditScope"],
                ),
            )
            identity = (sample["processId"], sample["processNonce"])
            if identity in seen:
                raise ValueError("process identity reused")
            seen.add(identity)
            samples[role] = sample
    return ordinal, samples
