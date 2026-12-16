"""Pair-level checks for the frozen HashLife holdout evaluator."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, NotRequired, TypedDict, cast

if TYPE_CHECKING:
    from .hashlife_cutover import HoldoutModeResult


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
    from .hashlife_cutover import aligned_session_lower, d4_receipt, faq_activity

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
        if mode == "faq-four" and family in ("faq-cold", "faq-warm", "near-pressure"):
            if not faq_activity(left, expected_case, False) or not faq_activity(
                right, expected_case, True
            ):
                problems.append(f"FAQ execution or memo activity not attested: {name}")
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
            if family == "d4-repeat":
                for key in ("authoritativeD4OrbitRecords", "authoritativeD4Transforms"):
                    if (
                        type(d4_receipt(rm).get(key)) is not int
                        or d4_receipt(rm)[key] <= 0
                    ):
                        problems.append(f"D4 target activity missing: {name}: {key}")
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
        if family == "near-pressure" and not solver_pressure:
            for sample in (left, right):
                retained = sample["observedRetainedHighWaterBytes"]
                cap = expected_limit
                peak = sample["measurement"]["memoryEvidence"]["sampledOwnedPeakBytes"]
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
