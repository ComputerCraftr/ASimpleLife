#!/usr/bin/env python3
"""Combine a frozen v2 equal-work replay and independently registered CLI pressure.

Only the v2 both-arm pressure-floor result is replaced. All other v2 gates and
all public-CLI pressure evidence remain mandatory. Historical v2 output is kept.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict
import json
from pathlib import Path

from . import hashlife_cutover as cutover
from . import hashlife_d4_cli_pressure as pressure
from . import hashlife_promotion as promotion


class TimingPair(TypedDict):
    trial: int
    case: str
    excluded: bool
    samples: dict[str, promotion.TimingSample]


def timing_from_pairs(
    campaign: promotion.TimingCampaign,
    pairs: Sequence[TimingPair],
    role: str = "candidate",
) -> promotion.TimingResult:
    """Recompute the paired timing gate from authenticated raw measurements."""
    trials: list[dict[str, dict[str, list[float]]]] = [
        {
            item["case"]["name"]: {"candidate": [], "control": []}
            for item in campaign["cases"]
        }
        for _ in range(promotion.TRIALS)
    ]
    for pair in pairs:
        if pair["excluded"]:
            continue
        samples = pair["samples"]
        values = trials[pair["trial"]][pair["case"]]
        values["candidate"].append(
            promotion.measured_ratio(samples["baseline"], samples[role])
        )
        values["control"].append(
            promotion.measured_ratio(samples["control_left"], samples["control_right"])
        )
    return promotion.qualify_timing(campaign, trials)


def verify_backoff(
    campaign: promotion.TimingCampaign,
    pairs: Sequence[TimingPair],
    report: Mapping[str, object],
) -> bool:
    if not promotion.joint_comparison(campaign):
        return True
    timing = timing_from_pairs(campaign, pairs, "backoff_only")
    if timing != report.get("backoffControlTiming"):
        raise ValueError(
            "reported backoff control differs from raw paired measurements"
        )
    # This arm isolates the cost of retry support. It must avoid regressions
    # on every workload, while the joint candidate must also win its target.
    return all(w["regressionGatePassed"] for w in timing["workloads"].values())


def _equal_work_pairs(
    equal_path: Path, campaign: promotion.Campaign, equal: dict[str, Any]
) -> list[TimingPair]:
    items = {item["case"]["name"]: item for item in campaign["cases"]}
    seen: set[tuple[int, str, int]] = set()
    pairs = [
        json.loads(line)
        for line in (equal_path.parent / "pairs.jsonl").read_text().splitlines()
    ]
    for pair in pairs:
        key = (pair["trial"], pair["case"], pair["pair"])
        if (
            key in seen
            or pair["case"] not in items
            or pair["trial"] not in range(promotion.TRIALS)
            or pair["pair"] not in range(promotion.WARMUPS + promotion.PAIRS)
            or pair["excluded"] != (pair["pair"] < promotion.WARMUPS)
        ):
            raise ValueError("invalid equal-work sample inventory")
        seen.add(key)
        item = items[pair["case"]]
        expected_roles = {
            "baseline",
            "candidate",
            "control_left",
            "control_right",
            "baseline_audit",
            "candidate_audit",
        }
        if promotion.joint_comparison(campaign):
            expected_roles |= {"backoff_only", "backoff_audit"}
        if set(pair["samples"]) != expected_roles:
            raise ValueError("equal-work sample roles are incomplete")
        digest, owned_ratio, _, dispatch = promotion.validate_pair(
            pair["samples"], item, campaign, equal["exactDigests"][pair["case"]]
        )
        if not digest or not dispatch or owned_ratio > promotion.MAX_OWNED_RATIO:
            raise ValueError("equal-work exactness, memory or dispatch failed")
        if item["case"]["family"] == "near-pressure" and any(
            sample["measurement"]["pathReceipt"]["gcRuns"] <= 0
            for sample in pair["samples"].values()
        ):
            raise ValueError("equal-work pressure case did not collect")
    if len(seen) != len(items) * promotion.TRIALS * (
        promotion.WARMUPS + promotion.PAIRS
    ):
        raise ValueError("equal-work sample inventory is incomplete")
    return pairs


def _pressure_inputs(
    equal_path: Path,
    press_path: Path,
    equal_reg: dict[str, Any],
    equal: dict[str, Any],
    campaign: promotion.Campaign,
) -> tuple[dict[str, Any], dict[str, Any], pressure.PressurePlan, bool]:
    p_reg = json.loads(press_path.read_text())
    p_report = json.loads((press_path.parent / "pressure-report.json").read_text())
    typed = pressure.registered_receipt_format(p_reg) == "json-v1"
    if (
        equal["registrationSha256"] != cutover.digest(equal_path)
        or p_report["registrationSha256"] != cutover.digest(press_path)
        or equal_reg["binarySourceRevision"] != p_reg["binarySourceRevision"]
        or equal_reg["revision"] != p_reg["revision"]
        or promotion.source_revision() != p_reg["revision"]
    ):
        raise ValueError("split registrations do not pin the same source and reports")
    promotion.validate_binary_source(p_reg["binarySourceRevision"])
    p_plan = Path(p_reg["plan"])
    if (
        cutover.digest(p_plan) != p_reg["planSha256"]
        or cutover.digest(Path(pressure.__file__)) != p_reg["driverSha256"]
    ):
        raise ValueError("pressure plan or driver differs")
    plan: pressure.PressurePlan = json.loads(p_plan.read_text())
    pressure.validate_plan(plan)
    if (
        (campaign["name"], plan["name"])
        not in {
            ("d4-split-independent-v3-equal-work", "d4-independent-cli-pressure-v3"),
            ("d4-independent-periodic-guard-v4", "d4-independent-cli-pressure-v4"),
            ("d4-independent-task-reuse-v5", "d4-independent-task-pressure-v5"),
            ("d4-independent-combination-v6", "d4-independent-combination-pressure-v6"),
            ("d4-independent-no-backoff-v7", "d4-independent-no-backoff-pressure-v7"),
            ("d4-independent-only-v7", "d4-independent-only-pressure-v7"),
            ("d4-independent-flat-v8", "d4-independent-flat-pressure-v8"),
            ("d4-independent-flat-node-v9", "d4-independent-flat-node-pressure-v9"),
        }
        or plan.get("comparisonKind") != campaign.get("comparisonKind")
        or plan["seed"] in {item["case"]["seed"] for item in campaign["cases"]}
    ):
        raise ValueError("split campaigns do not have distinct preregistered inputs")
    if any(
        cutover.digest(Path(v["path"])) != v["sha256"]
        for v in p_reg["artifacts"].values()
    ):
        raise ValueError("pressure executable differs")
    return p_reg, p_report, plan, typed


def _verify_pressure(
    press_path: Path, plan: pressure.PressurePlan, p_report: dict[str, Any], typed: bool
) -> None:
    out = press_path.parent
    for name in ("candidate", "reference", "reload"):
        if not json.loads((out / name / "supervised.status.json").read_text())[
            "success"
        ]:
            raise ValueError("public CLI process failed")
    for role in ("candidate", "reference"):
        (pressure.check_typed_profile if typed else pressure.check_registered_profile)(
            (out / role / "supervised.stderr").read_text(), plan, role == "candidate"
        )
    observed = (pressure.check_typed_candidate if typed else pressure.check_candidate)(
        (out / "candidate" / "supervised.stderr").read_text(), plan["targetGeneration"]
    )
    digests = {
        cutover.digest(out / (name + ".rle"))
        for name in ("candidate", "reference", "reloaded")
    }
    if (
        not p_report["passed"]
        or observed != p_report["pressure"]
        or len(digests) != 1
        or p_report["checkpointSha256"] not in digests
    ):
        raise ValueError("pressure checkpoint evidence differs")


def qualify(
    equal_registration: Path, pressure_registration: Path, output: Path
) -> None:
    equal_path = equal_registration.resolve(strict=True)
    press_path = pressure_registration.resolve(strict=True)
    equal_reg = json.loads(equal_path.read_text())
    campaign, _ = promotion.validate_registration(equal_reg)
    equal = json.loads((equal_path.parent / "report.json").read_text())
    pairs = _equal_work_pairs(equal_path, campaign, equal)
    timing_plan = promotion.timing_campaign(campaign)
    timing = timing_from_pairs(timing_plan, pairs)
    if timing != equal["timing"]:
        raise ValueError("reported timing differs from raw paired measurements")
    _p_reg, p_report, plan, typed = _pressure_inputs(
        equal_path, press_path, equal_reg, equal, campaign
    )
    _verify_pressure(press_path, plan, p_report, typed)
    backoff_ok = verify_backoff(timing_plan, pairs, equal)
    passed = (
        timing["qualified"]
        and equal["memoryGatePassed"]
        and equal["dispatchGatePassed"]
        and backoff_ok
    )
    promotion.write_json(
        output,
        {
            "schemaVersion": 3,
            "qualified": passed,
            "equalRegistrationSha256": cutover.digest(equal_path),
            "pressureRegistrationSha256": cutover.digest(press_path),
            "oldPressureGatePassed": equal["pressureGatePassed"],
            "publicPressurePassed": True,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-registration", type=Path, required=True)
    parser.add_argument("--pressure-registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qualify(args.equal_registration, args.pressure_registration, args.output)


if __name__ == "__main__":
    main()
