#!/usr/bin/env python3
"""Combine a frozen v2 equal-work replay and independently registered CLI pressure.

Only the v2 both-arm pressure-floor result is replaced. All other v2 gates and
all public-CLI pressure evidence remain mandatory. Historical v2 output is kept.
"""

import argparse
import json
from pathlib import Path

import hashlife_cutover as cutover
import hashlife_d4_cli_pressure as pressure
import hashlife_promotion as promotion


def timing_from_pairs(campaign, pairs, role="candidate"):
    """Recompute the paired timing gate from authenticated raw measurements."""
    trials = [
        {item["case"]["name"]: {"candidate": [], "control": []}
         for item in campaign["cases"]}
        for _ in range(promotion.TRIALS)
    ]
    for pair in pairs:
        if pair["excluded"]:
            continue
        samples = pair["samples"]
        values = trials[pair["trial"]][pair["case"]]
        values["candidate"].append(promotion.measured_ratio(samples["baseline"], samples[role]))
        values["control"].append(promotion.measured_ratio(samples["control_left"], samples["control_right"]))
    return promotion.qualify_timing(campaign, trials)


def verify_backoff(campaign, pairs, report):
    if campaign.get("comparisonKind") not in ("d4-backoff-v1", "d4-task-reuse-backoff-v1"):
        return True
    timing = timing_from_pairs(campaign, pairs, "backoff_only")
    if timing != report.get("backoffControlTiming"):
        raise ValueError("reported backoff control differs from raw paired measurements")
    # This arm isolates the cost of retry support. It must avoid regressions
    # on every workload, while the joint candidate must also win its target.
    return all(w["regressionGatePassed"] for w in timing["workloads"].values())


def qualify(equal_registration, pressure_registration, output):
    equal_path = equal_registration.resolve(strict=True)
    press_path = pressure_registration.resolve(strict=True)
    equal_reg = json.loads(equal_path.read_text())
    campaign, _ = promotion.validate_registration(equal_reg)
    equal = json.loads((equal_path.parent / "report.json").read_text())
    items = {item["case"]["name"]: item for item in campaign["cases"]}
    seen = set()
    pairs = [json.loads(line) for line in (equal_path.parent / "pairs.jsonl").read_text().splitlines()]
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
        if campaign.get("comparisonKind") in ("d4-backoff-v1", "d4-task-reuse-backoff-v1"):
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
    timing = timing_from_pairs(campaign, pairs)
    if timing != equal["timing"]:
        raise ValueError("reported timing differs from raw paired measurements")
    p_reg = json.loads(press_path.read_text())
    p_report = json.loads((press_path.parent / "pressure-report.json").read_text())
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
    plan = json.loads(p_plan.read_text())
    pressure.validate_plan(plan)
    if (
        (campaign["name"], plan["name"]) not in {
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
    out = press_path.parent
    for name in ("candidate", "reference", "reload"):
        if not json.loads((out / name / "supervised.status.json").read_text())[
            "success"
        ]:
            raise ValueError("public CLI process failed")
    pressure.check_profile(
        (out / "candidate" / "supervised.stderr").read_text(),
        True,
        (plan.get("comparisonKind") in ("d4-backoff-v1", "d4-task-reuse-backoff-v1")) if plan.get("comparisonKind") else None,
        (plan.get("comparisonKind") in ("d4-task-reuse-v1", "d4-task-reuse-backoff-v1", "d4-task-flat-v1", "d4-task-flat-node-v1")) if plan.get("comparisonKind") in ("d4-only-v1", "d4-task-reuse-v1", "d4-task-reuse-backoff-v1", "d4-task-flat-v1", "d4-task-flat-node-v1") else None,
        True if plan.get("comparisonKind") in ("d4-task-flat-v1", "d4-task-flat-node-v1") else None,
        plan.get("comparisonKind") == "d4-task-flat-node-v1",
    )
    pressure.check_profile(
        (out / "reference" / "supervised.stderr").read_text(),
        False,
        False if plan.get("comparisonKind") else None,
        False if plan.get("comparisonKind") in ("d4-only-v1", "d4-task-reuse-v1", "d4-task-reuse-backoff-v1", "d4-task-flat-v1", "d4-task-flat-node-v1") else None,
        False if plan.get("comparisonKind") in ("d4-task-flat-v1", "d4-task-flat-node-v1") else None,
    )
    observed = pressure.check_candidate(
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
    backoff_ok = verify_backoff(campaign, pairs, equal)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--equal-registration", type=Path, required=True)
    parser.add_argument("--pressure-registration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qualify(args.equal_registration, args.pressure_registration, args.output)


if __name__ == "__main__":
    main()
