#!/usr/bin/env python3
"""Frozen FAQ v4/v5 selection/holdout with paired same-binary A/A controls.

The result qualifies only explicitly requested marked readouts, with ordinary
Life workloads as negative controls. Registration and all logs belong outside Git.
"""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import statistics

from . import hashlife_cutover as cutover
from . import hashlife_promotion as promotion

CAP = 32 * 1024 * 1024
FLOOR = 24 * 1024 * 1024
SCOPE = "faq-four-v1"
FAMILIES = (
    "faq-cold",
    "faq-warm",
    "near-pressure",
    "faq-refusal",
    "soups",
    "snapshot-round-trip",
)
ROLES = ("baseline", "candidate", "baseline_audit", "candidate_audit", "supervisor")


def frozen_corpus(version=4):
    """Immutable independent source words/seeds, determined before timing."""
    corpus = {}
    for split in ("selection", "holdout"):
        cases = []
        for family in FAMILIES:
            for index in range(2):
                label = f"asimplelife-faq-v{version}:{split}:{family}:{index}".encode()
                raw = hashlib.sha512(label).digest()
                seed = int.from_bytes(raw[:8], "little")
                name = f"faq-v{version}-{split}-{family}-{index}"
                if family in ("faq-cold", "faq-warm", "near-pressure", "faq-refusal"):
                    frame = index
                    work = {
                        "kind": "faq-four-tick",
                        "words": [
                            int.from_bytes(raw[i : i + 8], "little")
                            for i in range(8, 40, 8)
                        ],
                        "frame": frame,
                        "seam": [0, 1, 2, 3, 4, 5],
                        "marks": [[6, 7], [8, 7]] if frame == 0 else [[9, 7], [7, 7]],
                        "weights": [2, 5],
                        "work_budget": 0 if family == "faq-refusal" else 20_000,
                        "repetitions": 16
                        if family == "faq-warm"
                        else 2
                        if family == "near-pressure"
                        else 1,
                    }
                    if family == "near-pressure":
                        work.update(background_side=72, prelude_generations=224)
                elif family == "soups":
                    work = {"kind": "seeded-soup", "side": 16, "generations": 32}
                else:
                    work = {
                        "kind": "d4-session",
                        "operation": "snapshot-round-trip",
                        "side": 8,
                        "generations": 8,
                    }
                cases.append(
                    {
                        "name": name,
                        "family": family,
                        "seed": seed,
                        "allocationHardLimitBytes": CAP,
                        "workload": work,
                    }
                )
        corpus[split] = cases
    return corpus


def validate_corpus(corpus, version=4):
    if version not in (4, 5) or corpus != frozen_corpus(version):
        raise ValueError("FAQ frozen fixtures changed")
    seeds = [c["seed"] for split in corpus.values() for c in split]
    words = [
        tuple(c["workload"]["words"])
        for split in corpus.values()
        for c in split
        if c["workload"]["kind"] == "faq-four-tick"
    ]
    if len(seeds) != len(set(seeds)) or len(words) != len(set(words)):
        raise ValueError("overlapping independently frozen fixtures")


def scope(case):
    if case["family"] == "soups" and case["name"].startswith("faq-v5-"):
        return "faq-soup-v1"
    return SCOPE


def expected_request_hash(case, candidate):
    request = {
        "schemaVersion": 1,
        "profile": "interface8",
        "case": case,
        "warmPrefix": False,
        "allocationAuditScope": scope(case),
        "controls": cutover.control_overlay(
            "faq-automatic", faq_baseline=not candidate
        ),
    }
    return hashlib.sha256(
        json.dumps(request, separators=(",", ":")).encode()
    ).hexdigest()


def faq_witness(sample, case, candidate):
    # A zero budget is a deliberately refused candidate, which must reach the
    # exact literal fallback just like the disabled baseline.
    expected = candidate and case["family"] != "faq-refusal"
    return cutover.faq_activity(sample, case, expected)


def validate_samples(samples, case, previous=None):
    expected_roles = {
        "baseline",
        "candidate",
        "control_left",
        "control_right",
        "baseline_audit",
        "candidate_audit",
    }
    if set(samples) != expected_roles:
        raise ValueError("missing timed, A/A or audit role")
    digests = set()
    for role, sample in samples.items():
        candidate = role in ("candidate", "candidate_audit")
        if sample.get("requestSha256") != expected_request_hash(case, candidate):
            raise ValueError("request/role attestation differs")
        if (
            sample.get("zeroStartState") is not True
            or sample.get("warmPrefixComplete") is not False
        ):
            raise ValueError("not a fresh process/session")
        m = sample["measurement"]
        digest = m["exactDigest"]
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise ValueError("missing exact response digest")
        digests.add(digest)
        if (
            sample.get("allocationAuditScope") != scope(case)
            or m.get("profile") != "interface8"
        ):
            raise ValueError("incorrect audit scope")
        path = m["pathReceipt"]
        if m.get("fullGridMaterializations") != 0:
            raise ValueError("unexpected whole-grid materialization")
        if any(
            path.get(k) is not True
            for k in ("h2EmptyGuardEnabled", "packedParentEnabled", "separatorEnabled")
        ):
            raise ValueError("production baseline dispatch changed")
        if case["workload"]["kind"] == "faq-four-tick" and not faq_witness(
            sample, case, candidate
        ):
            raise ValueError("FAQ execution, refusal or memo counters mismatch")
        peak = m["memoryEvidence"]["sampledOwnedPeakBytes"]
        retained = sample["observedRetainedHighWaterBytes"]
        if (
            sample.get("trackedMemoryLimitBytes") != CAP
            or type(peak) is not int
            or type(retained) is not int
            or not 0 < peak <= CAP
            or not 0 <= retained <= CAP
        ):
            raise ValueError("owned memory limit or measurement invalid")
        runs = path.get("gcRuns")
        if case["family"] == "near-pressure" and (
            max(peak, retained) < FLOOR or type(runs) is not int or runs < 1
        ):
            raise ValueError("actual pressure/reclamation not reached")
    if len(digests) != 1 or (previous is not None and previous not in digests):
        raise ValueError("response digest differs")
    upper, _ = promotion.audit_bounds(samples["candidate_audit"])
    _, lower = promotion.audit_bounds(samples["baseline_audit"])
    aligned = cutover.aligned_session_lower(samples["baseline_audit"], case)
    if scope(case) == "faq-soup-v1" and (
        aligned is None
        or cutover.aligned_session_lower(samples["candidate_audit"], case) is None
    ):
        raise ValueError("missing live soup session phase")
    if aligned is not None:
        lower = max(lower, aligned)
    return digests.pop(), upper / lower


def verify_artifacts(paths):
    if set(paths) != set(ROLES):
        raise ValueError("wrong artifact roles")
    hashes = {role: cutover.digest(path) for role, path in paths.items()}
    if (
        hashes["baseline"] != hashes["candidate"]
        or hashes["baseline_audit"] != hashes["candidate_audit"]
    ):
        raise ValueError("A/B roles must use identical binaries within each build")
    if hashes["baseline"] == hashes["baseline_audit"]:
        raise ValueError("timing and audit builds must be distinct")
    return hashes


def register(args):
    corpus = json.loads(args.corpus.read_text())
    validate_corpus(corpus, args.version)
    paths = {name: getattr(args, name).resolve(strict=True) for name in ROLES}
    hashes = verify_artifacts(paths)
    revision = promotion.source_revision()
    source = promotion.validate_binary_source(args.binary_source_revision)
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise ValueError("qualification requires Apple Silicon")
    args.output.mkdir()
    registration = {
        "schemaVersion": args.version,
        "split": args.split,
        "revision": revision,
        "binarySourceRevision": source,
        "platform": platform.platform(),
        "corpus": str(args.corpus.resolve()),
        "corpusSha256": cutover.digest(args.corpus),
        "driverSha256": cutover.digest(Path(__file__)),
        "cutoverSha256": cutover.digest(Path(cutover.__file__)),
        "promotionSha256": cutover.digest(Path(promotion.__file__)),
        "artifacts": {k: {"path": str(paths[k]), "sha256": hashes[k]} for k in ROLES},
        "trials": promotion.TRIALS,
        "warmups": promotion.WARMUPS,
        "measuredPairs": promotion.PAIRS,
    }
    promotion.write_json(args.output / "registration.json", registration)


def registered(path):
    reg = json.loads(path.read_text())
    if (
        reg.get("schemaVersion") not in (4, 5)
        or reg.get("split") not in ("selection", "holdout")
        or reg.get("platform") != platform.platform()
        or platform.system() != "Darwin"
        or platform.machine() != "arm64"
        or promotion.source_revision() != reg["revision"]
        or promotion.validate_binary_source(reg["binarySourceRevision"])
        != reg["binarySourceRevision"]
        or (reg["trials"], reg["warmups"], reg["measuredPairs"])
        != (promotion.TRIALS, promotion.WARMUPS, promotion.PAIRS)
    ):
        raise ValueError("registration source, platform or policy changed")
    for name, source in [
        ("corpusSha256", Path(reg["corpus"])),
        ("driverSha256", Path(__file__)),
        ("cutoverSha256", Path(cutover.__file__)),
        ("promotionSha256", Path(promotion.__file__)),
    ]:
        if cutover.digest(source) != reg[name]:
            raise ValueError("registered input changed")
    corpus = json.loads(Path(reg["corpus"]).read_text())
    validate_corpus(corpus, reg["schemaVersion"])
    paths = {k: Path(reg["artifacts"][k]["path"]) for k in ROLES}
    hashes = verify_artifacts(paths)
    if any(hashes[k] != reg["artifacts"][k]["sha256"] for k in ROLES):
        raise ValueError("registered executable changed")
    return reg, corpus, paths


def run(args):
    regpath = args.registration.resolve(strict=True)
    reg, corpus, paths = registered(regpath)
    pin = cutover.digest(regpath)
    cases = corpus[reg["split"]]
    campaign = {"targetFamily": "faq-warm", "cases": [{"case": c} for c in cases]}
    root = regpath.parent
    raw = root / "children"
    raw.mkdir()
    trials, previous, max_ratio, seen, ordinal = [], {}, 0.0, set(), 0
    with (root / "pairs.jsonl").open("x") as log:
        for trial in range(promotion.TRIALS):
            ratios = {c["name"]: {"candidate": [], "control": []} for c in cases}
            trials.append(ratios)
            for case in cases[trial:] + cases[:trial]:
                for pair in range(promotion.WARMUPS + promotion.PAIRS):
                    groups = [
                        [
                            ("baseline", "baseline", False),
                            ("candidate", "candidate", True),
                        ],
                        [
                            ("control_left", "baseline", False),
                            ("control_right", "baseline", False),
                        ],
                        [
                            ("baseline_audit", "baseline_audit", False),
                            ("candidate_audit", "candidate_audit", True),
                        ],
                    ]
                    reverse = (trial + pair) % 2
                    if reverse:
                        groups[0], groups[1] = groups[1], groups[0]
                    samples = {}
                    for group in groups:
                        for role, artifact, candidate in (
                            reversed(group) if reverse else group
                        ):
                            ordinal += 1
                            sample = cutover.run(
                                paths["supervisor"],
                                paths[artifact],
                                case,
                                "faq-automatic",
                                raw,
                                ordinal,
                                audit_scope=scope(case),
                                faq_baseline=not candidate,
                            )
                            identity = (sample["processId"], sample["processNonce"])
                            if identity in seen:
                                raise ValueError("fresh process identity reused")
                            seen.add(identity)
                            samples[role] = sample
                    digest, owned = validate_samples(
                        samples, case, previous.get(case["name"])
                    )
                    previous[case["name"]] = digest
                    max_ratio = max(max_ratio, owned)
                    log.write(
                        json.dumps(
                            {
                                "trial": trial,
                                "case": case["name"],
                                "pair": pair,
                                "excluded": pair < promotion.WARMUPS,
                                "samples": samples,
                            }
                        )
                        + "\n"
                    )
                    log.flush()
                    if pair >= promotion.WARMUPS:
                        ratios[case["name"]]["candidate"].append(
                            promotion.measured_ratio(
                                samples["baseline"], samples["candidate"]
                            )
                        )
                        ratios[case["name"]]["control"].append(
                            promotion.measured_ratio(
                                samples["control_left"], samples["control_right"]
                            )
                        )
                print(
                    f"trial {trial + 1} {case['name']}: {statistics.median(ratios[case['name']]['candidate']):.5f}",
                    flush=True,
                )
    if cutover.digest(regpath) != pin:
        raise ValueError("registration changed during run")
    registered(regpath)
    timing = promotion.qualify_timing(campaign, trials)
    report = {
        "schemaVersion": reg["schemaVersion"],
        "registrationSha256": pin,
        "split": reg["split"],
        "timing": timing,
        "maxConservativeOwnedRatio": max_ratio,
        "exactDigests": previous,
        "pressureGatePassed": True,
        "memoryGatePassed": max_ratio <= promotion.MAX_OWNED_RATIO,
        "qualified": timing["qualified"] and max_ratio <= promotion.MAX_OWNED_RATIO,
    }
    promotion.write_json(root / "report.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    generate = sub.add_parser("freeze")
    generate.add_argument("--output", type=Path, required=True)
    generate.set_defaults(
        action=lambda a: promotion.write_json(a.output, frozen_corpus(a.version))
    )
    reg = sub.add_parser("register")
    for command in (generate, reg):
        command.add_argument("--version", type=int, choices=(4, 5), default=4)
    reg.add_argument("--corpus", type=Path, required=True)
    reg.add_argument("--split", choices=("selection", "holdout"), required=True)
    reg.add_argument("--output", type=Path, required=True)
    reg.add_argument("--binary-source-revision", required=True)
    for role in ROLES:
        reg.add_argument("--" + role.replace("_", "-"), type=Path, required=True)
    reg.set_defaults(action=register)
    measure = sub.add_parser("run")
    measure.add_argument("--registration", type=Path, required=True)
    measure.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
