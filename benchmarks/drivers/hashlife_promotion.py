#!/usr/bin/env python3
"""Register and run version 2 paired HashLife default qualification."""

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import platform
import statistics
from python_process import check_output, run as process_run
from typing import NamedTuple, NotRequired, TypedDict, cast

from . import hashlife_cutover as cutover

TRIALS = 3
WARMUPS = 1
PAIRS = 7
NEGLIGIBLE_REGRESSION = 1.01
MAX_REGRESSION = 1.03
MIN_TARGET_SIGNAL = 1.0025
MAX_OWNED_RATIO = 1.05
PRESSURE_CAP = 32 * 1024 * 1024
PRESSURE_FLOOR = PRESSURE_CAP * 3 // 4
ARTIFACTS = ("baseline", "candidate", "baseline_audit", "candidate_audit", "supervisor")
JOINT_ARTIFACTS = ARTIFACTS + ("backoff_only", "backoff_audit")
FLAT_PROFILE = (
    "pressureFlatAnswerEnabled",
    "pressureCompactAnswerEnabled",
    "pressureDenseActiveEnabled",
    "pressureCompactActiveEnabled",
    "pressureShardedActiveEnabled",
    "pressureResultReclaimEnabled",
    "resumableGcEnabled",
    "compactShapeIndexEnabled",
)


class D4Profile(NamedTuple):
    # None marks a field absent from a historical registration.
    backoff: bool | None = None
    reuse: bool | None = None
    flat: bool | None = None
    compact_node: bool = False


D4_PROFILES = {
    "d4-backoff-v1": D4Profile(backoff=True),
    "d4-only-v1": D4Profile(backoff=False, reuse=False),
    "d4-task-reuse-v1": D4Profile(backoff=False, reuse=True),
    "d4-task-reuse-backoff-v1": D4Profile(backoff=True, reuse=True),
    "d4-task-flat-v1": D4Profile(backoff=False, reuse=True, flat=True),
    "d4-task-flat-node-v1": D4Profile(
        backoff=False, reuse=True, flat=True, compact_node=True
    ),
}
JOINT_VARIANTS = tuple(k for k, v in D4_PROFILES.items() if v.backoff)
STAGED_VARIANTS = tuple(k for k, v in D4_PROFILES.items() if v.backoff is False)


class TimingMeasurement(TypedDict):
    elapsedNanos: int


class TimingSample(TypedDict):
    measurement: TimingMeasurement


class TimingCase(TypedDict):
    name: str
    family: str


class TimingEntry(TypedDict):
    case: TimingCase


class TimingCampaign(TypedDict):
    cases: list[TimingEntry]
    targetFamily: str


class TimingWorkload(TypedDict):
    trialRatios: list[float]
    controlRatios: list[float]
    observedNoiseRatio: float
    medianRatio: float
    maxAllowedRatio: float
    regressionGatePassed: bool


class TimingResult(TypedDict):
    targetTrialRatios: list[float]
    targetControlRatios: list[float]
    targetNoiseRatio: float
    repeatableTargetWin: bool
    workloads: dict[str, TimingWorkload]
    qualified: bool


def d4_profile(plan: Mapping[str, object]) -> D4Profile:
    kind = plan.get("comparisonKind")
    if kind is None:
        return D4Profile()
    if not isinstance(kind, str) or kind not in D4_PROFILES:
        raise ValueError("unrecognized D4 comparison kind")
    return D4_PROFILES[kind]


def joint_comparison(campaign: Mapping[str, object]) -> bool:
    return campaign.get("comparisonKind") in JOINT_VARIANTS


def artifact_names(campaign: Mapping[str, object]) -> tuple[str, ...]:
    return JOINT_ARTIFACTS if joint_comparison(campaign) else ARTIFACTS


def positive(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and type(value) in (int, float)
        and math.isfinite(value)
        and value > 0
    )


def qualify_timing(
    campaign: TimingCampaign, trials: list[dict[str, dict[str, list[float]]]]
) -> TimingResult:
    """Compare paired median log changes against the preregistered A/A control."""
    families = {
        item["case"]["name"]: item["case"]["family"] for item in campaign["cases"]
    }
    targets = [
        name for name, family in families.items() if family == campaign["targetFamily"]
    ]
    if len(targets) < 2 or len(trials) != TRIALS:
        raise ValueError(
            "promotion requires independent trials and multiple target cases"
        )
    candidate: dict[str, list[float]] = {name: [] for name in families}
    control: dict[str, list[float]] = {name: [] for name in families}
    for trial in trials:
        if set(trial) != set(families):
            raise ValueError("trial cases differ from registration")
        for name, comparisons in trial.items():
            for kind, samples in (("candidate", candidate), ("control", control)):
                ratios = comparisons[kind]
                if len(ratios) != PAIRS or not all(map(positive, ratios)):
                    raise ValueError("trial requires seven valid measured pairs")
                samples[name].append(statistics.median(map(math.log, ratios)))

    target_changes = [
        statistics.median(candidate[name][i] for name in targets) for i in range(TRIALS)
    ]
    target_controls = [
        statistics.median(control[name][i] for name in targets) for i in range(TRIALS)
    ]
    target_noise = max(math.log(MIN_TARGET_SIGNAL), *map(abs, target_controls))
    workloads: dict[str, TimingWorkload] = {}
    for name in families:
        noise = max(map(abs, control[name]))
        tolerance = min(
            math.log(MAX_REGRESSION), max(math.log(NEGLIGIBLE_REGRESSION), noise)
        )
        change = statistics.median(candidate[name])
        workloads[name] = {
            "trialRatios": list(map(math.exp, candidate[name])),
            "controlRatios": list(map(math.exp, control[name])),
            "observedNoiseRatio": math.exp(noise),
            "medianRatio": math.exp(change),
            "maxAllowedRatio": math.exp(tolerance),
            "regressionGatePassed": change <= tolerance,
        }
    target_passes = all(change < -target_noise for change in target_changes)
    return {
        "targetTrialRatios": list(map(math.exp, target_changes)),
        "targetControlRatios": list(map(math.exp, target_controls)),
        "targetNoiseRatio": math.exp(target_noise),
        "repeatableTargetWin": target_passes,
        "workloads": workloads,
        "qualified": target_passes
        and all(w["regressionGatePassed"] for w in workloads.values()),
    }


def source_revision() -> str:
    if check_output(["git", "status", "--porcelain"], cwd=cutover.ROOT):
        raise ValueError("register and measure from a clean checkout")
    return check_output(
        ["git", "rev-parse", "HEAD"], cwd=cutover.ROOT, text=True
    ).strip()


def validate_binary_source(revision: str) -> str:
    source = check_output(
        ["git", "rev-parse", "--verify", f"{revision}^{{commit}}"],
        cwd=cutover.ROOT,
        text=True,
    ).strip()
    process_run(
        [
            "git",
            "diff",
            "--quiet",
            source,
            "HEAD",
            "--",
            "Cargo.toml",
            "Cargo.lock",
            "build.rs",
            "src",
        ],
        cwd=cutover.ROOT,
        check=True,
    )
    return source


WorkloadCase = cutover.D4Case


class Entry(TypedDict):
    case: WorkloadCase
    baseDispatch: str


class Campaign(TypedDict):
    schemaVersion: int
    name: str
    trials: int
    warmups: int
    measuredPairs: int
    requireNativeBaseTarget: bool
    baselinePath: dict[str, bool]
    candidatePath: dict[str, bool]
    backoffPath: NotRequired[dict[str, bool]]
    targetFamily: str
    auditScope: str
    fixtureScope: NotRequired[str]
    comparisonKind: NotRequired[str]
    cases: list[Entry]
    qualificationKind: NotRequired[str]


class Artifact(TypedDict):
    path: str
    sha256: str


class Registration(TypedDict):
    schemaVersion: int
    machine: str
    platform: str
    revision: str
    binarySourceRevision: str
    campaign: str
    campaignSha256: str
    driverSha256: str
    controllerSha256: str
    artifacts: dict[str, Artifact]


class Measurement(TimingMeasurement):
    profile: str
    pathReceipt: dict[str, int]
    exactDigest: str
    memoryEvidence: dict[str, int]
    fullGridMaterializations: int


class Sample(TypedDict):
    processId: int
    processNonce: str
    measurement: Measurement
    requestSha256: str
    observedRetainedHighWaterBytes: int
    trackedMemoryLimitBytes: int
    allocationAuditScope: str
    observedChildPeakRssBytes: NotRequired[int]


class RegisteredTiming(TimingCampaign):
    comparisonKind: NotRequired[str]


def timing_campaign(campaign: Campaign) -> RegisteredTiming:
    timing: RegisteredTiming = {
        "cases": [{"case": entry["case"]} for entry in campaign["cases"]],
        "targetFamily": campaign["targetFamily"],
    }
    if "comparisonKind" in campaign:
        timing["comparisonKind"] = campaign["comparisonKind"]
    return timing


def validate_campaign(campaign: Campaign) -> None:
    if (
        type(campaign["schemaVersion"]) is not int
        or campaign["schemaVersion"] not in (2, 3)
        or campaign["trials"] != TRIALS
        or campaign["warmups"] != WARMUPS
        or campaign["measuredPairs"] != PAIRS
    ):
        raise ValueError("invalid promotion version or trial counts")
    if (
        campaign["schemaVersion"] == 3
        and campaign.get("qualificationKind") != "performance"
    ) or (campaign["schemaVersion"] == 2 and "qualificationKind" in campaign):
        raise ValueError("invalid promotion qualification kind")
    if type(campaign["requireNativeBaseTarget"]) is not bool or any(
        not path or not all(type(value) is bool for value in path.values())
        for path in (campaign["baselinePath"], campaign["candidatePath"])
    ):
        raise ValueError("registered dispatch path flags must be boolean")
    if campaign["targetFamily"] == "spatial-wide":
        baseline = campaign["baselinePath"]
        targets = [
            item["case"]
            for item in campaign["cases"]
            if item["case"]["family"] == "spatial-wide"
        ]
        if (
            campaign["auditScope"] != "d4-joint-v1"
            or baseline.get("spatialJumpEnabled") is not False
            or campaign["candidatePath"] != dict(baseline, spatialJumpEnabled=True)
            or len(targets) < 2
            or len({case["seed"] for case in targets}) != len(targets)
            or any(case["workload"].get("operation") != "wide-soup" for case in targets)
            or not any(
                item["case"]["workload"].get("operation") == "wide-soup-warm"
                for item in campaign["cases"]
            )
        ):
            raise ValueError(
                "spatial comparison requires distinct wide targets, warm control, and only the spatial feature changed"
            )
    elif campaign["targetFamily"] == "d4-repeat" or (
        campaign["candidatePath"].get("authoritativeD4Enabled")
        and (
            campaign["schemaVersion"] == 2
            or campaign["baselinePath"].get("authoritativeD4Enabled") is not True
        )
    ):
        baseline = campaign["baselinePath"]
        profile = d4_profile(campaign)
        joint = profile.backoff
        expected = dict(baseline, authoritativeD4Enabled=True)
        if profile.reuse is False and (
            baseline.get("pressureReuseTasksEnabled") is not False
            or baseline.get("pressureJumpBackoffEnabled") is not False
        ):
            raise ValueError("D4-only comparison requires disabled baseline controls")
        if profile.reuse:
            if (
                baseline.get("pressureReuseTasksEnabled") is not False
                or baseline.get("pressureJumpBackoffEnabled") is not False
            ):
                raise ValueError(
                    "task reuse comparison requires disabled baseline controls"
                )
            expected["pressureReuseTasksEnabled"] = True
        if profile.flat:
            if any(
                baseline.get(key) is not False
                for key in (
                    *FLAT_PROFILE,
                    "compactNodeIndexEnabled",
                    "compactTransformIndexEnabled",
                )
            ):
                raise ValueError(
                    "flat-answer profile requires disabled baseline controls"
                )
            expected.update(dict.fromkeys(FLAT_PROFILE, True))
            expected["compactNodeIndexEnabled"] = profile.compact_node
        if joint:
            if baseline.get("pressureJumpBackoffEnabled") is not False or campaign.get(
                "backoffPath"
            ) != dict(baseline, pressureJumpBackoffEnabled=True):
                raise ValueError(
                    "joint comparison requires a separate backoff-only control"
                )
            expected["pressureJumpBackoffEnabled"] = True
        if (
            campaign["targetFamily"] != "d4-repeat"
            or campaign["auditScope"] not in ("d4-joint-v1", "d4-joint-v2")
            or baseline.get("authoritativeD4Enabled") is not False
            or any(
                baseline.get(key) is not True
                for key in (
                    "packedLeafEnabled",
                    "packedParentEnabled",
                    "separatorEnabled",
                    "h2EmptyGuardEnabled",
                )
            )
            or campaign["candidatePath"] != expected
        ):
            raise ValueError("D4 comparison must change only the orbit owner")
        earlier = json.loads(
            (
                Path(__file__).resolve().parents[1]
                / "fixtures"
                / "hashlife_d4_native_v1.json"
            ).read_text()
        )
        cases = [item["case"] for item in campaign["cases"]]
        scope = campaign.get("fixtureScope", "native-32mib-v1")
        if scope not in ("native-32mib-v1", "native-32mib-pressure40-v2"):
            raise ValueError("unrecognized D4 fixture scope")
        for previous in ("selection", "holdout"):
            cutover.validate_d4_corpus(
                {"selection": earlier[previous], "holdout": cases}, scope
            )
    names: set[str] = set()
    pressure = 0
    native_targets = 0
    for item in campaign["cases"]:
        case = item["case"]
        if case["name"] in names or item["baseDispatch"] not in (
            "native",
            "none",
            "unrestricted",
        ):
            raise ValueError("duplicate case name or unrecognized base dispatch check")
        names.add(case["name"])
        if case["family"] == "near-pressure":
            if (
                campaign["schemaVersion"] == 2
                and case.get("allocationHardLimitBytes") != PRESSURE_CAP
            ):
                raise ValueError(
                    "near-pressure workloads must use the registered 32 MiB cap"
                )
            pressure += 1
        if (
            case["family"] == campaign["targetFamily"]
            and item["baseDispatch"] == "native"
        ):
            native_targets += 1
    if (campaign["schemaVersion"] == 2 and not pressure) or (
        campaign["requireNativeBaseTarget"] and native_targets < 2
    ):
        raise ValueError("required pressure or native target controls are missing")


def write_json(path: Path, data: object) -> None:
    with path.open("x") as output:
        json.dump(data, output, indent=2, allow_nan=False)
        output.write("\n")


def register(args: argparse.Namespace) -> None:
    manifest = args.campaign.resolve(strict=True)
    campaign: Campaign = json.loads(manifest.read_text())
    validate_campaign(campaign)
    artifacts = {
        key: getattr(args, key).resolve(strict=True) for key in artifact_names(campaign)
    }
    candidate_source = source_revision()
    if artifacts["baseline"] == artifacts["candidate"]:
        raise ValueError("register distinct baseline and candidate executables")
    args.output.mkdir()
    registration = {
        "schemaVersion": campaign["schemaVersion"],
        "revision": candidate_source,
        "binarySourceRevision": validate_binary_source(args.binary_source_revision),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "campaign": str(manifest),
        "campaignSha256": cutover.digest(manifest),
        "driverSha256": cutover.digest(Path(__file__)),
        "controllerSha256": cutover.digest(Path(cutover.__file__)),
        "artifacts": {
            key: {"path": str(path), "sha256": cutover.digest(path)}
            for key, path in artifacts.items()
        },
    }
    write_json(args.output / "registration.json", registration)


def validate_registration(
    registration: Registration,
) -> tuple[Campaign, dict[str, Path]]:
    if (
        type(registration["schemaVersion"]) is not int
        or registration["schemaVersion"] not in (2, 3)
        or registration["machine"] != "arm64"
        or platform.system() != "Darwin"
        or platform.platform() != registration["platform"]
        or source_revision() != registration["revision"]
    ):
        raise ValueError("registered source or platform differs")
    validate_binary_source(registration["binarySourceRevision"])
    manifest = Path(registration["campaign"])
    if (
        cutover.digest(manifest) != registration["campaignSha256"]
        or cutover.digest(Path(__file__)) != registration["driverSha256"]
        or cutover.digest(Path(cutover.__file__)) != registration["controllerSha256"]
    ):
        raise ValueError("registered campaign or runner differs")
    campaign: Campaign = json.loads(manifest.read_text())
    validate_campaign(campaign)
    if campaign["schemaVersion"] != registration["schemaVersion"]:
        raise ValueError("campaign and registration versions differ")
    artifacts = {
        key: Path(registration["artifacts"][key]["path"])
        for key in artifact_names(campaign)
    }
    if any(
        cutover.digest(path) != registration["artifacts"][key]["sha256"]
        for key, path in artifacts.items()
    ):
        raise ValueError("registered executable differs")
    return campaign, artifacts


def measured_ratio(left: TimingSample | Sample, right: TimingSample | Sample) -> float:
    a = left["measurement"]["elapsedNanos"]
    b = right["measurement"]["elapsedNanos"]
    if not (positive(a) and positive(b)):
        raise ValueError("missing positive elapsed time")
    return b / a


def paired_rss_ratio(samples: Mapping[str, Sample]) -> float:
    baseline = samples["baseline"].get("observedChildPeakRssBytes")
    candidate = samples["candidate"].get("observedChildPeakRssBytes")
    if (
        type(baseline) is not int
        or type(candidate) is not int
        or baseline <= 0
        or candidate <= 0
    ):
        raise ValueError("missing comparable process peak RSS")
    return candidate / baseline


def orbit_overlap_lower(
    sample: Mapping[str, object], logical: int, inline: int, solver: int
) -> int:
    """Use only heap observed while the same engine lives through the report."""

    def series(key: str) -> list[int]:
        raw = sample.get(key)
        if type(raw) is not list:
            raise ValueError("invalid D4 engine lifetime evidence")
        values = cast(list[object], raw)
        if (
            len(values) != 9
            or any(type(x) is not int or not 0 < x <= logical for x in values[:3])
            or any(values[3:])
        ):
            raise ValueError("invalid D4 engine lifetime evidence")
        return cast(list[int], values[:3])

    peaks = series("allocationPhaseRequestedPeakBytes")
    live = series("allocationPhaseRequestedLiveBytes")
    charged = sample.get("engineAccountedInlineLowerBoundBytes")
    if (
        type(charged) is not int
        or not 0 < charged <= inline
        or any(peaks[i] < max(live[max(0, i - 1)], live[i]) for i in range(3))
        or logical - live[0] != solver
    ):
        raise ValueError("invalid D4 engine lifetime evidence")
    return max(0, peaks[2] - live[0]) + charged


def audit_bounds(sample: Mapping[str, object], orbit: bool = False) -> tuple[int, int]:
    upper = sample["processRustAllocationPeakUpperBoundBytes"]
    logical = sample["processRustLogicalPeakUpperBoundBytes"]
    inline = sample["engineAccountedInlineUpperBoundBytes"]
    solver = sample["solverLogicalAllocationPeakLowerBoundBytes"]
    retained = sample["observedRetainedHighWaterBytes"]
    limit = sample["trackedMemoryLimitBytes"]
    if (
        type(upper) is not int
        or type(logical) is not int
        or type(inline) is not int
        or type(solver) is not int
        or type(retained) is not int
        or type(limit) is not int
        or not 0 < solver <= logical <= upper
        or not 0 < inline
        or not 0 < retained <= logical + inline
        or upper + inline > limit
    ):
        raise ValueError("invalid allocation audit bounds")
    lower = max(solver, retained)
    if orbit and sample.get("allocationAuditScope") == "d4-joint-v2":
        lower = max(lower, orbit_overlap_lower(sample, logical, inline, solver))
    return logical + inline, lower


def check_d4_execution(
    sample: Mapping[str, object],
    family: str,
    candidate: bool,
    scope: str = "d4-joint-v1",
    require_pressure: bool = True,
) -> None:
    measurement = cast(Measurement, sample["measurement"])
    path = measurement["pathReceipt"]
    if (
        sample.get("allocationAuditScope") != scope
        or measurement.get("profile") != "interface8"
    ):
        raise ValueError("D4 measurement lacks the registered acquisition scope")
    if family == "near-pressure" and require_pressure:
        count = path.get("gcEngineSliceCount")
        maximum = path.get("gcEngineSliceMaxUnits")
        if (
            type(count) is not int
            or count <= 0
            or type(maximum) is not int
            or not 0 < maximum <= 4096
        ):
            raise ValueError("D4 pressure run lacks bounded GC slices")
    if candidate and family == "d4-repeat":
        for key in (
            "authoritativeD4OrbitRecords",
            "authoritativeD4Transforms",
            "authoritativeD4SharedNonidentityRoots",
        ):
            value = path.get(key)
            if type(value) is not int or value <= 0:
                raise ValueError(f"missing D4 execution witness {key}")


def check_spatial_execution(
    sample: Mapping[str, object], case: WorkloadCase, candidate: bool
) -> bool:
    path = cast(Measurement, sample["measurement"])["pathReceipt"]
    lanes = path.get("spatialProjectedLanes")
    warm = path.get("spatialWarmHitDelta")
    warm_projected = path.get("spatialWarmProjectedDelta")
    if (
        type(lanes) is not int
        or lanes < 0
        or type(warm) is not int
        or warm < 0
        or type(warm_projected) is not int
        or warm_projected < 0
    ):
        raise ValueError("missing spatial dispatch evidence")
    if not candidate and lanes != 0:
        raise ValueError("disabled spatial path dispatched a lane")
    if case["workload"].get("operation") == "wide-soup-warm" and (
        warm == 0 or warm_projected != 0
    ):
        raise ValueError(
            "warm control did not bypass projected work with a resident result"
        )
    return case["family"] != "spatial-wide" or not candidate or lanes > 0


def validate_pair(
    samples: Mapping[str, Sample],
    item: Entry,
    campaign: Campaign,
    previous_digest: str | None,
) -> tuple[str, float, bool, bool]:
    case = item["case"]
    cap = case.get("allocationHardLimitBytes", 896 * 1024 * 1024)
    if campaign["schemaVersion"] == 3 and (type(cap) is not int or cap <= 0):
        raise ValueError("invalid allocation cap")
    digests = {sample["measurement"]["exactDigest"] for sample in samples.values()}
    if (
        len(digests) != 1
        or not all(digests)
        or (previous_digest is not None and previous_digest not in digests)
    ):
        raise ValueError("exact outputs differ across the registered workload")
    request_pins = {sample["requestSha256"] for sample in samples.values()}
    if len(request_pins) != 1:
        raise ValueError("timing, control and memory requests differ")
    if campaign["schemaVersion"] == 3:
        paired_rss_ratio(samples)
    pressure_passes = True
    dispatch_passes = True
    for role, sample in samples.items():
        measurement = sample["measurement"]
        path = measurement["pathReceipt"]
        base = path["baseTransitionLanes"]
        native = path["nativeBaseTransitionLanes"]
        if type(base) is not int or type(native) is not int or not 0 <= native <= base:
            raise ValueError("invalid base kernel accounting")
        if item["baseDispatch"] == "native" and native < 4:
            dispatch_passes = False
        if item["baseDispatch"] == "none" and base:
            dispatch_passes = False
        if role.startswith("backoff"):
            if "backoffPath" not in campaign:
                raise ValueError("backoff sample lacks a registered control")
            expected_path = campaign["backoffPath"]
        else:
            expected_path = (
                campaign["candidatePath"]
                if role.startswith("candidate")
                else campaign["baselinePath"]
            )
        if any(path.get(key) is not value for key, value in expected_path.items()):
            raise ValueError("compiled path did not match registration")
        if campaign["targetFamily"] in ("d4-repeat", "spatial-wide"):
            check_d4_execution(
                sample,
                case["family"],
                role.startswith("candidate"),
                campaign["auditScope"],
                campaign["schemaVersion"] == 2,
            )
        if campaign["targetFamily"] == "spatial-wide":
            dispatch_passes &= check_spatial_execution(
                sample, case, role.startswith("candidate")
            )
        peak = measurement["memoryEvidence"]["sampledOwnedPeakBytes"]
        retained = sample["observedRetainedHighWaterBytes"]
        if (
            type(peak) is not int
            or type(retained) is not int
            or not 0 < peak <= cap
            or not 0 <= retained <= cap
            or sample["trackedMemoryLimitBytes"] != cap
        ):
            raise ValueError("engine-owned allocation exceeds registration")
        if measurement["fullGridMaterializations"] != 0:
            raise ValueError("advancement materialized a full grid")
        if (
            campaign["schemaVersion"] == 2
            and case["family"] == "near-pressure"
            and (peak < PRESSURE_FLOOR or path["gcRuns"] <= 0)
        ):
            pressure_passes = False
    orbit = case["workload"]["kind"] == "d4-orbit"
    candidate_upper, _ = audit_bounds(samples["candidate_audit"], orbit)
    _, baseline_lower = audit_bounds(samples["baseline_audit"], orbit)
    owned_ratio = candidate_upper / baseline_lower
    if joint_comparison(campaign):
        backoff_upper, _ = audit_bounds(samples["backoff_audit"], orbit)
        owned_ratio = max(owned_ratio, backoff_upper / baseline_lower)
    return digests.pop(), owned_ratio, pressure_passes, dispatch_passes


def run(args: argparse.Namespace) -> None:
    registration_file = args.registration.resolve(strict=True)
    registration_hash = cutover.digest(registration_file)
    registration = json.loads(registration_file.read_text())
    campaign, artifacts = validate_registration(registration)
    out = registration_file.parent
    tasks = campaign["cases"]
    ordinal = 0
    seen: set[tuple[int, str]] = set()
    raw = out / "children"
    raw.mkdir()
    digests: dict[str, str] = {}
    max_owned_ratio: float = 0
    rss_ratios: dict[str, list[float]] = {item["case"]["name"]: [] for item in tasks}
    pressure_failures: set[str] = set()
    dispatch_failures: set[str] = set()
    trials: list[dict[str, dict[str, list[float]]]] = []
    with (out / "pairs.jsonl").open("x") as pair_log:
        for trial in range(TRIALS):
            ratios: dict[str, dict[str, list[float]]] = {}
            trials.append(ratios)
            for item in tasks[trial:] + tasks[:trial]:
                case = item["case"]
                name = case["name"]
                ratios[name] = {"control": [], "candidate": []}
                if joint_comparison(campaign):
                    ratios[name]["backoff"] = []
                for pair in range(WARMUPS + PAIRS):
                    groups = [
                        [("baseline", "baseline"), ("candidate", "candidate")],
                        [("control_left", "baseline"), ("control_right", "baseline")],
                        [
                            ("baseline_audit", "baseline_audit"),
                            ("candidate_audit", "candidate_audit"),
                        ],
                    ]
                    if joint_comparison(campaign):
                        groups.append(
                            [
                                ("backoff_only", "backoff_only"),
                                ("backoff_audit", "backoff_audit"),
                            ]
                        )
                    reverse = (pair + trial) % 2
                    if reverse:
                        groups[0], groups[1] = groups[1], groups[0]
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
                    pair_log.write(
                        json.dumps(
                            {
                                "trial": trial,
                                "case": name,
                                "pair": pair,
                                "excluded": pair < WARMUPS,
                                "samples": samples,
                            }
                        )
                        + "\n"
                    )
                    pair_log.flush()
                    digest, owned_ratio, pressure_passes, dispatch_passes = (
                        validate_pair(samples, item, campaign, digests.get(name))
                    )
                    if not pressure_passes:
                        pressure_failures.add(name)
                    if not dispatch_passes:
                        dispatch_failures.add(name)
                    digests[name] = digest
                    max_owned_ratio = max(max_owned_ratio, owned_ratio)
                    control = measured_ratio(
                        samples["control_left"], samples["control_right"]
                    )
                    candidate = measured_ratio(
                        samples["baseline"], samples["candidate"]
                    )
                    rss_ratio = (
                        paired_rss_ratio(samples)
                        if campaign["schemaVersion"] == 3
                        else None
                    )
                    if pair >= WARMUPS:
                        ratios[name]["control"].append(control)
                        ratios[name]["candidate"].append(candidate)
                        if rss_ratio is not None:
                            rss_ratios[name].append(rss_ratio)
                        if joint_comparison(campaign):
                            ratios[name]["backoff"].append(
                                measured_ratio(
                                    samples["baseline"], samples["backoff_only"]
                                )
                            )
                print(
                    f"trial {trial + 1} {name}: {statistics.median(ratios[name]['candidate']):.5f}"
                    f" A/A={statistics.median(ratios[name]['control']):.5f}",
                    flush=True,
                )
    if cutover.digest(registration_file) != registration_hash:
        raise ValueError("registration changed during measurement")
    validate_registration(registration)
    timing = qualify_timing(timing_campaign(campaign), trials)
    backoff_timing = None
    if joint_comparison(campaign):
        backoff_trials = [
            {
                name: {"candidate": values["backoff"], "control": values["control"]}
                for name, values in trial.items()
            }
            for trial in trials
        ]
        backoff_timing = qualify_timing(timing_campaign(campaign), backoff_trials)
    report: dict[str, object] = {
        "schemaVersion": campaign["schemaVersion"],
        "registrationSha256": registration_hash,
        "revision": registration["revision"],
        "timing": timing,
        "trials": trials,
        "exactDigests": digests,
        "maxConservativeOwnedRatio": max_owned_ratio,
        "memoryGatePassed": max_owned_ratio <= MAX_OWNED_RATIO,
        "pressureGatePassed": not pressure_failures,
        "pressureFailures": sorted(pressure_failures),
        "dispatchGatePassed": not dispatch_failures,
        "dispatchFailures": sorted(dispatch_failures),
        "qualified": timing["qualified"]
        and max_owned_ratio <= MAX_OWNED_RATIO
        and not pressure_failures
        and not dispatch_failures
        and (
            backoff_timing is None
            or all(
                w["regressionGatePassed"] for w in backoff_timing["workloads"].values()
            )
        ),
    }
    if campaign["schemaVersion"] == 3:
        rss_medians = {
            name: statistics.median(values) for name, values in rss_ratios.items()
        }
        report.pop("pressureGatePassed")
        report.pop("pressureFailures")
        report["qualificationKind"] = "performance"
        report["rssMedianRatios"] = rss_medians
        report["rssGatePassed"] = all(
            ratio <= MAX_OWNED_RATIO for ratio in rss_medians.values()
        )
        report["performanceQualified"] = bool(
            report.pop("qualified") and report["rssGatePassed"]
        )
    if backoff_timing is not None:
        report["backoffControlTiming"] = backoff_timing
    write_json(out / "report.json", report)
    print(
        json.dumps(
            {key: val for key, val in report.items() if key != "trials"}, indent=2
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    create = commands.add_parser("register")
    create.add_argument("--campaign", type=Path, required=True)
    create.add_argument("--output", type=Path, required=True)
    create.add_argument("--binary-source-revision", required=True)
    for key in JOINT_ARTIFACTS:
        create.add_argument(
            "--" + key.replace("_", "-"), type=Path, required=key in ARTIFACTS
        )
    create.set_defaults(action=register)
    measure = commands.add_parser("run")
    measure.add_argument("--registration", type=Path, required=True)
    measure.set_defaults(action=run)
    args = parser.parse_args()
    args.action(args)


if __name__ == "__main__":
    main()
