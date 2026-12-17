"""Validation and controls for the preregistered cutover workloads."""

from collections.abc import Mapping
from typing import NotRequired, TypedDict, cast

MODES = {
    "baseline": (False, False, False, False, False, False),
    "d4-joint": (False, True, True, False, False, False),
    "h2-guard": (False, True, True, False, False, False),
    "faq-four": (False, True, True, False, False, False),
    "warm": (True, False, False, False, False, False),
    "packed": (False, True, False, False, False, False),
    "separator": (False, False, True, False, False, False),
    "seven-mask": (False, False, False, True, False, False),
    "exhaustive-orientations": (False, False, False, False, False, True),
    "direct-canonical": (False, False, False, False, True, False),
    "packed-direct": (False, True, False, False, True, False),
    "packed-separator": (False, True, True, False, False, False),
    "packed-seven-mask": (False, True, False, True, False, False),
    "warm-packed": (True, True, False, False, False, False),
    "warm-separator": (True, False, True, False, False, False),
    "warm-seven-mask": (True, False, False, True, False, False),
    "warm-packed-seven-mask": (True, True, False, True, False, False),
}
KEYS = (
    "warmHit",
    "packedParent",
    "separator",
    "separatorCandidate",
    "directCanonical",
    "exhaustiveOrientations",
)


H2_BASE_MASK = 0x1008240000


class H2Workload(TypedDict):
    kind: str
    tiles: NotRequired[list[int]]
    bits_a: NotRequired[int]
    bits_b: NotRequired[int]
    level: NotRequired[int]


class H2Case(TypedDict):
    family: str
    name: str
    workload: H2Workload


class H2Corpus(TypedDict):
    selection: list[H2Case]
    holdout: list[H2Case]


def h2_guard_masks() -> set[int]:
    """Independent row-major D4 images of the preregistered sufficient mask."""
    masks: set[int] = set()
    for reflected in (False, True):
        for rotations in range(4):
            transformed = 0
            for y in range(8):
                for x in range(8):
                    if not (H2_BASE_MASK >> (y * 8 + x)) & 1:
                        continue
                    a, b = (7 - x if reflected else x), y
                    for _ in range(rotations):
                        a, b = 7 - b, a
                    transformed |= 1 << (b * 8 + a)
            masks.add(transformed)
    return masks


def validate_h2_targets(corpus: H2Corpus) -> None:
    masks = h2_guard_masks()
    if len(masks) != 8:
        raise ValueError("invalid H2 D4 mask orbit")
    split_words: list[set[int]] = []
    for split, all_cases in (
        ("selection", corpus["selection"]),
        ("holdout", corpus["holdout"]),
    ):
        words: set[int] = set()
        cases = [case for case in all_cases if case["family"] == "h2-empty"]
        if not cases:
            raise ValueError(f"missing H2 target cases in {split}")
        for case in cases:
            workload = case["workload"]
            if workload["kind"] == "h2-empty-quadrants":
                current = workload.get("tiles", [])
            elif workload["kind"] == "tile-pair":
                a, b = workload.get("bits_a"), workload.get("bits_b")
                if a is None or b is None:
                    raise ValueError("missing H2 periodic tile")
                current = [a, b]
                if workload.get("level", 0) < 5:
                    raise ValueError("H2 periodic target must be level at least 5")
            else:
                raise ValueError("unsupported H2 target workload")
            if not current or any(
                type(word) is not int
                or word <= 0
                or word >= 1 << 64
                or not any(word & ~mask == 0 for mask in masks)
                for word in current
            ):
                raise ValueError(f"H2 target outside certificate mask: {case['name']}")
            words.update(current)
        split_words.append(words)
    if split_words[0] & split_words[1]:
        raise ValueError("H2 target words overlap selection and holdout")


def d4_tile_orbit(bits: int) -> set[int]:
    result: set[int] = set()
    for reflected in (False, True):
        for rotations in range(4):
            word = 0
            for y in range(8):
                for x in range(8):
                    if (bits >> (y * 8 + x)) & 1:
                        a, b = (7 - x if reflected else x), y
                        for _ in range(rotations):
                            a, b = 7 - b, a
                        word |= 1 << (b * 8 + a)
            result.add(word)
    return result


class D4Case(TypedDict):
    name: str
    family: str
    seed: int
    workload: dict[str, object]
    allocationHardLimitBytes: NotRequired[int]


class D4Corpus(TypedDict):
    selection: list[D4Case]
    holdout: list[D4Case]


def validate_d4_corpus(corpus: D4Corpus, profile: str = "legacy") -> None:
    if profile == "legacy":
        families = {
            "d4-acquire": 4,
            "d4-repeat": 4,
            "snapshot-open": 2,
            "snapshot-round-trip": 2,
            "near-pressure": 2,
            "soup": 2,
        }
        pressure_limit = 32_000_000
    elif profile in ("native-32mib-v1", "native-32mib-pressure40-v2"):
        families = {
            "d4-acquire": 2,
            "d4-repeat": 2,
            "snapshot-open": 1,
            "snapshot-round-trip": 1,
            "near-pressure": 4,
        }
        pressure_limit = 33_554_432
    else:
        raise ValueError("unknown D4 corpus profile")
    split_orbits: list[set[int]] = []
    split_seeds: list[set[int]] = []
    for split, cases in (
        ("selection", corpus["selection"]),
        ("holdout", corpus["holdout"]),
    ):
        if len(cases) != sum(families.values()) or any(
            sum(c["family"] == name for c in cases) != count
            for name, count in families.items()
        ):
            raise ValueError(f"invalid D4 family inventory: {split}")
        if len({c["name"] for c in cases}) != len(cases):
            raise ValueError("duplicate D4 case name")
        seeds: set[int] = set()
        orbits: set[int] = set()
        for case in cases:
            family = case["family"]
            work = case["workload"]
            if type(case["seed"]) is not int or not 0 <= case["seed"] < 1 << 64:
                raise ValueError("invalid D4 case seed")
            seeds.add(case["seed"])
            if family in ("d4-acquire", "d4-repeat"):
                bits = work["bits"]
                if (
                    work["kind"] != "d4-orbit"
                    or type(bits) is not int
                    or not 0 < bits < 1 << 64
                    or work["repetitions"] != (1 if family == "d4-acquire" else 256)
                ):
                    raise ValueError("invalid D4 orbit workload")
                orbit = d4_tile_orbit(bits)
                if (
                    (work["shape_class"] == "asymmetric" and len(orbit) != 8)
                    or (work["shape_class"] == "symmetric" and not 2 <= len(orbit) <= 7)
                    or work["shape_class"] not in ("asymmetric", "symmetric")
                ):
                    raise ValueError("invalid D4 shape class")
                if (profile == "legacy" and case["seed"] != bits) or min(
                    orbit
                ) in orbits:
                    raise ValueError("reused D4 orbit")
                orbits.add(min(orbit))
            elif family in ("snapshot-open", "snapshot-round-trip", "near-pressure"):
                operation = "pressure-gc" if family == "near-pressure" else family
                expected_side = (
                    40
                    if profile == "native-32mib-pressure40-v2"
                    and split == "holdout"
                    and family == "near-pressure"
                    else 32
                )
                if (
                    work["kind"] != "d4-session"
                    or work["operation"] != operation
                    or work["side"] != expected_side
                    or work["generations"] != 128
                    or (
                        family == "near-pressure"
                        and case.get("allocationHardLimitBytes") != pressure_limit
                    )
                ):
                    raise ValueError("invalid D4 session workload")
            elif (
                work["kind"] != "seeded-soup"
                or work["side"] != 32
                or work["generations"] != 128
            ):
                raise ValueError("invalid D4 soup workload")
        if len(seeds) != len(cases):
            raise ValueError("reused D4 case seed")
        split_orbits.append(orbits)
        split_seeds.append(seeds)
    if split_orbits[0] & split_orbits[1] or split_seeds[0] & split_seeds[1]:
        raise ValueError("D4 selection and holdout overlap")


def d4_receipt(measurement: Mapping[str, object]) -> Mapping[str, int | bool]:
    value = measurement.get("pathReceipt")
    return cast(Mapping[str, int | bool], value) if isinstance(value, dict) else {}


class FaqDemand(TypedDict):
    kind: str
    words: list[int] | None
    frame: int
    marks: list[list[int]]
    seam: list[int]
    weights: list[int]
    work_budget: int
    repetitions: int
    background_side: NotRequired[int]
    prelude_generations: NotRequired[int]


def validate_faq_corpus(corpus: D4Corpus) -> None:
    """Keep the independently frozen marked-demand and real-root pressure scope."""
    splits: list[tuple[set[int], set[tuple[int, ...]], set[str]]] = []
    for cases in (corpus["selection"], corpus["holdout"]):
        expected = {
            "faq-cold": 2,
            "faq-warm": 2,
            "near-pressure": 2,
            "soups": 1,
            "snapshot-round-trip": 1,
        }
        if {
            family: sum(c["family"] == family for c in cases) for family in expected
        } != expected or len(cases) != 8:
            raise ValueError("invalid FAQ family inventory")
        if len({c["name"] for c in cases}) != len(cases):
            raise ValueError("duplicate FAQ case name")
        seeds: set[int] = set()
        sources: set[tuple[int, ...]] = set()
        for case in cases:
            seed = case["seed"]
            if type(seed) is not int or not 0 <= seed < 2**64 or seed in seeds:
                raise ValueError("invalid or reused FAQ seed")
            seeds.add(seed)
            if case.get("allocationHardLimitBytes") != 33_554_432:
                raise ValueError("FAQ cap must be 32 MiB")
            family = case["family"]
            if family in ("faq-cold", "faq-warm", "near-pressure"):
                work = cast(FaqDemand, case["workload"])
                words, frame = work["words"], work["frame"]
                marks = [[6, 7], [8, 7]] if frame == 0 else [[9, 7], [7, 7]]
                if (
                    work["kind"] != "faq-four-tick"
                    or frame not in (0, 1)
                    or type(frame) is not int
                    or work["marks"] != marks
                    or work["seam"] != [0, 1, 2, 3, 4, 5]
                    or work["weights"] != [2, 5]
                    or work["work_budget"] != 20_000
                    or any(type(v) is not int for v in work["seam"] + work["weights"])
                    or any(type(v) is not int for mark in work["marks"] for v in mark)
                    or not isinstance(words, list)
                    or len(words) != 4
                    or any(type(w) is not int or not 0 <= w < 2**64 for w in words)
                    or tuple(words) in sources
                ):
                    raise ValueError("invalid FAQ source or marked demand")
                sources.add(tuple(words))
                repetitions = (
                    16
                    if family == "faq-warm"
                    else (2 if family == "near-pressure" else 1)
                )
                if (
                    type(work.get("repetitions")) is not int
                    or work["repetitions"] != repetitions
                ):
                    raise ValueError("invalid FAQ repetition count")
                if family == "near-pressure":
                    if (
                        work.get("background_side") != 32
                        or work.get("prelude_generations") != 128
                    ):
                        raise ValueError(
                            "FAQ pressure must evolve its actual retained root"
                        )
                elif (
                    work.get("background_side", 0) != 0
                    or work.get("prelude_generations", 0) != 0
                ):
                    raise ValueError("unexpected FAQ prelude")
            elif family == "soups":
                if case["workload"] != {
                    "kind": "seeded-soup",
                    "side": 16,
                    "generations": 32,
                }:
                    raise ValueError("invalid FAQ soup control")
            elif case["workload"] != {
                "kind": "d4-session",
                "operation": "snapshot-round-trip",
                "side": 8,
                "generations": 8,
            }:
                raise ValueError("invalid FAQ snapshot control")
        splits.append((seeds, sources, {c["name"] for c in cases}))
    if any(splits[0][i] & splits[1][i] for i in range(3)):
        raise ValueError("FAQ selection and holdout overlap")


def object_map(value: object) -> Mapping[str, object]:
    if isinstance(value, dict):
        return cast(dict[str, object], value)
    return {}


def faq_activity(
    sample: Mapping[str, object], case: Mapping[str, object], candidate: bool
) -> bool:
    measurement = object_map(sample.get("measurement"))
    receipt = object_map(object_map(measurement.get("work")).get("faqFourTick"))
    workload = object_map(case.get("workload"))
    repetitions, budget = workload.get("repetitions"), workload.get("work_budget", 0)
    bound = receipt.get("workBound")
    if (
        type(repetitions) is not int
        or type(budget) is not int
        or type(bound) is not int
    ):
        return False
    assert (
        isinstance(repetitions, int)
        and isinstance(budget, int)
        and isinstance(bound, int)
    )
    return (
        sample.get("allocationAuditScope") == "faq-four-v1"
        and measurement.get("profile") == "interface8"
        and receipt.get("optimized") is candidate
        and type(receipt.get("repetitions")) is int
        and receipt["repetitions"] == repetitions
        and type(receipt.get("cacheHits")) is int
        and receipt["cacheHits"] == (repetitions - 1 if candidate else 0)
        and type(receipt.get("guardedSourceReads")) is int
        and receipt["guardedSourceReads"] == (93 if candidate else 0)
        and type(receipt.get("literalChartReads")) is int
        and receipt["literalChartReads"] == (0 if candidate else 256)
        and type(receipt.get("factors")) is int
        and receipt["factors"] == (115 if candidate else 0)
        and (0 < bound <= repetitions * budget if candidate else bound == 0)
        and receipt.get("contextLanes") == 64
        and receipt.get("legalContexts") == 50
    )


def aligned_session_lower(
    audit: Mapping[str, object], case: Mapping[str, object]
) -> int | None:
    """Lower bound at a phase whose entire interval owns the stack session.

    BeforeSolver records preexisting requested heap P. The audited scoped
    logical peak G and solver lower L satisfy P = G - L. A phase peak Q can
    include at most P preexisting bytes; its remainder and explicitly charged
    inline fields are disjoint and coexist at that phase's peak.
    """
    work = object_map(case.get("workload"))
    if work.get("kind") == "faq-four-tick" or (
        work.get("kind") == "seeded-soup"
        and audit.get("allocationAuditScope") == "faq-soup-v1"
    ):
        indices: tuple[int, ...] = (1,)
    elif (
        work.get("kind") == "d4-session"
        and work.get("operation") == "snapshot-round-trip"
    ):
        indices = (3, 4, 5, 6, 7)
    else:
        return None
    g = audit.get("processRustLogicalPeakUpperBoundBytes")
    lower = audit.get("solverLogicalAllocationPeakLowerBoundBytes")
    inline = audit.get("engineAccountedInlineLowerBoundBytes")
    inline_upper = audit.get("engineAccountedInlineUpperBoundBytes")
    phases = audit.get("allocationPhaseRequestedPeakBytes")
    if (
        type(g) is not int
        or type(lower) is not int
        or type(inline) is not int
        or type(inline_upper) is not int
        or not isinstance(phases, list)
    ):
        return None
    assert isinstance(g, int) and isinstance(lower, int)
    assert isinstance(inline, int) and isinstance(inline_upper, int)
    values = cast(list[object], phases)
    if (
        not 0 < lower <= g
        or not 0 < inline <= inline_upper
        or len(values) != 9
        or any(type(q) is not int or not 0 <= q <= g for q in values)
    ):
        return None
    q = max(cast(int, values[i]) for i in indices)
    if q == 0:
        return None
    return max(0, q - (g - lower)) + inline


def control_overlay(mode: str, faq_baseline: bool = False) -> dict[str, bool]:
    if mode == "faq-automatic" and not faq_baseline:
        return dict(zip(KEYS, MODES["faq-four"]))
    selected = "faq-four" if faq_baseline else mode
    controls: dict[str, bool] = dict(zip(KEYS, MODES[selected]))
    if selected == "h2-guard":
        controls["h2EmptyGuard"] = True
    if selected == "faq-four":
        controls["faqMarked"] = not faq_baseline
    return controls
