#!/usr/bin/env python3
"""Check two-tick discrepancies from the typed Rust importer's donor export."""

import argparse
import hashlib
import json
from pathlib import Path
from collections.abc import Callable
from importlib import import_module
from typing import NotRequired, Protocol, TypeVar, TypedDict, cast


class Solver(Protocol):
    def set(self, *, timeout: int) -> None: ...
    def add(self, formula: object) -> None: ...
    def check(self) -> object: ...


class Z3Api(Protocol):
    sat: object
    unsat: object

    def Bool(self, name: str) -> object: ...
    def BoolVal(self, value: bool) -> object: ...
    def If(self, condition: object, left: int, right: int) -> object: ...
    def Sum(self, items: list[object]) -> object: ...
    def And(self, *items: object) -> object: ...
    def Or(self, *items: object) -> object: ...
    def Xor(self, left: object, right: object) -> object: ...
    def Solver(self) -> Solver: ...
    def get_version_string(self) -> str: ...


# z3-solver does not publish a typed Python interface. This boundary describes
# only the operations used here; Z3 still constructs and solves every formula.
z3 = cast(Z3Api, import_module("z3"))
Point = tuple[int, int]
Key = tuple[int, int, int]
T = TypeVar("T")
U = TypeVar("U")


class QueryResult(TypedDict):
    backend: str
    status: str
    variables: int
    discrepancyAssignments: NotRequired[int]


class Receipt(TypedDict):
    schema: str
    sourceSha256: str
    mortonSha256: str
    inputSha256: str
    verifierSha256: str
    maskRowMajor: str
    affectedOutputCount: int
    twoStepResults: dict[str, QueryResult]
    oneStepWitnessOutputs: list[list[int]]
    mutationAddedCoordinate: list[int]
    mutationWitnessOutput: list[int]
    packedVariableLimit: int
    crossCheckedPackedWithSmt: bool
    z3Version: str


TILE = 8
PACKED_VARIABLE_LIMIT = 16
DONOR = "src/hashlife/canonical/h2_guard.rs"


def box(p: Point, radius: int) -> list[Point]:
    x, y = p
    return [
        (x + dx, y + dy)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
    ]


def variable_key(side: int, q: Point, holes: set[Point]) -> Key | None:
    x, y = q
    if 0 <= x < TILE and 0 <= y < TILE:
        return (side, x, y) if q in holes else None
    return (-1, x, y)


def discrepancy(
    p: Point,
    holes: set[Point],
    ticks: int,
    initial: Callable[[Key | None], T],
    life: Callable[[T, list[T]], T],
    different: Callable[[T, T], U],
) -> U:
    def start(side: int, q: Point) -> T:
        return initial(variable_key(side, q, holes))

    def step1(side: int, q: Point) -> T:
        return life(start(side, q), [start(side, v) for v in box(q, 1) if v != q])

    def value(side: int) -> T:
        if ticks == 1:
            return step1(side, p)
        return life(step1(side, p), [step1(side, q) for q in box(p, 1) if q != p])

    return different(value(0), value(1))


def packed_life(alive: int, neighbours: list[int]) -> int:
    ones = twos = fours = 0
    for cells in neighbours:
        carry = ones & cells
        ones ^= cells
        fours ^= twos & carry
        twos ^= carry
    # The eight-neighbour count is eligible only at 2 or 3. Eight wraps
    # these three bits to zero and is correctly excluded.
    return ~fours & twos & (ones | alive)


def packed_count(p: Point, holes: set[Point], ticks: int, keys: list[Key]) -> int:
    # Each bit is one assignment, with one periodic bit pattern per input.
    domain = (1 << (1 << len(keys))) - 1
    inputs = {
        key: (domain // ((1 << (1 << i)) + 1)) << (1 << i) for i, key in enumerate(keys)
    }

    def difference(left: int, right: int) -> int:
        return left ^ right

    return discrepancy(
        p,
        holes,
        ticks,
        lambda key: inputs.get(key, 0) if key is not None else 0,
        packed_life,
        difference,
    ).bit_count()


def solver_status(p: Point, holes: set[Point], ticks: int, keys: list[Key]) -> str:
    inputs = {key: z3.Bool("cell_%d_%d_%d" % key) for key in keys}

    def life(alive: object, cells: list[object]) -> object:
        count = z3.Sum([z3.If(cell, 1, 0) for cell in cells])
        return z3.Or(count == 3, z3.And(alive, count == 2))

    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(
        discrepancy(
            p,
            holes,
            ticks,
            lambda key: (
                inputs.get(key, z3.BoolVal(False))
                if key is not None
                else z3.BoolVal(False)
            ),
            life,
            z3.Xor,
        )
    )
    answer = solver.check()
    if answer not in (z3.sat, z3.unsat):
        raise RuntimeError(f"solver returned {answer} at {p}")
    return str(answer)


def query(p: Point, holes: set[Point], ticks: int, cross_check: bool) -> QueryResult:
    keys = sorted(
        {
            key
            for q in box(p, ticks)
            for side in range(2)
            if (key := variable_key(side, q, holes)) is not None
        }
    )
    if len(keys) > PACKED_VARIABLE_LIMIT:
        return {
            "backend": "smt",
            "status": solver_status(p, holes, ticks, keys),
            "variables": len(keys),
        }
    count = packed_count(p, holes, ticks, keys)
    status = "sat" if count else "unsat"
    if cross_check and status != solver_status(p, holes, ticks, keys):
        raise RuntimeError(f"packed count disagrees with SMT at {p}")
    return {
        "backend": "packed",
        "status": status,
        "variables": len(keys),
        "discrepancyAssignments": count,
    }


def affected(holes: set[Point]) -> list[Point]:
    return sorted({q for p in holes for q in box(p, 2)})


def independent_masks(holes: set[Point]) -> list[int]:
    def morton_bit(x: int, y: int) -> int:
        index = 0
        for i in range(2, -1, -1):
            index = index * 4 + 2 * ((y >> i) & 1) + ((x >> i) & 1)
        return 1 << (63 - index)

    masks: list[int] = []
    for reflected in (False, True):
        for rotations in range(4):
            mask = 0
            for x, y in holes:
                a, b = (7 - x if reflected else x), y
                for _ in range(rotations):
                    a, b = 7 - b, a
                mask |= morton_bit(a, b)
            masks.append(mask)
    return masks


def _authenticated_geometry(
    imported: dict[str, object],
) -> tuple[int, set[tuple[int, int]]]:
    mask_text = imported.get("rowMajorNwLsb")
    raw_masks = imported.get("mortonNwMsb")
    if not isinstance(mask_text, str) or not isinstance(raw_masks, list):
        raise ValueError("H2 donor mask fields are malformed")
    raw_masks = cast(list[object], raw_masks)
    if not all(isinstance(value, str) for value in raw_masks):
        raise ValueError("H2 donor Morton masks must be strings")
    mask = int(mask_text, 16)
    holes = {
        (x, y) for y in range(TILE) for x in range(TILE) if mask & (1 << (TILE * y + x))
    }
    masks = [int(value, 16) for value in raw_masks if isinstance(value, str)]
    if not 0 < mask < 1 << 64 or masks != independent_masks(holes):
        raise ValueError("H2 import differs from independent D4/Morton geometry")
    return mask, holes


def run(input_path: Path, source: Path, cross_check: bool) -> Receipt:
    payload = input_path.read_bytes()
    imported: object = json.loads(payload)
    if not isinstance(imported, dict):
        raise ValueError("H2 donor must be an object")
    imported = cast(dict[str, object], imported)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    morton_sha = hashlib.sha256(
        (source.parent.parent / "morton.rs").read_bytes()
    ).hexdigest()
    if (
        imported.get("schema") != "asimplelife-h2-donor-v2"
        or imported.get("sourceSha256") != source_sha
        or imported.get("mortonSha256") != morton_sha
    ):
        raise ValueError("H2 donor pin mismatch")
    mask, holes = _authenticated_geometry(imported)
    points = affected(holes)
    results = {f"{x},{y}": query((x, y), holes, 2, cross_check) for x, y in points}
    if {result["status"] for result in results.values()} != {"unsat"}:
        raise RuntimeError("two-tick miter distinguished admitted tiles")
    witnesses = [
        list(p) for p in points if query(p, holes, 1, cross_check)["status"] == "sat"
    ]
    if not witnesses:
        raise RuntimeError(
            "one-tick negative control did not distinguish admitted tiles"
        )
    mutant = holes | {(2, 3)}
    mutation_witness = next(
        (
            list(p)
            for p in affected(mutant)
            if query(p, mutant, 2, cross_check)["status"] == "sat"
        ),
        None,
    )
    if mutation_witness is None:
        raise RuntimeError("mask mutation was not rejected")
    return {
        "schema": "asimplelife-h2-cone-miter-v3",
        "mortonSha256": morton_sha,
        "sourceSha256": source_sha,
        "inputSha256": hashlib.sha256(payload).hexdigest(),
        "verifierSha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "maskRowMajor": f"0x{mask:016x}",
        "affectedOutputCount": len(points),
        "twoStepResults": results,
        "oneStepWitnessOutputs": witnesses,
        "mutationAddedCoordinate": [2, 3],
        "mutationWitnessOutput": mutation_witness,
        "packedVariableLimit": PACKED_VARIABLE_LIMIT,
        "crossCheckedPackedWithSmt": cross_check,
        "z3Version": z3.get_version_string(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument(
        "--source", type=Path, default=Path(__file__).resolve().parents[2] / DONOR
    )
    parser.add_argument("--cross-check", action="store_true")
    args = parser.parse_args()
    result = run(args.input, args.source, args.cross_check)
    with args.receipt.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
    backends = [q["backend"] for q in result["twoStepResults"].values()]
    print(
        json.dumps(
            {
                "affectedOutputs": len(backends),
                "packed": backends.count("packed"),
                "smt": backends.count("smt"),
                "twoStep": "unsat",
            }
        )
    )


if __name__ == "__main__":
    main()
