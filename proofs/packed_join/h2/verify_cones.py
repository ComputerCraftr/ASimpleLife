#!/usr/bin/env python3
"""Check two-tick discrepancies from the typed Rust importer's donor export."""

import argparse
import hashlib
import json
from pathlib import Path

import z3

TILE = 8
PACKED_VARIABLE_LIMIT = 16
DONOR = "src/hashlife/canonical/h2_guard.rs"


def box(p, radius):
    x, y = p
    return [(x + dx, y + dy) for dy in range(-radius, radius + 1)
            for dx in range(-radius, radius + 1)]


def variable_key(side, q, holes):
    x, y = q
    if 0 <= x < TILE and 0 <= y < TILE:
        return (side, x, y) if q in holes else None
    return (-1, x, y)


def discrepancy(p, holes, ticks, initial, life, different):
    def start(side, q):
        return initial(variable_key(side, q, holes))

    def step1(side, q):
        return life(start(side, q), [start(side, v) for v in box(q, 1) if v != q])

    def value(side):
        if ticks == 1:
            return step1(side, p)
        return life(step1(side, p), [step1(side, q) for q in box(p, 1) if q != p])

    return different(value(0), value(1))


def packed_life(alive, neighbours):
    ones = twos = fours = 0
    for cells in neighbours:
        carry = ones & cells
        ones ^= cells
        fours ^= twos & carry
        twos ^= carry
    # The eight-neighbour count is eligible only at 2 or 3. Eight wraps
    # these three bits to zero and is correctly excluded.
    return ~fours & twos & (ones | alive)


def packed_count(p, holes, ticks, keys):
    # Each bit is one assignment, with one periodic bit pattern per input.
    domain = (1 << (1 << len(keys))) - 1
    inputs = {key: (domain // ((1 << (1 << i)) + 1)) << (1 << i)
              for i, key in enumerate(keys)}
    return discrepancy(p, holes, ticks, lambda key: inputs.get(key, 0),
                       packed_life, lambda a, b: a ^ b).bit_count()


def solver_status(p, holes, ticks, keys):
    inputs = {key: z3.Bool("cell_%d_%d_%d" % key) for key in keys}

    def life(alive, cells):
        count = z3.Sum([z3.If(cell, 1, 0) for cell in cells])
        return z3.Or(count == 3, z3.And(alive, count == 2))

    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(discrepancy(p, holes, ticks, lambda key: inputs.get(key, z3.BoolVal(False)),
                           life, z3.Xor))
    answer = solver.check()
    if answer not in (z3.sat, z3.unsat):
        raise RuntimeError(f"solver returned {answer} at {p}")
    return str(answer)


def query(p, holes, ticks, cross_check):
    keys = sorted({key for q in box(p, ticks) for side in range(2)
                   if (key := variable_key(side, q, holes)) is not None})
    if len(keys) > PACKED_VARIABLE_LIMIT:
        return {"backend": "smt", "status": solver_status(p, holes, ticks, keys),
                "variables": len(keys)}
    count = packed_count(p, holes, ticks, keys)
    status = "sat" if count else "unsat"
    if cross_check and status != solver_status(p, holes, ticks, keys):
        raise RuntimeError(f"packed count disagrees with SMT at {p}")
    return {"backend": "packed", "status": status, "variables": len(keys),
            "discrepancyAssignments": count}


def affected(holes):
    return sorted({q for p in holes for q in box(p, 2)})


def independent_masks(holes):
    def morton_bit(x, y):
        index = 0
        for i in range(2, -1, -1):
            index = index * 4 + 2 * ((y >> i) & 1) + ((x >> i) & 1)
        return 1 << (63 - index)

    masks = []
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


def run(input_path, source, cross_check):
    payload = input_path.read_bytes()
    imported = json.loads(payload)
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    if imported["schema"] != "asimplelife-h2-donor-v1" or imported["sourceSha256"] != source_sha:
        raise ValueError("H2 donor pin mismatch")
    mask = int(imported["rowMajorNwLsb"], 16)
    holes = {(x, y) for y in range(TILE) for x in range(TILE) if mask & (1 << (TILE * y + x))}
    masks = [int(value, 16) for value in imported["mortonNwMsb"]]
    if not 0 < mask < 1 << 64 or masks != independent_masks(holes):
        raise ValueError("H2 import differs from independent D4/Morton geometry")
    points = affected(holes)
    results = {f"{x},{y}": query((x, y), holes, 2, cross_check) for x, y in points}
    if {result["status"] for result in results.values()} != {"unsat"}:
        raise RuntimeError("two-tick miter distinguished admitted tiles")
    witnesses = [list(p) for p in points if query(p, holes, 1, cross_check)["status"] == "sat"]
    if not witnesses:
        raise RuntimeError("one-tick negative control did not distinguish admitted tiles")
    mutant = holes | {(2, 3)}
    mutation_witness = next((list(p) for p in affected(mutant)
                             if query(p, mutant, 2, cross_check)["status"] == "sat"), None)
    if mutation_witness is None:
        raise RuntimeError("mask mutation was not rejected")
    return {
        "schema": "asimplelife-h2-cone-miter-v2",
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[3] / DONOR)
    parser.add_argument("--cross-check", action="store_true")
    args = parser.parse_args()
    result = run(args.input, args.source, args.cross_check)
    with args.receipt.open("x") as file:
        json.dump(result, file, indent=2, sort_keys=True)
        file.write("\n")
    backends = [q["backend"] for q in result["twoStepResults"].values()]
    print(json.dumps({"affectedOutputs": len(backends), "packed": backends.count("packed"),
                      "smt": backends.count("smt"), "twoStep": "unsat"}))


if __name__ == "__main__":
    main()
