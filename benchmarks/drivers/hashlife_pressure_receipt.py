"""Versioned public HashLife pressure receipts, independent of legacy traces."""

import json
from collections.abc import Mapping
from typing import Any, cast

PREFIX = "hashlife_receipt "
FEATURES = (
    "authoritative",
    "pressure_jump_backoff",
    "pressure_reuse_tasks",
    "pressure_flat_answer",
    "pressure_compact_answer",
    "pressure_dense_active",
    "pressure_compact_active",
    "pressure_sharded_active",
    "pressure_result_reclaim",
    "resumable_gc",
    "compact_shape_index",
    "compact_node_index",
    "compact_transform_index",
)
SNAPSHOT_NUMBERS = (
    "generation",
    "hard_bytes",
    "sampled_peak_bytes",
    "gc_runs",
    "nodes_before_compact",
    "nodes_after_compact",
    "reclaimed_slot_reuses",
)
SEGMENT_NUMBERS = ("start", "generation", "nodes", "gc_runs_total")


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate receipt field")
        result[key] = value
    return result


def parse(stderr: str) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in stderr.splitlines():
        if not line.startswith(PREFIX):
            if line.startswith("hashlife_receipt"):
                raise ValueError("malformed receipt prefix")
            continue
        raw: object = json.loads(line[len(PREFIX) :], object_pairs_hook=unique_object)
        if not isinstance(raw, dict):
            raise ValueError("receipt must be an object")
        record = cast(dict[str, Any], raw)
        kind = record.get("kind")
        if type(record.get("version")) is not int or record["version"] != 1:
            raise ValueError("unsupported receipt version")
        common = {"version", "kind", "phase"}
        numbers: tuple[str, ...]
        booleans: tuple[str, ...]
        if kind == "snapshot":
            expected = (
                common | set(FEATURES) | set(SNAPSHOT_NUMBERS) | {"reuse_available"}
            )
            numbers, booleans = SNAPSHOT_NUMBERS, (*FEATURES, "reuse_available")
            phases = {"loaded", "target", "advance"}
        elif kind == "segment":
            expected = common | set(SEGMENT_NUMBERS) | {"compacted"}
            numbers, booleans = SEGMENT_NUMBERS, ("compacted",)
            phases = {"denied", "reclaimed", "committed"}
        else:
            raise ValueError("unsupported receipt kind")
        if (
            set(record) != expected
            or not isinstance(record.get("phase"), str)
            or record["phase"] not in phases
            or any(
                type(record[name]) is not int or record[name] < 0 for name in numbers
            )
            or any(type(record[name]) is not bool for name in booleans)
        ):
            raise ValueError("malformed receipt fields")
        records.append(record)
    if not records:
        raise ValueError("no typed pressure receipts")
    return records


def target(records: list[dict[str, Any]]) -> dict[str, Any]:
    selected = [
        r for r in records if r["kind"] == "snapshot" and r["phase"] == "target"
    ]
    if len(selected) != 1:
        raise ValueError("missing or duplicate target receipt")
    return selected[0]


def segment_compacted(records: list[dict[str, Any]]) -> bool:
    denied: Mapping[str, Any] | None = None
    for event in records:
        if event["kind"] != "segment":
            continue
        if event["phase"] == "denied":
            denied = event
        elif event["phase"] == "reclaimed":
            if (
                denied is not None
                and event["compacted"]
                and event["generation"] == denied["generation"]
                and event["start"] == denied["start"]
                and event["gc_runs_total"] > denied["gc_runs_total"]
                and event["nodes"] < denied["nodes"]
            ):
                return True
            denied = None
        else:
            denied = None
    return False
