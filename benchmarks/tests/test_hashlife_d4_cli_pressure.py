import tempfile
import unittest
import json
import os
from python_process import run
from pathlib import Path

from benchmarks.drivers import hashlife_d4_cli_pressure as pressure
from benchmarks.drivers import hashlife_cutover as cutover
from benchmarks.drivers import hashlife_pressure_receipt as receipt


class PressureChecks(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("ASL_RECEIPT_CLI"), "requires the separately built public CLI"
    )
    def test_public_cli_receipt_is_accepted_by_the_qualification_parser(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            env = os.environ.copy()
            env.pop("ASL_TRACE_HASHLIFE_MEMORY", None)
            env["ASL_TRACE_HASHLIFE_RECEIPT"] = "1"
            result = run(
                [
                    os.environ["ASL_RECEIPT_CLI"],
                    "--headless",
                    "--pattern",
                    "glider",
                    "--target-generation",
                    "4",
                    "--export-rle",
                    str(Path(directory) / "out.rle"),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            target = receipt.target(receipt.parse(result.stderr))
            self.assertEqual(target["generation"], 4)
            self.assertIsInstance(target["authoritative"], bool)

    def test_registration_versions_pin_the_typed_parser_and_keep_legacy(self) -> None:
        self.assertEqual(
            pressure.registered_receipt_format({"schemaVersion": 3}), "legacy-v1"
        )
        typed = {
            "schemaVersion": 4,
            "receiptFormat": "json-v1",
            "receiptSha256": cutover.digest(Path(receipt.__file__)),
        }
        self.assertEqual(pressure.registered_receipt_format(typed), "json-v1")
        for bad in (
            {"schemaVersion": 3, "receiptFormat": "json-v1"},
            typed | {"receiptSha256": "wrong"},
            typed | {"schemaVersion": True},
            {"schemaVersion": 4},
            {"schemaVersion": 99},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pressure.registered_receipt_format(bad)

    def test_typed_receipts_reject_malformed_duplicate_and_wrong_types(self) -> None:
        snapshot: dict[str, object] = {name: False for name in receipt.FEATURES}
        snapshot.update({name: 0 for name in receipt.SNAPSHOT_NUMBERS})
        snapshot.update(
            version=1,
            kind="snapshot",
            phase="target",
            generation=256,
            hard_bytes=33554432,
            sampled_peak_bytes=25165824,
            gc_runs=1,
            nodes_before_compact=10,
            nodes_after_compact=8,
            reuse_available=False,
            authoritative=True,
        )
        line = receipt.PREFIX + json.dumps(snapshot) + "\n"
        self.assertTrue(pressure.check_typed_candidate(line, 256)["compacted"])
        plan: pressure.PressurePlan = {
            "schemaVersion": 3,
            "name": "test",
            "seed": 1,
            "width": 120,
            "height": 60,
            "targetGeneration": 256,
            "candidateLimitMiB": 32,
            "referenceLimitMiB": 896,
            "minimumSampledOwnedBytes": 24 * 1024 * 1024,
            "comparisonKind": "d4-only-v1",
        }
        pressure.check_typed_profile(line, plan, True)
        with self.assertRaises(ValueError):
            pressure.check_typed_profile(line, plan, False)
        for bad in (
            "",
            line + line,
            line + "hashlife_receipt-malformed\n",
            line.replace('"version": 1', '"version": 2'),
            line.replace('"gc_runs": 1', '"gc_runs": true'),
            line.replace('"phase": "target"', '"phase": "target", "phase": "target"'),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                pressure.check_typed_candidate(bad, 256)

    def test_typed_segment_witness_respects_order_and_generation(self) -> None:
        denied: dict[str, object] = {
            "version": 1,
            "kind": "segment",
            "phase": "denied",
            "start": 8,
            "generation": 8,
            "nodes": 100,
            "gc_runs_total": 0,
            "compacted": False,
        }
        reclaimed: dict[str, object] = denied | {
            "phase": "reclaimed",
            "nodes": 4,
            "gc_runs_total": 1,
            "compacted": True,
        }

        def line(value: dict[str, object]) -> str:
            return receipt.PREFIX + json.dumps(value) + "\n"

        self.assertTrue(
            receipt.segment_compacted(receipt.parse(line(denied) + line(reclaimed)))
        )
        self.assertFalse(
            receipt.segment_compacted(receipt.parse(line(reclaimed) + line(denied)))
        )
        self.assertFalse(
            receipt.segment_compacted(
                receipt.parse(line(denied) + line(reclaimed | {"generation": 9}))
            )
        )

    def test_legacy_trace_parser_rejects_ambiguous_and_empty_fields(self) -> None:
        trace = "hashlife_segment phase=denied nodes=10 last_denial=Some(Failure { size: 12 })"
        self.assertEqual(
            pressure.trace_fields(trace)["last_denial"], "Some(Failure { size: 12 })"
        )
        for malformed in (
            "",
            "hashlife_memory",
            "hashlife_memory stray phase=target",
            "hashlife_memory phase=target phase=other",
            "hashlife_memory phase=",
        ):
            with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                pressure.trace_fields(malformed)

    def test_variant_paths_are_distinct_and_refuse_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            first = pressure.staged_variant(root, "a" * 40, "d4-only-v1")
            second = pressure.staged_variant(root, "a" * 40, "d4-task-reuse-v1")
            self.assertNotEqual(first, second)
            with self.assertRaises(ValueError):
                pressure.staged_variant(root, "a" * 40, "../outside")
            (root / ("a" * 40)).symlink_to(root, target_is_directory=True)
            with self.assertRaises(ValueError):
                pressure.staged_variant(root, "a" * 40, "d4-only-v1")

    def test_segment_compaction_requires_matching_denial_and_node_drop(self) -> None:
        denied = "hashlife_segment phase=denied start=16 generation=16 nodes=100 gc_runs_total=0"
        reclaimed = "hashlife_segment phase=reclaimed start=16 generation=16 nodes=4 gc_runs_total=1 gc_reason=compacted"
        self.assertTrue(pressure.segment_compacted([denied, reclaimed]))
        for changed in (
            reclaimed.replace("nodes=4", "nodes=100"),
            reclaimed.replace("generation=16", "generation=17"),
            reclaimed.replace("gc_runs_total=1", "gc_runs_total=0"),
            reclaimed.replace(
                "gc_reason=compacted", "gc_reason=pressure_cache_release"
            ),
        ):
            self.assertFalse(pressure.segment_compacted([denied, changed]))
        self.assertFalse(pressure.segment_compacted([reclaimed]))

    def test_profile_and_fixed_limits_fail_closed(self) -> None:
        pressure.check_profile("hashlife_d4 phase=target authoritative=true\n", True)
        pressure.check_profile(
            "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=true\n",
            True,
            True,
        )
        with self.assertRaises(ValueError):
            pressure.check_profile(
                "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false\n",
                True,
                True,
            )
        with self.assertRaises(ValueError):
            pressure.check_profile(
                "hashlife_d4 phase=target authoritative=false\n", True
            )
        plan = {
            "schemaVersion": 3,
            "name": "test",
            "seed": 42,
            "width": 120,
            "height": 60,
            "targetGeneration": 256,
            "candidateLimitMiB": 32,
            "referenceLimitMiB": 896,
            "minimumSampledOwnedBytes": 24 * 1024 * 1024,
        }
        pressure.validate_plan(plan)
        for key, bad in (
            ("candidateLimitMiB", 33),
            ("minimumSampledOwnedBytes", 1),
            ("referenceLimitMiB", 32),
            ("width", 0),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pressure.validate_plan(plan | {key: bad})

    def test_task_reuse_profile_requires_exact_flags(self) -> None:
        good = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false pressure_reuse_tasks=true\n"
        pressure.check_profile(good, True, False, True)
        for changed in (
            good.replace("pressure_reuse_tasks=true", "pressure_reuse_tasks=false"),
            good.replace("pressure_jump_backoff=false", "pressure_jump_backoff=true"),
        ):
            with self.assertRaises(ValueError):
                pressure.check_profile(changed, True, False, True)

    def test_d4_only_profile_rejects_backoff_and_task_reuse(self) -> None:
        good = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false pressure_reuse_tasks=false\n"
        pressure.check_profile(good, True, False, False)
        for name in ("pressure_jump_backoff", "pressure_reuse_tasks"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pressure.check_profile(
                    good.replace(name + "=false", name + "=true"), True, False, False
                )

    def test_flat_profile_requires_every_transitive_feature(self) -> None:
        head = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false pressure_reuse_tasks=true "
        trace = (
            head
            + " ".join(key + "=true" for key in pressure.FLAT_TRACE)
            + " compact_node_index=false compact_transform_index=false\n"
        )
        pressure.check_profile(trace, True, False, True, True)
        for key in ("compact_node_index", "compact_transform_index"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pressure.check_profile(
                    trace.replace(key + "=false", key + "=true"),
                    True,
                    False,
                    True,
                    True,
                )
        for key in pressure.FLAT_TRACE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                pressure.check_profile(
                    trace.replace(key + "=true", key + "=false"),
                    True,
                    False,
                    True,
                    True,
                )
        node_trace = trace.replace(
            "compact_node_index=false", "compact_node_index=true"
        )
        pressure.check_profile(node_trace, True, False, True, True, True)
        with self.assertRaises(ValueError):
            pressure.check_profile(trace, True, False, True, True, True)
        with self.assertRaises(ValueError):
            pressure.check_profile(
                node_trace.replace(
                    "compact_transform_index=false", "compact_transform_index=true"
                ),
                True,
                False,
                True,
                True,
                True,
            )

    def test_combined_profile_requires_both_flags(self) -> None:
        good = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=true pressure_reuse_tasks=true\n"
        pressure.check_profile(good, True, True, True)
        for bad in (
            good.replace("pressure_jump_backoff=true", "pressure_jump_backoff=false"),
            good.replace("pressure_reuse_tasks=true", "pressure_reuse_tasks=false"),
        ):
            with self.assertRaises(ValueError):
                pressure.check_profile(bad, True, True, True)

    def test_requires_actual_reclamation_and_pressure(self) -> None:
        prefix = (
            "hashlife_memory phase=target generation=256 hard_bytes=33554432 "
            "sampled_peak_bytes=25165824\n"
        )
        gc = "hashlife_reclamation phase=target gc_runs=1 nodes_before_compact=10 nodes_after_compact=8\n"
        self.assertTrue(pressure.check_candidate(prefix + gc, 256)["compacted"])
        for bad in (
            prefix.replace("25165824", "25165823") + gc,
            prefix + gc.replace("nodes_after_compact=8", "nodes_after_compact=10"),
            prefix + gc.replace("gc_runs=1", "gc_runs=0"),
            prefix.replace("generation=256", "generation=255") + gc,
        ):
            with self.assertRaises(ValueError):
                pressure.check_candidate(bad, 256)

    def test_reuse_is_accepted_and_nonpositive_rejected(self) -> None:
        base = (
            "hashlife_memory phase=target generation=256 hard_bytes=33554432 sampled_peak_bytes=26000000\n"
            "hashlife_reclamation phase=target gc_runs=1 nodes_before_compact=10 nodes_after_compact=10\n"
        )
        self.assertTrue(
            pressure.check_candidate(
                base + "hashlife_reuse phase=target reclaimed_slot_reuses=1\n", 256
            )["reused"]
        )
        with self.assertRaises(ValueError):
            pressure.check_candidate(
                base + 2 * "hashlife_reuse phase=target reclaimed_slot_reuses=1\n", 256
            )
        with self.assertRaises(ValueError):
            pressure.check_candidate(
                base + "hashlife_reuse phase=target reclaimed_slot_reuses=0\n", 256
            )


if __name__ == "__main__":
    unittest.main()
