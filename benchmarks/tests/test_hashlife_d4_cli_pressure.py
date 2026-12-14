import tempfile
import unittest
from pathlib import Path

from benchmarks.drivers import hashlife_d4_cli_pressure as pressure


class PressureChecks(unittest.TestCase):
    def test_legacy_trace_parser_rejects_ambiguous_and_empty_fields(self) -> None:
        trace = "hashlife_segment phase=denied nodes=10 last_denial=Some(Failure { size: 12 })"
        self.assertEqual(pressure.trace_fields(trace)["last_denial"], "Some(Failure { size: 12 })")
        for malformed in ("", "hashlife_memory", "hashlife_memory stray phase=target",
                          "hashlife_memory phase=target phase=other", "hashlife_memory phase="):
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
        for changed in (good.replace("pressure_reuse_tasks=true", "pressure_reuse_tasks=false"),
                        good.replace("pressure_jump_backoff=false", "pressure_jump_backoff=true")):
            with self.assertRaises(ValueError):
                pressure.check_profile(changed, True, False, True)

    def test_d4_only_profile_rejects_backoff_and_task_reuse(self) -> None:
        good = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false pressure_reuse_tasks=false\n"
        pressure.check_profile(good, True, False, False)
        for name in ("pressure_jump_backoff", "pressure_reuse_tasks"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pressure.check_profile(good.replace(name + "=false", name + "=true"), True, False, False)

    def test_flat_profile_requires_every_transitive_feature(self) -> None:
        head = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=false pressure_reuse_tasks=true "
        trace = head + " ".join(key + "=true" for key in pressure.FLAT_TRACE) + " compact_node_index=false compact_transform_index=false\n"
        pressure.check_profile(trace, True, False, True, True)
        for key in ("compact_node_index", "compact_transform_index"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                pressure.check_profile(trace.replace(key + "=false", key + "=true"), True, False, True, True)
        for key in pressure.FLAT_TRACE:
            with self.subTest(key=key), self.assertRaises(ValueError):
                pressure.check_profile(trace.replace(key + "=true", key + "=false"), True, False, True, True)
        node_trace = trace.replace("compact_node_index=false", "compact_node_index=true")
        pressure.check_profile(node_trace, True, False, True, True, True)
        with self.assertRaises(ValueError):
            pressure.check_profile(trace, True, False, True, True, True)
        with self.assertRaises(ValueError):
            pressure.check_profile(node_trace.replace("compact_transform_index=false", "compact_transform_index=true"), True, False, True, True, True)

    def test_combined_profile_requires_both_flags(self) -> None:
        good = "hashlife_d4 phase=target authoritative=true pressure_jump_backoff=true pressure_reuse_tasks=true\n"
        pressure.check_profile(good, True, True, True)
        for bad in (good.replace("pressure_jump_backoff=true", "pressure_jump_backoff=false"),
                    good.replace("pressure_reuse_tasks=true", "pressure_reuse_tasks=false")):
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
            pressure.check_candidate(base + 2 * "hashlife_reuse phase=target reclaimed_slot_reuses=1\n", 256)
        with self.assertRaises(ValueError):
            pressure.check_candidate(
                base + "hashlife_reuse phase=target reclaimed_slot_reuses=0\n", 256
            )


if __name__ == "__main__":
    unittest.main()
