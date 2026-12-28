import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.drivers import check_evidence as check
from benchmarks.drivers import hashlife_cutover as cutover
from benchmarks.drivers import hashlife_cutover_registration as registration


class EvidenceHygieneTests(unittest.TestCase):
    def test_nested_first_violation_preserves_json_order(self) -> None:
        item: object = {"binary_sha256": "first"}
        for _ in range(2000):
            item = [item]
        self.assertEqual(
            check.execution_key({"nested": item, "sourceRevision": "second"}),
            "binary_sha256",
        )

    def test_portable_corpus_digest_and_threshold_stay_trackable(self) -> None:
        path = Path("benchmarks/policy.json")
        self.assertIsNone(
            check.leak(
                path,
                lambda: (
                    '{"corpusSha256": "fixture", "exactDigest": "portable-result", "targetTimingLimit": 0.90}'
                ),
            )
        )

    def test_local_keys_nested_in_portable_looking_files_are_rejected(self) -> None:
        path = Path("benchmarks/portable.json")
        finding = check.leak(
            path, lambda: '{"fixtures": [{"baseline_binary_sha256": "actual-run"}]}'
        )
        self.assertIsNotNone(finding)
        assert finding is not None
        self.assertIn("baseline_binary_sha256", finding)

    def test_ignored_artifacts_and_workstation_paths_are_rejected(self) -> None:
        self.assertIsNotNone(check.leak(Path("target/evidence/pair.json"), lambda: ""))
        self.assertIsNotNone(check.leak(Path("benchmarks/results.jsonl"), lambda: ""))
        self.assertIsNotNone(
            check.leak(
                Path("docs/notes.md"), lambda: "See target/future-measurements/run-a"
            )
        )
        self.assertIsNone(
            check.leak(
                Path("docs/notes.md"), lambda: "Write new output under evidence/."
            )
        )

    def test_legacy_local_registration_pins_new_artifacts_without_changing_policy(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            fixture = root / "corpus.json"
            fixture.write_text('{"case": "fixed fixture"}')
            policy = root / "policy.json"
            policy.write_text(
                json.dumps(
                    {"corpusSha256": cutover.digest(fixture), "targetTimingLimit": 0.9}
                )
            )
            original_policy = policy.read_bytes()
            artifacts = {name: root / name for name in registration.PINS}
            for name, artifact in artifacts.items():
                artifact.write_text(name)
            output = root / "ignored" / "registration.json"
            registration.register(policy, fixture, artifacts, output)
            actual = json.loads(output.read_text())
            self.assertEqual(actual["targetTimingLimit"], 0.9)
            self.assertEqual(
                actual["supervisorSha256"], cutover.digest(artifacts["supervisor"])
            )
            self.assertEqual(policy.read_bytes(), original_policy)
            with self.assertRaises(FileExistsError):
                registration.register(policy, fixture, artifacts, output)
            fixture.write_text('{"case": "different workload"}')
            with self.assertRaises(ValueError):
                registration.register(policy, fixture, artifacts, root / "other.json")


if __name__ == "__main__":
    unittest.main()
