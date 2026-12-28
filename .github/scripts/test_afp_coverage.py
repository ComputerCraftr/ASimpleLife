"""AFP report coverage controls with synthetic native closure records."""

import hashlib
import json
from pathlib import Path
import tempfile
from typing import cast
import unittest

import afp_coverage


class AfpCoverageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.sessions = {"Parent": self.root / "parent", "Typed": self.root / "typed"}
        for root in self.sessions.values():
            root.mkdir()
        (self.sessions["Parent"] / "A.thy").write_text(
            "theory A imports Pure begin end\n"
        )
        (self.sessions["Typed"] / "B.thy").write_text("theory B imports A begin end\n")
        (self.sessions["Typed"] / "sources").mkdir()
        self.donor = self.sessions["Typed"] / "sources" / "a.rs"
        self.donor.write_text("fn a() {}\n")
        self.digest = hashlib.sha256(self.donor.read_bytes()).hexdigest()
        self.closure: dict[str, object] = {
            "schema": "afp-native-closure-v1",
            "sessions": [
                {
                    "session": "Parent",
                    "root": str(self.sessions["Parent"]),
                    "theories": [
                        {
                            "name": "Parent.A",
                            "path": str(self.sessions["Parent"] / "A.thy"),
                        }
                    ],
                    "loads": [],
                },
                {
                    "session": "Typed",
                    "root": str(self.sessions["Typed"]),
                    "theories": [
                        {
                            "name": "Typed.B",
                            "path": str(self.sessions["Typed"] / "B.thy"),
                        }
                    ],
                    "loads": [{"path": str(self.donor), "sha256": self.digest}],
                },
            ],
        }
        self.rows: list[dict[str, object]] = [
            {"theory": "Parent.A", "results": []},
            {"theory": "Typed.B", "results": []},
        ]

    def validate(self, rows: tuple[list[dict[str, object]], ...]) -> dict[str, int]:
        return afp_coverage.validate(
            json.dumps(self.closure).encode(),
            tuple(json.dumps({"reports": items}).encode() for items in rows),
            self.sessions,
            "Typed",
            (self.digest,),
        )

    def test_combined_and_split_report_coverage(self) -> None:
        self.assertEqual(self.validate((self.rows,)), {"Parent": 1, "Typed": 1})
        self.assertEqual(
            self.validate(([self.rows[0]], [self.rows[1]])), {"Parent": 1, "Typed": 1}
        )

    def test_missing_duplicate_unexpected_and_findings_fail(self) -> None:
        with self.assertRaisesRegex(ValueError, "no AFP reports"):
            self.validate(())
        bad: tuple[tuple[list[dict[str, object]], ...], ...] = (
            ([self.rows[0]],),
            (self.rows, [self.rows[0]]),
            (self.rows + [{"theory": "Typed.C", "results": []}],),
            ([self.rows[0], {"theory": "Typed.B", "results": ["finding"]}],),
            ([],),
        )
        for rows in bad:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                self.validate(rows)

    def test_donor_alias_contents_and_receipt_hash_are_checked(self) -> None:
        self.donor.write_text("fn changed() {}\n")
        with self.assertRaisesRegex(ValueError, "staged donor"):
            self.validate((self.rows,))
        self.donor.write_text("fn a() {}\n")
        with self.assertRaisesRegex(ValueError, "proof receipt"):
            afp_coverage.validate(
                json.dumps(self.closure).encode(),
                (json.dumps({"reports": self.rows}).encode(),),
                self.sessions,
                "Typed",
                ("0" * 64,),
            )
        (self.sessions["Typed"] / "sources" / "extra.rs").write_text("fn extra() {}\n")
        with self.assertRaisesRegex(ValueError, "source inventory"):
            self.validate((self.rows,))

    def test_unknown_root_and_duplicate_native_ids_fail(self) -> None:
        sessions = cast(list[dict[str, object]], self.closure["sessions"])
        parent = sessions[0]
        theories = cast(list[dict[str, object]], parent["theories"])
        theories.append(theories[0])
        with self.assertRaisesRegex(ValueError, "duplicate native theory"):
            self.validate((self.rows,))
        theories.pop()
        sessions[1]["root"] = str(self.sessions["Parent"])
        with self.assertRaisesRegex(ValueError, "mismatched native session"):
            self.validate((self.rows,))

    def test_snapshot_rejects_symlinks(self) -> None:
        (self.sessions["Typed"] / "alias").symlink_to(self.donor)
        with self.assertRaises(ValueError):
            afp_coverage.snapshot(tuple(self.sessions.values()))

    def test_receipt_is_complete_and_never_replaced(self) -> None:
        output = self.root / "coverage.json"
        afp_coverage.publish(output, {"schema": "afp-coverage-v1"})
        self.assertEqual(json.loads(output.read_bytes()), {"schema": "afp-coverage-v1"})
        with self.assertRaises(FileExistsError):
            afp_coverage.publish(output, {"schema": "wrong"})
        self.assertEqual(json.loads(output.read_bytes()), {"schema": "afp-coverage-v1"})


class ProofBindingTests(unittest.TestCase):
    def setUp(self) -> None:
        import python_process as process

        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name).resolve()
        self.root = self.base / "repo"
        self.root.mkdir()
        for args in (
            ("init", "-q"),
            ("config", "user.email", "ci@example.invalid"),
            ("config", "user.name", "CI"),
        ):
            process.run(["git", *args], cwd=self.root, check=True, timeout=10)
        (self.root / "proofs").mkdir()
        (self.root / "proofs/ROOT").write_text("session Parent = HOL +\n")
        process.run(["git", "add", "-A"], cwd=self.root, check=True, timeout=10)
        process.run(
            ["git", "commit", "-qm", "proof"], cwd=self.root, check=True, timeout=10
        )

        def git(*args: str) -> str:
            return (
                process.check_output(["git", *args], cwd=self.root, timeout=10)
                .decode()
                .strip()
            )

        self.typed = self.base / "typed"
        self.typed.mkdir()
        (self.typed / "ROOT").write_text("session Typed = Parent +\n")
        (self.typed / "B.thy").write_text("theory B imports A begin end\n")
        self.logs = self.base / "logs"
        self.logs.mkdir()
        for name in ("typed-build.status", "typed-build.stdout"):
            (self.logs / name).write_text("proof passed\n")
        self.receipt: dict[str, object] = {
            "version": 2,
            "mode": "typed",
            "watchdogOutcome": "status=exit status: 0\n",
            "sourceIdentityStable": True,
            "donorsVerified": True,
            "retirementConfirmed": True,
            "sourceCommit": git("rev-parse", "HEAD"),
            "sourceTree": git("rev-parse", "HEAD^{tree}"),
            "stagedFileSha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.typed.iterdir()
            },
            "donorSha256": {"src/a.rs": "1" * 64},
            "donorCount": 1,
            "logSha256": {
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in self.logs.iterdir()
            },
        }

    def bind(self) -> tuple[str, ...]:
        return afp_coverage.proof_binding(
            self.root, self.typed, json.dumps(self.receipt).encode(), self.logs
        )

    def test_retained_proof_binding_refuses_mutations(self) -> None:
        self.assertEqual(self.bind(), ("1" * 64,))
        self.receipt["donorsVerified"] = False
        with self.assertRaisesRegex(ValueError, "successful typed build"):
            self.bind()
        self.receipt["donorsVerified"] = True
        (self.typed / "B.thy").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "typed stage differs"):
            self.bind()
        (self.typed / "B.thy").write_text("theory B imports A begin end\n")
        (self.logs / "typed-build.stdout").write_text("changed\n")
        with self.assertRaisesRegex(ValueError, "proof build log differs"):
            self.bind()


if __name__ == "__main__":
    unittest.main()
