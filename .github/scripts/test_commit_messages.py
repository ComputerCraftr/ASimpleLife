"""Exercise real Git ranges and their GitHub event boundaries."""

from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
from tempfile import TemporaryDirectory
import unittest

from commit_messages import event_range, violations


class CommitMessagesTests(unittest.TestCase):
    def test_checks_introduced_commits_but_not_legacy_history(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)

            def commit(subject: str) -> str:
                subprocess.run(
                    [
                        "git",
                        "-c",
                        "user.name=Test",
                        "-c",
                        "user.email=test@example.com",
                        "-c",
                        "commit.gpgsign=false",
                        "commit",
                        "-qm",
                        subject,
                        "--allow-empty",
                    ],
                    cwd=root,
                    check=True,
                )
                return subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=root, text=True
                ).strip()

            base = commit("Grandfathered subject")
            first_valid = commit("fix(gc)!: preserve slots")
            bad = commit("Bad subject")
            tip = commit("docs: explain scope")
            self.assertEqual(violations(root, base, first_valid), [])
            self.assertEqual(violations(root, base, tip), [f"{bad[:12]} 'Bad subject'"])
            self.assertEqual(violations(root, bad, tip), [])
            repeated = commit("docs: explain scope\n\nDifferent body")
            self.assertEqual(
                violations(root, tip, repeated),
                [f"{repeated[:12]} duplicates previous subject"],
            )
            subprocess.run(
                ["git", "update-ref", "refs/remotes/origin/main", base],
                cwd=root,
                check=True,
            )
            self.assertEqual(
                event_range(
                    root,
                    "push",
                    {
                        "ref": "refs/heads/feature",
                        "before": "0" * 40,
                        "after": tip,
                    },
                ),
                (base, tip),
            )
            with self.assertRaises(ValueError):
                violations(root, "0" * 40, tip)
            with self.assertRaises(subprocess.CalledProcessError):
                violations(root, "1" * 40, tip)

    def test_dispatch_uses_actual_pr_head_not_synthetic_merge(self) -> None:
        self.assertEqual(
            event_range(
                Path("."),
                "pull_request",
                {
                    "pull_request": {
                        "base": {"ref": "main", "sha": "base"},
                        "head": {"sha": "head"},
                    },
                    "after": "merge",
                },
            ),
            ("base", "head"),
        )
        self.assertEqual(
            event_range(
                Path("."),
                "push",
                {"ref": "refs/heads/main", "before": "old", "after": "new"},
            ),
            ("old", "new"),
        )
        with self.assertRaises(ValueError):
            event_range(Path("."), "unsupported", {})


if __name__ == "__main__":
    unittest.main()
