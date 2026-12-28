"""Validate each newly introduced Conventional Commit subject."""

import json
import os
from pathlib import Path
import re
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
from typing import Any

SUBJECT = re.compile(r"[a-z][a-z0-9-]*(?:\([^()\s]+\))?!?: \S.*")
REVISION = re.compile(r"[0-9a-f]{40}")


def event_range(root: Path, event: str, payload: dict[str, Any]) -> tuple[str, str]:
    if event == "push" and payload["ref"] == "refs/heads/main":
        return payload["before"], payload["after"]

    if event == "pull_request":
        request = payload["pull_request"]
        if request["base"]["ref"] == "main":
            return request["base"]["sha"], request["head"]["sha"]
        head = request["head"]["sha"]
    elif event == "push":
        head = payload["after"]
    elif event in ("schedule", "workflow_dispatch"):
        head = git(root, "rev-parse", "--verify", "HEAD").strip()
    else:
        raise ValueError(f"unsupported GitHub event: {event}")
    base = git(root, "rev-parse", "--verify", "refs/remotes/origin/main").strip()
    return base, head


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=root, text=True)


def violations(root: Path, before: str, after: str) -> list[str]:
    for revision in (before, after):
        if not REVISION.fullmatch(revision) or revision == "0" * 40:
            raise ValueError(
                "expected a nonzero full commit SHA for both range endpoints"
            )
        git(root, "cat-file", "-e", f"{revision}^{{commit}}")

    failures: list[str] = []
    for revision in git(root, "rev-list", f"{before}..{after}").splitlines():
        subject = git(root, "show", "-s", "--format=%s", revision).rstrip("\n")
        if not SUBJECT.fullmatch(subject):
            failures.append(f"{revision[:12]} {subject!r}")
    return failures


def main() -> int:
    try:
        event = os.environ["GITHUB_EVENT_NAME"]
        payload = json.loads(
            Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8")
        )
        failures = violations(Path.cwd(), *event_range(Path.cwd(), event, payload))
    except (
        KeyError,
        OSError,
        TypeError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        print(f"Commit range check failed: {error}", file=sys.stderr)
        return 1
    if failures:
        print(
            "Invalid Conventional Commit subjects:",
            *failures,
            sep="\n",
            file=sys.stderr,
        )
        return 1
    print("Conventional Commit subjects passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
