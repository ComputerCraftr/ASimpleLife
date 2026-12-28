"""Validate each newly introduced Conventional Commit subject."""

import json
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
from typing import Any

from verified_tooling.git_support.commit_policy import violations as violations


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
