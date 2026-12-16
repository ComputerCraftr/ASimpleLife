"""Resolve historical input paths for the legacy direct-script CLIs."""

from pathlib import Path
import sys


def rewrite_legacy_inputs() -> None:
    options = {"--campaign", "--corpus", "--policy", "--registration"}
    root = Path(__file__).resolve().parent
    for i in range(1, len(sys.argv)):
        if sys.argv[i - 1] not in options:
            continue
        old = Path(sys.argv[i])
        if (
            len(old.parts) != 2
            or old.parts[0] != "benchmarks"
            or old.suffix != ".json"
            or old.exists()
        ):
            continue
        candidates = [root / folder / old.name for folder in ("fixtures", "policies")]
        matches = [candidate for candidate in candidates if candidate.is_file()]
        if len(matches) == 1:
            sys.argv[i] = str(matches[0])
