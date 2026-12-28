"""Relay generated-C test accounting without weakening libtest parsing."""

from collections.abc import Generator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import tempfile
from typing import Any, cast

FILE_ENV = "ASIMPLELIFE_C_TEST_STATS_FILE"
MAX_BYTES = 16 * 1024 * 1024
MAX_EVENT = 64 * 1024


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate C test statistics key")
        result[key] = value
    return result


def _nonnegative(value: Any) -> bool:
    return type(value) is int and value >= 0


def _work(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    value = cast(dict[str, object], payload)
    if set(value) != {
        "outcome",
        "compiler_invocations",
        "compiler_outcome",
        "execution_attempts",
        "milliseconds",
        "notes",
    }:
        return False
    return (
        all(
            value[key] is None or isinstance(value[key], str)
            for key in ("outcome", "compiler_outcome")
        )
        and all(
            _nonnegative(value[key])
            for key in ("compiler_invocations", "execution_attempts")
        )
        and isinstance(value["milliseconds"], dict)
        and all(
            isinstance(key, str) and _nonnegative(item)
            for key, item in cast(dict[object, object], value["milliseconds"]).items()
        )
        and isinstance(value["notes"], list)
        and all(isinstance(note, str) for note in cast(list[object], value["notes"]))
    )


def relay(path: Path) -> None:
    with path.open("rb") as stream:
        data = stream.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or (data and not data.endswith(b"\n")):
        raise ValueError("invalid or oversized C test statistics")
    for line in data.splitlines():
        if len(line) + 1 > MAX_EVENT:
            raise ValueError("oversized C test statistics event")
        try:
            prefix, payload = line.decode("utf-8").split(" ", 1)
            value = json.loads(
                payload,
                object_pairs_hook=_object,
                parse_constant=lambda _: (_ for _ in ()).throw(
                    ValueError("invalid constant")
                ),
            )
        except (UnicodeError, ValueError) as error:
            raise ValueError("invalid C test statistics event") from error
        if prefix == "C_TEST_WORK" and _work(value):
            print(f"{prefix} {json.dumps(value, ensure_ascii=True)}", flush=True)
        elif prefix == "C_TEST_CACHE_BYPASS" and isinstance(value, str):
            print(f"{prefix} {json.dumps(value, ensure_ascii=True)}", flush=True)
        else:
            raise ValueError("invalid C test statistics payload")


@contextmanager
def cross_stats() -> Generator[None, None, None]:
    """Scope a fresh file to this cross run; never trust an inherited path."""
    previous = os.environ.pop(FILE_ENV, None)
    try:
        if "ASIMPLELIFE_C_TEST_STATS" not in os.environ:
            yield
            return
        with tempfile.TemporaryDirectory(prefix="asl-c-test-stats-") as directory:
            path = Path(directory) / "events"
            path.touch(mode=0o600, exist_ok=False)
            os.environ[FILE_ENV] = str(path)
            try:
                yield
            finally:
                os.environ.pop(FILE_ENV, None)
                relay(path)
    finally:
        if previous is not None:
            os.environ[FILE_ENV] = previous
