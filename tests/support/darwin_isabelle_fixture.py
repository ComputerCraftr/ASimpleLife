#!/usr/bin/env python3
"""Small local Isabelle/helper process topology for Darwin guard controls."""

from __future__ import annotations

import os
import subprocess

from python_process import Popen, python_argv
import sys
import time
from pathlib import Path


def helper() -> None:
    timing = sys.argv[1]
    try:
        if timing:
            raise PermissionError
        os.setsid()
    except (PermissionError, OSError):
        child = os.fork()
        if child:
            _, status = os.waitpid(child, 0)
            raise SystemExit(os.waitstatus_to_exitcode(status)) from None
        os.setsid()
    print(os.getpid(), flush=True)
    os.execv(sys.argv[2], sys.argv[2:])


def build() -> None:
    mode = os.environ["NC_FAKE_MODE"]
    count = 3 if mode == "sequential" else 1
    for _ in range(count):
        timing = os.environ.get("NC_FAKE_TIMING", "")
        process = Popen(
            (
                os.environ["ISABELLE_BASH_PROCESS"],
                timing,
                # The supervisor registers this session via BASH_ENV before
                # exec. Keep the payload and its arguments out of shell source.
                "/bin/bash",
                "-c",
                'exec "$@"',
                "isabelle-job",
                *python_argv("isolated", os.environ["NC_FAKE_JOB"]),
            ),
            stdout=subprocess.PIPE,
        )
        assert process.stdout is not None
        first = process.stdout.readline()
        if not first:
            raise SystemExit(2)
        print("worker " + first.decode("ascii").strip(), flush=True)
        if mode == "orphan":
            until = time.monotonic() + 3
            while not Path(os.environ["NC_FAKE_MARKER"]).exists():
                if time.monotonic() >= until:
                    raise SystemExit("worker did not start")
                time.sleep(0.01)
            process.kill()
            process.wait()
            os._exit(0)
        if mode == "timeout":
            time.sleep(30)
        rest = process.stdout.read()
        if rest:
            sys.stdout.buffer.write(rest)
            sys.stdout.buffer.flush()
        status = process.wait()
        if status:
            raise SystemExit(status)


def main() -> None:
    if Path(sys.argv[0]).name == "bash_process":
        helper()
    elif sys.argv[1] == "env":
        os.environ["ISABELLE_HOME"] = os.environ["NC_FAKE_HOME"]
        os.environ["ISABELLE_BASH_PROCESS"] = os.environ["NC_FAKE_HELPER"]
        os.execv(sys.argv[2], sys.argv[2:])
    else:
        assert sys.argv[1] == "build"
        build()


if __name__ == "__main__":
    main()
