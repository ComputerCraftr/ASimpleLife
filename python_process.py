# SPDX-License-Identifier: BSD-3-Clause
"""Shared process entry points and explicit Python interpreter modes."""

from collections.abc import Callable, Mapping
from functools import wraps
import os
import math
import subprocess
import sys
from typing import Any, Literal, ParamSpec, TypeVar, cast

PythonMode = Literal["source", "isolated", "remote", "control"]
P = ParamSpec("P")
R = TypeVar("R")


def python_argv(
    mode: PythonMode, *args: str, executable: str | None = None
) -> list[str]:
    interpreter = executable if executable is not None else sys.executable
    if mode == "source":
        return [interpreter, "-B", *args]
    if mode == "isolated":
        return [interpreter, "-I", "-B", *args]
    if mode == "remote":
        return [interpreter, "-B", *args]
    if mode == "control":
        return [interpreter, *args]
    raise ValueError(f"unknown Python execution mode: {mode}")


def python_env(
    env: Mapping[str, str] | None = None,
    *,
    mode: Literal["normal", "pip-regression"] = "normal",
) -> dict[str, str]:
    result = dict(os.environ if env is None else env)
    result["PYTHONDONTWRITEBYTECODE"] = "1"
    if mode == "normal":
        result.pop("PIP_NO_COMPILE", None)
    elif mode != "pip-regression":
        raise ValueError(f"unknown environment mode: {mode}")
    return result


def run_pip_regression(
    command: list[str], *, env: Mapping[str, str]
) -> subprocess.CompletedProcess[str]:
    """Run the intentional inherited-pip-environment negative control."""
    return subprocess.run(
        command,
        env=python_env(env, mode="pip-regression"),
        capture_output=True,
        text=True,
        check=True,
    )


def _with_env(function: Callable[P, R]) -> Callable[P, R]:
    @wraps(function)
    def invoke(*args: P.args, **kwargs: P.kwargs) -> R:
        options = cast(dict[str, Any], kwargs)
        timeout: object = options.get("timeout")
        if timeout is not None and (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or not math.isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("timeout must be a positive finite number")
        options["env"] = python_env(cast(Mapping[str, str] | None, options.get("env")))
        return function(*args, **kwargs)

    return invoke


run = _with_env(subprocess.run)
Popen = _with_env(subprocess.Popen)
check_output = _with_env(subprocess.check_output)
check_call = _with_env(subprocess.check_call)
CalledProcessError = subprocess.CalledProcessError
CompletedProcess = subprocess.CompletedProcess
SubprocessError = subprocess.SubprocessError
PIPE = subprocess.PIPE
DEVNULL = subprocess.DEVNULL
STDOUT = subprocess.STDOUT
