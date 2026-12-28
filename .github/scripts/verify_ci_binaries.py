"""Validate actual Cargo artifacts, not assumptions about cargo test selection."""

import json
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
from typing import Any

from verified_tooling.build_policy.elf import validate_static_musl_executable
from verified_tooling.build_policy.pe import validate_msvc_executable


def binary_targets(metadata: dict[str, Any]) -> set[tuple[str, str]]:
    """Select binaries independently of members that provide only libraries."""
    members = set(metadata["workspace_members"])
    return {
        (package["id"], target["name"])
        for package in metadata["packages"]
        if package["id"] in members
        for target in package["targets"]
        if "bin" in target["kind"]
    }


def record_binary_receipt(
    message: dict[str, Any],
    expected: set[tuple[str, str]],
    artifacts: dict[tuple[str, str], tuple[str, list[str], dict[str, object]]],
) -> None:
    if (
        message.get("reason") == "compiler-artifact"
        and message.get("executable")
        and "bin" in message["target"]["kind"]
    ):
        key = (message["package_id"], message["target"]["name"])
        if key in expected:
            if key in artifacts:
                raise RuntimeError(f"duplicate compiled binary target: {key}")
            artifacts[key] = (
                message["executable"],
                message["features"],
                message["profile"],
            )


def require_complete_inventory(
    expected: set[tuple[str, str]],
    artifacts: dict[tuple[str, str], tuple[str, list[str], dict[str, object]]],
) -> None:
    missing = expected - artifacts.keys()
    if missing:
        raise RuntimeError(f"missing compiled binary targets: {sorted(missing)}")


def release_binaries(target: str | None = None) -> dict[tuple[str, str], Path]:
    """Build and enumerate every workspace binary from Cargo's actual receipts."""
    metadata = json.loads(
        subprocess.check_output(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            text=True,
        )
    )
    expected = binary_targets(metadata)
    if not expected:
        raise RuntimeError("no ordinary binary targets discovered")
    artifacts: dict[tuple[str, str], tuple[str, list[str], dict[str, object]]] = {}
    command = [
        "cargo",
        "build",
        "--locked",
        "--workspace",
        "--bins",
        "--all-features",
        "--release",
        "--message-format=json",
    ]
    if target is not None:
        command.extend(["--target", target])
    with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as child:
        if child.stdout is None:
            raise RuntimeError("Cargo JSON output pipe is missing")
        for line in child.stdout:
            message = json.loads(line)
            record_binary_receipt(message, expected, artifacts)
        if child.wait() != 0:
            raise RuntimeError("ordinary release binary build failed")
    require_complete_inventory(expected, artifacts)
    binaries: dict[tuple[str, str], Path] = {}
    for key in sorted(expected):
        executable, features, profile = artifacts[key]
        path = Path(executable)
        if (
            not path.is_file()
            or profile["test"]
            or (target is not None and os.name != "nt" and not os.access(path, os.X_OK))
        ):
            raise RuntimeError(f"not an ordinary executable: {key} {path}")
        print(
            json.dumps(
                {
                    "target": key[1],
                    "executable": str(path),
                    "features": features,
                    "profile": profile,
                }
            )
        )
        if path.resolve() in (item.resolve() for item in binaries.values()):
            raise RuntimeError(f"binary targets share an output path: {key} {path}")
        binaries[key] = path
    return binaries


def verify_musl_artifacts(binaries: dict[tuple[str, str], Path]) -> None:
    if not binaries:
        raise RuntimeError("no musl executables found")
    for executable in binaries.values():
        validate_static_musl_executable(executable, "x86_64")


def verify_musl_binaries() -> None:
    verify_musl_artifacts(release_binaries("x86_64-unknown-linux-musl"))


def verify_msvc_artifact(path: Path) -> None:
    imports = subprocess.check_output(
        ["llvm-readobj", "--coff-imports", str(path)], text=True
    ).lower()
    if any(name in imports for name in ("vcruntime", "msvcp", "ucrtbase")):
        raise RuntimeError(f"dynamic MSVC CRT dependency: {path}")
    validate_msvc_executable(path, "x86_64")


def main() -> None:
    if os.name == "nt":
        rustc = subprocess.check_output(["rustc", "-vV"], text=True)
        if "host: x86_64-pc-windows-msvc" not in rustc.splitlines():
            raise RuntimeError(
                "merged MSVC gate requires the original x86_64 MSVC target"
            )
    for path in release_binaries().values():
        if os.name == "nt":
            verify_msvc_artifact(path)
    if os.name == "nt":
        verify_msvc_library()


def verify_msvc_library() -> None:
    cfg = subprocess.check_output(
        [
            "cargo",
            "rustc",
            "--locked",
            "--lib",
            "--release",
            "--",
            "--print",
            "cfg",
        ],
        text=True,
    )
    if 'target_feature="crt-static"' not in cfg.splitlines():
        raise RuntimeError("MSVC static CRT not enabled")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"CI artifact inventory failed: {error}", file=sys.stderr)
        sys.exit(1)
