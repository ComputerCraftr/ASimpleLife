"""Stage and run the shared CI plan in the isolated FreeBSD guest."""

import hashlib
import os
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys

from verified_tooling.ci_plan import guest, guest_cache_session, guest_transport, plan
from verified_tooling.ci_plan.guest_identity import dependency_input_digest
from verified_tooling.process import reporting

import ci
import guest_cache

GUEST = "/tmp/asl-ci"
SOURCE = f"{GUEST}/source"
HELPER = f"{SOURCE}/.github/scripts/freebsd_ci.py"
RSYNC = "--rsync-path=/usr/local/bin/rsync"
REQUIRED_KEY_INPUTS = {
    "Cargo.lock",
    "python_process.py",
    "Cargo.toml",
    ".cargo/config.toml",
    ".github/scripts/ci.py",
    ".github/scripts/freebsd_ci.py",
    ".github/scripts/guest_cache.py",
    ".github/workflows/ci.yml",
}


TRANSPORT = guest_transport.Transport("freebsd", GUEST, SOURCE, HELPER)


def cache_key(
    source: Path, identity: bytes, scope: str, authority: plan.Identity
) -> str:
    """Bind the existing Life dependency scope to an authenticated checkout."""
    if scope not in {"main", "validation"} or not identity:
        raise ValueError("invalid FreeBSD cache scope or toolchain identity")
    digest = dependency_input_digest(
        source,
        authority,
        required=frozenset(REQUIRED_KEY_INPUTS),
        exact=frozenset(
            {
                "Cargo.lock",
                "python_process.py",
                ".cargo/config.toml",
                ".github/workflows/ci.yml",
            }
        ),
        suffixes=(),
        basenames=("Cargo.toml",),
        prefix_suffixes=((".github/scripts/", ".py"),),
    )
    abi = hashlib.sha256(identity).hexdigest()
    return f"{scope}-freebsd-15.1-amd64-cross-release-all-v3-{abi}-{digest}"


def report() -> None:
    guest_transport.report(
        Path.home() / ".local/bin/freebsd",
        os.environ["PREPARED_HIT"],
        "FreeBSD prepared image exact hit",
        ci.append_action_file,
    )


def stage() -> None:
    identity = identify()
    source = Path("source").resolve(strict=True)
    authority = guest.source_identity(
        source, os.environ["GITHUB_SHA"], frozenset({"verified_tooling"})
    )
    scope = os.environ["ASL_CACHE_SCOPE"]
    key = cache_key(source, identity, scope, authority)

    digest = hashlib.sha256(key.encode()).hexdigest()

    def validate(path: Path) -> None:
        if cache_key(path, identity, scope, authority) != key:
            raise RuntimeError("FreeBSD cache inputs changed during staging")

    guest_transport.stage(
        source,
        authority,
        TRANSPORT,
        pin_marker="asl-source-pin.json",
        markers={"asl-cache-input": (scope + "\n" + digest).encode()},
        validate_inputs=validate,
        run=_run,
    )
    Path("toolchain.txt").write_bytes(identity)
    sys.stdout.buffer.write(identity)
    sys.stdout.buffer.flush()
    ci.append_action_file(
        "GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest()
    )
    archive = guest_transport.archive_key(
        TRANSPORT, lambda command: subprocess.check_output(command)
    )
    ci.append_action_file("GITHUB_OUTPUT", "cache-key=" + archive)
    ci.append_action_file("GITHUB_OUTPUT", "dependency-digest=" + digest)


def _run(command: list[str]) -> None:
    ci.run(command)


def send_cache() -> None:
    guest_transport.send_cache(TRANSPORT, "guest-deps/", _run)


def collect() -> None:
    guest_transport.collect(TRANSPORT, "guest-deps/", _run)
    digest = os.environ["ASL_DEPENDENCY_DIGEST"]
    guest_cache_session.verify_copyback(
        guest_cache.FREEBSD,
        Path.cwd() / "source/Cargo.lock",
        Path.cwd() / "guest-deps",
        scope=os.environ["ASL_CACHE_SCOPE"],
        dependency_sha256=digest,
        build_flags_sha256=digest,
        expected_key=os.environ["ASL_ARCHIVE_KEY"],
    )


def identify() -> bytes:
    def guest(command: list[str]) -> bytes:
        return subprocess.check_output(["ssh", "freebsd", *command])

    system = guest(["uname", "-s"]).decode().strip()
    arch = guest(["uname", "-m"]).decode().strip()
    release = guest(["uname", "-r"]).decode().strip()
    if system != "FreeBSD" or arch != "amd64" or not release.startswith("15.1-RELEASE"):
        raise RuntimeError(f"unexpected guest: {system} {arch} {release}")
    identity = b"".join(
        guest(command)
        for command in (
            ["uname", "-mr"],
            ["freebsd-version", "-ku"],
            ["rustc", "-vV"],
            ["cargo", "-V"],
            ["cargo", "clippy", "--version"],
            ["cc", "--version"],
            subprocess.python_argv("source", "-V", executable="python3"),
        )
    )
    guest(
        subprocess.python_argv("source", "-c", "'import tomllib'", executable="python3")
    )
    return identity


def verify_staged_source(source: Path) -> plan.Identity:
    return guest_transport.verify_staged_source(
        source, "asl-source-pin.json", frozenset({"verified_tooling"})
    )


def guest_run(cache_hit: str) -> None:
    if cache_hit not in ("true", "false"):
        raise ValueError("FreeBSD cache status must be true or false")
    os.chdir(SOURCE)
    phase = "checkout"
    try:
        authority = verify_staged_source(Path.cwd())
        ci.run(["git", "ls-files", "--error-unmatch", "Cargo.lock"])
        os.environ["CARGO_HOME"] = f"{GUEST}/work/cargo"
        os.environ["CARGO_TARGET_DIR"] = f"{GUEST}/work/target"
        print(f"FreeBSD exact dependency hit: {cache_hit}", flush=True)
        phase = "restore"
        incoming = Path(f"{GUEST}/incoming")
        if incoming.is_dir() != (cache_hit == "true"):
            raise RuntimeError("cache hit and incoming directory disagree")
        if cache_hit == "true":
            guest_cache.main("restore")
        else:
            Path(f"{GUEST}/work").mkdir()
        profiles = (("lint", "lint"), ("cross", "cross"), ("smoke", "portable-smoke"))
        steps: list[plan.Step] = []
        previous: tuple[str, ...] = ()
        for name, profile in profiles:
            command = subprocess.python_argv(
                "source", str(Path(__file__).with_name("ci.py")), profile
            )
            steps.append(plan.Step(name, authority, tuple(command), previous))
            previous = (name,)

        def run_step(step: plan.Step) -> int:
            nonlocal phase
            phase = step.name
            ci.run(list(step.argv))
            return 0

        outcomes = plan.execute(steps, run_step)
        if any(outcome.status != "passed" for outcome in outcomes):
            raise RuntimeError("FreeBSD guest plan did not complete")
        guest.authenticate_checkout(Path.cwd(), authority)

    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        reporting.error("FreeBSD", f"{phase} failed: {str(error)[:800]}")
        raise


def main(args: list[str]) -> None:
    if args == ["report"]:
        report()
    elif args == ["stage"]:
        stage()
    elif args == ["send-cache"]:
        send_cache()
    elif args == ["collect"]:
        collect()
    elif len(args) == 2 and args[0] == "run":
        guest_run(args[1])
    elif args in (["stage-cache"], ["archive-key"]):
        os.chdir(SOURCE)
        guest_cache.main("stage" if args == ["stage-cache"] else "identify")
    else:
        raise ValueError("unknown FreeBSD CI action")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FreeBSD CI failed: {error}", file=sys.stderr)
        sys.exit(1)
