"""Stage and run the shared CI plan in the isolated FreeBSD guest."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys

import ci
import guest_cache

GUEST = "/tmp/asl-ci"
SOURCE = f"{GUEST}/source"
HELPER = f"{SOURCE}/.github/scripts/freebsd_ci.py"
RSYNC = "--rsync-path=/usr/local/bin/rsync"


def report() -> None:
    wrapper = Path.home() / ".local/bin/freebsd"
    if not wrapper.is_file() or not os.access(wrapper, os.X_OK):
        raise RuntimeError("FreeBSD shell wrapper is missing or not executable")
    ci.append_action_file("GITHUB_PATH", str(wrapper.parent))
    message = f"FreeBSD prepared image exact hit: {os.environ['PREPARED_HIT']}"
    print(message, flush=True)
    ci.append_action_file("GITHUB_STEP_SUMMARY", message)


def stage() -> None:
    # This runs after the prepared image is saved and after a credential-free checkout.
    identity = identify()
    ci.run(["ssh", "freebsd", "mkdir", "-m", "700", GUEST])
    ci.run(["rsync", RSYNC, "-rtp", "source/", f"freebsd:{SOURCE}/"])
    Path("toolchain.txt").write_bytes(identity)
    sys.stdout.buffer.write(identity)
    sys.stdout.buffer.flush()
    ci.append_action_file("GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest())


def send_cache() -> None:
    ci.run(["rsync", RSYNC, "-rtp", "guest-deps/", f"freebsd:{GUEST}/incoming/"])


def collect() -> None:
    ci.run(["ssh", "freebsd", "python3", "-B", HELPER, "stage-cache"])
    ci.run(["rsync", RSYNC, "-rtp", f"freebsd:{GUEST}/outgoing/", "guest-deps/"])


def identify() -> bytes:
    def guest(command: list[str]) -> bytes:
        return subprocess.check_output(["ssh", "freebsd", *command])

    system = guest(["uname", "-s"]).decode().strip()
    arch = guest(["uname", "-m"]).decode().strip()
    release = guest(["uname", "-r"]).decode().strip()
    if system != "FreeBSD" or arch != "amd64" or not release.startswith("15.1-RELEASE"):
        raise RuntimeError(f"unexpected guest: {system} {arch} {release}")
    identity = b"".join(guest(command) for command in (
        ["uname", "-mr"], ["freebsd-version", "-ku"], ["rustc", "-vV"], ["cargo", "-V"],
        ["cargo", "clippy", "--version"], ["cc", "--version"], ["python3", "-V"],
    ))
    guest(["python3", "-c", "'import tomllib'"])
    return identity


def guest_run(cache_hit: str) -> None:
    if cache_hit not in ("true", "false"):
        raise ValueError("FreeBSD cache status must be true or false")
    os.chdir(SOURCE)
    phase = "checkout"
    try:
        ci.run(["git", "ls-files", "--error-unmatch", "Cargo.lock"])
        os.environ["CARGO_HOME"] = f"{GUEST}/cargo"
        os.environ["CARGO_TARGET_DIR"] = f"{GUEST}/target"
        print(f"FreeBSD exact dependency hit: {cache_hit}", flush=True)
        phase = "restore"
        incoming = Path(f"{GUEST}/incoming")
        if incoming.is_dir() != (cache_hit == "true"):
            raise RuntimeError("cache hit and incoming directory disagree")
        if cache_hit == "true":
            guest_cache.main("restore")
        for phase, profile in (("lint", "lint"), ("cross", "cross"), ("smoke", "portable-smoke")):
            ci.main([profile])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        message = str(error)[:800].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
        print(f"::error title=FreeBSD::{phase} failed: {message}", flush=True)
        raise


def stage_cache() -> None:
    os.chdir(SOURCE)
    guest_cache.main("stage")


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
    elif args == ["stage-cache"]:
        stage_cache()
    else:
        raise ValueError("unknown FreeBSD CI action")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"FreeBSD CI failed: {error}", file=sys.stderr)
        sys.exit(1)
