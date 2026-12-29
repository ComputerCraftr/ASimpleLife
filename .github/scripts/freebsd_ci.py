"""Stage and run the shared CI plan in the isolated FreeBSD guest."""

import hashlib
import json
import os
import re
from pathlib import Path
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
import tempfile
from typing import cast

from verified_tooling.ci_plan import guest, plan
from verified_tooling.process import reporting

import ci
import guest_cache

GUEST = "/tmp/asl-ci"
SOURCE = f"{GUEST}/source"
HELPER = f"{SOURCE}/.github/scripts/freebsd_ci.py"
RSYNC = "--rsync-path=/usr/local/bin/rsync"
KEY_INPUTS = (
    "Cargo.lock",
    "python_process.py",
    ":(glob)**/Cargo.toml",
    ".cargo/config.toml",
    ":(glob).github/scripts/*.py",
    ".github/workflows/ci.yml",
)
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


def cache_key(source: Path, identity: bytes, scope: str) -> str:
    """Pin guest ABI and actual tracked dependency inputs in a fresh key namespace."""
    if scope not in {"main", "validation"} or not identity:
        raise ValueError("invalid FreeBSD cache scope or toolchain identity")
    root = source.resolve(strict=True)
    raw = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "-z", "--", *KEY_INPUTS]
    )
    if not raw.endswith(b"\0"):
        raise ValueError("missing FreeBSD cache input inventory")
    names = raw[:-1].split(b"\0")
    if len(names) != len(set(names)):
        raise ValueError("ambiguous FreeBSD cache input inventory")
    if not REQUIRED_KEY_INPUTS.issubset({os.fsdecode(name) for name in names}):
        raise ValueError("missing required FreeBSD cache input")
    digest = hashlib.sha256()
    for raw_name in sorted(names):
        relative = Path(os.fsdecode(raw_name))
        path = root / relative
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or not guest_cache.regular(root, path)
        ):
            raise ValueError("invalid FreeBSD cache input")
        with path.open("rb") as stream:
            content = hashlib.file_digest(stream, "sha256").digest()
        digest.update(len(raw_name).to_bytes(8, "big"))
        digest.update(raw_name)
        digest.update(content)
    link = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--stage", "-z", "--", "verified_tooling"]
    )
    if (
        not link.startswith(b"160000 ")
        or not link.endswith(b" 0\tverified_tooling\0")
        or link.count(b"\0") != 1
    ):
        raise ValueError("missing verified_tooling gitlink")
    digest.update(link)
    abi = hashlib.sha256(identity).hexdigest()
    return f"{scope}-freebsd-15.1-amd64-cross-release-all-v3-{abi}-{digest.hexdigest()}"


def report() -> None:
    wrapper = Path.home() / ".local/bin/freebsd"
    if not wrapper.is_file() or not os.access(wrapper, os.X_OK):
        raise RuntimeError("FreeBSD shell wrapper is missing or not executable")
    ci.append_action_file("GITHUB_PATH", str(wrapper.parent))
    message = f"FreeBSD prepared image exact hit: {os.environ['PREPARED_HIT']}"
    print(message, flush=True)
    ci.append_action_file("GITHUB_STEP_SUMMARY", message)


def stage() -> None:
    # Source authority is the CI caller commit, not the reusable workflow's ref.
    identity = identify()
    source = Path("source").resolve(strict=True)
    authority = guest.source_identity(
        source, os.environ["GITHUB_SHA"], frozenset({"verified_tooling"})
    )
    key = cache_key(source, identity, os.environ["ASL_CACHE_SCOPE"])
    with tempfile.TemporaryDirectory(prefix="asl-freebsd-source-") as temporary:
        staged = Path(temporary) / "source"
        guest.stage_checkout(source, staged, authority)
        (staged / ".git/asl-source-pin.json").write_text(
            json.dumps(
                {
                    "revision": authority.revision,
                    "tree": authority.tree,
                    "links": authority.links,
                },
                sort_keys=True,
            )
        )
        (staged / ".git/asl-cache-input").write_text(
            os.environ["ASL_CACHE_SCOPE"]
            + "\n"
            + hashlib.sha256(key.encode()).hexdigest()
        )
        if cache_key(staged, identity, os.environ["ASL_CACHE_SCOPE"]) != key:
            raise RuntimeError("FreeBSD cache inputs differ from staged checkout")
        ci.run(["ssh", "freebsd", "mkdir", "-m", "700", GUEST])
        ci.run(["rsync", RSYNC, "-rtp", str(staged) + "/", f"freebsd:{SOURCE}/"])
        guest.authenticate_checkout(source, authority)
        if cache_key(source, identity, os.environ["ASL_CACHE_SCOPE"]) != key:
            raise RuntimeError("FreeBSD cache inputs changed during staging")
    Path("toolchain.txt").write_bytes(identity)
    sys.stdout.buffer.write(identity)
    sys.stdout.buffer.flush()
    ci.append_action_file(
        "GITHUB_OUTPUT", "abi=" + hashlib.sha256(identity).hexdigest()
    )
    archive = subprocess.check_output(
        [
            "ssh",
            "freebsd",
            *subprocess.python_argv(
                "source", HELPER, "archive-key", executable="python3"
            ),
        ],
        text=True,
    ).strip()
    if not re.fullmatch(r"vt-archives-v1-[a-f0-9]{64}", archive):
        raise ValueError("invalid guest archive identity")
    ci.append_action_file("GITHUB_OUTPUT", "cache-key=" + archive)


def send_cache() -> None:
    ci.run(["rsync", RSYNC, "-rtp", "guest-deps/", f"freebsd:{GUEST}/incoming/"])


def collect() -> None:
    ci.run(
        [
            "ssh",
            "freebsd",
            *subprocess.python_argv(
                "source", HELPER, "stage-cache", executable="python3"
            ),
        ]
    )
    ci.run(["rsync", RSYNC, "-rtp", f"freebsd:{GUEST}/outgoing/", "guest-deps/"])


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
    """Check the host-authenticated source and gitlinks after transport."""
    pin = source / ".git/asl-source-pin.json"
    if pin.is_symlink() or not pin.is_file() or pin.stat().st_size > 65536:
        raise ValueError("missing guest source authority")
    raw: object = json.loads(pin.read_bytes())
    if not isinstance(raw, dict):
        raise ValueError("invalid guest source authority")
    data = cast(dict[str, object], raw)
    if set(data) != {"revision", "tree", "links"} or not isinstance(
        data["revision"], str
    ):
        raise ValueError("invalid guest source authority")
    links = data["links"]
    actual = guest.source_identity(
        source, data["revision"], frozenset({"verified_tooling"})
    )
    if actual.tree != data["tree"] or list(map(list, actual.links)) != links:
        raise ValueError("guest source authority mismatch")
    return actual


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
