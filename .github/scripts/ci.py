"""One portable command plan for CI jobs and the FreeBSD guest."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
import time
import tomllib
from typing import cast

import ci_retention
import verify_ci_binaries as verify_ci_binaries


def cargo_test(filter_name: str, *arguments: str) -> list[str]:
    return [
        "cargo",
        "test",
        "--locked",
        "--lib",
        "--release",
        filter_name,
        "--",
        *arguments,
    ]


KERNELS = [
    cargo_test("hashlife::kernels::", "--nocapture"),
    cargo_test("hashlife::node::packed_leaf::tests::", "--nocapture"),
    cargo_test("eight_distinct_admitted_tiles_use_one_real_h1_wave", "--nocapture"),
]
NATIVE_EXTRA = [
    cargo_test(name, "--nocapture")
    for name in (
        "bf::coefficient_kernels::tests",
        "bf::tests::polynomial_backend::manual_rich_native_and_forced_scalar_paths_match_full_state",
        "bf::tests::polynomial_backend::contracts::variable_trip_native_and_forced_scalar_match_at_o3",
        "bf::tests::c_super_runtime::wide_multiply",
        "hashlife::tests::cache::hashlife_d4",
        "bf::tests::c_super_runtime::generated_c_scan_uses_the_runtime_selected_kernel",
        "bf::tests::c_super_runtime::emitted_simd",
        "bf::tests::c_super_runtime::super_c_runtime_summary_and_probe_use_their_kernel_families",
        "bf::tests::c_super_runtime::generated_c_batched_kernels_match_forced_scalar_with_wrapped_addresses",
    )
]
MIRI_TESTS = [
    (
        "probe_table::tests::miri_probe_table_storage_lifecycle_preserves_initialized_slots",
        True,
    ),
    (
        "probe_table::tests::append_only_gc_tombstones_are_reused_without_rehash_allocation",
        True,
    ),
    (
        "probe_table::tests::fallible_reserve_rejects_capacity_overflow_without_mutation",
        True,
    ),
    ("probe_table::tests::bounded_", False),
    ("hashing::tests::murmur3_fmix64_matches_reference_vectors", True),
    ("bf::coefficient_kernels::tests", False),
    (
        "hashlife::memory::tests::replacement_reservation_does_not_charge_retained_bytes_twice",
        True,
    ),
    (
        "hashlife::memory::tests::checked_allocator_boundaries_reject_unrepresentable_values",
        True,
    ),
    (
        "hashlife::population::tests::population_saturation_matches_three_limb_oracle",
        True,
    ),
    (
        "hashlife::kernels::tests::control_match_contract_handles_collisions_and_poisoned_tags",
        True,
    ),
    (
        "hashlife::kernels::tests::dedup_contract_requires_fingerprint_and_full_key_equality",
        True,
    ),
    ("hashlife::future::decision::manager::", False),
    ("hashlife::future::decision::candidate::constructor_tests::", False),
]


@contextmanager
def phase(label: str) -> Iterator[None]:
    started = time.monotonic()
    try:
        yield
    finally:
        print(f"{label} elapsed seconds: {time.monotonic() - started:.3f}", flush=True)


def run(
    command: list[str], *, stdout: int | None = None
) -> subprocess.CompletedProcess[str]:
    if ci_retention.active is not None:
        ci_retention.active.observe(command)
    with phase(" ".join(command[:2])):
        return _run(command, stdout=stdout)


def passing_libtest_summary(line: str) -> bool:
    """Parse the stable libtest summary; stable Rust has no JSON test stream."""
    match = re.fullmatch(
        r"test result: (ok|FAILED)\. ([0-9]+) passed; ([0-9]+) failed; "
        r"([0-9]+) ignored; ([0-9]+) measured; ([0-9]+) filtered out; "
        r"finished in [0-9]+(?:\.[0-9]+)?s",
        line.rstrip("\r\n"),
    )
    if match is None:
        raise ValueError("malformed libtest summary")
    return match[1] == "ok" and int(match[2]) > 0 and int(match[3]) == 0


def libtest_inventory(listing: str) -> set[str]:
    """Require one complete stable libtest listing and consistent counts."""
    tests: set[str] = set()
    benchmarks: set[str] = set()
    totals: tuple[int, int] | None = None
    for line in listing.splitlines():
        if not line:
            continue
        if totals is not None:
            raise ValueError("unexpected output after libtest totals")
        if line.endswith(": test") or line.endswith(": benchmark"):
            name, kind = line.rsplit(": ", 1)
            if not name or name in tests or name in benchmarks:
                raise ValueError("empty or duplicate libtest name")
            (tests if kind == "test" else benchmarks).add(name)
        elif match := re.fullmatch(r"([0-9]+) tests?, ([0-9]+) benchmarks?", line):
            totals = (int(match[1]), int(match[2]))
        else:
            raise ValueError("malformed libtest listing")
    if totals != (len(tests), len(benchmarks)):
        raise ValueError("missing or inconsistent libtest totals")
    return tests


def _run(
    command: list[str], *, stdout: int | None = None
) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(map(str, command)), flush=True)
    # The FreeBSD toolchain check emits plain text. Only a compilation
    # must supply a complete Cargo diagnostic stream.
    lint = command[:2] == ["cargo", "clippy"] and command[2:] != ["--version"]
    if lint or ("--lib" in command and "test" in command):
        # Cargo reports success even when a renamed filter selects nothing.
        # Stream diagnostics and require a positive libtest summary as well.
        summaries = 0
        passed = False
        finished = 0
        cargo_ok = False
        malformed = False
        malformed_summary = False
        diagnostics: list[str] = []
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, text=True, errors="replace"
        ) as child:
            if child.stdout is None:
                raise RuntimeError("Cargo output pipe is missing")
            for line in child.stdout:
                if lint:
                    try:
                        raw_event: object = json.loads(line)
                    except json.JSONDecodeError:
                        malformed = True
                        continue
                    if not isinstance(raw_event, dict):
                        malformed = True
                        continue
                    event = cast(dict[str, object], raw_event)
                    if not isinstance(event.get("reason"), str):
                        malformed = True
                        continue
                    if event["reason"] == "compiler-message":
                        raw_message = event.get("message")
                        if not isinstance(raw_message, dict):
                            malformed = True
                            continue
                        message = cast(dict[str, object], raw_message)
                        rendered = message.get("rendered")
                        if isinstance(rendered, str):
                            print(rendered, end="", flush=True)
                        if message.get("level") == "error" and len(diagnostics) < 5:
                            location = ""
                            spans = message.get("spans")
                            if isinstance(spans, list):
                                span_items = cast(list[object], spans)
                                primary = next(
                                    (
                                        cast(dict[str, object], span)
                                        for span in span_items
                                        if isinstance(span, dict)
                                        and cast(dict[str, object], span).get(
                                            "is_primary"
                                        )
                                    ),
                                    None,
                                )
                                if primary:
                                    location = (
                                        f"{primary.get('file_name', '?')}:"
                                        f"{primary.get('line_start', '?')}:"
                                        f"{primary.get('column_start', '?')}: "
                                    )
                            diagnostics.append(
                                location + str(message.get("message", "error"))[:160]
                            )
                    elif event["reason"] == "build-finished":
                        finished += 1
                        cargo_ok = event.get("success") is True
                else:
                    print(line, end="", flush=True)
                    if line.startswith("test result:"):
                        summaries += 1
                        try:
                            passed = passing_libtest_summary(line)
                        except ValueError:
                            malformed_summary = True
            if status := child.wait():
                if lint and diagnostics:
                    raise RuntimeError(
                        f"Clippy failed ({status}): {' | '.join(diagnostics)}"
                    )
                raise subprocess.CalledProcessError(status, command)
        if lint and malformed:
            raise RuntimeError("Malformed Cargo diagnostic event")
        if lint and (finished != 1 or not cargo_ok):
            raise RuntimeError("Missing or ambiguous successful Cargo completion event")
        if not lint and (malformed_summary or summaries != 1 or not passed):
            raise RuntimeError(f"No passing library tests reported by {command}")
        return subprocess.CompletedProcess[str](command, 0)
    return subprocess.run(command, check=True, stdout=stdout, text=True)


def commands(name: str) -> list[list[str]]:
    if name == "cross":
        return [
            [
                "cargo",
                "check",
                "--locked",
                "--workspace",
                "--all-targets",
                "--all-features",
            ],
            [
                "cargo",
                "test",
                "--locked",
                "--workspace",
                "--all-features",
                "--release",
                "--",
                "--nocapture",
            ],
        ]
    if name == "native":
        return KERNELS + NATIVE_EXTRA
    if name == "scalar":
        return KERNELS + [cargo_test("hashlife::tests::correctness", "--nocapture")]
    if name == "generated-c":
        return [
            ["cargo", "test", "--locked", "--lib", name, "--", "--nocapture"]
            for name in (
                "template_compiles_standalone_under_strict_c23_compatibility_mode",
                "runtime_is_clean_under_asan_ubsan",
                "bf::tests::polynomial_backend::contracts::high_wrap_powered_execution_is_ubsan_clean",
                "bf::tests::polynomial_backend::signed_63bit_polynomial_native_execution_matches_interpreter_under_sanitizers",
            )
        ]
    if name == "quality":
        return [
            ["cargo", "fmt", "--all", "--", "--check"],
            subprocess.python_argv("source", ".github/scripts/c_format.py"),
            subprocess.python_argv("source", "-m", "benchmarks.drivers.check_evidence"),
            subprocess.python_argv("source", ".github/scripts/python_checks.py"),
            [
                "cargo",
                "test",
                "--locked",
                "--lib",
                "--all-features",
                "source_shape",
                "--",
                "--nocapture",
            ],
        ]
    if name == "miri":
        return [["cargo", "miri", "setup"]] + [
            [
                "cargo",
                "miri",
                "test",
                "--locked",
                "--lib",
                test,
                "--",
                *(["--exact"] if exact else []),
                "--test-threads=1",
            ]
            for test, exact in MIRI_TESTS
        ]
    raise ValueError(f"unknown CI plan: {name}")


def control_crate(path: Path) -> None:
    """Standalone compiler controls have no parent workspace. Copy its actual forbids."""
    root = Path(__file__).resolve().parents[2]
    manifest = tomllib.loads((root / "Cargo.toml").read_text(encoding="utf-8"))
    for member in [
        manifest,
        *(
            tomllib.loads((root / item / "Cargo.toml").read_text(encoding="utf-8"))
            for item in manifest["workspace"]["members"]
        ),
    ]:
        if member.get("lints", {}).get("workspace") is not True:
            raise ValueError(
                "Every workspace package must inherit the shared lint policy"
            )
    package = '[workspace]\n[package]\nname = "ci-control"\nversion = "0.0.0"\nedition = "2024"\n'
    for tool, rules in manifest["workspace"]["lints"].items():
        package += f"[lints.{tool}]\n"
        for lint, level in rules.items():
            if level == "forbid":
                package += f'{lint} = "forbid"\n'
    (path / "src").mkdir()
    (path / "Cargo.toml").write_text(package, encoding="utf-8")
    (path / "Cargo.lock").write_text(
        'version = 4\n\n[[package]]\nname = "ci-control"\nversion = "0.0.0"\n',
        encoding="utf-8",
    )


def lint_command(*, all_features: bool = False) -> list[str]:
    command = ["cargo", "clippy", "--locked", "--workspace", "--all-targets"]
    if all_features:
        command.append("--all-features")
    command.append("--message-format=json")
    return [*command, "--", "-D", "warnings"]


LINT_CONTROLS = (
    ("positive", "pub fn value() -> u8 { 1 }\n", None),
    ("dead_code", "fn hidden() {}\n", "dead_code"),
    ("unused_imports", "use std::fmt::Debug;\npub fn value() {}\n", "unused_imports"),
    (
        "undocumented_unsafe_blocks",
        "pub fn value() -> u8 { unsafe { core::ptr::read(&1) } }\n",
        "clippy::undocumented_unsafe_blocks",
    ),
    ("missing_safety_doc", "pub unsafe fn value() {}\n", "clippy::missing_safety_doc"),
    (
        "unsafe_op_in_unsafe_fn",
        "/// # Safety\n/// Pointer must be valid.\npub unsafe fn value(p: *const u8) -> u8 { *p }\n",
        "E0133",
    ),
    ("inner_allow_dead_code", "#![allow(dead_code)]\npub fn value() {}\n", "E0453"),
    (
        "inner_allow_unused_imports",
        "#![allow(unused_imports)]\npub fn value() {}\n",
        "E0453",
    ),
)


def verify_lint_controls() -> None:
    """Compile isolated controls through exactly the workspace lint command."""
    with ci_retention.control_directory(prefix="asl-lint-controls-") as directory:
        path = Path(directory)
        control_crate(path)
        for name, source, expected in LINT_CONTROLS:
            (path / "src" / "lib.rs").write_text(source, encoding="utf-8")
            print(f"Checking lint control {name}", flush=True)
            command = lint_command()
            # Controls replace the same source file repeatedly. Isolate fingerprints
            # even on coarse clocks and when CI exports a shared target directory.
            env = os.environ | {"CARGO_TARGET_DIR": str(path / "target" / name)}
            result = subprocess.run(
                command, cwd=path, env=env, capture_output=True, text=True, check=False
            )
            codes: set[str] = set()
            for line in result.stdout.splitlines():
                try:
                    message = json.loads(line)
                except json.JSONDecodeError as error:
                    raise RuntimeError(
                        f"Malformed lint-control output: {name}"
                    ) from error
                if message.get("reason") == "compiler-message":
                    diagnostic = message.get("message", {})
                    if diagnostic.get("level") == "error" and diagnostic.get("code"):
                        codes.add(diagnostic["code"]["code"])
            if expected is None:
                valid = result.returncode == 0 and not codes
            else:
                valid = result.returncode != 0 and codes == {expected}
            if not valid:
                raise RuntimeError(
                    f"Lint control {name} failed: exit={result.returncode}, codes={codes}, stderr={result.stderr}"
                )


RUSTDOC_STRICT_FLAGS = "-D warnings"


def rustdoc_command() -> list[str]:
    return ["cargo", "doc", "--locked", "--workspace", "--all-features", "--no-deps"]


def strict_rustdoc() -> None:
    """Check the actual rustdoc command and verify its broken-link enforcement."""
    env = os.environ.copy()
    if "CARGO_ENCODED_RUSTDOCFLAGS" in env:
        raise ValueError(
            "Use RUSTDOCFLAGS so strict documentation flags cannot be overridden"
        )
    env["RUSTDOCFLAGS"] = (
        env.get("RUSTDOCFLAGS", "") + " " + RUSTDOC_STRICT_FLAGS
    ).strip()
    with ci_retention.control_directory(prefix="asl-rustdoc-controls-") as directory:
        path = Path(directory)
        control_crate(path)
        for name, source, should_pass in (
            ("valid", "/// Link to [`value`].\npub fn value() {}\n", True),
            ("broken", "/// Link to [`missing_item`].\npub fn value() {}\n", False),
        ):
            (path / "src" / "lib.rs").write_text(source, encoding="utf-8")
            result = subprocess.run(
                rustdoc_command(),
                cwd=path,
                env=env | {"CARGO_TARGET_DIR": str(path / name)},
                capture_output=True,
                text=True,
                check=False,
            )
            if should_pass:
                valid = result.returncode == 0
            else:
                valid = (
                    result.returncode != 0
                    and "broken_intra_doc_links" in result.stderr.replace("-", "_")
                    and "missing_item" in result.stderr
                )
            if not valid:
                raise RuntimeError(
                    f"Rustdoc control {name} failed: exit={result.returncode}, stderr={result.stderr}"
                )
    print("+", " ".join(rustdoc_command()), flush=True)
    subprocess.run(rustdoc_command(), env=env, check=True)


def strict_lint() -> None:
    if sys.platform.startswith("freebsd"):
        # Match the guest's packaged compiler and driver before checking code.
        def package(tool: str) -> str:
            binary = subprocess.check_output(["which", tool], text=True).strip()
            owner = subprocess.check_output(
                ["pkg", "which", "-q", binary], text=True
            ).strip()
            print(f"{binary} provided by {owner}", flush=True)
            return owner

        rust = package("rustc")
        if not rust or rust != package("clippy-driver"):
            raise RuntimeError(
                "FreeBSD Clippy must come from the installed rustc package"
            )
        run(["rustc", "--version"])
        run(["cargo", "clippy", "--version"])
    verify_lint_controls()
    run(lint_command())
    run(lint_command(all_features=True))


def selected_cases(plan: list[list[str]], inventory: set[str]) -> set[str]:
    """Resolve the positive libtest substring filters in one build configuration."""
    selected: set[str] = set()
    for command in plan:
        selector = command[command.index("--") - 1]
        matches = {case for case in inventory if selector in case}
        if not matches:
            raise ValueError(f"No library tests match {selector}")
        overlap = selected & matches
        if overlap:
            raise ValueError(
                f"Repeated library tests for {selector}: {sorted(overlap)}"
            )
        selected.update(matches)
    if not selected:
        raise ValueError("Empty focused library test plan")
    return selected


def verify_focused_plan(plan: list[list[str]]) -> None:
    # Cargo lists this runner's compiled tests, including target-dependent cfg.
    # Each actual invocation must also report a passing test, even if some
    # discovered names are ignored on this platform.
    builds = {tuple(command[: command.index("--") - 1]) for command in plan}
    if len(builds) != 1:
        raise ValueError("Expected one build configuration per focused job")
    listing = subprocess.check_output([*builds.pop(), "--", "--list"], text=True)
    inventory = libtest_inventory(listing)
    cases = selected_cases(plan, inventory)
    print(
        f"Selected {len(cases)} distinct library tests from {len(inventory)}",
        flush=True,
    )


def musl() -> None:
    target = "x86_64-unknown-linux-musl"
    cfg = run(
        [
            "cargo",
            "rustc",
            "--locked",
            "--lib",
            "--target",
            target,
            "--",
            "--print",
            "cfg",
        ],
        stdout=subprocess.PIPE,
    ).stdout
    if 'target_feature="crt-static"' not in cfg.splitlines():
        raise RuntimeError("musl static CRT is not enabled")
    run(
        [
            "cargo",
            "build",
            "--locked",
            "--workspace",
            "--all-features",
            "--release",
            "--target",
            target,
        ]
    )
    # Cargo's actual target directory may be overridden by the environment.
    import json

    metadata = json.loads(
        run(
            ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
            stdout=subprocess.PIPE,
        ).stdout
    )
    release = Path(metadata["target_directory"]) / target / "release"
    executables = [
        p for p in release.iterdir() if p.is_file() and os.access(p, os.X_OK)
    ]
    if not executables:
        raise RuntimeError("no musl executables found")
    for executable in executables:
        result = run(["readelf", "-d", str(executable)], stdout=subprocess.PIPE)
        if "(NEEDED)" in result.stdout:
            raise RuntimeError(
                f"musl executable contains a dynamic dependency: {executable}"
            )


def portable_smoke() -> None:
    """Exercise the release CLI and native DAG snapshot with portable kernels."""
    metadata = subprocess.check_output(
        ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
        text=True,
    )
    import json

    executable = (
        Path(json.loads(metadata)["target_directory"])
        / "release"
        / ("a_simple_life.exe" if os.name == "nt" else "a_simple_life")
    )
    with ci_retention.control_directory(prefix="asl-ci-snapshot-") as directory:
        path = Path(directory)
        board, before, after = (
            path / "state.hldb",
            path / "before.rle",
            path / "after.rle",
        )
        common = [
            str(executable),
            "--headless",
            "--pattern",
            "glider",
            "--target-generation",
            "4",
        ]
        run([*common, "--export-binary", str(board)])
        run([*common, "--export-rle", str(before)])
        run(
            [
                str(executable),
                "--headless",
                "--load",
                str(board),
                "--export-rle",
                str(after),
            ]
        )
        if (
            not board.is_file()
            or board.stat().st_size == 0
            or before.read_bytes() != after.read_bytes()
        ):
            raise RuntimeError("native snapshot roundtrip changed the exported state")
    for command in KERNELS:
        run(command)
    run(cargo_test("bf::coefficient_kernels::tests", "--nocapture"))


def append_action_file(key: str, line: str) -> None:
    if any(char in line for char in "\r\n"):
        raise ValueError(f"Unexpected newline for {key}")
    with Path(os.environ[key]).open("a", encoding="utf-8") as output:
        print(line, file=output)


def rust_setup() -> None:
    if os.environ["REQUESTED_TOOLCHAIN"] not in {"stable", "nightly"}:
        raise ValueError("Unsupported Rust toolchain")
    # Rustup accepts comma-separated lists. Actions cache keys cannot contain commas.
    for key in ("TARGETS", "COMPONENTS"):
        value = "".join(os.environ[key].split()).replace(",", "+")
        append_action_file("GITHUB_OUTPUT", f"{key.lower()}={value}")
    job = "-".join(
        os.environ[key] for key in ("GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT", "GITHUB_JOB")
    )
    directory = Path(os.environ["RUNNER_TEMP"]) / f"asimplelife-c-tests-{job}"
    append_action_file("GITHUB_ENV", f"ASIMPLELIFE_C_TEST_CACHE_DIR={directory}")


def report_cache() -> None:
    hit = os.environ.get("CACHE_HIT") or "false"
    if hit not in {"true", "false"}:
        raise ValueError("Invalid cache status")
    message = f"Rust dependency cache exact hit: {hit}"
    append_action_file("GITHUB_STEP_SUMMARY", message)
    print(message)


def setup_command(label: str, command: list[str]) -> None:
    """Expose the failing phase without publishing command output or local paths."""
    try:
        run(command)
    except OSError:
        print(f"::error title=Quality setup::Could not start {label}", flush=True)
        raise
    except subprocess.CalledProcessError as error:
        if command[:2] == ["docker", "run"] and error.returncode in {125, 126, 127}:
            label = "Docker image or container startup"
        print(
            f"::error title=Quality setup::{label} exited with status {error.returncode}",
            flush=True,
        )
        raise


# actionlint 1.7.12, including ShellCheck. Both registries must serve the
# same multi-platform manifest. Retry acquisition only, never the checks.
ACTIONLINT_IMAGE = "rhysd/actionlint@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667"


def actionlint_image() -> str:
    mirror = "mirror.gcr.io/" + ACTIONLINT_IMAGE
    try:
        run(["docker", "pull", mirror])
        return mirror
    except subprocess.CalledProcessError:
        print("Mirror pull failed, trying the pinned Docker Hub manifest.", flush=True)
        setup_command("Docker Hub image pull", ["docker", "pull", ACTIONLINT_IMAGE])
        return ACTIONLINT_IMAGE


def quality_setup() -> None:
    setup_command(
        "Pinned Python and C tool installation",
        subprocess.python_argv(
            "source",
            "-m",
            "pip",
            "install",
            "--no-compile",
            "-r",
            "requirements-python-ci.txt",
            "-r",
            "requirements-c-format-ci.txt",
        ),
    )
    setup_command(
        "Workflow validation (actionlint)",
        [
            "docker",
            "run",
            "--rm",
            "-v",
            f"{Path.cwd()}:/repo:ro",
            "-w",
            "/repo",
            "--pull=never",
            actionlint_image(),
        ],
    )


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise ValueError(
            "usage: ci.py rust-setup|cache-report|quality-setup|cross|native|scalar|generated-c|quality|lint|rustdoc|miri|musl|portable-smoke"
        )
    name = argv[0]
    if name == "rust-setup":
        rust_setup()
    elif name == "cache-report":
        report_cache()
    elif name == "quality-setup":
        quality_setup()
    elif name == "musl":
        musl()
    elif name == "portable-smoke":
        portable_smoke()
    elif name == "lint":
        strict_lint()
    elif name == "rustdoc":
        strict_rustdoc()
    else:
        plan = commands(name)
        if name in {"native", "scalar", "generated-c"}:
            verify_focused_plan(plan)
        for command in plan:
            run(command)
        if name == "cross":
            with phase("Cargo build and binary verification"):
                verify_ci_binaries.main()
        if name == "quality":
            strict_lint()
            strict_rustdoc()


if __name__ == "__main__":
    if (
        os.name == "posix"
        and hasattr(os, "waitid")
        and hasattr(os, "WNOWAIT")
        and ci_retention.supervisor_manifest() is None
    ):
        try:
            status = ci_retention.supervise(
                subprocess.python_argv(
                    "source", str(Path(__file__).resolve()), *sys.argv[1:]
                ),
                root=ci_retention.ROOT / "evidence" / "ci-runs",
            )
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            print(f"CI supervision failed: {error}", file=sys.stderr)
            sys.exit(1)
        if status < 0:
            signal.signal(-status, signal.SIG_DFL)
            os.kill(os.getpid(), -status)
        sys.exit(status)
    try:
        with (
            phase("CI plan"),
            ci_retention.plan_scope(sys.argv[1] if len(sys.argv) == 2 else "invalid"),
        ):
            main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if sys.argv[1:] == ["lint"]:
            summary = str(error).splitlines()[0][:500].replace("%", "%25")
            print(f"::error title=Rust lint::{summary}", flush=True)
        print(f"CI failed: {error}", file=sys.stderr)
        sys.exit(1)
