"""One portable command plan for CI jobs and the FreeBSD guest."""

from collections.abc import Generator
from contextlib import contextmanager
import os
from pathlib import Path
import signal
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
import sys
import tempfile
import time

from verified_tooling.ci_plan import focused, libtest, workspace
from verified_tooling.build_policy import rust_quality, rust_quality_controls, rustdoc
from verified_tooling.host_lease.platforms import canonical_os
from verified_tooling.process import quality_bootstrap, reporting
from verified_tooling.process.reporting import append_action_file as append_action_file

import ci_retention
import c_test_stats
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
COEFFICIENT_KERNELS = "bf::coefficient_kernels::tests"
NATIVE_EXTRA = [
    cargo_test(name, "--nocapture")
    for name in (
        COEFFICIENT_KERNELS,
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
PORTABLE_TESTS = [*KERNELS, cargo_test(COEFFICIENT_KERNELS, "--nocapture")]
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
def phase(label: str) -> Generator[None, None, None]:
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


def _cargo_subcommand(command: list[str]) -> str | None:
    if not command or command[0] != "cargo":
        return None
    index = 1
    if index < len(command) and command[index].startswith("+"):
        index += 1
    while index < len(command):
        option = command[index]
        if option in ("--config", "--color", "-C"):
            index += 2
        elif option.startswith("-"):
            index += 1
        else:
            return option
    return None


def _run(
    command: list[str], *, stdout: int | None = None
) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(map(str, command)), flush=True)
    if command[:2] == ["cargo", "test"] or command[:3] == ["cargo", "miri", "test"]:
        if stdout is not None:
            raise ValueError("Cargo test output is owned by the harness verifier")
        # Keep cold release linking outside the test discovery budget.
        if command == commands("cross")[1]:
            # A child can write diagnostics directly to stderr during libtest.
            passed = workspace.run_workspace(
                command, compile_timeout=1800, split_streams=True
            )
        else:
            passed = workspace.run_workspace(command)
        if passed <= 0:
            raise ValueError("No passing Cargo tests")
        return subprocess.CompletedProcess[str](command, 0)
    # Production Clippy requires the shared Cargo target and artifact verifier.
    # Only the exact native or rustup version probe may bypass that verifier.
    if _cargo_subcommand(command) == "clippy":
        native_probe = command == ["cargo", "clippy", "--version"]
        rustup_probe = (
            len(command) == 4
            and command[1].startswith("+")
            and command[2:] == ["clippy", "--version"]
        )
        if not (native_probe or rustup_probe):
            raise ValueError("Clippy must run through the shared target verifier")
    return subprocess.run(command, check=True, stdout=stdout, text=True)


def commands(name: str) -> list[list[str]]:
    if name == "msrv":
        return [["cargo", "check", "--locked", "--workspace", "--all-targets"]]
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
                "--",
                *(["--exact"] if exact else []),
                "--test-threads=1",
                *(
                    test
                    for test, selected_exact in MIRI_TESTS
                    if selected_exact == exact
                ),
            ]
            for exact in (True, False)
        ]
    raise ValueError(f"unknown CI plan: {name}")


def lint_policy() -> rust_quality.Policy:
    config = Path(rust_quality.__file__).with_name("rust_quality.toml")
    return rust_quality.load_policy(config.read_bytes())


def lint_command(
    selection: rust_quality.ManifestSelection,
    toolchain: rust_quality.Toolchain,
    *,
    all_features: bool = False,
) -> list[str]:
    return rust_quality.clippy_argv(
        lint_policy(),
        selection.workspace_manifest,
        "production",
        selection=selection,
        toolchain=toolchain,
        all_features=all_features,
        json_output=True,
    )


def verify_lint_controls(toolchain: rust_quality.Toolchain) -> None:
    with ci_retention.control_directory(prefix="asl-lint-controls-") as directory:
        rust_quality_controls.run_controls(
            lint_policy(),
            mode="production",
            parent=Path(directory),
            toolchain=toolchain,
        )


def quality_toolchain() -> rust_quality.Toolchain:
    if canonical_os(sys.platform) == "freebsd":
        version = subprocess.check_output(["rustc", "--version"], text=True).split()[1]
        return rust_quality.Toolchain("native", version)
    return rust_quality.Toolchain("rustup", lint_policy().toolchains["stable"])


def strict_rustdoc() -> None:
    flags = os.environ.get("RUSTDOCFLAGS", "").strip()
    if flags not in ("", "-C target-feature=+crt-static"):
        raise ValueError("unsupported Rustdoc platform flags")
    extra = ("-C", "target-feature=+crt-static") if flags else ()
    with ci_retention.control_directory(prefix="asl-rustdoc-controls-") as directory:
        rustdoc.run(
            ci_retention.ROOT / "Cargo.toml",
            toolchain=quality_toolchain(),
            control_parent=Path(directory),
            extra_flags=extra,
        )


def strict_lint() -> None:
    rust_quality.check_environment(os.environ)
    toolchain = quality_toolchain()
    rust_quality.verify_toolchain(toolchain)
    selection = rust_quality.metadata_selection(
        ci_retention.ROOT / "Cargo.toml", toolchain
    )
    verify_lint_controls(toolchain)
    for all_features in (False, True):
        rust_quality.run_step(
            lint_command(selection, toolchain, all_features=all_features), selection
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
    cfg_lines = set(cfg.splitlines())
    if 'target_feature="crt-static"' not in cfg_lines:
        raise RuntimeError("musl static CRT is not enabled")
    if (
        not {'target_arch="x86_64"', 'target_os="linux"', 'target_env="musl"'}
        <= cfg_lines
    ):
        raise RuntimeError("musl compiler target does not match x86_64 Linux musl")
    verify_ci_binaries.verify_musl_binaries()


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
    focused.run_focused(
        PORTABLE_TESTS,
        links=frozenset({"verified_tooling"}),
        run=run,
    )


def requested_toolchain() -> str:
    value = os.environ["REQUESTED_TOOLCHAIN"]
    pins = lint_policy().toolchains
    if value not in {pins["stable"], pins["msrv"], pins["miri"]}:
        raise ValueError("Unsupported Rust toolchain")
    return value


def rust_setup() -> None:
    requested_toolchain()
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
        reporting.error("Quality setup", f"Could not start {label}")
        raise
    except subprocess.CalledProcessError as error:
        if command[:2] == ["docker", "run"] and error.returncode in {125, 126, 127}:
            label = "Docker image or container startup"
        reporting.error(
            "Quality setup", f"{label} exited with status {error.returncode}"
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
    try:
        parent = Path(os.environ.get("RUNNER_TEMP", tempfile.gettempdir()))
        python, wheel = quality_bootstrap.setup(
            parent, ci_retention.ROOT / "requirements-python-ci.txt"
        )
        if os.environ.get("GITHUB_ACTIONS") == "true":
            quality_bootstrap.github_outputs(
                python,
                wheel,
                Path(os.environ["GITHUB_ENV"]),
                Path(os.environ["GITHUB_PATH"]),
            )
        else:
            print(
                f"Quality tools installed in {python.parent}; add it to PATH.",
                flush=True,
            )
    except OSError:
        reporting.error(
            "Quality setup", "Could not start Pinned Python and C tool installation"
        )
        raise
    except subprocess.CalledProcessError as error:
        reporting.error(
            "Quality setup",
            f"Pinned Python and C tool installation exited with status {error.returncode}",
        )
        raise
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


CROSS_DIAGNOSTIC_SOURCES = frozenset(
    {"workspace.py", "libtest.py", "verify_ci_binaries.py", "pe.py", "c_test_stats.py"}
)


def cross(plan: list[list[str]]) -> None:
    stage = "test statistics"
    try:
        with c_test_stats.cross_stats():
            for command in plan:
                stage = " ".join(command[:2])
                run(command)
                stage = "test statistics"
        stage = "release artifacts"
        with phase("Cargo build and binary verification"):
            verify_ci_binaries.main()
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        # Keep raw command lines, file paths and child output in the job log.
        if isinstance(error, subprocess.CalledProcessError):
            reason = f"exit {error.returncode}"
        elif isinstance(error, ValueError) and str(error).startswith("Cargo test "):
            reason = str(error).partition("\n")[0].partition("\r")[0][:320]
        else:
            reason = type(error).__name__
        reporting.error(
            "Cross validation",
            f"{stage} failed ({reason})"
            f"{reporting.failure_site(error, allowed_sources=CROSS_DIAGNOSTIC_SOURCES)}",
        )
        raise


def focused_failure_site(error: BaseException) -> str:
    """Report only a traceback location from the pinned focused verifier."""
    sources: dict[Path, str] = {}
    for module in (focused, libtest, workspace):
        filename = module.__file__
        if filename is not None:
            try:
                sources[Path(filename).resolve()] = Path(filename).name
            except (OSError, ValueError):
                continue
    trace = error.__traceback__
    site = ""
    count = 0
    while trace is not None:
        count += 1
        if count > 256:
            return ""
        try:
            name = sources.get(Path(trace.tb_frame.f_code.co_filename).resolve())
        except (OSError, ValueError):
            name = None
        if name is not None:
            site = f" at {name}:{trace.tb_lineno}"
        trace = trace.tb_next
    return site


def focused_plan(name: str, plan: list[list[str]]) -> None:
    """Report the failing focused phase without exposing command output."""
    stage = "inventory"

    def invoke(command: list[str]) -> subprocess.CompletedProcess[str]:
        nonlocal stage
        stage = f"selection {plan.index(command) + 1} of {len(plan)}"
        result = run(command)
        stage = "post-selection verification"
        return result

    try:
        focused.run_focused(plan, links=frozenset({"verified_tooling"}), run=invoke)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, ValueError) and str(error).startswith("Cargo test "):
            reason = str(error).partition("\n")[0].partition("\r")[0][:320]
        elif isinstance(error, subprocess.CalledProcessError):
            reason = f"exit {error.returncode}"
        else:
            reason = type(error).__name__
        reporting.error(
            "Focused validation",
            f"{name} {stage} failed ({reason}){focused_failure_site(error)}",
        )
        raise


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise ValueError(
            "usage: ci.py rust-setup|rust-select|cache-report|quality-setup|cross|msrv|native|scalar|generated-c|quality|lint|rustdoc|miri|musl|portable-smoke"
        )
    name = argv[0]
    if name == "rust-setup":
        rust_setup()
    elif name == "rust-select":
        version = requested_toolchain()
        run(["rustc", "+" + version, "--version", "--verbose"])
        append_action_file("GITHUB_ENV", f"RUSTUP_TOOLCHAIN={version}")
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
            focused_plan(name, plan)
            return
        if name == "cross":
            cross(plan)
        else:
            for command in plan:
                run(command)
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
            summary = str(error).splitlines()[0][:500]
            reporting.error("Rust lint", summary)
        print(f"CI failed: {error}", file=sys.stderr)
        sys.exit(1)
