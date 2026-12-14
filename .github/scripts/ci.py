"""One portable command plan for CI jobs and the FreeBSD guest."""

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import verify_ci_binaries as verify_ci_binaries


def cargo_test(filter_name: str, *arguments: str) -> list[str]:
    return ["cargo", "test", "--locked", "--lib", "--release", filter_name,
            "--", *arguments]


KERNELS = [
    cargo_test("hashlife::kernels::", "--nocapture"),
    cargo_test("hashlife::node::packed_leaf::tests::", "--nocapture"),
    cargo_test("eight_distinct_admitted_tiles_use_one_real_h1_wave", "--nocapture"),
]
NATIVE_EXTRA = [cargo_test(name, "--nocapture") for name in (
    "bf::coefficient_kernels::tests",
    "bf::tests::polynomial_backend::manual_rich_native_and_forced_scalar_paths_match_full_state",
    "bf::tests::polynomial_backend::contracts::variable_trip_native_and_forced_scalar_match_at_o3",
    "bf::tests::c_super_runtime::wide_multiply",
    "hashlife::tests::cache::hashlife_d4",
    "bf::tests::c_super_runtime::generated_c_scan_uses_the_runtime_selected_kernel",
    "bf::tests::c_super_runtime::emitted_simd",
    "bf::tests::c_super_runtime::super_c_runtime_summary_and_probe_use_their_kernel_families",
    "bf::tests::c_super_runtime::generated_c_batched_kernels_match_forced_scalar_with_wrapped_addresses",
)]
MIRI_TESTS = [
    ("probe_table::tests::miri_probe_table_storage_lifecycle_preserves_initialized_slots", True),
    ("probe_table::tests::append_only_gc_tombstones_are_reused_without_rehash_allocation", True),
    ("probe_table::tests::fallible_reserve_rejects_capacity_overflow_without_mutation", True),
    ("probe_table::tests::bounded_", False),
    ("hashing::tests::murmur3_fmix64_matches_reference_vectors", True),
    ("bf::coefficient_kernels::tests", False),
    ("hashlife::memory::tests::replacement_reservation_does_not_charge_retained_bytes_twice", True),
    ("hashlife::memory::tests::checked_allocator_boundaries_reject_unrepresentable_values", True),
    ("hashlife::population::tests::population_saturation_matches_three_limb_oracle", True),
    ("hashlife::kernels::tests::control_match_contract_handles_collisions_and_poisoned_tags", True),
    ("hashlife::kernels::tests::dedup_contract_requires_fingerprint_and_full_key_equality", True),
    ("hashlife::future::decision::manager::", False),
    ("hashlife::future::decision::candidate::constructor_tests::", False),
]


def run(command: list[str], *, stdout: int | None = None) -> subprocess.CompletedProcess[str]:
    print("+", " ".join(map(str, command)), flush=True)
    if "--lib" in command and "test" in command:
        # Cargo reports success even when a renamed filter selects nothing.
        # Stream diagnostics and require a positive libtest summary as well.
        passed = False
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True, errors="replace") as child:
            if child.stdout is None:
                raise RuntimeError("libtest stdout pipe is missing")
            for line in child.stdout:
                print(line, end="", flush=True)
                if re.match(r"^test result: ok\. [1-9][0-9]* passed; 0 failed;", line):
                    passed = True
            if status := child.wait():
                raise subprocess.CalledProcessError(status, command)
        if not passed:
            raise RuntimeError(f"No passing library tests reported by {command}")
        return subprocess.CompletedProcess[str](command, 0)
    return subprocess.run(command, check=True, stdout=stdout, text=True)


def commands(name: str) -> list[list[str]]:
    if name == "cross":
        return [["cargo", "check", "--locked", "--workspace", "--all-targets", "--all-features"],
                ["cargo", "test", "--locked", "--workspace", "--all-features", "--release", "--", "--nocapture"]]
    if name == "native":
        return KERNELS + NATIVE_EXTRA
    if name == "scalar":
        return KERNELS + [cargo_test("hashlife::tests::correctness", "--nocapture")]
    if name == "generated-c":
        return [["cargo", "test", "--locked", "--lib", name, "--", "--nocapture"] for name in (
            "template_compiles_standalone_under_strict_c23_compatibility_mode",
            "runtime_is_clean_under_asan_ubsan",
            "bf::tests::polynomial_backend::contracts::high_wrap_powered_execution_is_ubsan_clean",
            "bf::tests::polynomial_backend::signed_63bit_polynomial_native_execution_matches_interpreter_under_sanitizers",
        )]
    if name == "quality":
        return [["cargo", "fmt", "--all", "--", "--check"],
                [sys.executable, "-B", "-m", "benchmarks.drivers.check_evidence"],
                [sys.executable, "-B", ".github/scripts/python_checks.py"],
                ["cargo", "test", "--locked", "--lib", "--all-features", "source_shape", "--", "--nocapture"],
                ["cargo", "clippy", "--locked", "--workspace", "--all-targets", "--all-features", "--", "-D", "warnings"]]
    if name == "miri":
        return [["cargo", "miri", "setup"]] + [
            ["cargo", "miri", "test", "--locked", "--lib", test, "--", *(["--exact"] if exact else []), "--test-threads=1"]
            for test, exact in MIRI_TESTS]
    raise ValueError(f"unknown CI plan: {name}")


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
            raise ValueError(f"Repeated library tests for {selector}: {sorted(overlap)}")
        selected.update(matches)
    if not selected:
        raise ValueError("Empty focused library test plan")
    return selected


def verify_focused_plan(plan: list[list[str]]) -> None:
    # Cargo lists this runner's compiled tests, including target-dependent cfg.
    # Each actual invocation must also report a passing test, even if some
    # discovered names are ignored on this platform.
    builds = {tuple(command[:command.index("--") - 1]) for command in plan}
    if len(builds) != 1:
        raise ValueError("Expected one build configuration per focused job")
    listing = subprocess.check_output([*builds.pop(), "--", "--list"], text=True)
    inventory = {line.removesuffix(": test") for line in listing.splitlines() if line.endswith(": test")}
    cases = selected_cases(plan, inventory)
    print(f"Selected {len(cases)} distinct library tests from {len(inventory)}", flush=True)


def musl() -> None:
    target = "x86_64-unknown-linux-musl"
    cfg = run(["cargo", "rustc", "--locked", "--lib", "--target", target, "--", "--print", "cfg"],
              stdout=subprocess.PIPE).stdout
    if 'target_feature="crt-static"' not in cfg.splitlines():
        raise RuntimeError("musl static CRT is not enabled")
    run(["cargo", "build", "--locked", "--workspace", "--all-features", "--release", "--target", target])
    # Cargo's actual target directory may be overridden by the environment.
    import json
    metadata = json.loads(run(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
                              stdout=subprocess.PIPE).stdout)
    release = Path(metadata["target_directory"]) / target / "release"
    executables = [p for p in release.iterdir() if p.is_file() and os.access(p, os.X_OK)]
    if not executables:
        raise RuntimeError("no musl executables found")
    for executable in executables:
        result = run(["readelf", "-d", str(executable)], stdout=subprocess.PIPE)
        if "(NEEDED)" in result.stdout:
            raise RuntimeError(f"musl executable contains a dynamic dependency: {executable}")


def portable_smoke() -> None:
    """Exercise the release CLI and native DAG snapshot with portable kernels."""
    metadata = subprocess.check_output(["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"], text=True)
    import json
    executable = Path(json.loads(metadata)["target_directory"]) / "release" / ("a_simple_life.exe" if os.name == "nt" else "a_simple_life")
    with tempfile.TemporaryDirectory(prefix="asl-ci-snapshot-") as directory:
        path = Path(directory)
        board, before, after = path / "state.hldb", path / "before.rle", path / "after.rle"
        common = [str(executable), "--headless", "--pattern", "glider", "--target-generation", "4"]
        run([*common, "--export-binary", str(board)])
        run([*common, "--export-rle", str(before)])
        run([str(executable), "--headless", "--load", str(board), "--export-rle", str(after)])
        if not board.is_file() or board.stat().st_size == 0 or before.read_bytes() != after.read_bytes():
            raise RuntimeError("native snapshot roundtrip changed the exported state")
    for command in KERNELS:
        run(command)
    run(cargo_test("bf::coefficient_kernels::tests", "--nocapture"))


def main(argv: list[str]) -> None:
    if len(argv) != 1:
        raise ValueError("usage: ci.py cross|native|scalar|generated-c|quality|miri|musl|portable-smoke")
    name = argv[0]
    if name == "musl":
        musl()
    elif name == "portable-smoke":
        portable_smoke()
    else:
        plan = commands(name)
        if name in {"native", "scalar", "generated-c"}:
            verify_focused_plan(plan)
        for command in plan:
            run(command)
        if name == "cross":
            verify_ci_binaries.main()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"CI failed: {error}", file=sys.stderr)
        sys.exit(1)
