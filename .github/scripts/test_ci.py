"""Small fail-closed controls for the shared CI plan."""

import json
import os
from collections.abc import Callable
import _python_bootstrap as _python_bootstrap
import python_process as subprocess
from pathlib import Path
import tempfile
import tomllib
from types import FunctionType
import unittest
from unittest.mock import patch

import ci
import ci_retention
from verified_tooling.ci_plan import focused, libtest, workspace
from verified_tooling.build_policy import (
    cargo_events,
    rust_quality,
    rust_quality_controls,
    rustdoc,
)
import verify_ci_binaries


def lint_inputs() -> tuple[rust_quality.ManifestSelection, rust_quality.Toolchain]:
    root = Path(__file__).resolve().parents[2]
    manifest = root / "Cargo.toml"
    metadata = tomllib.loads(manifest.read_text())
    members = (
        manifest,
        *(root / item / "Cargo.toml" for item in metadata["workspace"]["members"]),
    )
    return rust_quality.ManifestSelection(manifest, members), rust_quality.Toolchain(
        "rustup", ci.lint_policy().toolchains["stable"]
    )


class PlanTests(unittest.TestCase):
    def test_focused_failure_site_requires_the_exact_pinned_module(self) -> None:
        def fail() -> None:
            raise ValueError("private path")

        fake = FunctionType(
            fail.__code__.replace(co_filename="/untrusted/workspace.py"), globals()
        )
        try:
            fake()
        except ValueError as error:
            self.assertIsNotNone(error.__traceback__)
            self.assertEqual(ci.focused_failure_site(error), "")
        else:
            self.fail("synthetic verifier did not raise")

        try:
            workspace.validate_workspace("", "", "", 0)
        except ValueError as error:
            self.assertRegex(ci.focused_failure_site(error), r"^ at workspace\.py:\d+$")
        else:
            self.fail("empty workspace evidence was accepted")

        def reject(*_args: object, **_kwargs: object) -> int:
            return workspace.validate_workspace("", "", "", 0)

        with (
            patch("ci.focused.run_focused", side_effect=reject),
            patch("ci.reporting.error") as diagnostic,
            self.assertRaises(ValueError),
        ):
            ci.focused_plan("native", [["first"]])
        self.assertRegex(
            diagnostic.call_args.args[1],
            r"^native inventory failed \(ValueError\) at workspace\.py:\d+$",
        )

    def test_focused_wide_multiply_rejects_merged_stderr(self) -> None:
        command = ci.commands("native")[6]
        self.assertEqual(command[5], "bf::tests::c_super_runtime::wide_multiply")
        prefix = "bf::tests::c_super_runtime::wide_multiply::"
        names = [
            prefix + name
            for name in (
                "unoptimized_multiply_families_match_scalar_without_vector_call_abi",
                "generated_c_wide_transfer_matches_forced_scalar_for_full_and_partial_lanes",
                "generated_super_c_wide_product_matches_forced_scalar_for_full_and_partial_lanes",
                "generated_c_polynomial_batch_respects_native_dispatch_boundary",
            )
        ]
        header = "     Running unittests src/lib.rs (target/release/deps/life)\n"
        listing = (
            "".join(f"{name}: test\n" for name in names) + "4 tests, 0 benchmarks\n"
        )
        ignored = "0 tests, 0 benchmarks\n"
        cases = "".join(f"test {name} ... ok\n" for name in names)
        summary = "test result: ok. 4 passed; 0 failed; 0 ignored; 0 measured; 2 filtered out; finished in 0.01s\n"
        warning = "workspace cleanup failed: synthetic diagnostic\n"
        with self.assertRaisesRegex(ValueError, "malformed or extra test outcome"):
            workspace.validate_workspace(
                header + listing,
                header + ignored,
                header + "running 4 tests\n" + warning + cases + summary,
                0,
            )

    def test_focused_reports_selection_and_preserves_failure(self) -> None:
        failure = ValueError("Cargo test execution failed: 101 (test x::y)\nprivate")

        def execute(
            plan: list[list[str]],
            *,
            links: frozenset[str],
            run: Callable[[list[str]], object],
        ) -> None:
            self.assertEqual(links, frozenset({"verified_tooling"}))
            run(plan[1])

        with (
            patch("ci.focused.run_focused", side_effect=execute),
            patch("ci.run", side_effect=failure),
            patch("ci.reporting.error") as diagnostic,
            self.assertRaises(ValueError) as raised,
        ):
            ci.focused_plan("native", [["first"], ["second"]])
        self.assertIs(raised.exception, failure)
        diagnostic.assert_called_once_with(
            "Focused validation",
            "native selection 2 of 2 failed (Cargo test execution failed: 101 (test x::y))",
        )

    def test_focused_inventory_failure_does_not_expose_details(self) -> None:
        with (
            patch("ci.focused.run_focused", side_effect=ValueError("private path")),
            patch("ci.reporting.error") as diagnostic,
            self.assertRaises(ValueError),
        ):
            ci.focused_plan("native", [["first"]])
        diagnostic.assert_called_once_with(
            "Focused validation", "native inventory failed (ValueError)"
        )

    def test_python_requirements_use_shared_catalog_and_project_solver(self) -> None:
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(
            (root / "requirements-python-ci.txt").read_text().splitlines(),
            ["-r verified_tooling/requirements-quality.txt", "z3-solver==5.5.0.0"],
        )
        self.assertTrue((root / "verified_tooling/requirements-quality.txt").is_file())

    def test_cross_reports_stage_without_leaking_command_and_reraises(self) -> None:
        for failure, reason in (
            (subprocess.CalledProcessError(101, ["private-command"]), "exit 101"),
            (subprocess.SubprocessError("private-command"), "SubprocessError"),
            (
                ValueError(
                    "Cargo test execution failed: 101 (test x::y)\r\n::error::other"
                ),
                "Cargo test execution failed: 101 (test x::y)",
            ),
        ):
            with (
                self.subTest(reason=reason),
                patch("ci.run", side_effect=[None, failure]),
                patch("builtins.print") as output,
            ):
                with self.assertRaises(type(failure)) as raised:
                    ci.main(["cross"])
                self.assertIs(raised.exception, failure)
                output.assert_called_once_with(
                    f"::error title=Cross validation::cargo test failed ({reason})",
                    flush=True,
                )

    def test_workspace_mismatch_preserves_source_location(self) -> None:
        def reject_empty(_command: list[str]) -> None:
            workspace.validate_workspace("", "", "", 0)

        with (
            patch("ci.run", side_effect=reject_empty),
            patch("builtins.print") as output,
            self.assertRaises(ValueError),
        ):
            ci.cross([["cargo", "test"]])
        output.assert_called_once()
        self.assertRegex(
            output.call_args.args[0],
            r"^::error title=Cross validation::cargo test failed \([^\r\n]*\) at workspace\.py:[0-9]+$",
        )

    def test_cross_artifact_error_has_separate_identity(self) -> None:
        with (
            patch("ci.run"),
            patch("ci.verify_ci_binaries.main", side_effect=ValueError("private-path")),
            patch("builtins.print") as output,
        ):
            with self.assertRaisesRegex(ValueError, "private-path"):
                ci.main(["cross"])
            output.assert_any_call(
                "::error title=Cross validation::release artifacts failed (ValueError)",
                flush=True,
            )

    def test_setup_reports_failure_and_preserves_status(self) -> None:
        failed = subprocess.CalledProcessError(1, ["pip", "private-path"])
        with (
            patch("ci.quality_bootstrap.setup", side_effect=failed),
            patch("builtins.print") as output,
        ):
            with self.assertRaises(subprocess.CalledProcessError) as raised:
                ci.main(["quality-setup"])
            self.assertIs(raised.exception, failed)
            output.assert_called_once_with(
                "::error title=Quality setup::Pinned Python and C tool installation exited with status 1",
                flush=True,
            )
        for code, expected in (
            (125, "Docker image or container startup"),
            (3, "Workflow validation (actionlint)"),
        ):
            failed = subprocess.CalledProcessError(code, ["docker"])
            with (
                self.subTest(code=code),
                patch(
                    "ci.quality_bootstrap.setup",
                    return_value=(Path("/venv/bin/python"), Path("/wheel")),
                ),
                patch.dict(
                    os.environ,
                    {
                        "GITHUB_ACTIONS": "true",
                        "GITHUB_ENV": "/env",
                        "GITHUB_PATH": "/path",
                    },
                ),
                patch("ci.quality_bootstrap.github_outputs"),
                patch("ci.run", side_effect=[None, failed]),
                patch("builtins.print") as output,
            ):
                with self.assertRaises(subprocess.CalledProcessError) as raised:
                    ci.main(["quality-setup"])
                self.assertIs(raised.exception, failed)
                output.assert_called_once_with(
                    f"::error title=Quality setup::{expected} exited with status {code}",
                    flush=True,
                )

    def test_actionlint_fallback_changes_only_registry_and_checks_once(self) -> None:
        failed = subprocess.CalledProcessError(1, ["docker", "pull"])
        with (
            patch(
                "ci.quality_bootstrap.setup",
                return_value=(Path("/venv/bin/python"), Path("/wheel")),
            ) as setup,
            patch.dict(
                os.environ,
                {
                    "GITHUB_ACTIONS": "true",
                    "GITHUB_ENV": "/env",
                    "GITHUB_PATH": "/path",
                },
            ),
            patch("ci.quality_bootstrap.github_outputs") as outputs,
            patch("ci.run", side_effect=[failed, None, None]) as run,
        ):
            ci.main(["quality-setup"])
        self.assertEqual(
            setup.call_args.args[1], ci_retention.ROOT / "requirements-python-ci.txt"
        )
        outputs.assert_called_once_with(
            Path("/venv/bin/python"), Path("/wheel"), Path("/env"), Path("/path")
        )
        mirror, hub, lint = [call.args[0] for call in run.call_args_list]
        self.assertEqual(mirror, ["docker", "pull", "mirror.gcr.io/" + hub[2]])
        self.assertEqual(hub[:2], ["docker", "pull"])
        self.assertRegex(hub[2], r"^rhysd/actionlint@sha256:[a-f0-9]{64}$")
        self.assertEqual(lint[:2], ["docker", "run"])
        self.assertEqual(lint[-2:], ["--pull=never", hub[2]])

    def test_quality_setup_remains_usable_locally(self) -> None:
        with (
            patch(
                "ci.quality_bootstrap.setup",
                return_value=(Path("/venv/bin/python"), Path("/wheel")),
            ),
            patch.dict(os.environ, {"GITHUB_ACTIONS": "false"}),
            patch("ci.quality_bootstrap.github_outputs") as outputs,
            patch("ci.run"),
            patch("builtins.print") as output,
        ):
            ci.main(["quality-setup"])
        outputs.assert_not_called()
        output.assert_called_once_with(
            "Quality tools installed in /venv/bin; add it to PATH.", flush=True
        )

    def test_rustdoc_uses_shared_driver_and_explicit_flags(self) -> None:
        for flags, expected in (
            ("", ()),
            ("-C target-feature=+crt-static", ("-C", "target-feature=+crt-static")),
        ):
            with (
                self.subTest(flags=flags),
                patch.dict(os.environ, {"RUSTDOCFLAGS": flags}),
                patch.object(rustdoc, "run") as run,
            ):
                ci.strict_rustdoc()
            self.assertEqual(run.call_args.args, (ci_retention.ROOT / "Cargo.toml",))
            self.assertEqual(run.call_args.kwargs["extra_flags"], expected)
            self.assertEqual(run.call_args.kwargs["toolchain"].kind, "rustup")
        with (
            patch.dict(os.environ, {"RUSTDOCFLAGS": "-A warnings"}),
            self.assertRaises(ValueError),
        ):
            ci.strict_rustdoc()

    def test_freebsd_uses_native_toolchain_for_shared_drivers(self) -> None:
        with (
            patch.object(ci, "canonical_os", return_value="freebsd"),
            patch.object(subprocess, "check_output", return_value="rustc 1.101.0"),
            patch.object(rustdoc, "run") as run,
            patch.object(rust_quality.Toolchain, "__post_init__"),
        ):
            ci.strict_rustdoc()
        self.assertEqual(run.call_args.kwargs["toolchain"].kind, "native")

    def test_freebsd_lint_keeps_native_toolchain_and_both_guarded_modes(self) -> None:
        selection, _ = lint_inputs()
        with (
            patch.object(ci, "canonical_os", return_value="freebsd"),
            patch.object(subprocess, "check_output", return_value="rustc 1.101.0"),
            patch.object(rust_quality.Toolchain, "__post_init__"),
            patch.object(rust_quality, "verify_toolchain"),
            patch.object(rust_quality, "metadata_selection", return_value=selection),
            patch.object(ci, "verify_lint_controls"),
            patch.object(rust_quality, "run_step") as step,
        ):
            ci.strict_lint()
        self.assertEqual(step.call_count, 2)
        for item in step.call_args_list:
            self.assertEqual(item.args[0][:2], ["cargo", "clippy"])
            self.assertIn("--workspace", item.args[0])
            self.assertIn("--all-targets", item.args[0])
            self.assertIs(item.args[1], selection)
        self.assertNotIn("--all-features", step.call_args_list[0].args[0])
        self.assertIn("--all-features", step.call_args_list[1].args[0])

    def test_lint_runs_both_feature_modes_through_shared_artifact_guard(self) -> None:
        selection, toolchain = lint_inputs()
        with (
            patch.object(ci, "quality_toolchain", return_value=toolchain),
            patch.object(rust_quality, "verify_toolchain"),
            patch.object(rust_quality, "metadata_selection", return_value=selection),
            patch.object(ci, "verify_lint_controls"),
            patch.object(rust_quality, "run_step") as step,
        ):
            ci.strict_lint()
        self.assertEqual(step.call_count, 2)
        self.assertNotIn("--all-features", step.call_args_list[0].args[0])
        self.assertIn("--all-features", step.call_args_list[1].args[0])
        for call in step.call_args_list:
            self.assertIs(call.args[1], selection)

    def test_lint_guard_rejects_missing_artifacts_in_real_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, source, artifact = (
                root / "Cargo.toml",
                root / "lib.rs",
                root / "lib.rmeta",
            )
            for path in (manifest, source, artifact):
                path.touch()
            target = cargo_events.Target(
                "pkg", "fixture", ("lib",), str(source.resolve())
            )
            actual, _ = lint_inputs()
            selection = rust_quality.ManifestSelection(
                actual.workspace_manifest, actual.members, {target: True}
            )
            record = json.dumps(
                {
                    "reason": "compiler-artifact",
                    "package_id": "pkg",
                    "target": {
                        "name": "fixture",
                        "kind": ["lib"],
                        "src_path": str(source),
                    },
                    "filenames": [str(artifact)],
                    "fresh": False,
                }
            )
            finish = json.dumps({"reason": "build-finished", "success": True})
            toolchain = rust_quality.Toolchain("rustup", "1.101.0")

            def completed(text: str) -> subprocess.CompletedProcess[str]:
                return subprocess.CompletedProcess([], 0, text, "")

            for outputs, succeeds in (
                ([record + "\n" + finish] * 2, True),
                ([finish], False),
            ):
                with (
                    self.subTest(succeeds=succeeds),
                    patch.object(ci, "quality_toolchain", return_value=toolchain),
                    patch.object(rust_quality, "verify_toolchain"),
                    patch.object(
                        rust_quality, "metadata_selection", return_value=selection
                    ),
                    patch.object(ci, "verify_lint_controls"),
                    patch.object(
                        rust_quality.process,
                        "run",
                        side_effect=[completed(value) for value in outputs],
                    ),
                ):
                    if succeeds:
                        ci.strict_lint()
                    else:
                        with self.assertRaisesRegex(ValueError, "missing Cargo"):
                            ci.strict_lint()

    def test_quality_entrypoint_uses_shared_lint_and_rustdoc_after_checks(self) -> None:
        with (
            patch.object(ci, "run") as run,
            patch.object(ci, "strict_lint") as lint,
            patch.object(ci, "strict_rustdoc") as docs,
        ):
            ci.main(["quality"])
        self.assertEqual(
            [item.args[0] for item in run.call_args_list], ci.commands("quality")
        )
        lint.assert_called_once_with()
        docs.assert_called_once_with()
        self.assertIn(
            subprocess.python_argv("source", ".github/scripts/c_format.py"),
            [item.args[0] for item in run.call_args_list],
        )

    def test_quality_uses_grouped_benchmark_checks(self) -> None:
        plan = ci.commands("quality")
        self.assertIn(
            subprocess.python_argv("source", "-m", "benchmarks.drivers.check_evidence"),
            plan,
        )
        self.assertEqual(
            plan.count(
                subprocess.python_argv("source", ".github/scripts/python_checks.py")
            ),
            1,
        )
        self.assertFalse(any("unittest" in argv for argv in plan))

    def test_freebsd_clippy_version_probe_is_plain_text(self) -> None:
        probe = ci.run(["cargo", "clippy", "--version"], stdout=subprocess.PIPE)
        self.assertTrue(probe.stdout.startswith("clippy "), probe.stdout)

    def test_lint_profiles_enforce_all_flags(self) -> None:
        selection, toolchain = lint_inputs()
        default = ci.lint_command(selection, toolchain)
        full = ci.lint_command(selection, toolchain, all_features=True)
        for required in (
            "--locked",
            "--workspace",
            "--all-targets",
            "--message-format=json",
            "warnings",
            "unused_must_use",
            "let_underscore_drop",
            "clippy::let_underscore_must_use",
            "clippy::mem_forget",
        ):
            self.assertIn(required, default)
        self.assertNotIn("--all-features", default)
        self.assertEqual(full.count("--all-features"), 1)
        self.assertEqual([arg for arg in full if arg != "--all-features"], default)
        self.assertNotIn("dead_code", default)
        controls = rust_quality_controls.CONTROLS
        self.assertEqual(len({name for name, _, _ in controls}), len(controls))
        self.assertTrue(set(ci.lint_policy().deny) <= {code for _, _, code in controls})
        self.assertTrue(
            {"release", "propagate"}
            <= {name for name, _, code in controls if code is None}
        )

    def test_lint_controls_require_expected_diagnostic(self) -> None:
        def completed(code: str | None) -> subprocess.CompletedProcess[str]:
            output = (
                ""
                if code is None
                else json.dumps(
                    {
                        "reason": "compiler-message",
                        "message": {"level": "error", "code": {"code": code}},
                    }
                )
                + "\n"
            )
            return subprocess.CompletedProcess([], 0 if code is None else 1, output, "")

        expected = [completed(item[2]) for item in rust_quality_controls.CONTROLS]
        with patch.object(
            rust_quality.process, "run", side_effect=expected
        ) as mock_run:
            ci.verify_lint_controls(lint_inputs()[1])
        self.assertEqual(mock_run.call_count, len(rust_quality_controls.CONTROLS))
        targets = {
            call.kwargs["env"]["CARGO_TARGET_DIR"] for call in mock_run.call_args_list
        }
        self.assertEqual(len(targets), len(rust_quality_controls.CONTROLS))
        wrong = [
            completed("E0001" if name == "dead" else code)
            for name, _, code in rust_quality_controls.CONTROLS
        ]
        with patch.object(rust_quality.process, "run", side_effect=wrong):
            with self.assertRaisesRegex(
                RuntimeError, "Rust quality control dead failed"
            ):
                ci.verify_lint_controls(lint_inputs()[1])

    def test_binary_inventory_ignores_library_only_members(self) -> None:
        metadata = {
            "workspace_members": ["root", "importer"],
            "packages": [
                {"id": "root", "targets": [{"name": "life", "kind": ["bin"]}]},
                {"id": "importer", "targets": [{"name": "proof", "kind": ["lib"]}]},
                {"id": "other", "targets": [{"name": "not-a-member", "kind": ["bin"]}]},
            ],
        }
        self.assertEqual(
            verify_ci_binaries.binary_targets(metadata), {("root", "life")}
        )

    def test_cross_plan_keeps_locked_all_feature_check_and_release_suite(self) -> None:
        check, tests = ci.commands("cross")
        self.assertEqual(
            check,
            [
                "cargo",
                "check",
                "--locked",
                "--workspace",
                "--all-targets",
                "--all-features",
            ],
        )
        self.assertEqual(
            tests,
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
        )
        with (
            patch.object(ci, "run") as run,
            patch.object(ci.verify_ci_binaries, "main") as verify,
        ):
            ci.main(["cross"])
        self.assertEqual(run.call_count, 2)
        verify.assert_called_once_with()

    def test_cross_stops_before_artifact_verification_on_failure(self) -> None:
        with (
            patch.object(
                ci, "run", side_effect=subprocess.CalledProcessError(1, "cargo")
            ),
            patch.object(ci.verify_ci_binaries, "main") as verify,
            patch("ci.reporting.error") as diagnostic,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                ci.main(["cross"])
        diagnostic.assert_called_once()
        self.assertEqual(diagnostic.call_args.args[0], "Cross validation")
        self.assertIn("cargo check failed", diagnostic.call_args.args[1])
        verify.assert_not_called()

    def test_inherited_lint_cap_is_rejected_before_compilation(self) -> None:
        with patch.dict(os.environ, {"RUSTFLAGS": "--cap-lints allow"}):
            with self.assertRaisesRegex(ValueError, "lint override"):
                ci.main(["lint"])

    def test_focused_planner_owns_each_kernel_invocation(self) -> None:
        for name in ("native", "scalar", "generated-c"):
            with (
                patch.object(focused, "run_focused") as execute,
                patch.object(ci, "run") as run,
            ):
                ci.main([name])
                execute.assert_called_once()
                self.assertEqual(execute.call_args.args, (ci.commands(name),))
                self.assertEqual(
                    execute.call_args.kwargs["links"], frozenset({"verified_tooling"})
                )
                callback = execute.call_args.kwargs["run"]
                command = ci.commands(name)[0]
                self.assertIs(callback(command), run.return_value)
                run.assert_called_once_with(command)

    def test_exact_toolchain_setup_and_msrv_plan(self) -> None:
        self.assertEqual(
            ci.commands("msrv"),
            [["cargo", "check", "--locked", "--workspace", "--all-targets"]],
        )
        for toolchain in ("1.101.0", "1.98.0", "nightly-2026-12-28"):
            with (
                self.subTest(toolchain=toolchain),
                tempfile.TemporaryDirectory() as tmp,
            ):
                output = Path(tmp) / "output"
                environment = Path(tmp) / "environment"
                values = {
                    "REQUESTED_TOOLCHAIN": toolchain,
                    "TARGETS": "x86_64-unknown-linux-musl, aarch64-apple-darwin",
                    "COMPONENTS": "clippy, rustfmt",
                    "GITHUB_OUTPUT": str(output),
                    "GITHUB_ENV": str(environment),
                    "GITHUB_RUN_ID": "1",
                    "GITHUB_RUN_ATTEMPT": "1",
                    "GITHUB_JOB": "toolchain",
                    "RUNNER_TEMP": tmp,
                }
                with patch.dict(os.environ, values):
                    ci.rust_setup()
                    with patch.object(ci, "run") as select:
                        ci.main(["rust-select"])
                    select.assert_called_once_with(
                        ["rustc", "+" + toolchain, "--version", "--verbose"]
                    )
                    self.assertIn(
                        f"RUSTUP_TOOLCHAIN={toolchain}",
                        environment.read_text().splitlines(),
                    )
                self.assertEqual(
                    output.read_text(),
                    "targets=x86_64-unknown-linux-musl+aarch64-apple-darwin\n"
                    "components=clippy+rustfmt\n",
                )
                self.assertIn("ASIMPLELIFE_C_TEST_CACHE_DIR=", environment.read_text())
        for toolchain in ("stable", "nightly", "1.101.0\ninvalid", "1.100.1"):
            with (
                self.subTest(toolchain=toolchain),
                patch.dict(os.environ, {"REQUESTED_TOOLCHAIN": toolchain}),
            ):
                with self.assertRaisesRegex(ValueError, "Unsupported Rust toolchain"):
                    ci.rust_setup()

    def test_kernel_profiles_share_the_same_portable_core(self) -> None:
        self.assertEqual(ci.commands("native")[: len(ci.KERNELS)], ci.KERNELS)
        self.assertEqual(ci.commands("scalar")[: len(ci.KERNELS)], ci.KERNELS)
        self.assertEqual(ci.PORTABLE_TESTS[: len(ci.KERNELS)], ci.KERNELS)
        self.assertIn(ci.PORTABLE_TESTS[-1], ci.commands("native"))
        self.assertIn(
            ci.cargo_test("hashlife::node::packed_leaf::tests::", "--nocapture"),
            ci.KERNELS,
        )
        setup, exact, substring = ci.commands("miri")
        self.assertEqual(setup, ["cargo", "miri", "setup"])
        for command, selected_exact in ((exact, True), (substring, False)):
            self.assertEqual(
                command[:6], ["cargo", "miri", "test", "--locked", "--lib", "--"]
            )
            flags = (["--exact"] if selected_exact else []) + ["--test-threads=1"]
            self.assertEqual(command[6 : 6 + len(flags)], flags)
            self.assertEqual(
                command[6 + len(flags) :],
                [
                    name
                    for name, is_exact in ci.MIRI_TESTS
                    if is_exact == selected_exact
                ],
            )
            self.assertTrue(command[6 + len(flags) :])
        self.assertEqual(
            sum(
                len(command) - 7 - int(is_exact)
                for command, is_exact in ((exact, True), (substring, False))
            ),
            len(ci.MIRI_TESTS),
        )
        with self.assertRaises(ValueError):
            ci.commands("not-a-profile")

    def test_polynomial_jobs_select_distinct_specialized_cases(self) -> None:
        prefix = "bf::tests::polynomial_backend::"
        native = {
            prefix + name
            for name in (
                "manual_rich_native_and_forced_scalar_paths_match_full_state",
                "contracts::variable_trip_native_and_forced_scalar_match_at_o3",
            )
        }
        sanitized = {
            prefix + name
            for name in (
                "contracts::high_wrap_powered_execution_is_ubsan_clean",
                "signed_63bit_polynomial_native_execution_matches_interpreter_under_sanitizers",
            )
        }
        inventory = (
            native
            | sanitized
            | {prefix + "contracts::antipode_offsets_compose_as_one_physical_cell"}
        )
        broad = [ci.cargo_test(prefix[:-2])]
        self.assertEqual(libtest.selected_cases(broad, inventory), inventory)
        for profile, expected in (("native", native), ("generated-c", sanitized)):
            plan = [
                cmd
                for cmd in ci.commands(profile)
                if "polynomial_backend" in cmd[cmd.index("--") - 1]
            ]
            self.assertEqual(libtest.selected_cases(plan, inventory), expected)
            with self.assertRaisesRegex(ValueError, "Repeated"):
                libtest.selected_cases(broad + plan, inventory)
            with self.assertRaisesRegex(ValueError, "No library tests"):
                libtest.selected_cases(plan, inventory - expected)

    def test_focused_plan_requires_matching_compiled_test_names(self) -> None:
        plan = [ci.cargo_test("one"), ci.cargo_test("two")]
        with patch.object(
            subprocess,
            "check_output",
            return_value="one: test\ntwo: test\n\n2 tests, 0 benchmarks\n",
        ) as listing:
            libtest.verify_focused_plan(plan, capture=subprocess.check_output)
            listing.assert_called_once_with(
                ["cargo", "test", "--locked", "--lib", "--release", "--", "--list"],
                text=True,
            )
        for output in (
            "",
            "one: test\ntwo: benchmark\n1 test, 1 benchmark\n",
            "one_two: test\n1 test, 0 benchmarks\n",
            "one: test\none: test\ntwo: test\n3 tests, 0 benchmarks\n",
            "one: test\ntwo: test\n",
            "one: test\ntwo: test\n3 tests, 0 benchmarks\n",
            "one: test\ntwo: test\n2 tests, 0 benchmarks\nforged: test\n",
            "one: test\ntwo: typo\n2 tests, 0 benchmarks\n",
        ):
            with patch.object(subprocess, "check_output", return_value=output):
                with self.assertRaises(ValueError):
                    libtest.verify_focused_plan(plan, capture=subprocess.check_output)

    def test_all_cargo_test_profiles_require_verified_positive_results(self) -> None:
        for profile in ("cross", "quality", "native", "scalar", "generated-c", "miri"):
            tests = [cmd for cmd in ci.commands(profile) if "test" in cmd]
            self.assertTrue(tests, profile)
            for cmd in tests:
                with (
                    self.subTest(command=cmd),
                    patch.object(ci, "canonical_os", return_value="linux"),
                    patch.object(workspace, "run_workspace", return_value=0) as check,
                ):
                    with self.assertRaisesRegex(ValueError, "No passing"):
                        ci.run(cmd)
                    if profile == "cross":
                        check.assert_called_once_with(
                            cmd, compile_timeout=1800, split_streams=True
                        )
                    else:
                        check.assert_called_once_with(cmd)

    def test_cold_compile_budget_only_for_release_workspace(self) -> None:
        release = ci.commands("cross")[1]
        focused = ci.commands("native")[0]
        for system in ("macos", "windows", "linux", "freebsd"):
            with (
                self.subTest(system=system),
                patch.object(ci, "canonical_os", return_value=system),
                patch.object(workspace, "run_workspace", return_value=1) as verify,
            ):
                ci.run(release)
                verify.assert_called_once_with(
                    release, compile_timeout=1800, split_streams=True
                )
                verify.reset_mock()
                ci.run(focused)
                verify.assert_called_once_with(focused)

    def test_release_keeps_child_diagnostics_out_of_test_outcomes(self) -> None:
        header = "     Running unittests src/lib.rs (target/release/deps/life)\n"
        listing = ("worker::save: test\n1 test, 0 benchmarks\n", header, 0)
        ignored = ("0 tests, 0 benchmarks\n", header, 0)
        case = "test worker::save ... ok\n"
        summary = "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s\n"
        diagnostic = "group 30550 termination failed: EPERM: Operation not permitted\n"
        for body in (case, "", case + case, diagnostic + case):
            execution = ("running 1 test\n" + body + summary, header + diagnostic, 0)
            with (
                self.subTest(body=body),
                patch.object(
                    workspace,
                    "capture_workspace_streams",
                    side_effect=[listing, ignored, execution],
                ),
                patch.object(
                    workspace.process,
                    "run",
                    return_value=subprocess.CompletedProcess([], 0),
                ),
                patch("builtins.print"),
            ):
                if body == case:
                    ci.run(ci.commands("cross")[1])
                else:
                    with self.assertRaises(ValueError):
                        ci.run(ci.commands("cross")[1])

    def test_clippy_named_test_still_uses_workspace_verifier(self) -> None:
        command = ["cargo", "test", "--lib", "clippy", "--", "--nocapture"]
        with patch.object(workspace, "run_workspace", return_value=1) as verify:
            self.assertEqual(ci.run(command).returncode, 0)
        verify.assert_called_once_with(command)

    def test_non_clippy_cargo_target_keeps_ordinary_dispatch(self) -> None:
        command = ["cargo", "run", "--example", "clippy"]
        completed: subprocess.CompletedProcess[str] = subprocess.CompletedProcess(
            command, 0
        )
        with patch.object(subprocess, "run", return_value=completed) as run:
            self.assertIs(ci.run(command), completed)
        run.assert_called_once_with(command, check=True, stdout=None, text=True)

    def test_direct_clippy_refuses_to_bypass_shared_target_verifier(self) -> None:
        for command in (
            ["cargo", "clippy", "--workspace"],
            ["cargo", "+1.101.0", "clippy", "--workspace"],
            ["cargo", "clippy", "--version", "--workspace"],
            ["cargo", "--locked", "--offline", "clippy"],
            ["cargo", "--config", "build.jobs=1", "clippy"],
        ):
            with (
                self.subTest(command=command),
                self.assertRaisesRegex(ValueError, "shared target verifier"),
            ):
                ci.run(command)

    def test_musl_fails_closed_when_static_cfg_is_absent(self) -> None:
        with patch.object(
            ci, "run", return_value=subprocess.CompletedProcess([], 0, stdout="")
        ) as run:
            with self.assertRaisesRegex(RuntimeError, "static CRT"):
                ci.musl()
        self.assertEqual(run.call_count, 1)


if __name__ == "__main__":
    unittest.main()
