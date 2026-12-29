use crate::RequiredExt;
use crate::test_support::{CfgPredicate, RustRepository, repository_root};
use serde_json::Value;
use std::fs;
use std::path::Path;

#[test]
fn cargo_targets_force_static_crt_for_musl_and_msvc() {
    let repo_root = repository_root(Path::new(env!("CARGO_MANIFEST_DIR")));
    // The crate guard below checks the effective compiler cfg, including flags
    // from Cargo and the environment. Cross-platform CI compiles it on MSVC;
    // musl() separately verifies rustc's effective cfg and the built binaries.
    let repository = RustRepository::discover(&repo_root).or_invariant("parsed repository sources");
    let lib = repository
        .source_containing_macro("compile_error")
        .or_invariant("unique crate compile guard source");
    assert_eq!(
        lib.macro_cfg_predicate("compile_error"),
        Some(CfgPredicate::All(vec![
            CfgPredicate::Not(Box::new(CfgPredicate::Flag("doc".to_string()))),
            CfgPredicate::Any(vec![
                CfgPredicate::KeyValue {
                    key: "target_env".to_string(),
                    value: "musl".to_string(),
                },
                CfgPredicate::KeyValue {
                    key: "target_env".to_string(),
                    value: "msvc".to_string(),
                },
            ]),
            CfgPredicate::Not(Box::new(CfgPredicate::KeyValue {
                key: "target_feature".to_string(),
                value: "crt-static".to_string(),
            })),
        ])),
        "the crate must reject non-rustdoc musl or MSVC builds that disable crt-static"
    );

    let workflow = read_yaml(&repo_root, ".github/workflows/ci.yml");
    let jobs = workflow["jobs"].as_object().or_invariant("CI jobs");
    for (name, job) in jobs {
        if name == "scalar-fallback" {
            // The shared selector authenticates this revision against the Git tree.
            let pin = job["uses"]
                .as_str()
                .and_then(|target| {
                    target.strip_prefix(
                        "ComputerCraftr/verified-tooling/.github/workflows/rust-focused.yml@",
                    )
                })
                .or_invariant("pinned scalar workflow");
            assert!(pin.len() == 40 && pin.bytes().all(|b| b.is_ascii_hexdigit()));
            assert_eq!(job["with"]["caller-job"], name.as_str());
            assert_eq!(job["needs"], "selection");
            continue;
        }
        let steps = job["steps"].as_array().or_invariant("job steps");
        let actions: Vec<_> = steps
            .iter()
            .filter_map(|step| step["uses"].as_str())
            .collect();
        assert!(
            actions
                .iter()
                .any(|action| action.starts_with("actions/checkout@")),
            "job {name} lacks checkout"
        );
        for step in steps {
            if step["uses"]
                .as_str()
                .is_some_and(|action| action.starts_with("actions/checkout@"))
            {
                assert_eq!(step["with"]["submodules"], "recursive", "{name}");
            }
        }
        if name == "cross-platform" {
            let mut wrappers = steps
                .iter()
                .filter(|step| step["uses"] == "./source/verified_tooling/.github/actions/freebsd");
            let guest = wrappers.next().or_invariant("pinned FreeBSD action");
            assert!(wrappers.next().is_none());
            assert_eq!(guest["if"], "matrix.mode == 'freebsd-vm'");
            assert_eq!(guest["with"]["arch"], "${{ matrix.arch }}");
            assert_eq!(guest["with"]["release"], "${{ matrix.release }}");
            assert_eq!(
                guest["with"]["cache-writer-repository"],
                "ComputerCraftr/ASimpleLife"
            );
            assert_eq!(
                guest["with"].as_object().or_invariant("guest inputs").len(),
                3
            );
            assert!(
                !actions
                    .iter()
                    .any(|action| action.starts_with("vmactions/"))
            );
            assert_guest_isolation(&repo_root);
            let mut guest_runs = steps.iter().filter(|step| step["shell"] == "freebsd {0}");
            let execution = guest_runs.next().or_invariant("FreeBSD execution step");
            assert!(guest_runs.next().is_none());
            assert_eq!(execution["if"], "matrix.mode == 'freebsd-vm'");
            let plan = execution["run"].as_str().or_invariant("guest script");
            assert!(workflow_argv(
                plan,
                Some("${{ steps.deps.outputs.cache-hit == 'true' }}"),
                &[
                    "python3.12",
                    "-B",
                    "/tmp/asl-ci/source/.github/scripts/freebsd_ci.py",
                    "run",
                    "ASL_EXPRESSION"
                ]
            ));
            let vm_index = steps
                .iter()
                .position(|step| step["uses"] == guest["uses"])
                .or_invariant("FreeBSD VM position");
            let checkout_index = steps
                .iter()
                .position(|step| {
                    step["uses"]
                        .as_str()
                        .is_some_and(|action| action.starts_with("actions/checkout@"))
                })
                .or_invariant("FreeBSD checkout position");
            assert!(
                checkout_index < vm_index,
                "the runner must check out the pinned action before guest preparation"
            );
            assert_eq!(steps[checkout_index]["with"]["path"], "source");
            assert_eq!(steps[checkout_index]["with"]["persist-credentials"], false);
            let restores: Vec<_> = steps.iter().filter(|step| step["id"] == "deps").collect();
            let [restore] = restores.as_slice() else {
                crate::invariant_failure!("one guest cache restore required")
            };
            let saves: Vec<_> = steps
                .iter()
                .filter(|step| {
                    step["uses"]
                        .as_str()
                        .is_some_and(|uses| uses.starts_with("actions/cache/save@"))
                })
                .collect();
            let [save] = saves.as_slice() else {
                crate::invariant_failure!("one guest cache save required")
            };
            assert!(
                restore["uses"]
                    .as_str()
                    .is_some_and(|uses| uses.starts_with("actions/cache/restore@"))
            );
            assert_eq!(restore["with"]["path"], "guest-deps");
            assert_eq!(save["with"]["path"], "guest-deps");
            assert_eq!(
                save["with"]["key"],
                "${{ steps.deps.outputs.cache-primary-key }}"
            );
            assert_eq!(restore["if"], "matrix.mode == 'freebsd-vm'");
            assert_eq!(
                save["if"],
                "matrix.mode == 'freebsd-vm' && env.ASL_CACHE_WRITE == 'true' && steps.deps.outputs.cache-hit != 'true'"
            );
            assert!(restore["with"].get("restore-keys").is_none());
            let key = restore["with"]["key"]
                .as_str()
                .or_invariant("guest cache key");
            assert_eq!(key, "${{ steps.guest.outputs.cache-key }}");
            let stages: Vec<_> = steps.iter().filter(|step| step["id"] == "guest").collect();
            let [stage] = stages.as_slice() else {
                crate::invariant_failure!("one guest stage required")
            };
            assert!(workflow_argv(
                stage["run"].as_str().or_invariant("guest staging command"),
                None,
                &[
                    "python3",
                    "-B",
                    "source/.github/scripts/freebsd_ci.py",
                    "stage"
                ]
            ));
            let stage_index = steps
                .iter()
                .position(|step| step["id"] == "guest")
                .or_invariant("guest stage position");
            let restore_index = steps
                .iter()
                .position(|step| step["id"] == "deps")
                .or_invariant("guest restore position");
            assert!(vm_index < stage_index && stage_index < restore_index);
        } else if matches!(name.as_str(), "selection" | "docs" | "verdict") {
            let required = match name.as_str() {
                "selection" => "python3 -B -m verified_tooling.ci_plan.reusable select",
                "docs" => "python3 -B -m benchmarks.drivers.check_evidence",
                _ => "python3 -B -m verified_tooling.ci_plan.verdict",
            };
            assert!(steps.iter().any(|step| step["run"] == required), "{name}");
        } else {
            assert!(
                actions.contains(&"./.github/actions/rust-setup"),
                "job {name} lacks shared Rust setup"
            );
        }
    }
    let cross = &jobs["cross-platform"];
    let rows = cross["strategy"]["matrix"]["include"]
        .as_array()
        .or_invariant("platform matrix");
    assert_eq!(rows.len(), 4);
    for (row, (system, mode)) in rows.iter().zip([
        ("linux", "native"),
        ("macos", "native"),
        ("windows", "native"),
        ("freebsd", "freebsd-vm"),
    ]) {
        assert_eq!(row["os"], system);
        assert_eq!(row["mode"], mode);
        assert_eq!(row["lane"], "cross");
    }
    let steps = cross["steps"].as_array().or_invariant("platform steps");
    assert!(
        steps
            .iter()
            .filter_map(|step| step["run"].as_str())
            .any(|run| workflow_argv(
                run,
                Some("${{ runner.os == 'Windows' && 'python' || 'python3' }}"),
                &["ASL_EXPRESSION", ".github/scripts/ci.py", "cross"]
            )),
        "ordinary binary artifact inventory must run on every platform"
    );
    // The driver tests exercise the actual command vectors and verifier invocation.
    assert!(
        jobs["quality"]["steps"]
            .as_array()
            .or_invariant("quality steps")
            .iter()
            .filter_map(|step| step["run"].as_str())
            .any(|run| workflow_argv(run, None, &["python3", ".github/scripts/ci.py", "quality"]))
    );
    assert!(jobs.contains_key("static-crt-musl"));
    assert!(jobs.contains_key("native-kernels"));
    assert!(jobs.contains_key("scalar-fallback"));
    assert!(
        jobs.contains_key("generated-c"),
        "debug sanitizer configuration is not redundant with release coverage"
    );
    assert!(jobs.contains_key("miri"));
    assert_eq!(jobs["verdict"]["if"], "always()");
    assert_eq!(jobs["docs"]["needs"], "selection");
    assert_eq!(
        workflow["concurrency"]["cancel-in-progress"],
        "${{ github.ref != 'refs/heads/codex/validate-marked-default' && github.ref != 'refs/heads/main' && github.event_name != 'workflow_dispatch' && github.event_name != 'schedule' }}"
    );

    let rust_setup = read_yaml(&repo_root, ".github/actions/rust-setup/action.yml");
    let setup_actions = rust_setup["runs"]["steps"]
        .as_array()
        .or_invariant("Rust setup steps")
        .iter()
        .filter_map(|step| step["uses"].as_str())
        .collect::<Vec<_>>();
    assert!(
        setup_actions.contains(&"dtolnay/rust-toolchain@6c977a6ca4077a0ceb28ffbe03f59d46e9ac8772",)
            && setup_actions
                .iter()
                .any(|action| action.starts_with("Swatinem/rust-cache@")),
        "the shared Rust setup must own the pinned installer and cache actions"
    );

    let dependabot = read_yaml(&repo_root, ".github/dependabot.yml");
    let ecosystems = dependabot["updates"]
        .as_array()
        .or_invariant("Dependabot updates")
        .iter()
        .filter_map(|update| update["package-ecosystem"].as_str())
        .collect::<Vec<_>>();
    assert!(
        ecosystems.contains(&"github-actions") && ecosystems.contains(&"cargo"),
        "Dependabot must keep both GitHub actions and Cargo dependencies current"
    );
}

#[test]
fn rust_toolchains_pin_installer_msrv_and_miri() {
    let root = repository_root(Path::new(env!("CARGO_MANIFEST_DIR")));
    let setup = read_yaml(&root, ".github/actions/rust-setup/action.yml");
    assert_eq!(setup["inputs"]["toolchain"]["default"], "1.101.0");
    let steps = setup["runs"]["steps"]
        .as_array()
        .or_invariant("setup steps");
    let installers: Vec<_> = steps
        .iter()
        .filter(|step| {
            step["uses"]
                .as_str()
                .is_some_and(|name| name.starts_with("dtolnay/rust-toolchain@"))
        })
        .collect();
    let [installer] = installers.as_slice() else {
        crate::invariant_failure!("one exact Rust installer required");
    };
    assert_eq!(
        installer["uses"],
        "dtolnay/rust-toolchain@6c977a6ca4077a0ceb28ffbe03f59d46e9ac8772"
    );
    assert_eq!(installer["with"]["toolchain"], "${{ inputs.toolchain }}");
    assert_eq!(installer["with"]["targets"], "${{ inputs.targets }}");
    assert_eq!(installer["with"]["components"], "${{ inputs.components }}");
    let selector = steps
        .iter()
        .find(|step| step["name"] == "Select exact Rust toolchain")
        .or_invariant("toolchain selector");
    let selection = selector["run"].as_str().or_invariant("selection script");
    assert_eq!(
        selector["env"]["REQUESTED_TOOLCHAIN"],
        "${{ inputs.toolchain }}"
    );
    assert!(workflow_argv(
        selection,
        Some("${{ runner.os == 'Windows' && 'python' || 'python3' }}"),
        &["ASL_EXPRESSION", ".github/scripts/ci.py", "rust-select"]
    ));
    let workflow = read_yaml(&root, ".github/workflows/ci.yml");
    let msrv = workflow["jobs"]["msrv"]["steps"]
        .as_array()
        .or_invariant("MSRV steps");
    let msrv_setup = msrv
        .iter()
        .find(|step| step["uses"] == "./.github/actions/rust-setup")
        .or_invariant("MSRV setup");
    assert_eq!(msrv_setup["with"]["toolchain"], "1.98.0");
    assert!(
        msrv.iter()
            .any(|step| step["run"] == "python3 .github/scripts/ci.py msrv")
    );
    let miri = &workflow["jobs"]["miri"];
    assert_eq!(miri["env"]["MIRIFLAGS"], "-Zmiri-strict-provenance");
    let miri_setup = miri["steps"]
        .as_array()
        .or_invariant("Miri steps")
        .iter()
        .find(|step| step["uses"] == "./.github/actions/rust-setup")
        .or_invariant("Miri setup");
    assert_eq!(miri_setup["with"]["toolchain"], "nightly-2026-12-28");
    assert_eq!(miri_setup["with"]["components"], "miri, rust-src");
}

fn workflow_argv(run: &str, expression: Option<&str>, expected: &[&str]) -> bool {
    if run.contains(['\n', '\r']) {
        return false;
    }
    let command = if let Some(expression) = expression {
        if run.matches(expression).count() != 1 {
            return false;
        }
        run.replacen(expression, "ASL_EXPRESSION", 1)
    } else {
        run.to_owned()
    };
    if command.contains("${{") {
        return false;
    }
    shlex::split(&command).is_some_and(|words| words == expected)
}

#[test]
fn workflow_argv_checks_quotes_expressions_and_extra_commands() {
    let expression = "${{ steps.deps.outputs.cache-hit == 'true' }}";
    let expected = ["python3", "-B", "runner.py", "ASL_EXPRESSION"];
    assert!(workflow_argv(
        &format!("python3  -B runner.py \"{expression}\""),
        Some(expression),
        &expected
    ));
    for bad in [
        format!("python3 -B runner.py {expression} extra"),
        format!("python3 -B runner.py {expression} {expression}"),
        "python3 -B runner.py true".to_string(),
        format!("python3 -B runner.py {expression}; echo bad"),
    ] {
        assert!(!workflow_argv(&bad, Some(expression), &expected));
    }
}

fn assert_guest_isolation(root: &Path) {
    let action = read_yaml(root, "verified_tooling/.github/actions/freebsd/action.yml");
    assert_eq!(action["runs"]["using"], "composite");
    let steps = action["runs"]["steps"]
        .as_array()
        .or_invariant("guest action steps");
    let [validate, vm] = steps.as_slice() else {
        crate::invariant_failure!("expected one pinned source-free VM preparation");
    };
    assert_eq!(validate["shell"], "bash");
    assert!(validate.get("uses").is_none());
    assert_eq!(action["inputs"]["python"]["default"], "3.12");
    let revision = vm["uses"]
        .as_str()
        .and_then(|target| target.strip_prefix("vmactions/freebsd-vm@"))
        .or_invariant("pinned VM provider");
    assert!(revision.len() == 40 && revision.bytes().all(|b| b.is_ascii_hexdigit()));
    let settings = &vm["with"];
    assert_eq!(settings["arch"], "${{ inputs.arch }}");
    assert_eq!(settings["release"], "${{ inputs.release }}");
    assert_eq!(settings["sync"], "no");
    assert_eq!(settings["copyback"], "false");
    assert!(settings.get("run").is_none());
    // Review the complete bootstrap, including preparation and cache policy,
    // when the shared action changes. Keep only its identity here.
    assert_eq!(
        crate::hashing::sha256_hex(
            read_repo_file(root, "verified_tooling/.github/actions/freebsd/action.yml").as_bytes()
        ),
        "77687864e327eba555b73c1941ae50e1129376d91425908177934c7c3a29cdac"
    );
}

fn read_repo_file(repo_root: &Path, relative: &str) -> String {
    let path = repo_root.join(relative);
    fs::read_to_string(&path).unwrap_or_else(|error| {
        crate::invariant_failure!("failed to read {}: {error}", path.display())
    })
}

fn read_yaml(repo_root: &Path, relative: &str) -> Value {
    yaml_serde::from_str(&read_repo_file(repo_root, relative))
        .unwrap_or_else(|error| crate::invariant_failure!("failed to parse {relative}: {error}"))
}
