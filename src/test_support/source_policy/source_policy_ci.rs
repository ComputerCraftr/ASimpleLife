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
        if name == "freebsd" {
            let guests: Vec<_> = steps
                .iter()
                .filter(|step| {
                    step["uses"]
                        .as_str()
                        .is_some_and(|action| action.starts_with("vmactions/freebsd-vm@"))
                })
                .collect();
            let [guest] = guests.as_slice() else {
                crate::invariant_failure!("expected one FreeBSD VM");
            };
            let settings = &guest["with"];
            assert_eq!(settings["arch"], "x86_64");
            assert_eq!(settings["release"], "15.1");
            assert_eq!(settings["sync"], "no");
            assert_eq!(settings["copyback"], "false");
            let mut guest_runs = steps.iter().filter(|step| step["shell"] == "freebsd {0}");
            let execution = guest_runs.next().or_invariant("FreeBSD execution step");
            assert!(guest_runs.next().is_none());
            assert!(execution.get("if").is_none());
            let plan = execution["run"].as_str().or_invariant("guest script");
            assert_eq!(
                plan,
                "python3 -B /tmp/asl-ci/source/.github/scripts/freebsd_ci.py run \"${{ steps.deps.outputs.cache-hit == 'true' }}\""
            );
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
                vm_index < checkout_index,
                "guest preparation must precede checkout"
            );
        } else {
            assert!(
                actions.contains(&"./.github/actions/rust-setup"),
                "job {name} lacks shared Rust setup"
            );
        }
    }
    assert!(jobs.contains_key("freebsd"));
    let cross = &jobs["cross-platform"];
    assert_eq!(
        cross["strategy"]["matrix"]["os"],
        serde_json::json!(["macos-latest", "ubuntu-latest", "windows-latest"])
    );
    let steps = cross["steps"].as_array().or_invariant("platform steps");
    assert!(
        steps
            .iter()
            .any(|step| step["run"] == "${{ runner.os == 'Windows' && 'python' || 'python3' }} .github/scripts/ci.py cross"),
        "ordinary binary artifact inventory must run on every platform"
    );
    // The driver tests exercise the actual command vectors and verifier invocation.
    assert!(
        jobs["quality"]["steps"]
            .as_array()
            .or_invariant("quality steps")
            .iter()
            .any(|step| step["run"] == "python3 .github/scripts/ci.py quality")
    );
    assert!(jobs.contains_key("static-crt-musl"));
    assert!(jobs.contains_key("native-kernels"));
    assert!(jobs.contains_key("scalar-fallback"));
    assert!(
        jobs.contains_key("generated-c"),
        "debug sanitizer configuration is not redundant with release coverage"
    );
    assert!(jobs.contains_key("miri"));
    assert_eq!(workflow["concurrency"]["cancel-in-progress"], true);

    let rust_setup = read_yaml(&repo_root, ".github/actions/rust-setup/action.yml");
    let setup_actions = rust_setup["runs"]["steps"]
        .as_array()
        .or_invariant("Rust setup steps")
        .iter()
        .filter_map(|step| step["uses"].as_str())
        .collect::<Vec<_>>();
    assert!(
        setup_actions.contains(&"dtolnay/rust-toolchain@stable")
            && setup_actions.contains(&"dtolnay/rust-toolchain@nightly")
            && setup_actions
                .iter()
                .any(|action| action.starts_with("Swatinem/rust-cache@")),
        "the shared Rust setup must own stable, nightly, and cache actions"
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
