use std::fs;
use std::path::{Path, PathBuf};

#[path = "discovery_targets.rs"]
mod targets;
pub(crate) use targets::{CargoTarget, CargoTargetKind, cargo_target_roots};

/// Find the nearest Git worktree boundary for a crate nested in a repository.
/// Source archives without Git metadata retain their supplied root.
pub(crate) fn repository_root(start: &Path) -> PathBuf {
    if let Some(root) = start
        .ancestors()
        .find(|directory| directory.join(".git").exists())
    {
        return root.to_path_buf();
    }
    start
        .ancestors()
        .find(|directory| {
            fs::read_to_string(directory.join("Cargo.toml"))
                .ok()
                .and_then(|contents| contents.parse::<toml::Table>().ok())
                .is_some_and(|manifest| manifest.contains_key("workspace"))
        })
        .unwrap_or(start)
        .to_path_buf()
}

fn excluded_directory(root: &Path, path: &Path) -> bool {
    // A nested Git checkout is a different repository, even when it is not a
    // symlink. Its own policy run can discover its sources independently.
    if path.join(".git").exists() {
        return true;
    }
    let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
        return false;
    };
    if name == ".git" {
        return true;
    }
    // Fresh proof builds stage byte-identical Rust donors here. The Git
    // index and explicit Cargo targets remain additive below this filter.
    if name == "evidence" && path.parent() == Some(root) {
        return true;
    }
    if name == "vendor" {
        return path.parent() == Some(root);
    }
    if name == "target" {
        return path.parent() == Some(root)
            || path
                .parent()
                .is_some_and(|parent| parent.join("Cargo.toml").is_file());
    }
    false
}

fn has_extension(path: &Path, extensions: &[&str]) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extensions.contains(&extension))
}

#[cfg(unix)]
fn tracked_path(bytes: &[u8]) -> Result<PathBuf, String> {
    use std::os::unix::ffi::OsStrExt;
    Ok(PathBuf::from(std::ffi::OsStr::from_bytes(bytes)))
}

#[cfg(not(unix))]
fn tracked_path(bytes: &[u8]) -> Result<PathBuf, String> {
    std::str::from_utf8(bytes)
        .map(PathBuf::from)
        .map_err(|error| format!("invalid Git source path: {error}"))
}

fn owned_directory(root: &Path, path: &Path) -> Result<bool, String> {
    Ok(owned_path(root, path, true)?.is_some())
}

fn normalized_path(path: &Path) -> PathBuf {
    let mut result = PathBuf::new();
    for part in path.components() {
        match part {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                result.pop();
            }
            other => result.push(other.as_os_str()),
        }
    }
    result
}

/// Check an absolute or root-relative source path without traversing symlinks
/// or crossing a nested Git repository boundary. Explicitly referenced files
/// may be owned even beneath an otherwise excluded generated-output directory.
pub(crate) fn owned_source_path(root: &Path, path: &Path) -> Result<Option<PathBuf>, String> {
    owned_path(root, path, false)
}

fn owned_path(root: &Path, path: &Path, directory: bool) -> Result<Option<PathBuf>, String> {
    let root = normalized_path(root);
    let full = if path.is_absolute() || path.starts_with(&root) {
        path.to_path_buf()
    } else {
        root.join(path)
    };
    let Ok(relative) = full.strip_prefix(&root) else {
        return Ok(None);
    };
    let mut current = root.clone();
    let mut components = relative.components().peekable();
    while let Some(component) = components.next() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if current == root || !current.pop() {
                    return Ok(None);
                }
            }
            std::path::Component::Normal(name) => {
                current.push(name);
                let metadata = match fs::symlink_metadata(&current) {
                    Ok(metadata) => metadata,
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
                    Err(error) => {
                        return Err(format!("cannot inspect {}: {error}", current.display()));
                    }
                };
                if components.peek().is_none() {
                    let kind = metadata.file_type();
                    let matches = if directory {
                        kind.is_dir() && !current.join(".git").exists()
                    } else {
                        kind.is_file()
                    };
                    return Ok(matches.then_some(current));
                }
                if !metadata.file_type().is_dir() || current.join(".git").exists() {
                    return Ok(None);
                }
            }
            _ => return Ok(None),
        }
    }
    Ok(None)
}

/// Check a candidate without exposing an unvalidated path to callers.
pub(crate) fn owned_regular_file(root: &Path, path: &Path) -> Result<bool, String> {
    Ok(owned_source_path(root, path)?.is_some())
}

/// Include tracked files even under generated-directory exclusions. Git's index
/// is additive: untracked sources still come from the ordinary walk.
fn tracked_sources(root: &Path, extensions: &[&str]) -> Result<Vec<PathBuf>, String> {
    if !repository_root(root).join(".git").exists() {
        return Ok(Vec::new());
    }
    let output = std::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(["ls-files", "--cached", "-z", "--"])
        .output()
        .map_err(|error| {
            format!(
                "failed to inspect tracked sources in {}: {error}",
                root.display()
            )
        })?;
    if !output.status.success() {
        return Err(format!(
            "failed to inspect tracked sources in {}: {}",
            root.display(),
            String::from_utf8_lossy(&output.stderr)
        ));
    }
    let mut files = Vec::new();
    for name in output
        .stdout
        .split(|byte| *byte == 0)
        .filter(|name| !name.is_empty())
    {
        let relative = tracked_path(name)?;
        let path = root.join(&relative);
        if has_extension(&path, extensions)
            && let Some(owned) = owned_source_path(root, &path)?
        {
            files.push(owned);
        }
    }
    Ok(files)
}

/// Discover owned sources, including build scripts and integration tests. Never
/// follow symlinks into another repository or recurse through standard Cargo
/// output and the repository's top-level vendored dependencies. The supplied
/// root remains exact; callers can use `repository_root` for whole-repo policy.
pub(crate) fn source_files(root: &Path, extensions: &[&str]) -> Result<Vec<PathBuf>, String> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        for entry in fs::read_dir(&directory).map_err(|error| error.to_string())? {
            let entry = entry.map_err(|error| error.to_string())?;
            let kind = entry.file_type().map_err(|error| error.to_string())?;
            let path = entry.path();
            if kind.is_dir() {
                if !excluded_directory(root, &path) {
                    pending.push(path);
                }
            } else if kind.is_file() && has_extension(&path, extensions) {
                files.push(path);
            }
        }
    }
    files.extend(tracked_sources(root, extensions)?);
    // Explicit Cargo target paths are owned even if their parent resembles a
    // generated directory. Target discovery scans TOML only, so this cannot
    // recurse back into the Rust-target inventory.
    if extensions.contains(&"rs") {
        files.extend(
            cargo_target_roots(root)?
                .into_iter()
                .map(|target| target.path),
        );
    }
    files.sort();
    files.dedup();
    Ok(files)
}

#[cfg(test)]
fn assert_fixture_command(mut command: std::process::Command, label: &str) {
    use crate::RequiredExt;
    let output = command.output().or_invariant("run fixture command");
    assert!(
        output.status.success(),
        "{label} failed: status={}; stdout={} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
fn discovery_includes_arbitrary_module_layouts_and_excludes_generated_sources() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-discovery-{}", std::process::id()));
    fs::create_dir_all(&root).or_invariant("fixture root");
    let mut git = std::process::Command::new("git");
    git.args(["init", "--quiet"]).arg(&root);
    assert_fixture_command(git, "git init");
    for file in [
        "build.rs",
        "tests/nested/check.rs",
        "renamed/kernel.c",
        "renamed/kernel.h",
        "target/generated.rs",
        ".git/hidden.rs",
        "vendor/foreign.c",
    ] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().or_invariant("fixture parent"))
            .or_invariant("fixture directory");
        fs::write(path, "").or_invariant("fixture file");
    }
    let paths = source_files(&root, &["rs", "c", "h"]).or_invariant("discover sources");
    let relative: Vec<_> = paths
        .iter()
        .map(|path| path.strip_prefix(&root).or_invariant("relative path"))
        .collect();
    assert_eq!(
        relative,
        [
            Path::new("build.rs"),
            Path::new("renamed/kernel.c"),
            Path::new("renamed/kernel.h"),
            Path::new("tests/nested/check.rs")
        ]
    );
    fs::remove_dir_all(root).or_invariant("remove discovery fixture");
}

#[test]
fn source_named_target_and_vendor_are_not_generated_output() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-named-target-{}", std::process::id()));
    for file in [
        "Cargo.toml",
        "src/target/owned.rs",
        "src/vendor/owned.c",
        "src/evidence/analysis.rs",
        "evidence/packed-join-proof/sources/duplicate.rs",
        "crates/a/Cargo.toml",
        "crates/a/src/target/inner.rs",
        "crates/a/target/generated.rs",
        "target/generated.rs",
        "vendor/foreign.c",
    ] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().or_invariant("fixture parent"))
            .or_invariant("fixture directory");
        fs::write(path, "").or_invariant("fixture file");
    }
    let paths = source_files(&root, &["rs", "c"]).or_invariant("discover sources");
    assert_eq!(
        paths,
        vec![
            root.join("crates/a/src/target/inner.rs"),
            root.join("src/evidence/analysis.rs"),
            root.join("src/target/owned.rs"),
            root.join("src/vendor/owned.c")
        ]
    );
    fs::remove_dir_all(root).or_invariant("remove fixture");
}

#[test]
fn repository_root_accepts_git_file_and_nested_crate() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-root-{}", std::process::id()));
    let nested = root.join("crates/a/src");
    fs::create_dir_all(&nested).or_invariant("fixture directory");
    fs::write(root.join(".git"), "gitdir: elsewhere\n").or_invariant("worktree marker");
    assert_eq!(repository_root(&nested), root);
    fs::remove_dir_all(&root).or_invariant("remove fixture");
}

#[test]
fn tracked_sources_inside_generated_paths_are_not_hidden() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-tracked-{}", std::process::id()));
    fs::create_dir_all(&root).or_invariant("fixture root");
    let mut git = std::process::Command::new("git");
    git.args(["init", "--quiet"]).arg(&root);
    assert_fixture_command(git, "git init");
    for file in ["target/owned.rs", "target/generated.rs", "vendor/owned.c"] {
        let path = root.join(file);
        fs::create_dir_all(path.parent().or_invariant("fixture parent"))
            .or_invariant("fixture directory");
        fs::write(path, "").or_invariant("fixture file");
    }
    let mut git = std::process::Command::new("git");
    git.arg("-C")
        .arg(&root)
        .args(["add", "--force", "--", "target/owned.rs", "vendor/owned.c"]);
    assert_fixture_command(git, "git add fixture");
    let paths = source_files(&root, &["rs", "c"]).or_invariant("discover tracked sources");
    assert_eq!(
        paths,
        vec![root.join("target/owned.rs"), root.join("vendor/owned.c")]
    );
    fs::remove_dir_all(root).or_invariant("remove fixture");
}

#[cfg(unix)]
#[test]
fn tracked_source_cannot_escape_through_replaced_symlink_parent() {
    use crate::RequiredExt;
    use std::os::unix::fs::symlink;
    let root = std::env::temp_dir().join(format!("source-symlink-{}", std::process::id()));
    let outside =
        std::env::temp_dir().join(format!("source-symlink-outside-{}", std::process::id()));
    fs::create_dir_all(root.join("target")).or_invariant("fixture root");
    fs::create_dir_all(&outside).or_invariant("outside fixture");
    let mut git = std::process::Command::new("git");
    git.args(["init", "--quiet"]).arg(&root);
    assert_fixture_command(git, "git init");
    fs::write(root.join("target/owned.rs"), "").or_invariant("tracked source");
    let mut git = std::process::Command::new("git");
    git.arg("-C")
        .arg(&root)
        .args(["add", "--force", "--", "target/owned.rs"]);
    assert_fixture_command(git, "git add fixture");
    fs::remove_dir_all(root.join("target")).or_invariant("remove original target");
    fs::write(outside.join("owned.rs"), "").or_invariant("outside source");
    symlink(&outside, root.join("target")).or_invariant("replacement symlink");
    assert!(
        !owned_regular_file(&root, &root.join("target/owned.rs")).or_invariant("safe path check")
    );
    assert!(
        source_files(&root, &["rs"])
            .or_invariant("discovery")
            .is_empty()
    );
    fs::write(root.join("hidden.rs"), "").or_invariant("local source");
    fs::create_dir(root.join("owned_dir")).or_invariant("owned directory");
    assert_eq!(
        owned_source_path(&root, &root.join("target/../hidden.rs")).or_invariant("symlink path"),
        None
    );
    assert_eq!(
        owned_source_path(&root, &root.join("owned_dir/../hidden.rs"))
            .or_invariant("ordinary parent path"),
        Some(root.join("hidden.rs"))
    );
    fs::remove_dir_all(&root).or_invariant("remove fixture");
    fs::remove_dir_all(&outside).or_invariant("remove outside fixture");
}

#[test]
fn nested_repository_is_a_separate_ownership_boundary() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-nested-repo-{}", std::process::id()));
    fs::create_dir_all(root.join("nested/.git")).or_invariant("nested marker");
    fs::write(root.join("nested/code.rs"), "").or_invariant("nested source");
    fs::write(root.join("owned.rs"), "").or_invariant("owned source");
    assert_eq!(
        source_files(&root, &["rs"]).or_invariant("discovery"),
        vec![root.join("owned.rs")]
    );
    fs::remove_dir_all(root).or_invariant("remove fixture");
}

#[test]
fn explicit_untracked_cargo_target_inside_output_directory_is_included() {
    use crate::RequiredExt;
    let root = std::env::temp_dir().join(format!("source-explicit-target-{}", std::process::id()));
    fs::create_dir_all(root.join("target")).or_invariant("fixture root");
    fs::write(root.join("Cargo.toml"), "[package]\nname = \"fixture\"\nversion = \"0.1.0\"\n[[bin]]\nname = \"custom\"\npath = \"target/owned.rs\"\n").or_invariant("manifest");
    fs::write(root.join("target/owned.rs"), "").or_invariant("owned target");
    fs::write(root.join("target/generated.rs"), "").or_invariant("generated file");
    assert!(owned_regular_file(&root, Path::new("target/owned.rs")).or_invariant("owned source"));
    assert!(!owned_regular_file(&root, &root.join("../unowned.rs")).or_invariant("outside source"));
    assert_eq!(
        source_files(&root, &["rs"]).or_invariant("discovery"),
        vec![root.join("target/owned.rs")]
    );
    fs::remove_dir_all(root).or_invariant("remove fixture");
}
