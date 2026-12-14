//! Cargo target roots, independent of repository-specific directory names.
use super::{
    Path, PathBuf, fs, normalized_path, owned_directory, owned_source_path, repository_root,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CargoTargetKind {
    Library,
    Binary,
    Build,
    Example,
    Test,
    Bench,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CargoTarget {
    pub(crate) path: PathBuf,
    pub(crate) kind: CargoTargetKind,
}

fn push_if_file(
    root: &Path,
    targets: &mut Vec<CargoTarget>,
    path: PathBuf,
    kind: CargoTargetKind,
) -> Result<(), String> {
    if let Some(path) = owned_source_path(root, &path)? {
        targets.push(CargoTarget { path, kind });
    }
    Ok(())
}

fn conventional_directory(
    root: &Path,
    package: &Path,
    directory: &str,
    kind: CargoTargetKind,
    targets: &mut Vec<CargoTarget>,
) -> Result<(), String> {
    let directory = package.join(directory);
    let directory = normalized_path(&directory);
    let relative = directory.strip_prefix(root).map_err(|_| {
        format!(
            "Cargo target directory outside repository: {}",
            directory.display()
        )
    })?;
    if !owned_directory(root, relative)? {
        return Ok(());
    }
    for entry in
        fs::read_dir(&directory).map_err(|error| format!("{}: {error}", directory.display()))?
    {
        let entry = entry.map_err(|error| error.to_string())?;
        let kind_of_file = entry.file_type().map_err(|error| error.to_string())?;
        let path = entry.path();
        if kind_of_file.is_file() && path.extension().is_some_and(|extension| extension == "rs") {
            push_if_file(root, targets, path, kind)?;
        } else if kind_of_file.is_dir() {
            push_if_file(root, targets, path.join("main.rs"), kind)?;
        }
    }
    Ok(())
}

fn explicit_targets(
    root: &Path,
    package: &Path,
    manifest: &toml::Table,
    section: &str,
    directory: &str,
    kind: CargoTargetKind,
    targets: &mut Vec<CargoTarget>,
) -> Result<(), String> {
    let Some(entries) = manifest.get(section) else {
        return Ok(());
    };
    let entries = entries
        .as_array()
        .ok_or_else(|| format!("{section} targets must be an array"))?;
    for entry in entries {
        let table = entry
            .as_table()
            .ok_or_else(|| format!("{section} target must be a table"))?;
        if let Some(path) = table.get("path").and_then(toml::Value::as_str) {
            push_if_file(root, targets, package.join(path), kind)?;
        } else {
            let name = table
                .get("name")
                .and_then(toml::Value::as_str)
                .ok_or_else(|| format!("{section} target has neither path nor name"))?;
            if kind == CargoTargetKind::Binary
                && manifest
                    .get("package")
                    .and_then(toml::Value::as_table)
                    .and_then(|package| package.get("name"))
                    .and_then(toml::Value::as_str)
                    == Some(name)
            {
                push_if_file(root, targets, package.join("src/main.rs"), kind)?;
            }
            let directory = package.join(directory);
            push_if_file(root, targets, directory.join(format!("{name}.rs")), kind)?;
            push_if_file(root, targets, directory.join(name).join("main.rs"), kind)?;
        }
    }
    Ok(())
}

fn package_targets(
    root: &Path,
    manifest_path: &Path,
    targets: &mut Vec<CargoTarget>,
) -> Result<(), String> {
    let source = fs::read_to_string(manifest_path)
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    let manifest: toml::Table = source
        .parse()
        .map_err(|error| format!("{}: {error}", manifest_path.display()))?;
    let Some(package_table) = manifest.get("package").and_then(toml::Value::as_table) else {
        return Ok(());
    };
    let package = manifest_path
        .parent()
        .ok_or_else(|| "Cargo manifest has no directory".to_string())?;
    if let Some(lib) = manifest.get("lib").and_then(toml::Value::as_table) {
        let path = lib
            .get("path")
            .and_then(toml::Value::as_str)
            .unwrap_or("src/lib.rs");
        push_if_file(root, targets, package.join(path), CargoTargetKind::Library)?;
    } else if package_table.get("autolib").and_then(toml::Value::as_bool) != Some(false) {
        push_if_file(
            root,
            targets,
            package.join("src/lib.rs"),
            CargoTargetKind::Library,
        )?;
    }
    match package_table.get("build") {
        Some(toml::Value::Boolean(false)) => {}
        Some(toml::Value::String(path)) => {
            push_if_file(root, targets, package.join(path), CargoTargetKind::Build)?
        }
        _ => push_if_file(
            root,
            targets,
            package.join("build.rs"),
            CargoTargetKind::Build,
        )?,
    }
    for (section, directory, kind, flag) in [
        ("bin", "src/bin", CargoTargetKind::Binary, "autobins"),
        (
            "example",
            "examples",
            CargoTargetKind::Example,
            "autoexamples",
        ),
        ("test", "tests", CargoTargetKind::Test, "autotests"),
        ("bench", "benches", CargoTargetKind::Bench, "autobenches"),
    ] {
        explicit_targets(root, package, &manifest, section, directory, kind, targets)?;
        if package_table.get(flag).and_then(toml::Value::as_bool) != Some(false) {
            if kind == CargoTargetKind::Binary {
                push_if_file(root, targets, package.join("src/main.rs"), kind)?;
            }
            conventional_directory(root, package, directory, kind, targets)?;
        }
    }
    Ok(())
}

/// Discover explicit and conventional target root files in all owned packages.
pub(crate) fn cargo_target_roots(root: &Path) -> Result<Vec<CargoTarget>, String> {
    let mut targets = Vec::new();
    for path in super::source_files(root, &["toml"])? {
        if path.file_name().is_some_and(|name| name == "Cargo.toml") {
            package_targets(root, &path, &mut targets)?;
        }
    }
    targets.sort_by(|a, b| {
        a.path
            .cmp(&b.path)
            .then((a.kind as u8).cmp(&(b.kind as u8)))
    });
    targets.dedup();
    Ok(targets)
}

#[cfg(test)]
mod tests {
    use super::{CargoTargetKind, cargo_target_roots, fs, repository_root};
    use crate::RequiredExt;

    #[test]
    fn discovers_workspace_target_roots_without_repo_path_allowlists() {
        let root =
            std::env::temp_dir().join(format!("asl-target-discovery-{}", std::process::id()));
        let files = [
            ("Cargo.toml", "[workspace]\nmembers = [\"crates/one\"]\n"),
            (
                "crates/one/Cargo.toml",
                "[package]\nname = \"one\"\nversion = \"0.1.0\"\nautotests = false\n[[test]]\nname = \"custom\"\npath = \"checks/deep.rs\"\n[[bin]]\nname = \"special\"\npath = \"code/run.rs\"\n",
            ),
            ("crates/one/src/lib.rs", ""),
            ("crates/one/src/main.rs", ""),
            ("crates/one/src/bin/tool/main.rs", ""),
            ("crates/one/checks/deep.rs", ""),
            ("crates/one/code/run.rs", ""),
            ("crates/one/tests/ignored_auto.rs", ""),
            ("crates/one/benches/bench.rs", ""),
            ("crates/one/examples/demo.rs", ""),
        ];
        for (name, contents) in files {
            let path = root.join(name);
            fs::create_dir_all(path.parent().or_invariant("fixture parent"))
                .or_invariant("fixture directory");
            fs::write(path, contents).or_invariant("fixture file");
        }
        assert_eq!(repository_root(&root.join("crates/one")), root);
        let targets = cargo_target_roots(&root).or_invariant("target roots");
        let has = |path: &str, kind| {
            targets
                .iter()
                .any(|target| target.path == root.join(path) && target.kind == kind)
        };
        assert!(has("crates/one/src/lib.rs", CargoTargetKind::Library));
        assert!(has("crates/one/src/main.rs", CargoTargetKind::Binary));
        assert!(has(
            "crates/one/src/bin/tool/main.rs",
            CargoTargetKind::Binary
        ));
        assert!(has("crates/one/code/run.rs", CargoTargetKind::Binary));
        assert!(has("crates/one/checks/deep.rs", CargoTargetKind::Test));
        assert!(!has(
            "crates/one/tests/ignored_auto.rs",
            CargoTargetKind::Test
        ));
        assert!(has("crates/one/benches/bench.rs", CargoTargetKind::Bench));
        assert!(has("crates/one/examples/demo.rs", CargoTargetKind::Example));
        fs::remove_dir_all(root).or_invariant("remove target fixture");
    }
}
