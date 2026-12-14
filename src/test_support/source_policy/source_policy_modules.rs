use super::source_policy_duplicates::module_edges;
use crate::test_support::{CargoTarget, CargoTargetKind, RustSource, attributes_are_test_only};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

pub(super) type RustFiles = BTreeMap<PathBuf, RustSource>;

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Context {
    Production(ProductionContext),
    Test,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct ProductionContext {
    pub(super) target: usize,
    pub(super) cfg: Vec<String>,
}

impl Context {
    fn descend(&self, test_only: bool, cfg: &[String]) -> Self {
        match self {
            Self::Production(parent) if !test_only => {
                let mut next = parent.clone();
                next.cfg.extend_from_slice(cfg);
                next.cfg.sort_unstable();
                next.cfg.dedup();
                Self::Production(next)
            }
            _ => Self::Test,
        }
    }
}

#[cfg(test)]
fn fixture_path(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut result = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir if result.ends_with("..") || result.as_os_str().is_empty() => {
                result.push(component);
            }
            Component::ParentDir => {
                result.pop();
            }
            _ => result.push(component),
        }
    }
    result
}

pub(super) fn production_contexts(
    files: &mut RustFiles,
    targets: &[CargoTarget],
    mut resolve_module: impl FnMut(&Path) -> Option<PathBuf>,
    mut load_module: impl FnMut(&Path) -> Option<RustSource>,
) -> BTreeMap<PathBuf, Vec<ProductionContext>> {
    let mut pending = Vec::new();
    for (target_id, target) in targets.iter().enumerate() {
        let context = match target.kind {
            CargoTargetKind::Test | CargoTargetKind::Bench => Context::Test,
            _ => Context::Production(ProductionContext {
                target: target_id,
                cfg: Vec::new(),
            }),
        };
        pending.push((target.path.clone(), true, context));
    }

    let mut paths = BTreeMap::<_, BTreeSet<Context>>::new();
    let mut walked = BTreeSet::new();
    let mut edges = BTreeMap::new();
    let mut resolved_paths = BTreeMap::new();
    while let Some((path, directory_owned, context)) = pending.pop() {
        if let std::collections::btree_map::Entry::Vacant(entry) = files.entry(path.clone()) {
            let Some(source) = load_module(&path) else {
                continue;
            };
            entry.insert(source);
        }
        let Some(source) = files.get(&path) else {
            continue;
        };
        let syntax = source.syntax();
        let context = context.descend(attributes_are_test_only(&syntax.attrs), &[]);
        if !walked.insert((path.clone(), directory_owned, context.clone())) {
            continue;
        }
        paths
            .entry(path.clone())
            .or_default()
            .insert(context.clone());
        let edges = edges
            .entry((path.clone(), directory_owned))
            .or_insert_with(|| module_edges(&path, syntax, directory_owned));
        for edge in edges {
            for candidate in &edge.candidates {
                let resolved = resolved_paths
                    .entry(candidate.clone())
                    .or_insert_with(|| resolve_module(candidate));
                if let Some(child) = resolved {
                    pending.push((
                        child.clone(),
                        edge.directory_owned,
                        context.descend(edge.test_only, &edge.cfg),
                    ));
                }
            }
        }
    }

    files
        .keys()
        .map(|path| {
            let configs = paths.remove(path).map_or_else(
                || {
                    vec![ProductionContext {
                        target: targets.len(),
                        cfg: Vec::new(),
                    }]
                },
                |contexts| {
                    contexts
                        .into_iter()
                        .filter_map(|context| match context {
                            Context::Production(flags) => Some(flags),
                            Context::Test => None,
                        })
                        .collect()
                },
            );
            (path.clone(), configs)
        })
        .collect()
}

#[test]
fn classification_follows_targets_shared_sources_and_annotated_module_directories() {
    use crate::RequiredExt;
    let mut files: RustFiles = [
        (
            "crate/entry.rs",
            r#"
            #[cfg(feature = "fast")]
            #[path = "elsewhere/main_impl.rs"] mod implementation;
            #[cfg(test)]
            #[path = "fixtures/unit.rs"] mod checked;
        "#,
        ),
        ("crate/elsewhere/main_impl.rs", "mod nested;"),
        ("crate/elsewhere/nested.rs", "fn shared() {}"),
        ("crate/fixtures/unit.rs", "mod test_support;"),
        ("crate/fixtures/test_support.rs", "fn helper() {}"),
        (
            "crate/checks/driver.rs",
            r#"
            #[path = "../elsewhere/nested.rs"] mod shared;
            mod other;
        "#,
        ),
        ("crate/checks/other.rs", "fn helper() {}"),
        ("crate/off_to_the_side.rs", "fn unattached() {}"),
    ]
    .into_iter()
    .map(|(path, source)| {
        (
            PathBuf::from(path),
            RustSource::parse(source).or_invariant("fixture Rust syntax"),
        )
    })
    .collect();
    let targets = [
        CargoTarget {
            path: "crate/entry.rs".into(),
            kind: CargoTargetKind::Library,
        },
        CargoTarget {
            path: "crate/checks/driver.rs".into(),
            kind: CargoTargetKind::Test,
        },
    ];
    let contexts = production_contexts(
        &mut files,
        &targets,
        |path| Some(fixture_path(path)),
        |_| None,
    );
    assert_eq!(contexts[Path::new("crate/elsewhere/nested.rs")].len(), 1);
    assert_eq!(
        contexts[Path::new("crate/elsewhere/nested.rs")][0]
            .cfg
            .len(),
        1
    );
    assert!(contexts[Path::new("crate/fixtures/unit.rs")].is_empty());
    assert!(contexts[Path::new("crate/fixtures/test_support.rs")].is_empty());
    assert!(contexts[Path::new("crate/checks/driver.rs")].is_empty());
    assert!(contexts[Path::new("crate/checks/other.rs")].is_empty());
    assert_eq!(
        contexts[Path::new("crate/off_to_the_side.rs")][0].target,
        targets.len()
    );
}
