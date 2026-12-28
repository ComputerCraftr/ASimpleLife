use crate::RequiredExt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[path = "source_policy_ast.rs"]
mod source_policy_ast;
#[path = "source_policy_ci.rs"]
mod source_policy_ci;
#[path = "source_policy_duplicates.rs"]
mod source_policy_duplicates;
#[path = "source_policy_globs.rs"]
mod source_policy_globs;
#[path = "source_policy_mixers.rs"]
mod source_policy_mixers;
#[path = "source_policy_modules.rs"]
mod source_policy_modules;
#[path = "source_policy_narrowing.rs"]
mod source_policy_narrowing;

use crate::test_support::{
    RustRepository, RustSource, ast::RustIndex, c::CSource, cargo_target_roots, owned_source_path,
    repository_root,
};
use source_policy_ast::{
    SourceFunction, SourceStruct, TestBlock, TestOnlyProductionMutator, c_source_functions,
    c_source_functions_parsed, c_source_structs, c_source_structs_parsed, rust_source_functions,
    rust_source_functions_indexed, rust_source_structs, rust_source_structs_indexed,
    rust_test_blocks, rust_test_blocks_indexed, rust_test_only_production_mutators,
    rust_test_only_production_mutators_indexed,
};
use source_policy_mixers::{
    InlineHashMixer, c_inline_hash_mixers, c_inline_hash_mixers_parsed, rust_inline_hash_mixers,
    rust_inline_hash_mixers_indexed,
};
use source_policy_modules::{RustFiles, production_contexts};
use source_policy_narrowing::{
    NarrowingViolation, rust_wide_narrowing_violations, rust_wide_narrowing_violations_indexed,
};

const MAX_SOURCE_LINES: usize = 1000;
const MAX_STRUCT_FIELDS: usize = 24;
const SOURCE_POLICY_EXTENSIONS: &[&str] = &["rs", "c", "h", "py", "thy", "ML", "ml"];
fn collect_source_files(root: &Path, extensions: &[&str]) -> Vec<PathBuf> {
    crate::test_support::source_files(root, extensions).or_invariant("discover policy sources")
}

#[derive(Default)]
struct SourceInventory {
    oversized: Vec<String>,
    functions: Vec<SourceFunction>,
    structs: Vec<SourceStruct>,
    test_only_mutators: Vec<TestOnlyProductionMutator>,
    tests: Vec<TestBlock>,
    mixers: Vec<InlineHashMixer>,
    narrowing: Vec<NarrowingViolation>,
    duplicates: Vec<String>,
    glob_imports: Vec<String>,
}

impl SourceInventory {
    fn discover(root: &Path) -> Self {
        let mut inventory = Self::default();
        let mut rust = RustFiles::new();
        let targets = cargo_target_roots(root).or_invariant("discover all owned Cargo targets");
        let target_paths = targets
            .iter()
            .map(|target| &target.path)
            .collect::<std::collections::BTreeSet<_>>();
        for path in collect_source_files(root, SOURCE_POLICY_EXTENSIONS) {
            let source = read_source(&path);
            if target_paths.contains(&path) || path.extension().is_some_and(|ext| ext == "rs") {
                let parsed = parse_rust_file(&path, &source);
                rust.insert(path, parsed);
            } else {
                inventory.check_line_limit(
                    root,
                    &path,
                    crate::test_support::physical_lines(&source),
                );
                if path.extension().is_some_and(|ext| ext == "c" || ext == "h") {
                    inventory.inspect_c(&path, &source);
                }
            }
        }
        let mut contexts = production_contexts(
            &mut rust,
            &targets,
            |path| owned_source_path(root, path).or_invariant("inspect declared module ownership"),
            |path| Some(parse_rust_file(path, &read_source(path))),
        );
        let mut implementations = Vec::new();
        for (path, parsed) in rust {
            inventory.check_line_limit(root, &path, parsed.line_count());
            let syntax = parsed.syntax();
            let index = RustIndex::new(syntax);
            inventory.inspect_rust(&path, syntax, &index);
            for config in contexts
                .remove(&path)
                .or_invariant("every parsed Rust source has a scope")
            {
                implementations.extend(source_policy_duplicates::collect(
                    &path,
                    &index,
                    &config.cfg,
                    &config.target.to_string(),
                ));
            }
        }
        inventory.duplicates = source_policy_duplicates::duplicates(&implementations);
        inventory
    }

    fn check_line_limit(&mut self, root: &Path, path: &Path, count: usize) {
        if count > MAX_SOURCE_LINES {
            self.oversized.push(format!(
                "{} has {count} lines",
                relative_to(root, path).display()
            ));
        }
    }

    fn inspect_rust(&mut self, path: &Path, syntax: &syn::File, index: &RustIndex<'_>) {
        self.glob_imports.extend(
            source_policy_globs::imports(index)
                .into_iter()
                .map(|item| format!("{}: {item}", path.display())),
        );
        self.functions
            .extend(rust_source_functions_indexed(path, index));
        self.structs
            .extend(rust_source_structs_indexed(path, index));
        self.test_only_mutators
            .extend(rust_test_only_production_mutators_indexed(path, index));
        self.tests.extend(rust_test_blocks_indexed(path, index));
        self.mixers
            .extend(rust_inline_hash_mixers_indexed(path, index));
        self.narrowing
            .extend(rust_wide_narrowing_violations_indexed(path, syntax, index));
    }

    fn inspect_c(&mut self, path: &Path, source: &str) {
        let parsed = CSource::try_parse(source).unwrap_or_else(|error| {
            crate::invariant_failure!("failed to parse {}: {error}", path.display())
        });
        let functions = parsed.functions();
        self.functions
            .extend(c_source_functions_parsed(path, source, &functions));
        self.structs
            .extend(c_source_structs_parsed(path, source, &parsed));
        self.mixers
            .extend(c_inline_hash_mixers_parsed(path, source, &functions));
    }
}

fn read_source(path: &Path) -> String {
    fs::read_to_string(path).unwrap_or_else(|error| {
        crate::invariant_failure!("failed to read {}: {error}", path.display())
    })
}

fn parse_rust_file(path: &Path, source: &str) -> RustSource {
    RustSource::parse(source).unwrap_or_else(|error| {
        crate::invariant_failure!("failed to parse {}: {error}", path.display())
    })
}

fn policy_root() -> &'static Path {
    static ROOT: OnceLock<PathBuf> = OnceLock::new();
    ROOT.get_or_init(|| repository_root(Path::new(env!("CARGO_MANIFEST_DIR"))))
}

fn inventory() -> &'static SourceInventory {
    static INVENTORY: OnceLock<SourceInventory> = OnceLock::new();
    INVENTORY.get_or_init(|| SourceInventory::discover(policy_root()))
}

fn relative_to<'a>(root: &Path, path: &'a Path) -> &'a Path {
    path.strip_prefix(root)
        .or_invariant("source under repository root")
}

#[test]
fn source_policy_detects_wide_narrowing_without_comment_or_name_false_positives() {
    let fixture = r#"
        fn bad(bytes: u128, coordinate: i128, small: u8) {
            let a = bytes as usize;
            let b = i64::try_from(coordinate);
            let c = bytes.try_into();
            let d = small as u64;
            let harmless_name = "bytes as usize";
            // let ignored = coordinate as i64;
        }
    "#;
    let violations = rust_wide_narrowing_violations(Path::new("fixture.rs"), fixture);
    assert_eq!(
        violations
            .iter()
            .map(|violation| violation.target.as_str())
            .collect::<Vec<_>>(),
        ["usize", "i64", "untyped try_into", "u64"]
    );

    let boundary = r##"
        #[doc = "source-policy: checked-narrowing-boundary"]
        fn checked(bytes: u128) { let _ = usize::try_from(bytes); }
        fn unchecked(bytes: u128) { let _ = usize::try_from(bytes); }
    "##;
    let boundary_violations = rust_wide_narrowing_violations(Path::new("boundary.rs"), boundary);
    assert_eq!(
        boundary_violations
            .iter()
            .map(|violation| violation.function.as_str())
            .collect::<Vec<_>>(),
        ["unchecked"],
        "a checked-boundary marker must exempt only the annotated function"
    );
}

#[test]
fn source_policy_detects_inline_hash_mixers_without_comment_or_variable_false_positives() {
    let rust_source = r#"
        fn ad_hoc(mut value: u64) -> u64 {
            value = (value ^ (value >> 33)).wrapping_mul(0xff51afd7ed558ccd);
            value
        }
        fn xorshift_rng(mut state: u64) -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state
        }
        fn unrelated(mut value: u64) -> u64 {
            let wrapping_mul = "(value ^ (value >> 33)).wrapping_mul(7)";
            // value = (value ^ (value >> 33)).wrapping_mul(7);
            value = value.wrapping_mul(7);
            value ^ wrapping_mul.len() as u64
        }
    "#;
    let rust_mixers = rust_inline_hash_mixers(Path::new("fixture.rs"), rust_source);
    assert_eq!(
        rust_mixers
            .iter()
            .map(|mixer| mixer.function.as_str())
            .collect::<Vec<_>>(),
        ["ad_hoc"]
    );

    let c_source = r#"
        unsigned long ad_hoc(unsigned long value) {
            value = (value ^ (value >> 33)) * 0xff51afd7ed558ccdUL;
            return value;
        }
        unsigned long unrelated(unsigned long value) {
            /* value = (value ^ (value >> 33)) * 7; */
            return value * 7;
        }
    "#;
    let c_mixers = c_inline_hash_mixers(Path::new("fixture.c"), c_source);
    assert_eq!(
        c_mixers
            .iter()
            .map(|mixer| mixer.function.as_str())
            .collect::<Vec<_>>(),
        ["ad_hoc"]
    );
}

#[test]
fn source_policy_detects_rust_functions_methods_and_direct_recursion() {
    let source = r###"
        fn multiline_generic<T>(
            value: T,
        ) -> T where T: Clone {
            let note = r#"multiline_generic() and } are text"#;
            // multiline_generic(value);
            value
        }

        fn recurse(value: usize) -> usize {
            recurse(value - 1)
        }

        fn similarly_named() {
            recurse_later();
            module::similarly_named();
        }

        fn shadowed_local() {
            let shadowed_local = || {};
            shadowed_local();
        }

        fn shadowed_pattern() {
            let (shadowed_pattern,) = (|| {},);
            shadowed_pattern();
        }

        fn shadowed_parameter(shadowed_parameter: impl Fn()) {
            shadowed_parameter();
        }

        fn shadowed_closure_parameter() {
            let invoke = |shadowed_closure_parameter: fn()| shadowed_closure_parameter();
        }

        fn shadowed_match_arm(value: Option<fn()>) {
            match value {
                Some(shadowed_match_arm) => shadowed_match_arm(),
                None => {}
            }
        }

        fn shadowed_if_let(value: Option<fn()>) {
            if let Some(shadowed_if_let) = value {
                shadowed_if_let();
            }
        }

        fn shadowed_let_chain(value: Option<fn()>) {
            if let Some(shadowed_let_chain) = value
                && { shadowed_let_chain(); true }
            {}
        }

        fn shadowed_for_loop(values: Vec<fn()>) {
            for shadowed_for_loop in values {
                shadowed_for_loop();
            }
        }

        fn shadowed_nested_scope() {
            {
                let shadowed_nested_scope = || {};
                shadowed_nested_scope();
            }
        }

        fn call_before_shadowing() {
            call_before_shadowing();
            let call_before_shadowing = || {};
        }

        fn call_after_shadow_scope() {
            {
                let call_after_shadow_scope = || {};
                call_after_shadow_scope();
            }
            call_after_shadow_scope();
        }

        struct Walker;
        impl Walker {
            fn through_self<T>(
                &self,
            ) { self.through_self::<T>(); }
            fn through_self_type(&self) { Self::through_self_type(self); }
            fn through_concrete_type(&self) { Walker::through_concrete_type(self); }
            fn other_receivers(&self, other: &Walker) {
                other.other_receivers(self);
                self.other.other_receivers(self);
                module::other_receivers();
            }
            fn bare_free_function(&self) { bare_free_function(); }
        }

        trait Step {
            fn through_qself(&self);
            fn through_concrete_trait(&self);
            fn through_trait_path(&self);
        }
        impl Step for Walker {
            fn through_qself(&self) {
                <Self as Step>::through_qself(self);
            }
            fn through_concrete_trait(&self) {
                <Walker as Step>::through_concrete_trait(self);
            }
            fn through_trait_path(&self) {
                Step::through_trait_path(self);
            }
        }


        mod a { pub trait SameName { fn other_trait_path(&self); } }
        mod b { pub trait SameName { fn other_trait_path(&self); } }
        impl a::SameName for Walker {
            fn other_trait_path(&self) {
                b::SameName::other_trait_path(self);
            }
        }
    "###;
    let functions = rust_source_functions(Path::new("fixture.rs"), source);
    let recursive = functions
        .iter()
        .filter(|function| function.directly_recursive)
        .map(|function| function.name.as_str())
        .collect::<Vec<_>>();

    assert_eq!(
        recursive,
        [
            "recurse",
            "call_before_shadowing",
            "call_after_shadow_scope",
            "through_self",
            "through_self_type",
            "through_concrete_type",
            "through_qself",
            "through_concrete_trait",
            "through_trait_path"
        ]
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "multiline_generic")
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "similarly_named")
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "other_receivers")
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "bare_free_function" && !function.directly_recursive)
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "other_trait_path" && !function.directly_recursive)
    );
}

#[test]
fn source_policy_detects_c_functions_and_only_direct_symbol_calls() {
    let source = r#"
        int declared_only(int value);
        static int (*callback)(int);

        static int multiline(
            int value,
            int (*transform)(int)
        ) {
            const char *text = "multiline(value) and } are text";
            /* multiline(value); */
            callback(value);
            transform(value);
            multiline_later(value);
            object.multiline(value);
            return value;
        }

        static int recurse(int value) {
            return recurse(value - 1);
        }

        static int pointer_shadow(int value) {
            int (*pointer_shadow)(int) = callback;
            return pointer_shadow(value);
        }
    "#;
    let functions = c_source_functions(Path::new("fixture.h"), source);

    assert_eq!(functions.len(), 3);
    assert!(
        functions
            .iter()
            .any(|function| function.name == "multiline" && !function.directly_recursive)
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "recurse" && function.directly_recursive)
    );
    assert!(
        functions
            .iter()
            .any(|function| function.name == "pointer_shadow" && !function.directly_recursive)
    );
}

#[test]
fn source_policy_parses_ignored_test_reasons_from_attributes() {
    let tests = rust_test_blocks(
        Path::new("fixture.rs"),
        r#"
            #[test]
            #[ignore = "diagnostic benchmark"]
            fn diagnostic() {}

            #[test]
            #[ignore]
            fn missing_reason() {}

            #[test]
            fn active() {}
        "#,
    );
    assert_eq!(tests[0].ignored_reasons, ["diagnostic benchmark"]);
    assert_eq!(tests[1].ignored_reasons, [""]);
    assert!(tests[2].ignored_reasons.is_empty());
}

fn is_non_release_reason(reason: &str) -> bool {
    let Some((category, explanation)) = reason.split_once(':') else {
        return false;
    };
    matches!(
        category,
        "non-release benchmark" | "non-release exhaustive sweep"
    ) && !explanation.trim().is_empty()
}

#[test]
fn ignored_tests_explain_their_non_release_workload() {
    let offenders: Vec<_> = inventory()
        .tests
        .iter()
        .flat_map(|test| {
            test.ignored_reasons
                .iter()
                .filter(|reason| !is_non_release_reason(reason))
                .map(|reason| {
                    format!(
                        "{}: `{}` has an unclassified ignore reason ({reason:?})",
                        relative_to(policy_root(), &test.path).display(),
                        test.name
                    )
                })
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "Ignored tests must declare an explained non-release benchmark or exhaustive sweep:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn ignored_test_policy_requires_a_known_category_and_explanation() {
    assert!(is_non_release_reason(
        "non-release benchmark: compares deep advances"
    ));
    assert!(is_non_release_reason(
        "non-release exhaustive sweep: enumerates 2^25 states"
    ));
    for invalid in [
        "",
        "slow",
        "non-release benchmark:   ",
        "non-release correctness: broken",
    ] {
        assert!(!is_non_release_reason(invalid));
    }
}

#[test]
fn source_policy_detects_struct_sizes_and_test_only_production_mutators() {
    let source = r#"
        struct ExactlyTwentyFour {
            f01: u8, f02: u8, f03: u8, f04: u8, f05: u8, f06: u8,
            f07: u8, f08: u8, f09: u8, f10: u8, f11: u8, f12: u8,
            f13: u8, f14: u8, f15: u8, f16: u8, f17: u8, f18: u8,
            f19: u8, f20: u8, f21: u8, f22: u8, f23: u8, f24: u8,
        }
        struct TwentyFive(
            u8, u8, u8, u8, u8, u8, u8, u8, u8, u8,
            u8, u8, u8, u8, u8, u8, u8, u8, u8, u8,
            u8, u8, u8, u8, u8,
        );
        struct Production;
        impl Production {
            #[cfg(test)]
            fn mutate_for_test(&mut self) { self.value = 1; }
            #[cfg(test)]
            fn inspect_for_test(&self) {}
            #[cfg(test)]
            fn local_only(&mut self) {
                let mutation_text = "self.value = 2;";
                // self.value = 3;
                consume(mutation_text);
            }
        }
        #[cfg(test)]
        impl Production {
            fn call_mutator_for_test(&mut self) { self.production_call(); }
        }
        #[cfg(test)]
        struct Fixture;
        #[cfg(test)]
        impl Fixture {
            fn mutate_fixture(&mut self) {}
        }
    "#;
    let path = Path::new("fixture.rs");
    let structs = rust_source_structs(path, source);
    let mutators = rust_test_only_production_mutators(path, source);

    assert_eq!(
        structs
            .iter()
            .find(|item| item.name == "ExactlyTwentyFour")
            .map(|item| item.field_count),
        Some(24)
    );
    assert_eq!(
        structs
            .iter()
            .find(|item| item.name == "TwentyFive")
            .map(|item| item.field_count),
        Some(25)
    );
    let mut methods = mutators
        .iter()
        .map(|mutator| mutator.method.as_str())
        .collect::<Vec<_>>();
    methods.sort_unstable();
    assert_eq!(methods, ["mutate_for_test"]);

    let c_source = r#"
        struct TwentyFourFields {
            int f01, f02, f03, f04, f05, f06;
            int f07, f08, f09, f10, f11, f12;
            int f13, f14, f15, f16, f17, f18;
            int f19, f20, f21, f22, f23, f24;
        };
        struct TwentyFiveFields {
            int f01; int f02; int f03; int f04; int f05;
            int f06; int f07; int f08; int f09; int f10;
            int f11; int f12; int f13; int f14; int f15;
            int f16; int f17; int f18; int f19; int f20;
            int f21; int f22; int f23; int f24; int f25;
        };
    "#;
    let c_structs = c_source_structs(Path::new("fixture.c"), c_source);
    assert_eq!(
        c_structs
            .iter()
            .find(|item| item.name == "TwentyFourFields")
            .map(|item| item.field_count),
        Some(24),
        "C policy must count every declarator, not only declaration statements"
    );
    assert_eq!(
        c_structs
            .iter()
            .find(|item| item.name == "TwentyFiveFields")
            .map(|item| item.field_count),
        Some(25)
    );
}

#[test]
fn source_files_have_at_most_1000_lines() {
    let offenders = &inventory().oversized;
    assert!(
        offenders.is_empty(),
        "Owned source files must contain at most {} lines:\n{}",
        MAX_SOURCE_LINES,
        offenders.join("\n")
    );
}

#[test]
fn physical_lines_count_cr_lf_and_crlf_without_a_phantom_final_line() {
    use crate::test_support::physical_lines;

    assert_eq!(physical_lines(""), 0);
    for separator in ["\r", "\n", "\r\n"] {
        for lines in [999, 1000, 1001] {
            let text = vec!["π\u{2028}x"; lines].join(separator);
            assert_eq!(physical_lines(&text), lines);
            assert_eq!(physical_lines(&format!("{text}{separator}")), lines);
        }
    }
}

#[test]
fn line_limit_covers_all_owned_files_including_custom_target_modules() {
    let root = std::env::temp_dir().join(format!("asl-policy-lines-{}", std::process::id()));
    for (name, lines, text) in [
        ("target/hidden.module", 1001, "// Rust source\n"),
        ("native/renamed/internal.h", 1001, "// C header\n"),
        ("src/within_limit.rs", 999, "// Rust source\n"),
        (
            "benchmarks/nested/within_limit.py",
            999,
            "# Python source\n",
        ),
        ("benchmarks/nested/limit.py", 1000, "# Python source\n"),
        ("benchmarks/nested/overflow.py", 1001, "# Python source\n"),
        (
            "proofs/nested/within_limit.thy",
            999,
            "(* Isabelle source *)\n",
        ),
        ("proofs/nested/limit.thy", 1000, "(* Isabelle source *)\n"),
        (
            "proofs/nested/overflow.thy",
            1001,
            "(* Isabelle source *)\n",
        ),
        ("proofs/nested/at_limit.ML", 1000, "(* ML source *)\n"),
        ("proofs/nested/overflow.ml", 1001, "(* ML source *)\n"),
        ("target/generated.py", 1001, "# generated output\n"),
        ("target/generated.thy", 1001, "(* generated output *)\n"),
        ("target/unrelated.rs", 1001, "// generated output\n"),
    ] {
        let file = root.join(name);
        fs::create_dir_all(file.parent().or_invariant("fixture parent"))
            .or_invariant("fixture directory");
        fs::write(file, text.repeat(lines)).or_invariant("fixture source");
    }
    fs::write(
        root.join("Cargo.toml"),
        "[package]\nname = 'fixture'\nversion = '0.0.0'\n[lib]\npath = 'target/entry'\n",
    )
    .or_invariant("fixture manifest");
    fs::write(root.join("target/entry"), "include!(\"hidden.module\");\n")
        .or_invariant("fixture entry");
    let oversized = SourceInventory::discover(&root).oversized;
    fs::remove_dir_all(root).or_invariant("remove line-limit fixture");
    assert_eq!(oversized.len(), 5, "{oversized:?}");
    assert!(
        oversized
            .iter()
            .any(|item| item.ends_with("hidden.module has 1001 lines"))
    );
    assert!(
        oversized
            .iter()
            .any(|item| item.ends_with("internal.h has 1001 lines"))
    );
    for (path, count) in [
        ("benchmarks/nested/overflow.py", 1001),
        ("proofs/nested/overflow.thy", 1001),
        ("proofs/nested/overflow.ml", 1001),
    ] {
        let relative: PathBuf = path.split('/').collect();
        let expected = format!("{} has {count} lines", relative.display());
        assert!(
            oversized.iter().any(|item| item.ends_with(&expected)),
            "{oversized:?}"
        );
    }
}

#[test]
fn source_files_do_not_use_wildcard_imports() {
    let found = &inventory().glob_imports;
    assert!(
        found.is_empty(),
        "wildcard imports must be explicit:\n{}",
        found.join("\n")
    );
}

#[test]
fn production_functions_do_not_duplicate_implementations() {
    let found = &inventory().duplicates;
    assert!(
        found.is_empty(),
        "duplicate production implementations:\n{}",
        found.join("\n")
    );
}

#[test]
fn hashlife_cell_translation_borrows_chunks_without_a_live_cell_copy() {
    let repository =
        RustRepository::discover(policy_root()).or_invariant("parsed repository Rust sources");
    let source = repository
        .source_containing_callable("translated_embedded_cells")
        .or_invariant("unique HashLife cell translation source");
    assert_eq!(
        source.callable_method_count("translated_embedded_cells", "live_cells"),
        Some(0),
        "HashLife embedding must borrow occupied storage instead of allocating a full live-cell copy"
    );
    assert!(
        source
            .callable_method_count("translated_embedded_cells", "occupied_chunks")
            .is_some_and(|count| count > 0),
        "HashLife embedding no longer uses the borrowed occupied-chunk API"
    );
}

#[test]
fn source_files_do_not_use_direct_recursion() {
    let repo_root = policy_root();
    let offenders = inventory()
        .functions
        .iter()
        .filter(|function| function.directly_recursive)
        .map(|function| {
            let display_path = function
                .path
                .strip_prefix(repo_root)
                .or_invariant("required value")
                .display();
            format!(
                "{display_path}: `{}` contains a direct self-call",
                function.name
            )
        })
        .collect::<Vec<_>>();

    assert!(
        offenders.is_empty(),
        "Source files must not use direct recursion:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn source_functions_do_not_define_inline_hash_mixers() {
    let repo_root = policy_root();
    let offenders: Vec<_> = inventory()
        .mixers
        .iter()
        .map(|mixer| {
            let display_path = relative_to(repo_root, &mixer.path).display();
            format!(
                "{display_path}: `{}` contains an inline hash mixer",
                mixer.function
            )
        })
        .collect();

    assert!(
        offenders.is_empty(),
        "Use crate::hashing::mix64 instead of defining XOR-shift/multiply finalizers:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn source_structs_have_at_most_24_fields() {
    let repo_root = policy_root();
    let offenders = inventory()
        .structs
        .iter()
        .filter(|item| item.field_count > MAX_STRUCT_FIELDS)
        .map(|item| {
            let display_path = item
                .path
                .strip_prefix(repo_root)
                .or_invariant("required value")
                .display();
            format!(
                "{display_path}: `{}` has {} fields",
                item.name, item.field_count
            )
        })
        .collect::<Vec<_>>();

    assert!(
        offenders.is_empty(),
        "Source structs must have at most {MAX_STRUCT_FIELDS} fields; split by responsibility:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn production_types_do_not_expose_test_only_mutators() {
    let repo_root = policy_root();
    let offenders = inventory()
        .test_only_mutators
        .iter()
        .map(|item| {
            let display_path = item
                .path
                .strip_prefix(repo_root)
                .or_invariant("required value")
                .display();
            format!(
                "{display_path}: `{}::{}` is a test-only mutable inherent method",
                item.owner, item.method
            )
        })
        .collect::<Vec<_>>();

    assert!(
        offenders.is_empty(),
        "Exercise production behavior or use a test-only fixture type instead of mutating production types:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn wide_values_narrow_only_in_checked_boundary_functions() {
    let repo_root = policy_root();
    let offenders: Vec<_> = inventory()
        .narrowing
        .iter()
        .map(|violation| {
            let display_path = relative_to(repo_root, &violation.path).display();
            format!(
                "{display_path}: `{}` uses a forbidden integer narrowing to {}",
                violation.function, violation.target
            )
        })
        .collect();
    assert!(
        offenders.is_empty(),
        "Use explicit checked/infallible conversions, or a narrowly marked checked-boundary function:\n{}",
        offenders.join("\n")
    );
}

#[test]
fn test_names_do_not_drift_from_high_risk_invariants() {
    let repo_root = policy_root();
    let tests = &inventory().tests;
    let mut offenders = Vec::new();

    for test in tests {
        let display_path = test
            .path
            .strip_prefix(repo_root)
            .or_invariant("required value")
            .display();
        let facts = &test.facts;
        let name = test.name.as_str();

        if name.contains("not_summarized")
            && !facts.uses_bf_ir_variant("Loop")
            && ["Affine", "Shift", "Distribute", "Square", "MulAdd"]
                .iter()
                .any(|variant| facts.uses_bf_ir_variant(variant))
        {
            offenders.push(format!(
                "{display_path}: `{name}` claims not_summarized but expects non-loop richer IR"
            ));
        }

        if name.contains("stays_loop") && !facts.uses_bf_ir_variant("Loop") {
            offenders.push(format!(
                "{display_path}: `{name}` claims stays_loop but does not assert a guarded loop"
            ));
        }

        if name.contains("summarizes_to_distribute")
            && !facts.uses_bf_ir_variant("Distribute")
            && ["Affine", "Shift"]
                .iter()
                .any(|variant| facts.uses_bf_ir_variant(variant))
        {
            offenders.push(format!(
                "{display_path}: `{name}` claims summarize-to-distribute but asserts canonical single-target lowering"
            ));
        }

        if facts.has_bare_oracle_verify_assertion() {
            offenders.push(format!(
                "{display_path}: `{name}` uses a bare verify_* assertion without probe context"
            ));
        }

        if name.contains("render") && facts.calls_contains() && !facts.has_diagnostic_literal() {
            offenders.push(format!(
                "{display_path}: `{name}` checks rendered output without printing the frame/diff on failure"
            ));
        }

        if facts.has_normalize_assert_eq() {
            offenders.push(format!(
                "{display_path}: `{name}` compares normalized grids without shared context-rich messaging"
            ));
        }
    }

    assert!(
        offenders.is_empty(),
        "High-risk test name/invariant drift detected:\n{}",
        offenders.join("\n")
    );
}
