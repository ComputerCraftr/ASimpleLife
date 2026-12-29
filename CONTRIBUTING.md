# Contributor standards

Start by explaining what changes for someone using the program and how to try
it. Put implementation details, proof scope, and benchmark results after that
explanation. Link to the relevant command, source file, or recorded result.

## Give each change a clear commit

- Use a Conventional Commit subject, such as `fix(tui): keep focus after resize`,
  `perf(classifier): reuse component discovery`, or `docs: explain proof scope`.
  Use a short imperative summary and a scope when it helps locate the change.
  [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/)
  CI checks proposed commits against `main` and checks the exact newly added
  commit range on pushes to `main`. Use feat, fix, perf, refactor, test, docs,
  build, ci or chore. Keep history linear. Consecutive subjects must differ,
  including the first new commit and its parent. Older history is preserved.
  To opt in to the same local commit-msg and pre-push checks on POSIX, run
  `python3 -B -m verified_tooling.git_support.commit_policy install` after initializing
  submodules. The [shared policy](verified_tooling) describes custom hooks.
- Keep independently reviewable fixes in separate commits. Put relevant test,
  proof, and benchmark results in the commit body. State which inputs or
  platforms were covered.
- Check `git status --short --branch` and `git log --oneline @{upstream}..HEAD`
  before handing off a branch with an upstream. Record the final commit IDs so
  someone can distinguish committed work from local edits.
- When sharing a Codex worktree, attach the checkout to the chat and record
  its path, branch, and commit. Use `git worktree list` to confirm the path.
  Before retiring it, confirm that useful changes are integrated or saved in
  a named recovery ref. Keep Finder metadata, build outputs, and raw validation
  logs out of commits. Save local execution evidence under
  `evidence/` and keep portable policies and inputs in Git. Run
  `python3 -B -m benchmarks.drivers.check_evidence` before sharing benchmark changes.
  See [.gitignore](.gitignore).

## Run the checks that cover the change

Run these from the repository root for Rust changes.

```sh
cargo fmt --all -- --check
cargo check --locked --workspace --all-targets --all-features
python3 .github/scripts/ci.py lint
cargo test --locked --workspace --all-features --release
```

The lint command uses Python 3.11 or newer and checks all targets with
both default and all features. The simulator and proof importer inherit
their lint policy from the [workspace manifest](Cargo.toml).
That policy forbids dead code, unused imports, undocumented unsafe blocks, missing
safety contracts and implicit unsafe operations in unsafe functions. Standalone compiler fixtures copy the workspace forbids and verify that local lint overrides cannot silence the rules.
Review the actual safety conditions as well.

For the same quality checks as CI, use Python 3.12 in a virtual environment
with Rustfmt and Clippy installed for the active Rust toolchain.

```sh
git submodule update --init --recursive
python -B -m pip install --no-compile -r requirements-python-ci.txt
python -B .github/scripts/ci.py quality
```

Give complete test programs their normal language extension so the shared
checks can find them. The [fixture policy](fixture-policy.toml) reserves
typed `.fixture` suffixes for fragments and negative inputs. Each must
match one rule and have a Rust `include_str!` reference. The importer tests
exercise the mutations. Isabelle checks the declarations in their generated
theories.

The [C formatter](.github/scripts/c_format.py) uses the shared LLVM 80-column
profile for tracked C programs and generator templates. Preview one file with

```sh
clang-format --style="file:$PWD/verified_tooling/build_policy/presets/llvm80/.clang-format" \
  --assume-filename=template.c < src/bf/bf.c.in
```

The [Python runner](.github/scripts/python_checks.py) uses the pinned
[verified-tooling runner](verified_tooling/quality/python_quality.py) for the tracked
inventory, AST parsing, Ruff, strict mypy and strict Pyright. It runs the CI,
benchmark and BF board tests together and rejects missing suites or duplicate
test IDs. Stage new Python files before running it so Git includes them.
The same parsed modules feed the structural checks and static call graph.
For owned Python code, including tests, keep files at or below 1,000 physical
lines, functions at or below 300 lines, and cognitive complexity at or below
25. Use named imports and keep classes within the 24-field limit. The
[Python adapter](verified_tooling/source_ast/python_structure.py) defines
which branches and declarations contribute to these counts. CI rejects direct and
mutual recursion among resolved Python calls and reports unresolved calls
separately. Dynamic dispatch can hide edges from this check.
The [callable checker](verified_tooling/source_ast/python_clones.py) also
flags structurally identical implementations within a lexical scope. It
keeps stubs and constant lambdas in the inventory and omits them from
duplicate findings. Review matches before sharing an implementation.

The [CI workflow](.github/workflows/ci.yml) covers macOS, Linux, Windows, and
a FreeBSD 15.1 guest. Every job runs its checks even on a cache hit. Host jobs
separate Rust dependencies by runner, toolchain, job and compiler settings.
FreeBSD prepares the guest before copying the checkout. The
[guest cache filter](.github/scripts/guest_cache.py) transfers up to 256 MiB of
checksum-verified crates and complete release library groups with Cargo
fingerprints. It excludes executable tests, build scripts and workspace outputs.
When refreshing guest packages, bump the prepared image suffix in the workflow.
Compare cold and warm runs of the same commit using the cache hit messages,
VM setup duration and the shared runner's build and test timings.

Use the [test build inventory](docs/test-build-inventory.md) to find checks for
terminal behavior, generated C, native and scalar kernels, static CRT linkage,
or targeted Miri runs. See [portable tile kernels](docs/portable-hashlife-kernels.md)
for backend selection and differential tests. The [generated-C test guide](docs/generated-c-tests.md)
explains compilation caching and its controls. Dependency changes should carry the manifest and lockfile
updates together when the resolution changes.

The [source-check boundaries](docs/source-check-boundaries.md) explain which
checks parse syntax, which consume tool output, and what their results establish.
The [source policies](src/test_support/source_policy/source_shape.rs) discover owned
Rust, C, Python, Isabelle theory and ML files across the repository, including
nested packages and custom Rust target and module paths. One inventory applies
an inclusive limit of 1,000 physical lines per file. LF, CRLF and CR each
end one line. A trailing newline adds no extra line. Rust and C declarations are also
parsed for checks on recursion, structure size, integer narrowing, and other
rules. Python, theory and ML files receive the line-count check.

The duplicate check compares nontrivial Rust implementations in each Cargo
target and inherent methods on the same owner. Renaming parameters or local
variables with the same scope preserves a match. Types, fields, literal values,
and qualified paths stay significant. Macros and ambiguous binding patterns
use exact syntax comparison.

Use an `#[ignore]` reason beginning with `non-release benchmark:` or
`non-release exhaustive sweep:` for those opt-in workloads and explain the
reason after the category. The check also reads reasons inside `cfg_attr`.
Keep unsafe code inside the repository's existing safety boundaries and
describe the invariant at each unsafe operation.

Use the [proof instructions](proofs/README.md) when changing the
Rust code covered by Isabelle or the importer. The proof instructions specify
the source revision, toolchain, and limits to record. Use the [benchmark
instructions](docs/future-recurrence.md) when changing HashLife performance
defaults. Record the compared revisions, workloads, result checks, and host.
The absolute HashLife performance gate applies to the designated Apple M2
runner: `cargo run --locked --release --bin hashlife_perf_gate` checks its
five-second and 1 GiB limits. Run
`cargo +nightly miri test --lib bf::coefficient_kernels::tests -- --test-threads=1`
for the targeted Miri check. [Dependency validation](docs/dependency-upgrade-status.md)
records dependency updates; keep [Cargo.lock](Cargo.lock) with relevant manifest changes.

## Maintain documentation links

- Use repository-relative links for checked-in files. Link directly to a
  primary source for an external standard, release, or tool reference.
- Give commands with their working directory, required tools, and the result a
  reader should expect. Check a command after moving the files it uses.
- Mark dated measurements and proof receipts with the revision they cover.
  Keep machine-local logs under `evidence/`. Link to checked-in instructions or
  a tracked record so the documentation works in a fresh checkout.

### Process ownership and local receipts

Use [python_process.py](python_process.py) for Python command construction and
subprocess calls. Source and remote interpreters suppress bytecode. Installed
isolation also ignores environment-based import paths. Reserve control mode
for deliberate regression tests. Pass pip `--no-compile` explicitly.
[Process tests](benchmarks/tests/test_python_process.py) exercise real children.

The shared CI entry point owns each run's compiler controls and generated C
cache under ignored `evidence/ci-runs/`. It records the source revision,
dependency hashes, tool versions and command digest before removing scratch.
A pending publication, unknown owner or unrecognized output requires review.
Keep unique diagnostics and proof receipts. A path in an old receipt alone
does not establish ongoing ownership.

Initialize the pinned BSD-3-Clause tools before testing or running proofs.

```sh
git submodule update --init --recursive
python3 -B verified_tooling/isabelle_format/check.py --repo . --base HEAD
```

For offline builds, fetch the pinned objects first and add `--no-fetch` to the
update command. Use a pre-format revision as the baseline when comparing edits.
The Pure lexer checks spelling and spans under Pure syntax. Imported keywords,
ROOT semantics, AFP checks and kernel acceptance need separate verification.
The Python policy uses the same parsed tree for its checks and source receipt.
See the [shared tools](verified_tooling) for provenance and conformance tests.
