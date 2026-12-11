# Rust dependency refresh record

This records the December 10, 2026, package update in `09a9c47`. The update
also changed how the terminal tests validate window sizes. The current package
requirements and resolved versions are in the [manifest](../Cargo.toml) and
[lockfile](../Cargo.lock).

The manifest and lockfile update the runtime versions of `serde`,
`serde_json`, `sha2`, `wide`, `ctrlc`, and `signal-hook`. Development
dependencies move to `nix` 0.32, `vt100` 0.18, `syn` 3.0.10, and
Tree-sitter 0.27.2. The PTY harness validates nonzero dimensions before
passing them to the updated `vt100` parser.

The resolved refresh includes `serde` 1.0.230, `serde_json` 1.0.157,
`sha2` 0.11.3, and `ctrlc` 3.5.4.
[Serde release](https://crates.io/crates/serde/1.0.230) ·
[Serde JSON release](https://crates.io/crates/serde_json/1.0.157) ·
[SHA-2 release](https://crates.io/crates/sha2/0.11.3) ·
[Ctrl-C release](https://crates.io/crates/ctrlc/3.5.4)

`Cargo.lock` records transitive versions, including narrower compatibility
lines of `nix` and older major versions of `syn`. The Windows runtime
still uses the 0.61 line of `windows-sys`.

## Validation

At that revision, all 11 pseudo-terminal tests, strict all-target and all-feature
Clippy, and the Windows MSVC library cross-check passed on macOS with Rust 1.99.1.

```sh
cargo test --locked --release --test tui_signals -- --test-threads=2
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo check --locked --lib --all-features --target x86_64-pc-windows-msvc
```

Run the full Windows executable and CRT import checks in Windows CI.
HashLife promotion receipts apply to their pinned binaries and lockfiles.
