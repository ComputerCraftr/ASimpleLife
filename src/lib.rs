#![deny(unsafe_code)]
#[cfg(all(
    not(doc),
    any(target_env = "musl", target_env = "msvc"),
    not(target_feature = "crt-static")
))]
compile_error!("musl and MSVC release targets require target-feature=+crt-static");

pub mod app;
pub mod benchmark;
pub mod bf;
pub mod bitgrid;
pub(crate) mod cache_policy;
pub mod classify;
pub mod cli;
pub mod engine;
pub mod generators;
pub(crate) mod hashing;
pub mod hashlife;
mod invariant;
mod legacy_life;
pub mod life;
pub mod memo;
pub mod normalize;
pub mod oracle;
pub mod persistence;
#[allow(unsafe_code)]
pub(crate) mod probe_table;
pub mod recurrence;
pub mod render;
pub mod rle;
mod simd_arithmetic;
pub(crate) mod simd_layout;
pub(crate) mod symmetry;
pub mod term;
#[cfg(test)]
pub(crate) mod test_support;
pub mod tui;
pub(crate) mod wide_math;

pub use invariant::{RequiredErrorExt, RequiredExt, invariant_failure};

#[cfg(test)]
#[path = "benchmark/correctness_tests.rs"]
mod benchmark_correctness;
#[cfg(test)]
#[path = "classify/policy_tests.rs"]
mod classifier_policy;
#[cfg(test)]
#[path = "engine/correctness_tests.rs"]
mod engine_correctness;
#[cfg(test)]
#[path = "engine/session_tests.rs"]
mod engine_session_tests;
#[cfg(test)]
#[path = "oracle/checkpoint_tests.rs"]
mod oracle_checkpoint_tests;
#[cfg(test)]
#[path = "oracle/session_tests.rs"]
mod oracle_tests;
#[cfg(test)]
#[path = "test_support/source_policy/source_shape.rs"]
mod source_shape;
