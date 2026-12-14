#[path = "../classify/policy_tests.rs"]
mod classifier_policy;
mod correctness;
mod correctness_bench;
mod hashlife_cache;
mod hashlife_correctness;
mod hashlife_diagnostics;
mod hashlife_scheduler;
mod hashlife_support;
mod main_tests;
#[path = "../oracle/session_tests.rs"]
mod oracle;
#[path = "../oracle/checkpoint_tests.rs"]
mod oracle_checkpoints;
mod source_shape;
