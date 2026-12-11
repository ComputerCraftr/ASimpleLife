//! Bounded symbolic future contracts.
//!
//! The test-only reference models a
//! tile with a fresh one-cell exterior ring at every tick, record the tile's
//! exact contribution to neighbor counts in that ring, and retain the complete
//! terminal tile. Resource exhaustion is an explicit inconclusive result.
//! The operation limit is a stricter manager-epoch cap shared by every
//! concrete-tile derivation; cache-pressure clears never reset reported work.
//! A work unit is a bounded contract, apply, apply-frame, branch or constant
//! dispatch, including warm probes. Expanded apply nodes are reported separately.
//! These are deterministic work measures, not elapsed CPU cycles.
//! Exhausting all tile states and exterior rings for one exact step proves
//! arbitrary exterior time sequences by induction: each terminal tile is the
//! next step's concrete input. The horizon-two regression does not claim a
//! separate exhaustive enumeration of all 24 exterior time-copy bits.

mod candidate;
mod composition;
mod contract;
#[cfg(test)]
mod experiment;
mod manager;
mod template;

#[cfg(test)]
pub(super) use experiment::{ExperimentCase, run_8x8_experiment};
#[cfg(test)]
pub(super) use manager::DecisionLimits;
#[cfg(test)]
pub(super) use template::{ContractTemplate, CountRepresentation, VariableOrder};

#[cfg(test)]
mod tests;
