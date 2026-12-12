use super::*;

#[allow(dead_code)] // Staged owner primitives; engine wiring follows.
mod d4_adapters;
#[cfg(feature = "authoritative-d4")]
#[allow(dead_code)] // Staged owner primitives; engine wiring follows.
mod d4_compare;
#[cfg(feature = "authoritative-d4")]
#[allow(dead_code)] // Staged owner primitives; engine wiring follows.
mod d4_intern;
#[cfg(feature = "authoritative-d4")]
#[allow(dead_code)] // Staged owner primitives; engine wiring follows.
mod d4_occurrence;
#[cfg(feature = "authoritative-d4")]
mod d4_store;
mod h2_guard;
mod identity;
pub(super) mod orientations;
mod parents;
mod resident_policy;
pub(super) mod results;
mod shape_index;
#[cfg(all(feature = "reserved-gc-step", not(feature = "authoritative-d4")))]
pub(in crate::hashlife) mod shape_preflight;
mod shapes;
mod transform;

#[cfg(test)]
mod orbit_tests;

#[cfg(test)]
mod quotient_tests;

#[cfg(test)]
mod deep_d4_tests;

#[cfg(test)]
mod orientations_resource_tests;
