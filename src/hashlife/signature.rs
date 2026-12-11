use crate::bitgrid::{Cell, Coord};

/// An exact interned-root identity within one HashLife session and GC epoch.
///
/// A compaction changes the epoch before a remapped root can be observed. The
/// root level prevents an accidentally reused numeric id from matching a root
/// with different geometry. When resumable GC is enabled, a slot generation
/// also distinguishes different roots occupying the same slot in one epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HashLifeStateIdentity {
    pub(crate) session: u64,
    pub(crate) epoch: u64,
    pub(crate) root: u64,
    pub(crate) level: u32,
    #[cfg(feature = "resumable-gc")]
    pub(crate) slot_generation: u32,
}

/// A constant-time checkpoint over the current interned root.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashLifeStateCheckpoint {
    pub generation: u64,
    pub origin: Cell,
    pub identity: HashLifeStateIdentity,
    pub population: u128,
    pub root_span: Coord,
}
