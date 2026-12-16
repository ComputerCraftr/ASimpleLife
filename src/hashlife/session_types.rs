use super::{GridExtractionError, HashLifeSnapshotError};

pub(super) const DEFAULT_SOFT_MEMORY_BYTES: u128 = 1600 * 1024 * 1024;
pub(super) const DEFAULT_HARD_MEMORY_BYTES: u128 = 2048 * 1024 * 1024;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionAdvanceStats {
    pub requested_generations: u64,
    pub completed_generations: u64,
    pub starting_generation: u64,
    pub reached_generation: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HashLifeExecutionStats {
    pub allocated_bytes: u128,
    pub nodes: usize,
    pub arena_epoch: u64,
    pub gc_runs: usize,
    /// Successful reuse of a previously reclaimed arena slot in this session.
    #[cfg(feature = "resumable-gc")]
    pub reclaimed_slot_reuses: u64,
    /// Most recent collection decision; useful for opt-in GC diagnostics.
    #[cfg(feature = "resumable-gc")]
    pub last_gc_reason: &'static str,
    #[cfg(feature = "resumable-gc")]
    pub gc_nodes_before_mark: usize,
    #[cfg(feature = "resumable-gc")]
    pub gc_nodes_after_mark: usize,
    /// Optional cache backing storage released by bounded reclamation polls.
    #[cfg(feature = "resumable-gc")]
    pub gc_cache_bytes_released: usize,
    pub dependency_stalls: usize,
    pub materializations: usize,
    pub candidate_lanes: usize,
    pub portable_vector_lanes: usize,
    pub vectorized_structural_lanes: usize,
    pub scalar_fallback_lanes: usize,
    pub native_avx2_lanes: usize,
    pub native_neon_lanes: usize,
    pub d4_candidate_lanes: usize,
    pub native_d4_candidate_lanes: usize,
    pub native_d4_prefix_compare_lanes: usize,
    pub native_d4_exact_winner_lanes: usize,
    pub swar_control_groups: usize,
    pub native_avx2_control_groups: usize,
    pub native_neon_control_groups: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HashLifeLimits {
    pub soft_memory_bytes: u128,
    pub hard_memory_bytes: u128,
}

impl Default for HashLifeLimits {
    fn default() -> Self {
        Self {
            soft_memory_bytes: DEFAULT_SOFT_MEMORY_BYTES,
            hard_memory_bytes: DEFAULT_HARD_MEMORY_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashLifeAdvanceError {
    Cancelled {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
    },
    NotLoaded {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
    },
    MemoryBudgetExceeded {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        requested_generation: u64,
        reached_generation: u64,
        allocated_bytes: u128,
        limit_bytes: u128,
    },
    GenerationOverflow {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
    },
    CoordinateRangeExceeded {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
        required_level: u32,
    },
    AllocationFailed {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
        requested_bytes: u128,
    },
    NodeIdExhausted {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
    },
    CanonicalReferenceExhausted {
        starting_generation: u64,
        requested_delta: u64,
        completed_generations: u64,
        reached_generation: u64,
    },
}

impl HashLifeAdvanceError {
    pub const fn completed_generations(self) -> u64 {
        match self {
            Self::Cancelled {
                completed_generations,
                ..
            } => completed_generations,
            Self::NotLoaded {
                completed_generations,
                ..
            }
            | Self::MemoryBudgetExceeded {
                completed_generations,
                ..
            }
            | Self::GenerationOverflow {
                completed_generations,
                ..
            }
            | Self::CoordinateRangeExceeded {
                completed_generations,
                ..
            }
            | Self::AllocationFailed {
                completed_generations,
                ..
            }
            | Self::NodeIdExhausted {
                completed_generations,
                ..
            }
            | Self::CanonicalReferenceExhausted {
                completed_generations,
                ..
            } => completed_generations,
        }
    }

    pub const fn reached_generation(self) -> u64 {
        match self {
            Self::Cancelled {
                reached_generation, ..
            } => reached_generation,
            Self::NotLoaded {
                reached_generation, ..
            }
            | Self::MemoryBudgetExceeded {
                reached_generation, ..
            }
            | Self::GenerationOverflow {
                reached_generation, ..
            }
            | Self::CoordinateRangeExceeded {
                reached_generation, ..
            }
            | Self::AllocationFailed {
                reached_generation, ..
            }
            | Self::NodeIdExhausted {
                reached_generation, ..
            }
            | Self::CanonicalReferenceExhausted {
                reached_generation, ..
            } => reached_generation,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HashLifeConversionError {
    Cancelled,
    MemoryBudgetExceeded {
        retained_bytes: u128,
        candidate_bytes: u128,
        limit_bytes: u128,
    },
    AllocationFailed {
        requested_bytes: u128,
    },
    NodeIdExhausted,
    CanonicalReferenceExhausted,
    CoordinateRangeExceeded {
        axis: &'static str,
    },
    Snapshot(HashLifeSnapshotError),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum HashLifeMaterializationError {
    Conversion(HashLifeConversionError),
    Extraction(GridExtractionError),
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HashLifeCheckpointProfile {
    pub metadata_reads: usize,
    pub subtree_visits: usize,
}

/// Diagnostics for canonical storage and reuse, separate from execution counters.
#[cfg(feature = "resumable-gc")]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HashLifeReclamationStats {
    /// Audit counters: node/shape tombstones, free node/shape rows, synchronous fallbacks, join restarts, mark restarts.
    #[cfg(feature = "future-memory-audit")]
    pub continuation_events: [u64; 7],
    /// Slot-search audit: eligible hits, misses, complete misses, summed and
    /// maximum earlier free slots, and misses with unused append capacity.
    #[cfg(feature = "future-memory-audit")]
    pub slot_eligibility: [u64; 6],
    /// Optional canonical and non-jump secondary bytes, followed by resident
    /// jump bytes (which can contain live answers and are not freely releasable).
    #[cfg(feature = "future-memory-audit")]
    pub optional_storage_bytes: (u128, u128, u128),
    /// Nonempty engine and cache reclamation slices recorded by this owner.
    #[cfg(feature = "future-memory-audit")]
    pub gc_slices: usize,
    /// Session high-water mark, including slices before the measured window.
    #[cfg(feature = "future-memory-audit")]
    pub gc_max_slice_units: usize,
    /// Most recent denied engine reservation (file, line, requested, retained, transient).
    #[cfg(feature = "future-memory-audit")]
    pub last_denial: Option<(&'static str, u32, u128, u128, u128)>,
    /// Engine bytes before and after the successful active collection with
    /// the largest starting size. Zeroes mean no observed reduction.
    pub largest_active_reclaim: (usize, usize),
    /// Successful claims from the published canonical-shape free chain.
    pub reclaimed_shape_row_reuses: u64,
    pub canonical_shape_rows: usize,
    pub canonical_shape_index_entries: usize,
    pub canonical_shape_index_capacity: usize,
    pub canonical_shape_index_bytes: usize,
    /// Sampled engine-owned capacity peak; lifetime coverage is incomplete.
    #[cfg(feature = "future-memory-audit")]
    pub engine_sampled_owned_peak_bytes: u128,
    #[cfg(feature = "future-memory-audit")]
    pub engine_scoped_total_peak_bytes: u128,
    #[cfg(feature = "future-memory-audit")]
    pub engine_lifetime_coverage_complete: bool,
}
