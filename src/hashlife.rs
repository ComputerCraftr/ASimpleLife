use crate::RequiredExt;
#[cfg(test)]
use crate::bitgrid::BitGrid;
use crate::bitgrid::Coord;
use crate::cache_policy::should_run_active_hashlife_gc;
#[cfg(any(test, not(feature = "authoritative-d4")))]
use crate::hashing::structural_node_fingerprint;
use crate::hashing::{
    StructuralFingerprint, hash_packed_jump_fingerprint, hash_packed_node_fingerprint,
    hash_u64_words_with_level, hash_u64_words_with_level_batch, hash_words, mix64,
    structural_leaf_fingerprint,
};
use crate::probe_table::{
    ProbeKey, ProbeKeyEqualityReceipt, ProbeMode, ProbePrimitiveReceipt, ProbeTable,
};
use crate::simd_layout::{
    AlignedU32Batch, AlignedU64WordBatch4, AlignedU64WordBatch9, SIMD_BATCH_LANES,
};
use crate::symmetry::D4Symmetry as Symmetry;
use bytemuck::must_cast;
use std::collections::HashMap;
use wide::u64x8;

#[cfg(feature = "pressure-sharded-active")]
mod active_index;
mod advance;
mod arena;
mod cache_lifecycle;
mod canonical;
mod embed;
mod future;
mod gc;
mod geometry;
mod handles;
mod kernels;
mod memory;
mod node;
mod node_index;
mod population;
mod scheduler;
pub(crate) mod session;
mod session_types;
#[cfg(feature = "compact-shape-index")]
mod shape_rows;
mod signature;
mod simd;
mod snapshot;
mod stats;
mod transform_index;
mod work;
#[cfg(feature = "future-memory-audit")]
#[doc(hidden)]
pub use future::runtime::{
    AllocationAuditCheckpoint, AllocationAuditPeaks, measure_request_json_with_allocation_bound,
};
#[cfg(feature = "experimental-future")]
#[doc(hidden)]
pub use future::runtime::{
    ExecutionProfile, Measurement, measure as measure_future_workload, measure_request_json,
};
#[cfg(test)]
mod test_probes;

#[cfg(feature = "resumable-gc")]
pub use gc::quiescent::HashLifeReclamation;
pub use geometry::{HashLifeGeometryError, MAX_COORD_ROOT_LEVEL};
pub use memory::{HashLifeAllocationClass, HashLifeAllocationFailure};
pub use population::PopulationCount;
pub use scheduler::packed_parent::faq_four_tick::{
    Demand as MarkedFourTickDemand, Response as MarkedFourTickResponse,
};
#[cfg(feature = "experimental-future")]
pub use scheduler::packed_parent::faq_six_tick::{
    Demand as MarkedSixTickDemand, Outcome as MarkedSixTickOutcome,
    Response as MarkedSixTickResponse,
};
pub use session::{CostChart, CostParent, CostSector, FourTickCost};
#[cfg(feature = "resumable-gc")]
pub use session::{
    HashLifeAdvancePoll, HashLifeOwnedAdvance, HashLifeOwnedTailReclamation, HashLifeShapeMarkPoll,
    HashLifeShapeReclaimPoll, HashLifeShapeReclamation, HashLifeTailPoll, HashLifeTailReclamation,
};
pub use session::{HashLifeSession, MarkedFourTick};
#[cfg(feature = "experimental-future")]
pub use session::{
    MarkedGridRequest, MarkedGridResult, MarkedParent, MarkedParentHandle, MarkedParentRequest,
    MarkedParentResult, PlanarTickContext, PlanarTickHandle, PlanarTickResponse, ThroughSeamDemand,
    ThroughSeamResponse,
};
pub(crate) use session_types::HashLifeMaterializationError;
#[cfg(feature = "resumable-gc")]
pub use session_types::HashLifeReclamationStats;
pub use session_types::{
    HashLifeAdvanceError, HashLifeConversionError, HashLifeExecutionStats, HashLifeLimits,
    SessionAdvanceStats,
};
pub use signature::{HashLifeStateCheckpoint, HashLifeStateIdentity};
pub use snapshot::{
    HashLifeSnapshotError, OwnedHashLifeSnapshot,
    deserialize_from_reader as deserialize_snapshot_from_reader,
    deserialize_to_grid as deserialize_snapshot_to_grid, serialize_grid as serialize_grid_snapshot,
    serialize_grid_to_writer as serialize_grid_snapshot_to_writer,
};
use stats::{
    DISCOVER_BATCH, DependentEdge, DiscoveredJumpTask, EmbeddedCell, HashLifeStats,
    JUMP_SYMMETRY_MAX_LEVEL, JUMP_SYMMETRY_MAX_POPULATION, JoinIntent, NO_DEPENDENT, PendingTask,
    Phase1CommitLane, Phase1ReadyLane, Phase2CommitLane, Phase2ReadyLane,
    RecursiveParentBatchRecord, RecursiveParentChildRef, SimdBatchResult, SimdLaneResult,
    SimdPackedBatch, SimdProvisionalInputs, SimdProvisionalPayload, SimdProvisionalRecord,
    Step0LaneDispatch, Step0TaskRecord, TaskRecord, UniqueJumpQueryRecord,
    UniqueOrientedResultRecord,
};
#[cfg(test)]
pub(crate) use stats::{
    DiagnosticCacheRates, DiagnosticCacheSizes, DiagnosticFallbacks, DiagnosticGc,
    DiagnosticMaterializations, DiagnosticOverview, DiagnosticTransforms, DiagnosticWorkRates,
    HashLifeDiagnosticSummary, HashLifeRuntimeStats, RuntimeEngineStats,
};
pub use stats::{
    HASHLIFE_CHECKPOINT_MAX_POPULATION, HASHLIFE_FULL_GRID_MAX_CHUNKS,
    HASHLIFE_FULL_GRID_MAX_POPULATION,
};

use handles::{CanonicalShapeId, NodeId, PackedTransformId};
type CanonicalNodeRef = CanonicalShapeId;
#[cfg(not(feature = "compact-shape-index"))]
type ShapeInsertCursor =
    crate::probe_table::ProbeInsertCursor<CanonicalStructKey, CanonicalNodeRef>;
#[cfg(feature = "compact-shape-index")]
type ShapeInsertCursor = crate::probe_table::ShapeHandleCursor;
use arena::NodeColumns;
use memory::{EngineAllocationFailure, EngineIdCapacity};
use population::PopulationStat;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridExtractionPolicy {
    ViewportOnly,
    BoundedRegion {
        min_x: Coord,
        min_y: Coord,
        max_x: Coord,
        max_y: Coord,
    },
    FullGridIfUnder {
        max_population: u128,
        max_chunks: usize,
        max_bounds_span: Coord,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GridExtractionError {
    NotLoaded,
    AllocationFailed,
    PopulationLimitExceeded { population: u128, limit: u128 },
    ChunkLimitExceeded { chunks: usize, limit: usize },
    BoundsSpanLimitExceeded { bounds_span: Coord, limit: Coord },
}

#[derive(Clone, Copy, Debug)]
struct CanonicalJumpKey {
    structural: CanonicalStructKey,
    step_exp: u32,
    symmetry_admitted: bool,
}

impl PartialEq for CanonicalJumpKey {
    fn eq(&self, other: &Self) -> bool {
        self.step_exp == other.step_exp
            && self.symmetry_admitted == other.symmetry_admitted
            && self.structural == other.structural
    }
}

impl Eq for CanonicalJumpKey {}

impl CanonicalJumpKey {
    fn empty() -> Self {
        Self {
            structural: CanonicalStructKey::leaf(false),
            step_exp: 0,
            symmetry_admitted: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CanonicalStructKey {
    level: u32,
    children: [CanonicalNodeRef; 4],
    fingerprint: StructuralFingerprint,
}

impl PartialEq for CanonicalStructKey {
    fn eq(&self, other: &Self) -> bool {
        canonical_struct_key_eq(*self, *other).0
    }
}

impl Eq for CanonicalStructKey {}

impl CanonicalStructKey {
    fn leaf(alive: bool) -> Self {
        Self {
            level: 0,
            children: [
                if alive {
                    CanonicalShapeId::LIVE
                } else {
                    CanonicalShapeId::DEAD
                },
                CanonicalShapeId::DEAD,
                CanonicalShapeId::DEAD,
                CanonicalShapeId::DEAD,
            ],
            fingerprint: structural_leaf_fingerprint(alive),
        }
    }

    #[cfg(test)]
    fn synthetic(level: u32, children: [CanonicalNodeRef; 4]) -> Self {
        let child_fingerprints = children.map(|child| {
            structural_node_fingerprint(
                0,
                [
                    structural_leaf_fingerprint(child.raw() & 1 != 0),
                    structural_leaf_fingerprint(child.raw() & 2 != 0),
                    structural_leaf_fingerprint(child.raw() & 4 != 0),
                    structural_leaf_fingerprint(child.raw() & 8 != 0),
                ],
            )
        });
        Self {
            level,
            children,
            fingerprint: structural_node_fingerprint(level, child_fingerprints),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct SemanticPrefix {
    words: [u64; 2],
    bit_len: u16,
    complete: bool,
}

impl SemanticPrefix {
    const LIMIT: usize = 128;

    #[cfg(feature = "pressure-short-prefix")]
    fn stored(self) -> u64 {
        self.words[0]
    }

    #[cfg(not(feature = "pressure-short-prefix"))]
    fn stored(self) -> Self {
        self
    }

    fn leaf(alive: bool) -> Self {
        Self {
            words: [u64::from(alive) << 63, 0],
            bit_len: 1,
            complete: true,
        }
    }

    fn parent(children: [Self; 4]) -> Self {
        let mut prefix = 0_u128;
        let mut output_bit = 0_usize;
        for child in children {
            let count = usize::from(child.bit_len).min(Self::LIMIT - output_bit);
            if count == 0 {
                continue;
            }
            let bits = u128::from(child.words[0]) << 64 | u128::from(child.words[1]);
            let keep = u128::MAX << (Self::LIMIT - count);
            prefix |= (bits & keep) >> output_bit;
            output_bit += count;
            if output_bit == Self::LIMIT {
                break;
            }
        }
        Self {
            words: [
                u64::try_from(prefix >> 64).or_invariant("prefix high word fits"),
                u64::try_from(prefix & u128::from(u64::MAX)).or_invariant("prefix low word fits"),
            ],
            bit_len: u16::try_from(output_bit).or_invariant("semantic prefix exceeds 128 bits"),
            complete: children.iter().all(|child| child.complete)
                && children
                    .iter()
                    .map(|child| usize::from(child.bit_len))
                    .sum::<usize>()
                    <= Self::LIMIT,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CanonicalShapeMeta {
    key: CanonicalStructKey,
    #[cfg(feature = "pressure-short-prefix")]
    prefix: u64,
    #[cfg(not(feature = "pressure-short-prefix"))]
    prefix: SemanticPrefix,
    stabilizer: u8,
    h2_empty: bool,
}

#[derive(Clone, Copy, Debug)]
struct PackedNodeKey {
    level: u32,
    children: [NodeId; 4],
}

impl PackedNodeKey {
    pub(super) fn new(level: u32, children: [NodeId; 4]) -> Self {
        Self { level, children }
    }
}

impl PartialEq for PackedNodeKey {
    fn eq(&self, other: &Self) -> bool {
        self.level == other.level && self.children == other.children
    }
}

impl Eq for PackedNodeKey {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(test)]
struct TransformCacheKey {
    node: NodeId,
    symmetry: Symmetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedSymmetryKey {
    packed: PackedNodeKey,
    symmetry: Symmetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedTransformShapeKey {
    level: u32,
    children: [PackedTransformId; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedTransformNode {
    level: u32,
    #[cfg(feature = "resumable-gc")]
    leaf_alive: bool,
    #[cfg(not(feature = "resumable-gc"))]
    leaf_population: u64,
    children: [PackedTransformId; 4],
    canonical_ref: CanonicalNodeRef,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PackedTransformOrderEntry {
    structural: CanonicalStructKey,
    aliases: u8,
    stabilizer: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct JumpQuery {
    node: NodeId,
    step_exp: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShellKey {
    node: NodeId,
    target_level: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RelativeBounds {
    min_x: Coord,
    min_y: Coord,
    max_x: Coord,
    max_y: Coord,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct CanonicalNodeIdentity {
    packed: PackedNodeKey,
    structural: CanonicalStructKey,
    symmetry: Symmetry,
}

#[derive(Clone, Copy, Debug)]
struct CanonicalNodeProbe {
    node: CanonicalNodeIdentity,
    fingerprint: u64,
    used_cached_fingerprint: bool,
}

#[derive(Clone, Copy, Debug)]
struct CanonicalJumpProbe {
    key: CanonicalJumpKey,
    node: CanonicalNodeIdentity,
    fingerprint: u64,
    used_cached_fingerprint: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OverlapMissRecord {
    representative_lane: usize,
    identity: CanonicalNodeIdentity,
    fingerprint: u64,
    join_level: u32,
    join_children: [[NodeId; 4]; 5],
    overlaps: [NodeId; 9],
}

#[derive(Clone, Copy, Debug)]
struct CompactedDiscoveredTask {
    task: DiscoveredJumpTask,
    duplicate_count: u8,
}

#[derive(Clone, Copy, Debug)]
struct ChunkChildState {
    compacted: CompactedDiscoveredTask,
    present: bool,
    blocked: bool,
    enqueued: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct EmbedLayoutCacheKey {
    step_exp: u32,
    width: Coord,
    height: Coord,
    span: Coord,
}

impl ProbeKey for PackedNodeKey {
    fn fingerprint(&self) -> u64 {
        hash_packed_node_fingerprint(self.level, self.children.map(u64::from))
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        let (equal, comparisons) = packed_node_key_eq(*self, *other);
        fixed_key_equality(equal, comparisons)
    }
}

impl ProbeKey for CanonicalStructKey {
    fn fingerprint(&self) -> u64 {
        self.fingerprint.probe_hash()
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        let (equal, comparisons) = canonical_struct_key_eq(*self, *other);
        fixed_key_equality(equal, comparisons)
    }
}

#[cfg(test)]
impl ProbeKey for TransformCacheKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            0x5452_414E_5346_4F52,
            [u64::from(self.node), self.symmetry.fingerprint_code()],
        )
    }
}

impl ProbeKey for PackedSymmetryKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            0x5041_434B_5359_4D4D,
            [self.packed.fingerprint(), self.symmetry.fingerprint_code()],
        )
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        let (packed_equal, comparisons) = packed_node_key_eq(self.packed, other.packed);
        if !packed_equal {
            return fixed_key_equality(false, comparisons);
        }
        fixed_key_equality(self.symmetry == other.symmetry, comparisons + 1)
    }
}

impl ProbeKey for PackedTransformShapeKey {
    fn fingerprint(&self) -> u64 {
        hash_u64_words_with_level(self.level, self.children.map(u64::from))
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        let (equal, comparisons) =
            level_and_four_children_eq(self.level, self.children, other.level, other.children);
        fixed_key_equality(equal, comparisons)
    }
}

impl ProbeKey for JumpQuery {
    fn fingerprint(&self) -> u64 {
        hash_words(
            0x4A55_4D50_5155_4552,
            [u64::from(self.node), u64::from(self.step_exp)],
        )
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        if self.node != other.node {
            return fixed_key_equality(false, 1);
        }
        fixed_key_equality(self.step_exp == other.step_exp, 2)
    }
}

impl ProbeKey for NodeId {
    fn fingerprint(&self) -> u64 {
        mix64(u64::from(*self))
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        fixed_key_equality(self == other, 1)
    }
}

impl ProbeKey for CanonicalShapeId {
    fn fingerprint(&self) -> u64 {
        hash_words(0x5359_4D4D_4554_5259, [u64::from(*self)])
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        fixed_key_equality(self == other, 1)
    }
}

impl ProbeKey for ShellKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            0x5348_454C_4C5F_4B45,
            [u64::from(self.node), u64::from(self.target_level)],
        )
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        if self.node != other.node {
            return fixed_key_equality(false, 1);
        }
        fixed_key_equality(self.target_level == other.target_level, 2)
    }
}

impl ProbeKey for CanonicalJumpKey {
    fn fingerprint(&self) -> u64 {
        let fingerprint =
            hash_packed_jump_fingerprint(self.structural.fingerprint(), self.step_exp);
        if self.symmetry_admitted {
            hash_words(0xA5A5_5A5A_D4D4_C3C3, [fingerprint])
        } else {
            fingerprint
        }
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        if self.step_exp != other.step_exp {
            return fixed_key_equality(false, 1);
        }
        if self.symmetry_admitted != other.symmetry_admitted {
            return fixed_key_equality(false, 2);
        }
        let (equal, structural_comparisons) =
            canonical_struct_key_eq(self.structural, other.structural);
        fixed_key_equality(equal, structural_comparisons + 2)
    }
}

fn fixed_key_equality(equal: bool, comparisons: u128) -> ProbeKeyEqualityReceipt {
    ProbeKeyEqualityReceipt {
        equal,
        primitives: ProbePrimitiveReceipt {
            logical_compare: comparisons,
            ..ProbePrimitiveReceipt::default()
        },
        complete: true,
    }
}

fn level_and_four_children_eq<T: Copy + Eq>(
    left_level: u32,
    left_children: [T; 4],
    right_level: u32,
    right_children: [T; 4],
) -> (bool, u128) {
    if left_level != right_level {
        return (false, 1);
    }
    let mut comparisons = 1;
    for (left, right) in left_children.into_iter().zip(right_children) {
        comparisons += 1;
        if left != right {
            return (false, comparisons);
        }
    }
    (true, 5)
}

fn packed_node_key_eq(left: PackedNodeKey, right: PackedNodeKey) -> (bool, u128) {
    level_and_four_children_eq(left.level, left.children, right.level, right.children)
}

fn canonical_struct_key_eq(left: CanonicalStructKey, right: CanonicalStructKey) -> (bool, u128) {
    level_and_four_children_eq(left.level, left.children, right.level, right.children)
}

impl Symmetry {
    const fn fingerprint_code(self) -> u64 {
        match self {
            Self::Identity => 0,
            Self::Rotate90 => 1,
            Self::Rotate180 => 2,
            Self::Rotate270 => 3,
            Self::MirrorX => 4,
            Self::MirrorXRotate90 => 5,
            Self::MirrorXRotate180 => 6,
            Self::MirrorXRotate270 => 7,
        }
    }

    #[cfg(test)]
    fn transform_quadrants(self, quadrants: [NodeId; 4]) -> [NodeId; 4] {
        let permutation = self.quadrant_perm();
        [
            quadrants[permutation[0]],
            quadrants[permutation[1]],
            quadrants[permutation[2]],
            quadrants[permutation[3]],
        ]
    }

    #[cfg(test)]
    fn transform_overlap_nodes(
        self,
        engine: &mut HashLifeEngine,
        overlaps: [NodeId; 9],
    ) -> [NodeId; 9] {
        let permutation = self.grid3_perm();
        engine.transform_node_batch(
            [
                overlaps[permutation[0]],
                overlaps[permutation[1]],
                overlaps[permutation[2]],
                overlaps[permutation[3]],
                overlaps[permutation[4]],
                overlaps[permutation[5]],
                overlaps[permutation[6]],
                overlaps[permutation[7]],
                overlaps[permutation[8]],
            ],
            self,
        )
    }
}

#[derive(Debug)]
struct ResultCaches {
    #[cfg(feature = "pressure-root-resident")]
    scheduler_resident_root: Option<CanonicalJumpKey>,
    #[cfg(feature = "pressure-root-resident")]
    scheduler_resident_request: Option<(NodeId, u32)>,
    #[cfg(feature = "pressure-result-reclaim")]
    suppress_resident_jump_cache: bool,
    jump: ProbeTable<CanonicalJumpKey, PackedSymmetryKey>,
    root: ProbeTable<CanonicalJumpKey, PackedSymmetryKey>,
    overlap: ProbeTable<CanonicalStructKey, [NodeId; 9]>,
    oriented: ProbeTable<PackedSymmetryKey, PackedNodeKey>,
    materialized_packed: ProbeTable<PackedNodeKey, NodeId>,
    structural_fast_path: ProbeTable<NodeId, CanonicalNodeIdentity>,
    packed_structural_fast_path: ProbeTable<PackedNodeKey, CanonicalNodeIdentity>,
    shells: ProbeTable<ShellKey, NodeId>,
    bounds: ProbeTable<NodeId, RelativeBounds>,
}

#[cfg(not(feature = "compact-transform-roots"))]
type TransformRootSlot = Option<PackedNodeKey>;
#[cfg(feature = "compact-transform-roots")]
type TransformRootSlot = Option<NodeId>;

#[cfg(not(feature = "segmented-transform-storage"))]
type TransformNodes = Vec<PackedTransformNode>;
#[cfg(feature = "segmented-transform-storage")]
type TransformNodes = shape_rows::SegmentedRows<PackedTransformNode>;
#[cfg(not(feature = "segmented-transform-storage"))]
type TransformRoots = Vec<TransformRootSlot>;
#[cfg(feature = "segmented-transform-storage")]
type TransformRoots = shape_rows::SegmentedRows<TransformRootSlot>;

#[derive(Debug)]
struct TransformState {
    #[cfg(test)]
    cache: ProbeTable<TransformCacheKey, NodeId>,
    canonical_cache: ProbeTable<PackedSymmetryKey, PackedTransformId>,
    intern: transform_index::TransformIndex,
    #[cfg(not(feature = "resumable-gc"))]
    materialized: Vec<Option<NodeId>>,
    nodes: TransformNodes,
    packed_roots: TransformRoots,
}

#[derive(Debug)]
struct CanonicalCaches {
    shape_epoch: u64,
    #[cfg(feature = "resumable-gc")]
    free_shape_head: Option<CanonicalNodeRef>,
    #[cfg(feature = "resumable-gc")]
    free_shape_count: usize,
    #[cfg(feature = "resumable-gc")]
    shape_reuse_revision: u64,
    #[cfg(not(feature = "compact-shape-index"))]
    shape_intern: ProbeTable<CanonicalStructKey, CanonicalNodeRef>,
    #[cfg(feature = "compact-shape-index")]
    shape_intern: crate::probe_table::ShapeHandleTable,
    #[cfg(not(feature = "compact-shape-index"))]
    shapes: Vec<CanonicalShapeMeta>,
    #[cfg(feature = "compact-shape-index")]
    shapes: shape_rows::ShapeRows,
    node: ProbeTable<NodeId, CanonicalNodeIdentity>,
    packed: ProbeTable<PackedNodeKey, CanonicalNodeIdentity>,
    hot_packed: ProbeTable<PackedNodeKey, CanonicalNodeIdentity>,
    hot_packed_budget: usize,
    oriented: ProbeTable<PackedSymmetryKey, CanonicalNodeIdentity>,
    hot_oriented: ProbeTable<PackedSymmetryKey, CanonicalNodeIdentity>,
    hot_oriented_budget: usize,
    direct_parent: ProbeTable<CanonicalStructKey, CanonicalNodeIdentity>,
    hot_direct_parent: ProbeTable<CanonicalStructKey, CanonicalNodeIdentity>,
    hot_direct_parent_budget: usize,
    symmetry_refs: ProbeTable<CanonicalShapeId, canonical::orientations::OrientationRecord>,
}

#[cfg(not(feature = "pressure-sharded-active"))]
type ActiveResults = ProbeTable<CanonicalJumpKey, PackedSymmetryKey>;
#[cfg(feature = "pressure-sharded-active")]
type ActiveResults = active_index::ActiveIndex;

#[derive(Debug)]
pub struct HashLifeEngine {
    node_columns: NodeColumns,
    intern: node_index::PhysicalIndex,
    empty_by_level: Vec<NodeId>,
    result_caches: ResultCaches,
    active_jump_results: ActiveResults,
    transform_state: TransformState,
    canonical_caches: CanonicalCaches,
    future_state: future::FutureState,
    embed_layout_cache: HashMap<EmbedLayoutCacheKey, Coord>,
    retained_roots: Vec<NodeId>,
    dead_leaf: NodeId,
    live_leaf: NodeId,
    arena_epoch: u64,
    last_collection: gc::LastCollection,
    scheduler_active: bool,
    allocation_transaction_active: bool,
    allocation_hard_limit: u128,
    allocation_transient_reserved: u128,
    allocation_lifetime: memory::EngineAllocationLifetime,
    allocation_failure: Option<EngineAllocationFailure>,
    advance_cancellation: Option<[std::sync::Arc<std::sync::atomic::AtomicBool>; 2]>,
    id_capacity: EngineIdCapacity,
    #[cfg(test)]
    symmetry_gate_override: Option<(u32, u64)>,
    stats: HashLifeStats,
}

#[derive(Clone, Copy, Debug)]
#[cfg(test)]
struct EmbeddedJump {
    root: NodeId,
    root_level: u32,
    root_size: Coord,
    world_to_root_x: Coord,
    world_to_root_y: Coord,
    result_origin_x: Coord,
    result_origin_y: Coord,
}

impl Default for HashLifeEngine {
    fn default() -> Self {
        Self::with_initial_budget(u128::MAX)
    }
}

impl HashLifeEngine {
    fn with_initial_budget(hard_limit: u128) -> Self {
        // If the cap cannot even fit two arena segments, keep optional
        // tables in their post-reclamation state until the first insertion.
        let node_columns = NodeColumns::default();
        let defer =
            hard_limit < node_columns.growth_reservation_bytes_for(arena::NODE_SEGMENT_LEN + 1);
        let mut oracle = Self {
            node_columns,
            #[cfg(not(feature = "compact-node-index"))]
            intern: ProbeTable::new(ProbeMode::AppendOnly),
            #[cfg(feature = "compact-node-index")]
            intern: crate::probe_table::ShapeHandleTable::new(),
            empty_by_level: Vec::new(),
            result_caches: ResultCaches {
                #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_root: None,
                #[cfg(feature = "pressure-root-resident")]
                scheduler_resident_request: None,
                #[cfg(feature = "pressure-result-reclaim")]
                suppress_resident_jump_cache: false,
                jump: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                root: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                overlap: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                oriented: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                materialized_packed: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                structural_fast_path: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                packed_structural_fast_path: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                shells: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                bounds: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
            },
            active_jump_results: ActiveResults::new(ProbeMode::Mutable),
            transform_state: TransformState {
                #[cfg(test)]
                cache: ProbeTable::with_capacity(ProbeMode::Scratch, 64),
                canonical_cache: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                #[cfg(not(feature = "compact-transform-index"))]
                intern: ProbeTable::new(ProbeMode::AppendOnly),
                #[cfg(feature = "compact-transform-index")]
                intern: crate::probe_table::ShapeHandleTable::new(),
                #[cfg(not(feature = "resumable-gc"))]
                materialized: Vec::new(),
                nodes: TransformNodes::new(),
                packed_roots: TransformRoots::new(),
            },
            canonical_caches: CanonicalCaches {
                shape_epoch: 0,
                #[cfg(feature = "resumable-gc")]
                free_shape_head: None,
                #[cfg(feature = "resumable-gc")]
                free_shape_count: 0,
                #[cfg(feature = "resumable-gc")]
                shape_reuse_revision: 0,
                #[cfg(not(feature = "compact-shape-index"))]
                shape_intern: ProbeTable::new(ProbeMode::AppendOnly),
                #[cfg(feature = "compact-shape-index")]
                shape_intern: crate::probe_table::ShapeHandleTable::new(),
                #[cfg(not(feature = "compact-shape-index"))]
                shapes: Vec::new(),
                #[cfg(feature = "compact-shape-index")]
                shapes: shape_rows::ShapeRows::new(),
                node: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                packed: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                hot_packed: ProbeTable::optional(ProbeMode::Mutable, defer),
                hot_packed_budget: 0,
                oriented: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                hot_oriented: ProbeTable::optional(ProbeMode::Mutable, defer),
                hot_oriented_budget: 0,
                direct_parent: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
                hot_direct_parent: ProbeTable::optional(ProbeMode::Mutable, defer),
                hot_direct_parent_budget: 0,
                symmetry_refs: ProbeTable::optional(ProbeMode::RebuildOnGc, defer),
            },
            future_state: future::FutureState::new(0),
            embed_layout_cache: HashMap::new(),
            retained_roots: Vec::with_capacity(1),
            dead_leaf: NodeId::ZERO,
            live_leaf: NodeId::ZERO,
            arena_epoch: 0,
            last_collection: gc::LastCollection::default(),
            scheduler_active: false,
            allocation_transaction_active: false,
            allocation_hard_limit: u128::MAX,
            allocation_transient_reserved: 0,
            allocation_lifetime: memory::EngineAllocationLifetime::default(),
            allocation_failure: None,
            advance_cancellation: None,
            id_capacity: EngineIdCapacity::FULL,
            #[cfg(test)]
            symmetry_gate_override: None,
            stats: HashLifeStats::default(),
        };
        oracle.initialize_runtime_state();
        oracle.sample_allocation_lifetime();
        oracle.last_collection.nodes = oracle.node_count();
        oracle
    }
}

impl HashLifeEngine {
    fn record_fingerprint_probe(&mut self, used_cached_fingerprint: bool, count: usize) {
        if used_cached_fingerprint {
            self.stats.canonical_fallback.cached_fingerprint_probes += count;
        } else {
            self.stats.canonical_fallback.recomputed_fingerprint_probes += count;
        }
    }

    #[cfg(test)]
    pub(crate) fn with_symmetry_gate_for_tests(max_level: u32, max_population: u64) -> Self {
        let mut oracle = Self {
            symmetry_gate_override: Some((max_level, max_population)),
            ..Self::default()
        };
        oracle.clear_transient_state(false);
        oracle.stats = HashLifeStats::default();
        oracle
    }

    fn node_count(&self) -> usize {
        self.node_columns.len()
    }

    fn allocated_bytes(&self) -> usize {
        #[cfg(feature = "resumable-gc")]
        let shape_mark_bytes = self
            .last_collection
            .pending_shape_mark
            .as_ref()
            .map_or(0, |mark| mark.allocated_bytes())
            + self
                .last_collection
                .spare_shape_mark
                .as_ref()
                .map_or(0, |mark| mark.allocated_bytes());
        #[cfg(not(feature = "resumable-gc"))]
        let shape_mark_bytes = 0;
        shape_mark_bytes
            + self.node_columns.allocated_bytes()
            + self.intern.allocated_bytes()
            + self.result_caches.allocated_bytes()
            + self.active_jump_results.allocated_bytes()
            + self.canonical_caches.allocated_bytes()
            + self.transform_state.allocated_bytes()
            + self.future_state.allocated_bytes()
            + self.empty_by_level.capacity() * std::mem::size_of::<NodeId>()
            + self.retained_roots.capacity() * std::mem::size_of::<NodeId>()
            + self.embed_layout_cache.capacity()
                * std::mem::size_of::<(EmbedLayoutCacheKey, Coord)>()
    }

    fn push_node(
        &mut self,
        level: u32,
        population: PopulationStat,
        nw: NodeId,
        ne: NodeId,
        sw: NodeId,
        se: NodeId,
    ) -> NodeId {
        let children = [nw, ne, sw, se];
        let identity_ref = self.build_node_identity_ref(level, children, population.value());
        let reusable = if level == 0 {
            None
        } else {
            self.select_reusable_parent_slot(children)
        };
        self.push_node_with_identity(level, population, children, identity_ref, reusable)
    }

    fn push_node_with_identity(
        &mut self,
        level: u32,
        population: PopulationStat,
        children: [NodeId; 4],
        identity_ref: CanonicalNodeRef,
        reusable: Option<NodeId>,
    ) -> NodeId {
        let node_id = reusable.unwrap_or_else(|| {
            NodeId::try_from(self.node_count())
                .or_invariant("HashLife node arena exceeded u32 capacity")
        });
        if level != 0 {
            debug_assert!(
                children.into_iter().all(|child| child.precedes(node_id)),
                "HashLife arena topology requires every child id to precede its parent"
            );
        }
        #[cfg(feature = "resumable-gc")]
        if let Some(reused) = reusable {
            self.node_columns.commit_reusable_node(
                reused,
                level,
                population,
                children,
                identity_ref,
            );
            return reused;
        }
        self.node_columns
            .push(level, population, children, identity_ref);
        node_id
    }
}

#[cfg(test)]
#[path = "hashlife/test_suite.rs"]
pub(crate) mod tests;
