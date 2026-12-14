use std::sync::OnceLock;

use bytemuck::must_cast;
use wide::u64x8;

use super::work::PrimitiveWorkV1;
use super::{SIMD_BATCH_LANES, SimdBatchResult, SimdLaneResult, SimdPackedBatch};
use contracts::{
    D4CandidateBatch, D4CandidateBatchResult, D4PrefixBatch, D4PrefixDecision, DedupBatch,
    FingerprintBatch, KernelOperation, PopulationBatch, PopulationBatchResult,
};

// Count eight aligned neighbor masks in parallel, saturating each bit at four.
#[cfg(any(test, feature = "experimental-future"))]
macro_rules! h1_vectors {
    ($x:expr, $zero:expr, $border:expr, $col0:expr, $col7:expr, $and:ident, $or:ident, $xor:ident, $andnot:ident, $shl:ident, $shr:ident) => {{
        let x = $x;
        let left = $and($shl::<1>(x), $col0);
        let right = $and($shr::<1>(x), $col7);
        let neighbors = [
            left,
            right,
            $shl::<8>(x),
            $shr::<8>(x),
            $shl::<8>(left),
            $shr::<8>(left),
            $shl::<8>(right),
            $shr::<8>(right),
        ];
        let (mut a, mut b, mut c) = ($zero, $zero, $zero);
        for n in neighbors {
            let carry = $and(a, n);
            a = $xor(a, n);
            let carry2 = $and(b, carry);
            b = $xor(b, carry);
            c = $or(c, carry2);
            a = $andnot(c, a);
            b = $andnot(c, b);
        }
        let interior = $andnot($border, $and($andnot(c, b), $or(a, x)));
        [
            $and(x, $border),
            $and(a, $border),
            $and(b, $border),
            $and(c, $border),
            interior,
        ]
    }};
}

mod accounting;
#[cfg(any(test, feature = "authoritative-d4"))]
#[allow(unsafe_code)]
pub(super) mod d4_tile;
mod future;
pub(in crate::hashlife) use future::{H1Signature, scalar_h1};
#[allow(unsafe_code)]
mod avx2;
mod base_word;
pub(super) mod contracts;
#[allow(unsafe_code)]
mod neon;

const VECTOR_BREAK_EVEN_LANES: usize = 4;

fn scalar_base_transition(
    neighborhoods: &[u16; SIMD_BATCH_LANES],
    active_lanes: usize,
) -> [u8; SIMD_BATCH_LANES] {
    if cfg!(feature = "packed-leaf") {
        return base_word::scalar(neighborhoods, active_lanes);
    }
    contracts::scalar_base_transition(neighborhoods, active_lanes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KernelFlavor {
    Scalar,
    Portable,
    #[cfg(any(target_arch = "aarch64", test))]
    Neon,
    #[cfg(any(target_arch = "x86_64", test))]
    Avx2,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct KernelAccounting {
    pub(super) operation: Option<KernelOperation>,
    pub(super) candidate_lanes: usize,
    pub(super) portable_vector_lanes: usize,
    pub(super) scalar_lanes: usize,
    pub(super) native_avx2_lanes: usize,
    pub(super) native_neon_lanes: usize,
    pub(super) native_d4_candidate_lanes: usize,
    pub(super) native_d4_prefix_compare_lanes: usize,
    pub(super) native_d4_exact_winner_lanes: usize,
    pub(super) swar_control_groups: usize,
    pub(super) native_avx2_control_groups: usize,
    pub(super) native_neon_control_groups: usize,
    pub(super) primitive_work: PrimitiveWorkV1,
}

impl KernelAccounting {
    fn scalar(operation: KernelOperation, lanes: usize) -> Self {
        Self {
            operation: Some(operation),
            candidate_lanes: lanes,
            scalar_lanes: lanes,
            ..Self::default()
        }
    }

    fn portable(operation: KernelOperation, lanes: usize) -> Self {
        Self {
            operation: Some(operation),
            candidate_lanes: lanes,
            portable_vector_lanes: lanes,
            ..Self::default()
        }
    }

    pub(super) fn accumulate(&mut self, other: Self) {
        debug_assert!(
            self.operation.is_none() || self.operation == other.operation,
            "kernel accounting cannot combine different operations"
        );
        self.operation = other.operation.or(self.operation);
        self.candidate_lanes += other.candidate_lanes;
        self.portable_vector_lanes += other.portable_vector_lanes;
        self.scalar_lanes += other.scalar_lanes;
        self.native_avx2_lanes += other.native_avx2_lanes;
        self.native_neon_lanes += other.native_neon_lanes;
        self.native_d4_candidate_lanes += other.native_d4_candidate_lanes;
        self.native_d4_prefix_compare_lanes += other.native_d4_prefix_compare_lanes;
        self.native_d4_exact_winner_lanes += other.native_d4_exact_winner_lanes;
        self.swar_control_groups += other.swar_control_groups;
        self.native_avx2_control_groups += other.native_avx2_control_groups;
        self.native_neon_control_groups += other.native_neon_control_groups;
        self.primitive_work = self
            .primitive_work
            .checked_add(other.primitive_work)
            .unwrap_or(PrimitiveWorkV1 {
                logical_scalar_arithmetic: u128::MAX,
                logical_boolean: u128::MAX,
                ..PrimitiveWorkV1::default()
            });
    }

    #[cfg(target_arch = "x86_64")]
    fn avx2(operation: KernelOperation, lanes: usize) -> Self {
        Self {
            operation: Some(operation),
            candidate_lanes: lanes,
            native_avx2_lanes: lanes,
            ..Self::default()
        }
    }

    #[cfg(target_arch = "aarch64")]
    fn neon(operation: KernelOperation, lanes: usize) -> Self {
        Self {
            operation: Some(operation),
            candidate_lanes: lanes,
            native_neon_lanes: lanes,
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct KernelSet {
    flavor: KernelFlavor,
    // Override only presence and H1. Keep D4, base transitions and other
    // kernels on the same implementation for matched measurements.
    tile_flavor: KernelFlavor,
}

impl KernelSet {
    pub(super) fn selected() -> &'static Self {
        static SELECTED: OnceLock<KernelSet> = OnceLock::new();
        SELECTED.get_or_init(|| {
            let request = std::env::var("ASIMPLELIFE_HASHLIFE_KERNEL");
            Self::for_request(request.as_deref().ok(), detect_kernel_flavor())
        })
    }

    fn for_request(request: Option<&str>, native: KernelFlavor) -> Self {
        let flavor = if request == Some("scalar") {
            KernelFlavor::Scalar
        } else {
            native
        };
        let tile_flavor = if request == Some("portable") {
            KernelFlavor::Portable
        } else {
            flavor
        };
        Self {
            flavor,
            tile_flavor,
        }
    }

    #[cfg(test)]
    pub(super) fn uses_portable_tiles(self) -> bool {
        self.tile_flavor == KernelFlavor::Portable
    }

    pub(super) fn is_scalar(self) -> bool {
        self.flavor == KernelFlavor::Scalar
    }

    pub(super) fn evaluate(self, batch: &SimdPackedBatch) -> (SimdBatchResult, KernelAccounting) {
        let vectorized = self.tile_flavor != KernelFlavor::Scalar
            && batch.active_lanes >= VECTOR_BREAK_EVEN_LANES;
        if !vectorized {
            let mut accounting =
                KernelAccounting::scalar(KernelOperation::OutputPresence, batch.active_lanes);
            accounting.primitive_work = accounting::output_presence(batch.active_lanes);
            return (evaluate_scalar(batch), accounting);
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        let populations = batch.populations.map(must_cast);
        let (result, mut accounting) = match self.tile_flavor {
            #[cfg(target_arch = "x86_64")]
            KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                let (masks, accounting) =
                    avx2::evaluate(&populations, batch.active_mask, batch.active_lanes);
                (assemble_results(batch, masks), accounting)
            }
            #[cfg(target_arch = "aarch64")]
            KernelFlavor::Neon => {
                let (masks, accounting) =
                    neon::evaluate(&populations, batch.active_mask, batch.active_lanes);
                (assemble_results(batch, masks), accounting)
            }
            _ => (
                evaluate_vector(batch),
                KernelAccounting::portable(KernelOperation::OutputPresence, batch.active_lanes),
            ),
        };
        accounting.primitive_work = accounting::output_presence(batch.active_lanes);
        (result, accounting)
    }

    pub(super) fn fingerprints(
        self,
        batch: &FingerprintBatch,
    ) -> ([u64; SIMD_BATCH_LANES], KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(batch.active_lanes) {
            (
                contracts::scalar_fingerprints(batch),
                KernelAccounting::scalar(KernelOperation::Fingerprint, batch.active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::fingerprints(batch)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::fingerprints(batch),
                _ => (
                    contracts::scalar_fingerprints(batch),
                    KernelAccounting::scalar(KernelOperation::Fingerprint, batch.active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::fingerprint(batch.active_lanes);
        (result, accounting)
    }

    pub(super) fn control_matches(
        self,
        control: &[u8; 16],
        tags: &[u8; SIMD_BATCH_LANES],
        active_lanes: usize,
    ) -> ([u16; SIMD_BATCH_LANES], KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(active_lanes) {
            let mut accounting =
                KernelAccounting::portable(KernelOperation::ControlMatch, active_lanes);
            accounting.swar_control_groups = 1;
            (
                contracts::swar_control_matches(control, tags, active_lanes),
                accounting,
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::control_matches(control, tags, active_lanes)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::control_matches(control, tags, active_lanes),
                _ => (
                    contracts::swar_control_matches(control, tags, active_lanes),
                    {
                        let mut accounting =
                            KernelAccounting::portable(KernelOperation::ControlMatch, active_lanes);
                        accounting.swar_control_groups = 1;
                        accounting
                    },
                ),
            }
        };
        accounting.primitive_work = accounting::control_match(active_lanes);
        (result, accounting)
    }

    pub(super) fn compare_d4_prefixes(
        self,
        batch: &D4PrefixBatch,
    ) -> (D4PrefixDecision, KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(batch.active_lanes) {
            (
                contracts::scalar_d4_prefix(batch),
                KernelAccounting::scalar(KernelOperation::D4SemanticPrefix, batch.active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::d4_prefix(batch)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::d4_prefix(batch),
                _ => (
                    contracts::scalar_d4_prefix(batch),
                    KernelAccounting::scalar(KernelOperation::D4SemanticPrefix, batch.active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::d4_prefix(batch);
        (result, accounting)
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn normalize_d4_tiles(self, input: &[u64], output: &mut [d4_tile::TileMinimum]) {
        match self.flavor {
            #[cfg(target_arch = "aarch64")]
            KernelFlavor::Neon if input.len() >= 2 => d4_tile::normalize_neon(input, output),
            _ => d4_tile::normalize_scalar(input, output),
        }
    }

    pub(super) fn construct_d4_candidates(
        self,
        batch: &D4CandidateBatch,
    ) -> (D4CandidateBatchResult, KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(batch.active_lanes) {
            (
                contracts::scalar_d4_candidates(batch),
                KernelAccounting::scalar(KernelOperation::D4Candidate, batch.active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::d4_candidates(batch)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::d4_candidates(batch),
                _ => (
                    contracts::scalar_d4_candidates(batch),
                    KernelAccounting::scalar(KernelOperation::D4Candidate, batch.active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::d4_candidate(batch.active_lanes);
        (result, accounting)
    }

    pub(super) fn aggregate_population(
        self,
        batch: &PopulationBatch,
    ) -> (PopulationBatchResult, KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(batch.active_lanes) {
            (
                contracts::scalar_population(batch),
                KernelAccounting::scalar(KernelOperation::Population, batch.active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::population(batch)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::population(batch),
                _ => (
                    contracts::scalar_population(batch),
                    KernelAccounting::scalar(KernelOperation::Population, batch.active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::population(batch.active_lanes);
        (result, accounting)
    }

    pub(super) fn base_transition(
        self,
        neighborhoods: &[u16; SIMD_BATCH_LANES],
        active_lanes: usize,
    ) -> ([u8; SIMD_BATCH_LANES], KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(active_lanes) {
            (
                scalar_base_transition(neighborhoods, active_lanes),
                KernelAccounting::scalar(KernelOperation::BaseTransition, active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::base_transition(neighborhoods, active_lanes)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::base_transition(neighborhoods, active_lanes),
                _ => (
                    scalar_base_transition(neighborhoods, active_lanes),
                    KernelAccounting::scalar(KernelOperation::BaseTransition, active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::base_transition(active_lanes);
        (result, accounting)
    }

    pub(super) fn dedup(self, batch: &DedupBatch) -> ([u8; SIMD_BATCH_LANES], KernelAccounting) {
        let (result, mut accounting) = if !self.use_native(batch.active_lanes) {
            (
                contracts::scalar_dedup(batch),
                KernelAccounting::scalar(KernelOperation::Dedup, batch.active_lanes),
            )
        } else {
            match self.flavor {
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    avx2::dedup(batch)
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => neon::dedup(batch),
                _ => (
                    contracts::scalar_dedup(batch),
                    KernelAccounting::scalar(KernelOperation::Dedup, batch.active_lanes),
                ),
            }
        };
        accounting.primitive_work = accounting::dedup(batch);
        (result, accounting)
    }

    fn use_native(self, active_lanes: usize) -> bool {
        self.flavor != KernelFlavor::Scalar && active_lanes >= VECTOR_BREAK_EVEN_LANES
    }

    #[cfg(test)]
    pub(super) fn supports_native_d4_prefix(self) -> bool {
        match self.flavor {
            #[cfg(target_arch = "x86_64")]
            KernelFlavor::Avx2 => std::arch::is_x86_feature_detected!("avx2"),
            #[cfg(target_arch = "aarch64")]
            KernelFlavor::Neon => true,
            _ => false,
        }
    }

    #[cfg(test)]
    fn with_flavor(flavor: KernelFlavor) -> Self {
        Self {
            flavor,
            tile_flavor: flavor,
        }
    }
}

fn detect_kernel_flavor() -> KernelFlavor {
    #[cfg(target_arch = "aarch64")]
    {
        KernelFlavor::Neon
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            KernelFlavor::Avx2
        } else {
            KernelFlavor::Scalar
        }
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        KernelFlavor::Scalar
    }
}

fn evaluate_vector(batch: &SimdPackedBatch) -> SimdBatchResult {
    let output_presence = output_presence(batch);
    let output_nonzero_masks = output_presence.map(|population| {
        // Each all-ones comparison lane contributes its sign bit. Lane zero
        // is bit zero regardless of host byte order.
        let empty = population.simd_eq(u64x8::ZERO).to_bitmask();
        !empty.to_le_bytes()[0] & batch.active_mask
    });
    assemble_results(batch, output_nonzero_masks)
}

fn evaluate_scalar(batch: &SimdPackedBatch) -> SimdBatchResult {
    let populations = batch
        .populations
        .map(must_cast::<u64x8, [u64; SIMD_BATCH_LANES]>);
    let mut masks = [0_u8; 4];
    for (lane, _) in populations[0][..batch.active_lanes].iter().enumerate() {
        let lane_bit = 1_u8 << lane;
        masks[0] |= lane_bit
            * u8::from(
                populations[0][lane]
                    | populations[1][lane]
                    | populations[3][lane]
                    | populations[4][lane]
                    != 0,
            );
        masks[1] |= lane_bit
            * u8::from(
                populations[1][lane]
                    | populations[2][lane]
                    | populations[4][lane]
                    | populations[5][lane]
                    != 0,
            );
        masks[2] |= lane_bit
            * u8::from(
                populations[3][lane]
                    | populations[4][lane]
                    | populations[6][lane]
                    | populations[7][lane]
                    != 0,
            );
        masks[3] |= lane_bit
            * u8::from(
                populations[4][lane]
                    | populations[5][lane]
                    | populations[7][lane]
                    | populations[8][lane]
                    != 0,
            );
    }
    assemble_results(batch, masks)
}

fn output_presence(batch: &SimdPackedBatch) -> [u64x8; 4] {
    [
        batch.populations[0] | batch.populations[1] | batch.populations[3] | batch.populations[4],
        batch.populations[1] | batch.populations[2] | batch.populations[4] | batch.populations[5],
        batch.populations[3] | batch.populations[4] | batch.populations[6] | batch.populations[7],
        batch.populations[4] | batch.populations[5] | batch.populations[7] | batch.populations[8],
    ]
}

fn assemble_results(batch: &SimdPackedBatch, masks: [u8; 4]) -> SimdBatchResult {
    let mut lanes = [SimdLaneResult {
        output_nonzero_mask: 0,
    }; SIMD_BATCH_LANES];
    for (lane, result) in lanes[..batch.active_lanes].iter_mut().enumerate() {
        let lane_bit = 1_u8 << lane;
        result.output_nonzero_mask = u8::from((masks[0] & lane_bit) != 0)
            | (u8::from((masks[1] & lane_bit) != 0) << 1)
            | (u8::from((masks[2] & lane_bit) != 0) << 2)
            | (u8::from((masks[3] & lane_bit) != 0) << 3);
    }
    SimdBatchResult { lanes }
}

#[cfg(test)]
mod tests;
