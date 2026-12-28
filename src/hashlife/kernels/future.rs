#[cfg(any(test, feature = "experimental-future"))]
use super::{KernelFlavor, KernelSet, VECTOR_BREAK_EVEN_LANES};
#[cfg(any(test, feature = "experimental-future"))]
use crate::hashlife::work::PrimitiveWorkV1;

const BORDER: u64 = 0xff81_8181_8181_81ff;
const INTERIOR: u64 = 0x007e_7e7e_7e7e_7e00;

/// Scalar-equivalent circuit cost per active tile, excluding batch dispatch,
/// inactive output initialization, and temporary SIMD packing/scattering.
/// Eight shifts are arithmetic; Boolean work is 2 + 8*9 + 5 + 4.
#[cfg(any(test, feature = "experimental-future"))]
pub(in crate::hashlife) const H1_LANE_WORK: PrimitiveWorkV1 = PrimitiveWorkV1 {
    logical_scalar_arithmetic: 8,
    logical_boolean: 83,
    logical_compare: 0,
    word_load_64: 1,
    word_store_64: 5,
    control_byte_compare: 0,
    init_word: 0,
    copy_word: 0,
};

/// Row-major masks: border state, three little-endian saturated neighbor-count
/// planes on the border, and the next state of the strict interior.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hashlife) struct H1Signature {
    pub(in crate::hashlife) outer: u64,
    pub(in crate::hashlife) counts: [u64; 3],
    pub(in crate::hashlife) interior: u64,
}

/// Active lanes actually evaluated by each implementation.
#[cfg(any(test, feature = "experimental-future"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::hashlife) struct H1Work {
    pub(in crate::hashlife) scalar_lanes: usize,
    pub(in crate::hashlife) portable_vector_lanes: usize,
    pub(in crate::hashlife) native_avx2_lanes: usize,
    pub(in crate::hashlife) native_neon_lanes: usize,
    pub(in crate::hashlife) native_vector_groups: usize,
    pub(in crate::hashlife) primitive_work: PrimitiveWorkV1,
}

pub(in crate::hashlife) fn scalar_h1(bits: u64) -> H1Signature {
    let left = (bits << 1) & 0xfefe_fefe_fefe_fefe;
    let right = (bits >> 1) & 0x7f7f_7f7f_7f7f_7f7f;
    let neighbors = [
        left,
        right,
        bits << 8,
        bits >> 8,
        left << 8,
        left >> 8,
        right << 8,
        right >> 8,
    ];
    let (mut a, mut b, mut c) = (0_u64, 0_u64, 0_u64);
    for n in neighbors {
        let carry = a & n;
        a ^= n;
        let carry2 = b & carry;
        b ^= carry;
        c |= carry2;
        a &= !c;
        b &= !c;
    }
    H1Signature {
        outer: bits & BORDER,
        counts: [a & BORDER, b & BORDER, c & BORDER],
        interior: INTERIOR & ((!c & b) & (a | bits)),
    }
}

#[cfg(any(test, feature = "experimental-future"))]
impl KernelSet {
    /// Computes at most eight lanes. Panics if `active` exceeds eight.
    pub(in crate::hashlife) fn future_h1(
        &self,
        tiles: &[u64; 8],
        active: usize,
    ) -> ([H1Signature; 8], H1Work) {
        assert!(active <= 8, "H1 active lanes exceed batch capacity");
        let lanes = active as u128;
        let primitive_work = PrimitiveWorkV1 {
            logical_scalar_arithmetic: H1_LANE_WORK.logical_scalar_arithmetic * lanes,
            logical_boolean: H1_LANE_WORK.logical_boolean * lanes,
            word_load_64: H1_LANE_WORK.word_load_64 * lanes,
            word_store_64: H1_LANE_WORK.word_store_64 * lanes,
            ..PrimitiveWorkV1::default()
        };
        if active >= VECTOR_BREAK_EVEN_LANES {
            match self.tile_flavor {
                KernelFlavor::Portable => {
                    return (
                        portable_h1(tiles, active),
                        H1Work {
                            portable_vector_lanes: active,
                            primitive_work,
                            ..H1Work::default()
                        },
                    );
                }
                #[cfg(target_arch = "x86_64")]
                KernelFlavor::Avx2 if std::arch::is_x86_feature_detected!("avx2") => {
                    return (
                        super::avx2::future_h1(tiles, active),
                        H1Work {
                            native_avx2_lanes: active,
                            native_vector_groups: active.div_ceil(4),
                            primitive_work,
                            ..H1Work::default()
                        },
                    );
                }
                #[cfg(target_arch = "aarch64")]
                KernelFlavor::Neon => {
                    return (
                        super::neon::future_h1(tiles, active),
                        H1Work {
                            native_neon_lanes: active,
                            native_vector_groups: active.div_ceil(2),
                            primitive_work,
                            ..H1Work::default()
                        },
                    );
                }
                _ => {}
            }
        }
        let mut result = [H1Signature::default(); 8];
        for (out, &tile) in result.iter_mut().zip(tiles).take(active) {
            *out = scalar_h1(tile);
        }
        (
            result,
            H1Work {
                scalar_lanes: active,
                primitive_work,
                ..H1Work::default()
            },
        )
    }
}

// The same bit-sliced circuit as the native backends, using wide's safe,
// target-dependent representation. The compiler may lower this to scalar lanes.
#[cfg(any(test, feature = "experimental-future"))]
fn portable_h1(tiles: &[u64; 8], active: usize) -> [H1Signature; 8] {
    use wide::u64x8;
    fn and(a: u64x8, b: u64x8) -> u64x8 {
        a & b
    }
    fn or(a: u64x8, b: u64x8) -> u64x8 {
        a | b
    }
    fn xor(a: u64x8, b: u64x8) -> u64x8 {
        a ^ b
    }
    fn andnot(a: u64x8, b: u64x8) -> u64x8 {
        !a & b
    }
    fn shl<const N: u32>(a: u64x8) -> u64x8 {
        a << N
    }
    fn shr<const N: u32>(a: u64x8) -> u64x8 {
        a >> N
    }
    let planes = h1_vectors!(
        u64x8::from_array(*tiles),
        u64x8::ZERO,
        u64x8::splat(BORDER),
        u64x8::splat(0xfefe_fefe_fefe_fefe),
        u64x8::splat(0x7f7f_7f7f_7f7f_7f7f),
        and,
        or,
        xor,
        andnot,
        shl,
        shr
    )
    .map(u64x8::to_array);
    let mut result = [H1Signature::default(); 8];
    for lane in 0..active {
        result[lane] = H1Signature {
            outer: planes[0][lane],
            counts: [planes[1][lane], planes[2][lane], planes[3][lane]],
            interior: planes[4][lane],
        };
    }
    result
}

#[cfg(test)]
mod tests {
    use super::{H1Signature, KernelFlavor, KernelSet, PrimitiveWorkV1, scalar_h1};

    fn reference(bits: u64) -> H1Signature {
        let mut result = H1Signature::default();
        for y in 0..8_usize {
            for x in 0..8_usize {
                let bit = 1_u64 << (y * 8 + x);
                let neighbors = (0..64)
                    .filter(|&i| {
                        let (nx, ny) = (i % 8, i / 8);
                        (nx != x || ny != y)
                            && nx.abs_diff(x) <= 1
                            && ny.abs_diff(y) <= 1
                            && bits & (1_u64 << i) != 0
                    })
                    .count();
                if x == 0 || x == 7 || y == 0 || y == 7 {
                    result.outer |= bits & bit;
                    let count = neighbors.min(4);
                    for (plane, bits) in result.counts.iter_mut().enumerate() {
                        *bits |= u64::from((count >> plane) & 1 != 0) * bit;
                    }
                } else if neighbors == 3 || (neighbors == 2 && bits & bit != 0) {
                    result.interior |= bit;
                }
            }
        }
        result
    }

    #[test]
    fn exhaustive_local_rules_at_every_coordinate() {
        for y in 0..8_i32 {
            for x in 0..8_i32 {
                let mut tiles = [0; 8];
                let mut expected = [H1Signature::default(); 8];
                for pattern in 0_u16..512 {
                    let mut bits = 0_u64;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            let (nx, ny) = (x + dx, y + dy);
                            let p = (dy + 1) * 3 + dx + 1;
                            if (0..8).contains(&nx)
                                && (0..8).contains(&ny)
                                && pattern & (1 << p) != 0
                            {
                                bits |= 1_u64 << (ny * 8 + nx);
                            }
                        }
                    }
                    let lane = usize::from(pattern % 8);
                    tiles[lane] = bits;
                    expected[lane] = reference(bits);
                    assert_eq!(
                        scalar_h1(bits),
                        expected[lane],
                        "x={x} y={y} pattern={pattern}"
                    );
                    if lane == 7 {
                        assert_eq!(
                            KernelSet::selected().future_h1(&tiles, 8).0,
                            expected,
                            "x={x} y={y} pattern={pattern}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn batches_match_reference_and_account_for_real_dispatch() {
        let scalar = KernelSet::with_flavor(KernelFlavor::Scalar);
        let selected = *KernelSet::selected();
        let mut seed = 0x1234_5678_9abc_def0_u64;
        for iteration in 0..128 {
            let mut tiles = [0; 8];
            for tile in &mut tiles {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *tile = seed;
            }
            if iteration == 0 {
                tiles = [
                    0,
                    u64::MAX,
                    1,
                    1 << 63,
                    0xff,
                    0x0101_0101_0101_0101,
                    0xaaaa_aaaa_aaaa_aaaa,
                    0x5555_5555_5555_5555,
                ];
            }
            for active in 0..=8 {
                for kernel in [
                    scalar,
                    selected,
                    KernelSet::with_flavor(KernelFlavor::Portable),
                ] {
                    let (actual, work) = kernel.future_h1(&tiles, active);
                    let lanes = active as u128;
                    assert_eq!(
                        work.primitive_work,
                        PrimitiveWorkV1 {
                            logical_scalar_arithmetic: 8 * lanes,
                            logical_boolean: 83 * lanes,
                            word_load_64: lanes,
                            word_store_64: 5 * lanes,
                            ..PrimitiveWorkV1::default()
                        }
                    );
                    for lane in 0..8 {
                        assert_eq!(
                            actual[lane],
                            if lane < active {
                                reference(tiles[lane])
                            } else {
                                H1Signature::default()
                            }
                        );
                    }
                    assert_eq!(
                        work.scalar_lanes
                            + work.portable_vector_lanes
                            + work.native_avx2_lanes
                            + work.native_neon_lanes,
                        active
                    );
                    if active < 4 || matches!(kernel.tile_flavor, KernelFlavor::Scalar) {
                        assert_eq!(work.scalar_lanes, active);
                    } else {
                        if matches!(kernel.tile_flavor, KernelFlavor::Portable) {
                            assert_eq!(work.portable_vector_lanes, active);
                        }
                        #[cfg(target_arch = "x86_64")]
                        if matches!(kernel.tile_flavor, KernelFlavor::Avx2)
                            && std::arch::is_x86_feature_detected!("avx2")
                        {
                            assert_eq!(work.native_avx2_lanes, active);
                        }
                        #[cfg(target_arch = "aarch64")]
                        if matches!(kernel.tile_flavor, KernelFlavor::Neon) {
                            assert_eq!(work.native_neon_lanes, active);
                        }
                    }
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "H1 active lanes exceed batch capacity")]
    fn rejects_excess_lanes() {
        KernelSet::selected().future_h1(&[0; 8], 9);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_native_entry_is_exercised_when_available() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            eprintln!("AVX2 unavailable; native-entry test skipped");
            return;
        }
        let tiles = [
            0,
            u64::MAX,
            1,
            1 << 63,
            0xff,
            0x0101_0101_0101_0101,
            0xaaaa_aaaa_aaaa_aaaa,
            0x5555_5555_5555_5555,
        ];
        for active in 4..=8 {
            let (actual, work) =
                KernelSet::with_flavor(KernelFlavor::Avx2).future_h1(&tiles, active);
            assert_eq!(work.native_avx2_lanes, active);
            assert_eq!(work.native_vector_groups, active.div_ceil(4));
            for lane in 0..active {
                assert_eq!(actual[lane], reference(tiles[lane]));
            }
            for signature in &actual[active..] {
                assert_eq!(*signature, H1Signature::default());
            }
        }
    }
    #[test]
    #[ignore = "non-release benchmark: paired H1 packed tile kernels"]
    fn benchmark_portable_and_scalar_h1_tiles() {
        use std::hint::black_box;
        use std::time::Instant;
        let mut batches = [[0_u64; 8]; 32];
        let mut seed = 0x1248_71a3_7325_abcd_u64;
        for tile in batches.iter_mut().flatten() {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *tile = seed;
        }
        let flavors = [
            KernelFlavor::Scalar,
            KernelFlavor::Portable,
            KernelSet::selected().flavor,
        ];
        let expected = batches.map(|tiles| {
            KernelSet::with_flavor(KernelFlavor::Scalar)
                .future_h1(&tiles, 8)
                .0
        });
        for trial in 0..4 {
            for offset in 0..flavors.len() {
                let flavor = flavors[(offset + trial) % flavors.len()];
                let kernel = KernelSet::with_flavor(flavor);
                let start = Instant::now();
                for repeat in 0..4096 {
                    let index = repeat % batches.len();
                    let active = 4 + repeat % 5;
                    let actual = kernel.future_h1(black_box(&batches[index]), active).0;
                    assert_eq!(&actual[..active], &expected[index][..active]);
                    assert!(
                        actual[active..]
                            .iter()
                            .all(|lane| *lane == H1Signature::default())
                    );
                    black_box(actual);
                }
                if trial != 0 {
                    eprintln!("{flavor:?}: {:?}", start.elapsed());
                }
            }
        }
    }
}
