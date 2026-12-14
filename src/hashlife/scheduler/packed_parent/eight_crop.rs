//! A level-five cache miss with the maximum legal horizon. Only the center
//! 16×16 can be observed after eight ticks, so no exterior bits are needed.
#[cfg(not(feature = "authoritative-d4"))]
use super::tile_node;
#[cfg(feature = "authoritative-d4")]
use super::tile_nodes_8x8;
use super::{HashLifeEngine, NodeId};

// For each column, return the low bit and the carry of a three-bit sum.
#[inline]
fn triple(a: u32, b: u32, c: u32) -> (u32, u32) {
    let pair = a ^ b;
    (pair ^ c, (a & b) | (pair & c))
}

#[inline]
fn next_row(north: u32, center: u32, south: u32) -> u32 {
    let (n, n2) = triple(north << 1, north, north >> 1);
    let (s, s2) = triple(south << 1, south, south >> 1);
    let west = center << 1;
    let east = center >> 1;
    let (ones, carry) = triple(n, s, west ^ east);
    let horizontal = west & east;
    // Exactly one of the four carries means a total of two or three.
    let twos = (n2 ^ s2 ^ horizontal ^ carry) & !(n2 & s2) & !(horizontal & carry);
    twos & (ones | center)
}

fn crop(words: [u64; 16]) -> [u64; 4] {
    let mut rows = [0u32; 34];
    for (ty, tiles) in words.as_chunks::<4>().0.iter().enumerate() {
        let [a, b, c, d] = std::array::from_fn(|i| tiles[i].to_le_bytes());
        for y in 0..8 {
            rows[1 + 8 * ty + y] = u32::from_le_bytes([a[y], b[y], c[y], d[y]]);
        }
    }
    // Both buffers have a dead guard row above and below the live rows.
    let mut scratch = [0u32; 34];
    for _ in 0..4 {
        for i in 1..33 {
            scratch[i] = next_row(rows[i - 1], rows[i], rows[i + 1]);
        }
        for i in 1..33 {
            rows[i] = next_row(scratch[i - 1], scratch[i], scratch[i + 1]);
        }
    }
    std::array::from_fn(|q| {
        u64::from_le_bytes(std::array::from_fn(|y| {
            rows[9 + 8 * (q / 2) + y].to_le_bytes()[1 + q % 2]
        }))
    })
}

#[cfg(test)]
thread_local! {
    pub(in crate::hashlife::scheduler) static CROPS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl HashLifeEngine {
    pub(super) fn packed_eight_crop(&mut self, node: NodeId) -> NodeId {
        if self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        #[cfg(test)]
        CROPS.set(CROPS.get() + 1);
        let output = crop(self.packed_level_five_words(node));
        #[cfg(any(test, feature = "future-memory-audit"))]
        {
            self.stats.scheduler.frames.eight_tick_crops += 1;
        }
        let mut children = [self.dead_leaf; 4];
        #[cfg(feature = "authoritative-d4")]
        tile_nodes_8x8(self, &output, &mut children);
        #[cfg(not(feature = "authoritative-d4"))]
        for (child, bits) in children.iter_mut().zip(output) {
            *child = tile_node(self, bits, 8);
            if self.allocation_failed() {
                return self.dead_leaf;
            }
        }
        if self.allocation_failed() || self.poll_advance_cancellation() {
            return self.dead_leaf;
        }
        self.join(children[0], children[1], children[2], children[3])
    }
}

#[cfg(test)]
mod tests {
    use super::super::separator_candidate;
    use super::{crop, next_row};
    use crate::RequiredExt;

    #[test]
    fn every_neighbourhood_matches_life_at_each_interior_column() {
        for bits in 0u32..512 {
            let count = (bits & !16).count_ones();
            let expected = count == 3 || (count == 2 && bits & 16 != 0);
            for shift in 0..30 {
                let rows = [0, 3, 6].map(|offset| ((bits >> offset) & 7) << shift);
                assert_eq!(
                    next_row(rows[0], rows[1], rows[2]) & (2 << shift) != 0,
                    expected
                );
            }
        }
    }

    #[test]
    fn independent_thirteen_four_tick_windows_match_the_whole_crop() {
        let mut seed = 0xd650_3fee_fa53_9ef1_u64;
        for _ in 0..512 {
            let input: [u64; 16] = std::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            });
            let window = |src: &[u64], step: usize, i: usize| {
                let start = i / (step - 1) * step + i % (step - 1);
                separator_candidate::four_tick_center([
                    src[start],
                    src[start + 1],
                    src[start + step],
                    src[start + step + 1],
                ])
                .or_invariant("legal window")
            };
            let mid: [u64; 9] = std::array::from_fn(|i| window(&input, 4, i));
            let expected = std::array::from_fn(|i| window(&mid, 3, i));
            assert_eq!(crop(input), expected);
        }
    }
}
