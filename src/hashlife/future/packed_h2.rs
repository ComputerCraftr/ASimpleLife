//! Exact H2 leaf contracts, in 800 inline words and without a BDD or heap.
//!
//! Inputs are two row-major exterior rings around an 8x8 tile. Outputs are
//! tick-0 counts, tick-1 counts, and tick-2 cells, in that order. Each output
//! has its own fixed geometric support, ordered by input index. Truth-table
//! assignments are packed least-significant input first, 64 per word.

use crate::symmetry::D4Symmetry;
use std::cmp::Ordering;

pub(crate) const RING: usize = 36;
pub(crate) const INPUTS: usize = 72;
pub(crate) const OUTPUTS: usize = 136;
pub(crate) const PACKED_WORDS: usize = 800;
const MAX_SUPPORT: usize = 12;
const MAX_WORDS: usize = 64;
const ABSENT: usize = usize::MAX;

#[derive(Clone, Copy)]
struct Output {
    support: [usize; MAX_SUPPORT],
    rank: [usize; INPUTS],
    len: usize,
    offset: usize,
    words: usize,
    planes: usize,
    cells1: u64,
}
const EMPTY_OUTPUT: Output = Output {
    support: [0; MAX_SUPPORT],
    rank: [ABSENT; INPUTS],
    len: 0,
    offset: 0,
    words: 1,
    planes: 1,
    cells1: 0,
};

#[derive(Clone, Copy)]
struct Topology {
    ring: [usize; RING],
    ring_index: [usize; 100],
    ring_cells: [[usize; 3]; RING],
    ring_lens: [usize; RING],
    outputs: [Output; OUTPUTS],
    input_map: [[usize; INPUTS]; 8],
    output_map: [[usize; OUTPUTS]; 8],
    // Source axes in source output order, expressed in destination axes.
    axes: [[[usize; MAX_SUPPORT]; OUTPUTS]; 8],
}

const fn interior(p: usize) -> bool {
    p / 10 > 0 && p / 10 < 9 && (p % 10).wrapping_sub(1) < 8
}
const fn cell(p: usize) -> usize {
    (p / 10 - 1) * 8 + p % 10 - 1
}
const fn point(c: usize) -> usize {
    (c / 8 + 1) * 10 + c % 8 + 1
}
const fn neighbor(p: usize, n: usize) -> usize {
    // A 3x3 neighborhood without the center.
    let i = if n < 4 { n } else { n + 1 };
    (p / 10 + i / 3 - 1) * 10 + p % 10 + i % 3 - 1
}
const fn transform(p: usize, symmetry: usize) -> usize {
    let mut x = p % 10;
    let mut y = p / 10;
    if symmetry >= 4 {
        x = 9 - x;
    }
    let mut i = 0;
    while i < symmetry % 4 {
        let old = x;
        x = 9 - y;
        y = old;
        i += 1;
    }
    y * 10 + x
}

const fn topology() -> Topology {
    let mut t = Topology {
        ring: [0; RING],
        ring_index: [ABSENT; 100],
        ring_cells: [[0; 3]; RING],
        ring_lens: [0; RING],
        outputs: [EMPTY_OUTPUT; OUTPUTS],
        input_map: [[0; INPUTS]; 8],
        output_map: [[0; OUTPUTS]; 8],
        axes: [[[0; MAX_SUPPORT]; OUTPUTS]; 8],
    };
    let mut p = 0;
    let mut r = 0;
    while p < 100 {
        if !interior(p) {
            t.ring[r] = p;
            t.ring_index[p] = r;
            r += 1;
        }
        p += 1;
    }
    r = 0;
    while r < RING {
        let mut c = 0;
        while c < 64 {
            let q = point(c);
            let rp = t.ring[r];
            if (q % 10).abs_diff(rp % 10) <= 1 && (q / 10).abs_diff(rp / 10) <= 1 {
                t.ring_cells[r][t.ring_lens[r]] = c;
                t.ring_lens[r] += 1;
            }
            c += 1;
        }
        r += 1;
    }
    let mut o = 0;
    let mut offset = 0;
    while o < OUTPUTS {
        let mut out = EMPTY_OUTPUT;
        let mut used = [false; INPUTS];
        if o < 72 {
            out.planes = 2;
            if o >= RING {
                let r = o % RING;
                let mut n = 0;
                while n < t.ring_lens[r] {
                    out.cells1 |= 1 << t.ring_cells[r][n];
                    n += 1;
                }
            }
        } else {
            let p = point(o - 72);
            out.cells1 |= 1 << cell(p);
            let mut n = 0;
            while n < 8 {
                let q = neighbor(p, n);
                if interior(q) {
                    out.cells1 |= 1 << cell(q);
                } else {
                    used[RING + t.ring_index[q]] = true;
                }
                n += 1;
            }
        }
        let mut c = 0;
        while c < 64 {
            if out.cells1 & (1 << c) != 0 {
                let mut n = 0;
                while n < 8 {
                    let q = neighbor(point(c), n);
                    if !interior(q) {
                        used[t.ring_index[q]] = true;
                    }
                    n += 1;
                }
            }
            c += 1;
        }
        let mut i = 0;
        while i < INPUTS {
            if used[i] {
                assert!(out.len < MAX_SUPPORT);
                out.support[out.len] = i;
                out.rank[i] = out.len;
                out.len += 1;
            }
            i += 1;
        }
        out.words = if out.len > 6 { 1 << (out.len - 6) } else { 1 };
        out.offset = offset;
        offset += out.words * out.planes;
        t.outputs[o] = out;
        if o == 35 {
            assert!(offset == 72);
        }
        if o == 71 {
            assert!(offset == 160);
        }
        o += 1;
    }
    assert!(offset == PACKED_WORDS);
    let mut s = 0;
    while s < 8 {
        let mut i = 0;
        while i < INPUTS {
            t.input_map[s][i] = i / RING * RING + t.ring_index[transform(t.ring[i % RING], s)];
            i += 1;
        }
        o = 0;
        while o < OUTPUTS {
            let target = if o < 72 {
                t.input_map[s][o]
            } else {
                72 + cell(transform(point(o - 72), s))
            };
            t.output_map[s][o] = target;
            let mut axis = 0;
            while axis < t.outputs[o].len {
                let mapped = t.input_map[s][t.outputs[o].support[axis]];
                let rank = t.outputs[target].rank[mapped];
                assert!(rank != ABSENT);
                t.axes[s][o][axis] = rank;
                axis += 1;
            }
            assert!(t.outputs[o].len == t.outputs[target].len);
            o += 1;
        }
        s += 1;
    }
    t
}
static TOPOLOGY: Topology = topology();

// `transform_square` applies the inverse coordinate transform to a point.
fn action_index(s: D4Symmetry) -> usize {
    match s {
        D4Symmetry::Identity => 0,
        D4Symmetry::Rotate90 => 3,
        D4Symmetry::Rotate180 => 2,
        D4Symmetry::Rotate270 => 1,
        D4Symmetry::MirrorX => 4,
        D4Symmetry::MirrorXRotate90 => 5,
        D4Symmetry::MirrorXRotate180 => 6,
        D4Symmetry::MirrorXRotate270 => 7,
    }
}
#[cfg(test)]
pub(crate) fn map_input(s: D4Symmetry, index: usize) -> Option<usize> {
    TOPOLOGY.input_map[action_index(s)].get(index).copied()
}
#[cfg(test)]
pub(crate) fn map_output(s: D4Symmetry, index: usize) -> Option<usize> {
    TOPOLOGY.output_map[action_index(s)].get(index).copied()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
/// Conservative charged work units, not a count of machine instructions.
pub(crate) struct Work {
    pub word_ops: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    pub contract_bytes: usize,
    pub topology_bytes: usize,
    pub scratch_bytes: usize,
    pub build_work: u64,
    pub canonical_work: u64,
    pub compare_work: u64,
    pub materialize_work: u64,
}
// Work units count Boolean primitive operations and packed-word moves. The
// bounds also allow for fixed loop/control and metadata work per output.
pub(crate) const fn bounds() -> Bounds {
    Bounds {
        contract_bytes: PACKED_WORDS * 8,
        topology_bytes: std::mem::size_of::<Topology>(),
        scratch_bytes: 16 * 1024,
        build_work: 2_000_000,
        canonical_work: 12_000_000,
        compare_work: 400_000,
        materialize_work: 200_000,
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Error {
    WorkLimit,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Canonical {
    pub symmetry: D4Symmetry,
    pub aliases: u8,
    pub stabilizer: u8,
    pub work: Work,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PackedH2 {
    words: [u64; PACKED_WORDS],
}

const VARS: [u64; 6] = [
    0xaaaaaaaaaaaaaaaa,
    0xcccccccccccccccc,
    0xf0f0f0f0f0f0f0f0,
    0xff00ff00ff00ff00,
    0xffff0000ffff0000,
    0xffffffff00000000,
];
fn variable(out: &Output, input: usize, word: usize) -> u64 {
    let rank = out.rank[input];
    debug_assert!(rank != ABSENT);
    if rank < 6 {
        VARS[rank]
    } else if word & (1 << (rank - 6)) != 0 {
        !0
    } else {
        0
    }
}
fn initial(bits: u64, c: usize) -> u64 {
    if bits & (1 << c) != 0 { !0 } else { 0 }
}

// Ripple-add eight Boolean planes; the rule is (count == 3) | (alive & count == 2).
fn life(alive: u64, neighbors: &[u64; 8]) -> u64 {
    let (mut a, mut b, mut c, mut d) = (0, 0, 0, 0);
    for &v in neighbors {
        let carry1 = a & v;
        a ^= v;
        let carry2 = b & carry1;
        b ^= carry1;
        let carry3 = c & carry2;
        c ^= carry2;
        d ^= carry3;
    }
    !d & !c & b & (a | alive)
}
fn tick1(bits: u64, c: usize, out: &Output, word: usize) -> u64 {
    let p = point(c);
    let mut ns = [0; 8];
    for (n, value) in ns.iter_mut().enumerate() {
        let q = neighbor(p, n);
        *value = if interior(q) {
            initial(bits, cell(q))
        } else {
            variable(out, TOPOLOGY.ring_index[q], word)
        };
    }
    life(initial(bits, c), &ns)
}
fn count_planes(values: &[u64; 3]) -> (u64, u64) {
    let a = values[0] ^ values[1];
    (a ^ values[2], (values[0] & values[1]) | (a & values[2]))
}

impl PackedH2 {
    pub(crate) fn words(&self) -> &[u64; PACKED_WORDS] {
        &self.words
    }

    /// Materialize one selected frame. No rotated contracts are cached.
    #[cfg(test)]
    pub(crate) fn canonical_packed(&self, frame: D4Symmetry) -> Self {
        let mut work = Work::default();
        self.materialize(frame, &mut work)
    }

    pub(crate) fn canonical_packed_metered(
        &self,
        frame: D4Symmetry,
        max_work: u64,
    ) -> Result<(Self, Work), Error> {
        if max_work < bounds().materialize_work {
            return Err(Error::WorkLimit);
        }
        let mut work = Work::default();
        let packed = self.materialize(frame, &mut work);
        Ok((packed, work))
    }

    fn materialize(&self, frame: D4Symmetry, work: &mut Work) -> Self {
        let mut packed = Self::new();
        let mut buffer = [0; MAX_WORDS];
        for target in 0..OUTPUTS {
            let out = &TOPOLOGY.outputs[target];
            for plane in 0..out.planes {
                let count = self.view_plane(frame, target, plane, &mut buffer, work);
                let offset = out.offset + plane * out.words;
                packed.words[offset..offset + count].copy_from_slice(&buffer[..count]);
                work.word_ops += 64;
            }
        }
        packed
    }

    pub(crate) const fn new() -> Self {
        Self {
            words: [0; PACKED_WORDS],
        }
    }
    pub(crate) fn build(&mut self, bits: u64, max_work: u64) -> Result<Work, Error> {
        if max_work < bounds().build_work {
            return Err(Error::WorkLimit);
        }
        let mut work = Work::default();
        for (o, out) in TOPOLOGY.outputs.iter().enumerate() {
            for word in 0..out.words {
                let mut cells = [0; 64];
                for (c, value) in cells.iter_mut().enumerate() {
                    if out.cells1 & (1 << c) != 0 {
                        *value = tick1(bits, c, out, word);
                        work.word_ops += 128;
                    }
                }
                if o < 72 {
                    let r = o % RING;
                    let mut values = [0; 3];
                    for (n, value) in values.iter_mut().enumerate().take(TOPOLOGY.ring_lens[r]) {
                        let c = TOPOLOGY.ring_cells[r][n];
                        *value = if o < RING { initial(bits, c) } else { cells[c] };
                    }
                    let (low, high) = count_planes(&values);
                    self.words[out.offset + word] = low;
                    self.words[out.offset + out.words + word] = high;
                } else {
                    let p = point(o - 72);
                    let mut ns = [0; 8];
                    for (n, value) in ns.iter_mut().enumerate() {
                        let q = neighbor(p, n);
                        *value = if interior(q) {
                            cells[cell(q)]
                        } else {
                            variable(out, RING + TOPOLOGY.ring_index[q], word)
                        };
                    }
                    self.words[out.offset + word] = life(cells[o - 72], &ns);
                }
                work.word_ops += 128;
            }
        }
        Ok(work)
    }
    #[cfg(test)]
    pub(crate) fn evaluate(&self, inputs: &[bool; INPUTS]) -> [u8; OUTPUTS] {
        std::array::from_fn(|o| {
            let out = &TOPOLOGY.outputs[o];
            let mut row = 0;
            for i in 0..out.len {
                row |= usize::from(inputs[out.support[i]]) << i;
            }
            let low = (self.words[out.offset + row / 64] >> (row % 64)) & 1;
            let high = if out.planes == 2 {
                (self.words[out.offset + out.words + row / 64] >> (row % 64)) & 1
            } else {
                0
            };
            // Both planes are single bits.
            u8::from(low != 0) | (u8::from(high != 0) << 1)
        })
    }
}

fn axis_swap(words: &mut [u64; MAX_WORDS], count: usize, a: usize, b: usize, work: &mut Work) {
    // Charge for the full scan even when only some word pairs are exchanged.
    work.word_ops += 4 * u64::try_from(count).unwrap_or(64);
    let (a, b) = if a < b { (a, b) } else { (b, a) };
    if b < 6 {
        let shift = (1 << b) - (1 << a);
        let mask = !VARS[a] & VARS[b];
        for word in &mut words[..count] {
            let x = *word;
            *word = (x & !(mask | (mask >> shift)))
                | ((x & mask) >> shift)
                | ((x & (mask >> shift)) << shift);
            work.word_ops += 8;
        }
    } else if a < 6 {
        let high_bit = 1 << (b - 6);
        let shift = 1 << a;
        let mask = VARS[a];
        for i in 0..count {
            if i & high_bit == 0 {
                let j = i | high_bit;
                let x = words[i];
                let y = words[j];
                words[i] = (x & !mask) | ((y & !mask) << shift);
                words[j] = (y & mask) | ((x & mask) >> shift);
                work.word_ops += 8;
            }
        }
    } else {
        let x = 1 << (a - 6);
        let y = 1 << (b - 6);
        for i in 0..count {
            if i & x == 0 && i & y != 0 {
                words.swap(i, i ^ x ^ y);
                work.word_ops += 4;
            }
        }
    }
}

impl PackedH2 {
    fn view_plane(
        &self,
        symmetry: D4Symmetry,
        target: usize,
        plane: usize,
        buffer: &mut [u64; MAX_WORDS],
        work: &mut Work,
    ) -> usize {
        let inverse = action_index(symmetry.inverse());
        let source = TOPOLOGY.output_map[inverse][target];
        let out = &TOPOLOGY.outputs[source];
        buffer[..out.words].copy_from_slice(
            &self.words[out.offset + plane * out.words..out.offset + (plane + 1) * out.words],
        );
        work.word_ops += 64;
        let mut axes = TOPOLOGY.axes[action_index(symmetry)][source];
        for i in 0..out.len {
            while axes[i] != i {
                let j = axes[i];
                axis_swap(buffer, out.words, i, j, work);
                axes.swap(i, j);
            }
        }
        out.words
    }
    fn compare_inner(
        &self,
        other: &Self,
        a: D4Symmetry,
        b: D4Symmetry,
        work: &mut Work,
    ) -> Ordering {
        let mut left = [0; MAX_WORDS];
        let mut right = [0; MAX_WORDS];
        for target in 0..OUTPUTS {
            for plane in 0..TOPOLOGY.outputs[target].planes {
                let count = self.view_plane(a, target, plane, &mut left, work);
                other.view_plane(b, target, plane, &mut right, work);
                for i in 0..count {
                    work.word_ops += 1;
                    let order = left[i].cmp(&right[i]);
                    if order != Ordering::Equal {
                        return order;
                    }
                }
            }
        }
        Ordering::Equal
    }
    pub(crate) fn compare(
        &self,
        other: &Self,
        a: D4Symmetry,
        b: D4Symmetry,
        max_work: u64,
    ) -> Result<(Ordering, Work), Error> {
        if max_work < bounds().compare_work {
            return Err(Error::WorkLimit);
        }
        let mut work = Work::default();
        let order = self.compare_inner(other, a, b, &mut work);
        Ok((order, work))
    }
    /// Use `canonical_packed` and the repository's `hash_words` when a hash is
    /// needed; equality must still be checked against the packed words.
    /// Both bitsets use `D4Symmetry::ALL`: stabilizers preserve the input
    /// frame, and aliases produce the same minimum view as `symmetry`.
    pub(crate) fn canonical(&self, max_work: u64) -> Result<Canonical, Error> {
        if max_work < bounds().canonical_work {
            return Err(Error::WorkLimit);
        }
        let mut work = Work::default();
        let mut best = D4Symmetry::Identity;
        let mut stabilizer = 1u8;
        for (i, s) in D4Symmetry::ALL.into_iter().enumerate().skip(1) {
            if self.compare_inner(self, s, D4Symmetry::Identity, &mut work) == Ordering::Equal {
                stabilizer |= 1 << i;
            }
            if self.compare_inner(self, s, best, &mut work) == Ordering::Less {
                best = s;
            }
        }
        let mut aliases = 0u8;
        for (i, s) in D4Symmetry::ALL.into_iter().enumerate() {
            if self.compare_inner(self, s, best, &mut work) == Ordering::Equal {
                aliases |= 1 << i;
            }
        }
        Ok(Canonical {
            symmetry: best,
            aliases,
            stabilizer,
            work,
        })
    }
}

#[cfg(test)]
#[path = "packed_h2/tests.rs"]
mod tests;
