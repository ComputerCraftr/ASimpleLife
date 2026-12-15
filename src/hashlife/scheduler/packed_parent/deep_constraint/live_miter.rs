//! Bounded full 4×4-to-2×2 Life miter over four shared physical corners.
use super::compact_miter::{Builder, Gate, Scope};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Signal {
    Constant(bool),
    Gate(u16),
}

pub(in crate::hashlife) struct Circuit {
    pub(in crate::hashlife) graph: Builder,
}
impl Circuit {
    fn gate(&mut self, gate: Gate) -> Option<Signal> {
        self.graph.push(gate).map(Signal::Gate)
    }
    fn not(&mut self, x: Signal) -> Option<Signal> {
        match x {
            Signal::Constant(v) => Some(Signal::Constant(!v)),
            Signal::Gate(x) => self.gate(Gate::Not(x)),
        }
    }
    fn and(&mut self, a: Signal, b: Signal) -> Option<Signal> {
        match (a, b) {
            (Signal::Constant(false), _) | (_, Signal::Constant(false)) => {
                Some(Signal::Constant(false))
            }
            (Signal::Constant(true), other) | (other, Signal::Constant(true)) => Some(other),
            (Signal::Gate(a), Signal::Gate(b)) if a == b => Some(Signal::Gate(a)),
            (Signal::Gate(a), Signal::Gate(b)) => self.gate(Gate::And(a, b)),
        }
    }
    fn xor(&mut self, a: Signal, b: Signal) -> Option<Signal> {
        match (a, b) {
            (Signal::Constant(false), other) | (other, Signal::Constant(false)) => Some(other),
            (Signal::Constant(true), other) | (other, Signal::Constant(true)) => self.not(other),
            (Signal::Gate(a), Signal::Gate(b)) if a == b => Some(Signal::Constant(false)),
            (Signal::Gate(a), Signal::Gate(b)) => self.gate(Gate::Xor(a, b)),
        }
    }
    fn or(&mut self, a: Signal, b: Signal) -> Option<Signal> {
        let xor = self.xor(a, b)?;
        let and = self.and(a, b)?;
        self.xor(xor, and)
    }
    fn id(&mut self, value: Signal) -> Option<u16> {
        match value {
            Signal::Constant(v) => self.graph.push(Gate::Const(v)),
            Signal::Gate(id) => Some(id),
        }
    }
    fn next(&mut self, center: Signal, neighbours: [Signal; 8]) -> Option<Signal> {
        let mut count = [Signal::Constant(false); 4];
        for neighbour in neighbours {
            let mut carry = neighbour;
            for bit in &mut count {
                let next = self.and(*bit, carry)?;
                *bit = self.xor(*bit, carry)?;
                carry = next;
            }
        }
        let not_four = self.not(count[2])?;
        let not_eight = self.not(count[3])?;
        let eligible = self.and(count[1], not_four)?;
        let eligible = self.and(eligible, not_eight)?;
        let one_or_center = self.or(count[0], center)?;
        self.and(eligible, one_or_center)
    }
}

/// The two physical tiles share their four corner variables. Any `None`
/// means the graph is invalid or exceeds capacity and must use exact fallback.
pub(in crate::hashlife) fn encode(a: u16, b: u16) -> Option<(Circuit, u16)> {
    const CORNERS: [usize; 4] = [0, 3, 12, 15];
    if CORNERS.iter().any(|&i| ((a ^ b) >> i) & 1 != 0) {
        return None;
    }
    let mut c = Circuit {
        graph: Builder::new(
            4,
            Scope::FullCrop {
                horizon: 1,
                width: 2,
            },
        ),
    };
    let mut inputs = [Signal::Constant(false); 4];
    for (i, input) in inputs.iter_mut().enumerate() {
        *input = c.gate(Gate::Input(u8::try_from(i).ok()?))?;
    }
    let mut mismatch = Signal::Constant(false);
    for y in 1..3 {
        for x in 1..3 {
            let make = |bits: u16| {
                let at = |x: usize, y: usize| {
                    let index = 4 * y + x;
                    if let Some(port) = CORNERS.iter().position(|&p| p == index) {
                        inputs[port]
                    } else {
                        Signal::Constant((bits >> index) & 1 != 0)
                    }
                };
                let mut n = [Signal::Constant(false); 8];
                let mut count = 0;
                for ny in (y - 1)..=(y + 1) {
                    for nx in (x - 1)..=(x + 1) {
                        if (nx, ny) != (x, y) {
                            n[count] = at(nx, ny);
                            count += 1;
                        }
                    }
                }
                (at(x, y), n)
            };
            let (center_a, n_a) = make(a);
            let (center_b, n_b) = make(b);
            let output_a = c.next(center_a, n_a)?;
            let output_b = c.next(center_b, n_b)?;
            let diff = c.xor(output_a, output_b)?;
            mismatch = c.or(mismatch, diff)?;
        }
    }
    let discrepancy = c.id(mismatch)?;
    Some((c, discrepancy))
}

/// Reconstruct the two concrete tiles named by a bounded shared-input
/// witness. The caller independently replays them through the base kernel.
pub(in crate::hashlife) fn witness_tiles(a: u16, b: u16, witness: u32) -> Option<[u16; 8]> {
    if witness >= 16 {
        return None;
    }
    let mut corners = 0_u16;
    for (i, bit) in [0, 3, 12, 15].into_iter().enumerate() {
        corners |= u16::try_from((witness >> i) & 1).ok()? << bit;
    }
    let mut tiles = [0_u16; 8];
    tiles[0] = (a & !0x9009) | corners;
    tiles[1] = (b & !0x9009) | corners;
    Some(tiles)
}

#[cfg(test)]
mod tests {
    use super::super::compact_miter::{Gate, Limits, Outcome, Verification, analyze, verify};
    use super::{encode, witness_tiles};

    fn crop(board: u16) -> u8 {
        let mut result = 0;
        for (index, (x, y)) in [(1, 1), (2, 1), (1, 2), (2, 2)].into_iter().enumerate() {
            let mut n = 0;
            for dy in -1_i32..=1 {
                for dx in -1_i32..=1 {
                    if (dx, dy) != (0, 0) {
                        let bit = (y + dy) * 4 + x + dx;
                        n += (board >> bit) & 1;
                    }
                }
            }
            let center = board & (1 << (y * 4 + x)) != 0;
            result |= u8::from(n == 3 || (center && n == 2)) << index;
        }
        result
    }

    fn evaluate(nodes: &[Gate], discrepancy: u16, assignment: u8) -> bool {
        let mut values = [false; 256];
        for (i, gate) in nodes.iter().enumerate() {
            values[i] = match *gate {
                Gate::Input(bit) => assignment & (1 << bit) != 0,
                Gate::Const(v) => v,
                Gate::Not(a) => !values[usize::from(a)],
                Gate::And(a, b) => values[usize::from(a)] && values[usize::from(b)],
                Gate::Xor(a, b) => values[usize::from(a)] ^ values[usize::from(b)],
            };
        }
        values[usize::from(discrepancy)]
    }

    #[test]
    fn encoded_crop_tracks_literal_life_for_varied_sources() {
        let mut random = 0x1234_5678_9abc_def0_u64;
        let mut admitted = 0;
        for _ in 0..1024 {
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let a = u16::try_from(random & 0xffff).unwrap_or(0);
            random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
            let b = (u16::try_from(random & 0xffff).unwrap_or(0) & !0x9009) | (a & 0x9009);
            let Some((circuit, output)) = encode(a, b) else {
                continue;
            };
            let Some(graph) = circuit.graph.finish(output) else {
                continue;
            };
            admitted += 1;
            for assignment in 0_u8..16 {
                let mut corners = 0_u16;
                for (i, bit) in [0, 3, 12, 15].into_iter().enumerate() {
                    corners |= u16::from((assignment >> i) & 1) << bit;
                }
                assert_eq!(
                    evaluate(graph.nodes, graph.discrepancy, assignment),
                    crop((a & !0x9009) | corners) != crop((b & !0x9009) | corners)
                );
            }
        }
        assert!(
            admitted > 128,
            "bounded graph did not admit the intended sector"
        );
    }

    #[test]
    fn full_crop_miter_certifies_positive_and_replays_negative() -> Result<(), String> {
        let limits = Limits {
            work: 100_000,
            certificate_nodes: 31,
        };
        let (same, output) = encode(0x0012, 0x0012).ok_or("same source graph")?;
        let same_graph = same.graph.finish(output).ok_or("same source miter")?;
        let mut same_certificate = [0_u8; 31];
        let same_result = analyze(same_graph, 4, limits, &mut same_certificate, || false);
        let Outcome::Equivalent(same_proof) = same_result.outcome else {
            return Err("same source must be equivalent".into());
        };
        assert_eq!(
            verify(same_graph, &same_proof, limits, || false).outcome,
            Verification::Valid
        );
        let (positive, output) = encode(0x0012, 0x0014).ok_or("positive graph")?;
        let graph = positive.graph.finish(output).ok_or("positive miter")?;
        let mut certificate = [0_u8; 31];
        let analysis = analyze(graph, 4, limits, &mut certificate, || false);
        assert_eq!(analysis.coefficients, Some([0; 5]));
        let Outcome::Equivalent(proof) = analysis.outcome else {
            return Err("expected equivalent".into());
        };
        assert_eq!(
            verify(graph, &proof, limits, || false).outcome,
            Verification::Valid
        );
        let (negative, output) = encode(0x0012, 0).ok_or("negative graph")?;
        let graph = negative.graph.finish(output).ok_or("negative miter")?;
        let mut certificate = [0_u8; 31];
        let analysis = analyze(graph, 4, limits, &mut certificate, || false);
        let Outcome::Different { witness } = analysis.outcome else {
            return Err("expected witness".into());
        };
        let mut corners = 0_u16;
        for (i, bit) in [0, 3, 12, 15].into_iter().enumerate() {
            corners |= u16::try_from((witness >> i) & 1).map_err(|e| e.to_string())? << bit;
        }
        assert_ne!(crop(0x0012 | corners), crop(corners));
        Ok(())
    }

    #[test]
    fn encoded_full_crop_matches_scalar_for_all_shared_contexts() -> Result<(), String> {
        let mut tested = 0;
        for (a, b) in [
            (0x0012, 0x0014),
            (0x0012, 0),
            (0x2212, 0x2414),
            (0x901b, 0x901d),
        ] {
            let (circuit, output) = encode(a, b).ok_or("bounded full-crop graph")?;
            let graph = circuit.graph.finish(output).ok_or("complete graph")?;
            for assignment in 0_u8..16 {
                let mut physical = 0_u16;
                for (i, bit) in [0, 3, 12, 15].into_iter().enumerate() {
                    physical |= u16::from((assignment >> i) & 1) << bit;
                }
                let tiles = witness_tiles(a, b, u32::from(assignment)).ok_or("valid witness")?;
                assert_eq!(tiles[0], (a & !0x9009) | physical);
                assert_eq!(tiles[1], (b & !0x9009) | physical);
                assert_eq!(tiles[2..], [0; 6]);
                assert_eq!(
                    evaluate(graph.nodes, graph.discrepancy, assignment),
                    crop(tiles[0]) != crop(tiles[1])
                );
                tested += 1;
            }
        }
        assert_eq!(tested, 64);
        assert!(witness_tiles(0, 0, 16).is_none());
        assert!(encode(0, 1).is_none(), "shared port values must agree");
        Ok(())
    }
}
