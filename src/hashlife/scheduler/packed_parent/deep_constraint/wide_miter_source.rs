//! Physical source binding for a one-tick 8×8 to 4×4 crop miter.
//!
//! This module does not itself certify a discrepancy count or publish a
//! successor. Both factor networks use the same four physical port IDs.

const PORTS: [usize; 4] = [9, 14, 49, 54];
const CORRELATED_PORTS: [usize; 4] = [9, 10, 49, 54];

/// A fixed receiver cannot depend on any admitted shared port. A mismatch is
/// only a candidate witness; the caller independently replays the full crop.
pub(in crate::hashlife) fn fixed_difference(left: u64, right: u64, correlated: bool) -> bool {
    let next = |word: u64, output: usize| {
        let x = output % 4 + 2;
        let y = output / 4 + 2;
        let mut count = 0;
        for yy in y - 1..=y + 1 {
            for xx in x - 1..=x + 1 {
                if xx != x || yy != y {
                    count += (word >> (8 * yy + xx)) & 1;
                }
            }
        }
        count == 3 || (count == 2 && (word >> (8 * y + x)) & 1 != 0)
    };
    for output in 0..16 {
        let variable =
            matches!(output, 0 | 12 | 15) || if correlated { output == 1 } else { output == 3 };
        if !variable && next(left, output) != next(right, output) {
            return true;
        }
    }
    false
}

fn apply_assignment(mut word: u64, assignment: u8, ports: [usize; 4]) -> u64 {
    for (id, bit) in ports.into_iter().enumerate() {
        word = (word & !(1 << bit)) | (u64::from((assignment >> id) & 1) << bit);
    }
    word
}

pub(in crate::hashlife) fn with_assignment(word: u64, assignment: u8) -> u64 {
    apply_assignment(word, assignment, PORTS)
}

pub(in crate::hashlife) fn with_correlated_assignment(word: u64, assignment: u8) -> u64 {
    apply_assignment(word, assignment, CORRELATED_PORTS)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Input {
    Fixed(bool),
    Shared(usize),
}

#[derive(Clone, Copy)]
struct LifeFactor {
    center: Input,
    neighbours: [Input; 8],
}

pub(in crate::hashlife) struct SourcePair {
    words: [u64; 2],
    ports: [usize; 4],
}

pub(in crate::hashlife) struct Ports {
    pub(in crate::hashlife) left: [[bool; 2]; 4],
    pub(in crate::hashlife) right: [[bool; 2]; 4],
    pub(in crate::hashlife) fixed_disagreement: bool,
}

pub(in crate::hashlife) struct CorrelatedPorts {
    pub(in crate::hashlife) left: [[bool; 2]; 4],
    pub(in crate::hashlife) right: [[bool; 2]; 4],
    pub(in crate::hashlife) unary_left: [[bool; 2]; 2],
    pub(in crate::hashlife) unary_right: [[bool; 2]; 2],
    pub(in crate::hashlife) fixed_disagreement: bool,
}

impl CorrelatedPorts {
    pub(in crate::hashlife) fn witness(&self) -> Option<u8> {
        if self.fixed_disagreement {
            return Some(0);
        }
        for (assignment, (left, right)) in self.left.iter().zip(&self.right).enumerate() {
            if left != right {
                return u8::try_from(assignment).ok();
            }
        }
        for (id, (left, right)) in self.unary_left.iter().zip(&self.unary_right).enumerate() {
            if left[0] != right[0] {
                return Some(0);
            }
            if left[1] != right[1] {
                return u8::try_from(1_usize << (id + 2)).ok();
            }
        }
        None
    }
}

impl Ports {
    pub(in crate::hashlife) fn witness(&self) -> Option<u8> {
        if self.fixed_disagreement {
            return Some(0);
        }
        for (id, (left, right)) in self.left.iter().zip(&self.right).enumerate() {
            if left[0] != right[0] {
                return Some(0);
            }
            if left[1] != right[1] {
                return u8::try_from(1_usize << id).ok();
            }
        }
        None
    }
}

impl SourcePair {
    pub(in crate::hashlife) fn new(left: u64, right: u64) -> Option<Self> {
        Self::with_ports(left, right, PORTS)
    }

    pub(in crate::hashlife) fn correlated(left: u64, right: u64) -> Option<Self> {
        Self::with_ports(left, right, CORRELATED_PORTS)
    }

    fn with_ports(left: u64, right: u64, ports: [usize; 4]) -> Option<Self> {
        if ports.iter().any(|&bit| ((left ^ right) >> bit) & 1 != 0) {
            return None;
        }
        Some(Self {
            words: [left, right],
            ports,
        })
    }

    fn factor(&self, side: usize, output: usize) -> LifeFactor {
        let word = self.words[side];
        let ports = self.ports;
        let x = output % 4 + 2;
        let y = output / 4 + 2;
        let input = |index: usize| match ports.iter().position(|&port| port == index) {
            Some(port) => Input::Shared(port),
            None => Input::Fixed((word >> index) & 1 != 0),
        };
        let mut neighbours = [Input::Fixed(false); 8];
        let mut n = 0;
        for yy in y - 1..=y + 1 {
            for xx in x - 1..=x + 1 {
                if xx != x || yy != y {
                    neighbours[n] = input(8 * yy + xx);
                    n += 1;
                }
            }
        }
        LifeFactor {
            center: input(8 * y + x),
            neighbours,
        }
    }

    pub(in crate::hashlife) fn correlated_ports(&self) -> Option<CorrelatedPorts> {
        let mut joint = [[[false; 2]; 4]; 2];
        let mut unary = [[[false; 2]; 2]; 2];
        let mut fixed = [[false; 16]; 2];
        for side in 0..2 {
            for (receiver, fixed_output) in fixed[side].iter_mut().enumerate() {
                let factor = self.factor(side, receiver);
                let mut mask = 0_u8;
                for input in std::iter::once(&factor.center).chain(factor.neighbours.iter()) {
                    if let Input::Shared(id) = *input {
                        if id >= 4 || mask & (1 << id) != 0 {
                            return None;
                        }
                        mask |= 1 << id;
                    }
                }
                let expected = match receiver {
                    0 => 3,
                    1 => 2,
                    12 => 4,
                    15 => 8,
                    _ => 0,
                };
                if mask != expected {
                    return None;
                }
                let eval = |assignment: u8| {
                    let value = |input| match input {
                        Input::Fixed(v) => v,
                        Input::Shared(id) => assignment & (1 << id) != 0,
                    };
                    let count = factor.neighbours.iter().filter(|&&v| value(v)).count();
                    count == 3 || (count == 2 && value(factor.center))
                };
                match receiver {
                    0 | 1 => {
                        for (assignment, output) in joint[side].iter_mut().enumerate() {
                            output[receiver] = eval(u8::try_from(assignment).ok()?);
                        }
                    }
                    12 | 15 => {
                        let port = usize::from(receiver == 15);
                        unary[side][port] = [eval(0), eval(1 << (port + 2))];
                    }
                    _ => *fixed_output = eval(0),
                }
            }
        }
        Some(CorrelatedPorts {
            left: joint[0],
            right: joint[1],
            unary_left: unary[0],
            unary_right: unary[1],
            fixed_disagreement: fixed[0] != fixed[1],
        })
    }

    pub(in crate::hashlife) fn ports(&self) -> Option<Ports> {
        let mut outputs = [[[false; 2]; 4]; 2];
        let mut seen = [[None; 4]; 2];
        let mut fixed = [[false; 16]; 2];
        for side in 0..2 {
            for (receiver, fixed_output) in fixed[side].iter_mut().enumerate() {
                let factor = self.factor(side, receiver);
                let mut port = None;
                for input in std::iter::once(&factor.center).chain(factor.neighbours.iter()) {
                    if let Input::Shared(id) = *input {
                        if id >= 4 || port.is_some() {
                            return None;
                        }
                        port = Some(id);
                    }
                }
                let eval = |bit| {
                    let value = |input| match input {
                        Input::Fixed(v) => v,
                        Input::Shared(_) => bit,
                    };
                    let count = factor.neighbours.iter().filter(|&&v| value(v)).count();
                    count == 3 || (count == 2 && value(factor.center))
                };
                if let Some(id) = port {
                    if seen[side][id].replace(receiver).is_some() {
                        return None;
                    }
                    outputs[side][id] = [eval(false), eval(true)];
                } else {
                    *fixed_output = eval(false);
                }
            }
        }
        if seen[0] != seen[1] || seen[0].iter().any(Option::is_none) {
            return None;
        }
        Some(Ports {
            left: outputs[0],
            right: outputs[1],
            fixed_disagreement: fixed[0] != fixed[1],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CORRELATED_PORTS, Input, PORTS, SourcePair, fixed_difference, with_assignment,
        with_correlated_assignment,
    };

    fn transform(word: u64, frame: usize) -> u64 {
        let mut output = 0_u64;
        for y in 0..8 {
            for x in 0..8 {
                let (mut u, mut v) = if frame >= 4 { (7 - x, y) } else { (x, y) };
                for _ in 0..frame % 4 {
                    (u, v) = (7 - v, u);
                }
                output |= ((word >> (8 * y + x)) & 1) << (8 * v + u);
            }
        }
        output
    }

    fn literal(word: u64) -> u16 {
        let mut output = 0;
        for y in 2..6 {
            for x in 2..6 {
                let mut count = 0;
                for yy in y - 1..=y + 1 {
                    for xx in x - 1..=x + 1 {
                        if xx != x || yy != y {
                            count += (word >> (8 * yy + xx)) & 1;
                        }
                    }
                }
                let alive = (word >> (8 * y + x)) & 1 != 0;
                if count == 3 || (alive && count == 2) {
                    output |= 1 << (4 * (y - 2) + x - 2);
                }
            }
        }
        output
    }

    #[test]
    fn source_pair_keeps_only_packed_words_and_ports() -> Result<(), &'static str> {
        assert!(std::mem::size_of::<SourcePair>() <= 64);
        let pair = SourcePair::new(0xc00, 0x20400).ok_or("admitted shared ports")?;
        assert_eq!(pair.words, [0xc00, 0x20400]);
        assert_eq!(pair.ports, PORTS);
        Ok(())
    }

    #[test]
    fn physical_factors_match_literal_crop_for_shared_ports() {
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..128 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let left = seed;
            let right = seed.rotate_left(19) & !PORTS.iter().map(|p| 1_u64 << p).sum::<u64>()
                | seed & PORTS.iter().map(|p| 1_u64 << p).sum::<u64>();
            let pair = SourcePair::new(left, right);
            assert!(pair.is_some());
            let Some(pair) = pair else { return };
            let ports = pair.ports();
            assert!(ports.is_some());
            let Some(ports) = ports else { return };
            assert_eq!(
                fixed_difference(left, right, false),
                ports.fixed_disagreement
            );
            for assignment in 0..16_u8 {
                let mut crops = [0_u16; 2];
                for (side, original) in [left, right].into_iter().enumerate() {
                    let value = |input| match input {
                        Input::Fixed(bit) => bit,
                        Input::Shared(port) => assignment & (1 << port) != 0,
                    };
                    let actual = (0..16).fold(0_u16, |crop, i| {
                        let f = pair.factor(side, i);
                        let n = f.neighbours.iter().filter(|&&v| value(v)).count();
                        crop | (u16::from(n == 3 || (value(f.center) && n == 2)) << i)
                    });
                    crops[side] = actual;
                    let physical = with_assignment(original, assignment);
                    assert_eq!(actual, literal(physical));
                }
                let differs = ports.fixed_disagreement
                    || (0..4).any(|id| {
                        let bit = usize::from((assignment >> id) & 1);
                        ports.left[id][bit] != ports.right[id][bit]
                    });
                assert_eq!(differs, crops[0] != crops[1]);
                if ports.witness() == Some(assignment) {
                    assert!(differs);
                }
                if ports.witness().is_none() {
                    assert!(!differs);
                }
            }
        }
        assert!(SourcePair::new(0, 1 << PORTS[0]).is_none());
        let Some(mut invalid) = SourcePair::new(0, 0) else {
            return;
        };
        invalid.ports[1] = invalid.ports[0];
        assert!(invalid.ports().is_none());
        invalid.ports = CORRELATED_PORTS;
        assert!(invalid.ports().is_none());
    }

    #[test]
    fn complete_crop_controls_distinguish_context_and_fixed_output() -> Result<(), &'static str> {
        let positive = SourcePair::new(0xc00, 0x20400)
            .and_then(|p| p.ports())
            .ok_or("valid positive source pair")?;
        assert!(!positive.fixed_disagreement);
        assert_eq!(positive.left, positive.right);
        assert_eq!(positive.witness(), None);
        assert_ne!(literal(0xc00), literal(0xc00 | (1 << PORTS[0])));

        let negative = SourcePair::new(0, 0xc0000)
            .and_then(|p| p.ports())
            .ok_or("valid negative source pair")?;
        assert_eq!(literal(0), literal(0xc0000));
        assert!(!negative.fixed_disagreement);
        assert_eq!(negative.left[0][0], negative.right[0][0]);
        assert_ne!(negative.left[0][1], negative.right[0][1]);
        assert_eq!(negative.witness(), Some(1));
        assert_ne!(literal(1 << PORTS[0]), literal(0xc0000 | (1 << PORTS[0])));

        let block = (1_u64 << 27) | (1_u64 << 28) | (1_u64 << 35) | (1_u64 << 36);
        let fixed = SourcePair::new(0, block)
            .and_then(|p| p.ports())
            .ok_or("valid fixed-difference pair")?;
        assert!(fixed.fixed_disagreement);
        assert_eq!(fixed.witness(), Some(0));
        Ok(())
    }

    #[test]
    fn same_physical_factor_relation_survives_all_square_frames() -> Result<(), &'static str> {
        for frame in 0..8 {
            let left = transform(0xc00, frame);
            let right = transform(0x20400, frame);
            let ports = SourcePair::new(left, right)
                .and_then(|pair| pair.ports())
                .ok_or("frame must preserve admitted ports")?;
            assert!(!ports.fixed_disagreement, "frame {frame}");
            assert_eq!(ports.left, ports.right, "frame {frame}");
            for assignment in 0..16_u8 {
                let port_bits = PORTS.iter().enumerate().fold(0_u64, |bits, (i, &p)| {
                    bits | (u64::from((assignment >> i) & 1) << p)
                });
                assert_eq!(literal(left | port_bits), literal(right | port_bits));
            }
        }
        Ok(())
    }

    #[test]
    fn correlated_readout_preserves_each_physical_side_and_receiver() -> Result<(), &'static str> {
        // The literal source coordinates are independent of the compact port table.
        let physical_ports = [9_u32, 10, 49, 54];
        let mask = physical_ports
            .iter()
            .fold(0_u64, |bits, bit| bits | (1_u64 << bit));
        let mut seen = [[false; 2]; 4];
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..128 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let left = seed;
            let right = (seed.rotate_left(19) & !mask) | (left & mask);
            let ports = SourcePair::correlated(left, right)
                .and_then(|pair| pair.correlated_ports())
                .ok_or("physical correlated port incidence")?;
            for assignment in 0..16_u8 {
                for (word, joint, unary) in [
                    (left, &ports.left, &ports.unary_left),
                    (right, &ports.right, &ports.unary_right),
                ] {
                    let mut physical = word & !mask;
                    for (port, bit) in physical_ports.iter().enumerate() {
                        physical |= u64::from((assignment >> port) & 1) << bit;
                    }
                    let crop = literal(physical);
                    for receiver in 0..2 {
                        let value = (crop >> receiver) & 1 != 0;
                        assert_eq!(joint[usize::from(assignment & 3)][receiver], value);
                        seen[receiver][usize::from(value)] = true;
                    }
                    for (port, receiver) in [12, 15].into_iter().enumerate() {
                        let value = (crop >> receiver) & 1 != 0;
                        let choice = usize::from((assignment >> (port + 2)) & 1);
                        assert_eq!(unary[port][choice], value);
                        seen[port + 2][usize::from(value)] = true;
                    }
                }
            }
        }
        assert_eq!(seen, [[true; 2]; 4]);
        Ok(())
    }

    #[test]
    fn correlated_physical_factor_matches_joint_literal_crop() -> Result<(), &'static str> {
        let mask = CORRELATED_PORTS
            .iter()
            .fold(0_u64, |a, &bit| a | (1 << bit));
        let mut seed = 0x6a09_e667_f3bc_c909_u64;
        for _ in 0..128 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let left = seed;
            let right = (seed.rotate_left(19) & !mask) | (seed & mask);
            let pair = SourcePair::correlated(left, right).ok_or("shared source ports")?;
            let ports = pair.correlated_ports().ok_or("physical port incidence")?;
            assert_eq!(
                fixed_difference(left, right, true),
                ports.fixed_disagreement
            );
            for assignment in 0..16_u8 {
                let override_ports = |word| with_correlated_assignment(word, assignment);
                let differs = ports.fixed_disagreement
                    || ports.left[usize::from(assignment & 3)]
                        != ports.right[usize::from(assignment & 3)]
                    || (0..2).any(|i| {
                        let bit = usize::from((assignment >> (i + 2)) & 1);
                        ports.unary_left[i][bit] != ports.unary_right[i][bit]
                    });
                assert_eq!(
                    differs,
                    literal(override_ports(left)) != literal(override_ports(right))
                );
                if ports.witness() == Some(assignment) {
                    assert!(differs);
                }
                if ports.witness().is_none() {
                    assert!(!differs);
                }
            }
        }
        assert!(SourcePair::correlated(0, 1 << CORRELATED_PORTS[1]).is_none());
        let mut bad = SourcePair::correlated(0, 0).ok_or("zero source")?;
        bad.ports[1] = 11;
        assert!(bad.correlated_ports().is_none());
        let positive = SourcePair::correlated(0xc00, 0x20400)
            .and_then(|pair| pair.correlated_ports())
            .ok_or("correlated positive")?;
        assert!(!positive.fixed_disagreement);
        assert_eq!(positive.left, positive.right);
        assert_eq!(positive.unary_left, positive.unary_right);
        assert_eq!(positive.witness(), None);
        assert_ne!(positive.left[0], positive.left[3]);
        let negative = SourcePair::correlated(0, 0xc0000)
            .and_then(|pair| pair.correlated_ports())
            .ok_or("correlated negative")?;
        assert!(!negative.fixed_disagreement);
        assert_eq!(negative.left[0], negative.right[0]);
        assert_ne!(negative.left[1], negative.right[1]);
        assert_eq!(negative.witness(), Some(1));
        for frame in 0..8 {
            let left = transform(0xc00, frame);
            let right = transform(0x20400, frame);
            let pair = SourcePair::correlated(left, right);
            if frame == 7 {
                assert!(pair.is_none(), "wrong actual physical seam must refuse");
            } else {
                let ports = pair
                    .and_then(|p| p.correlated_ports())
                    .ok_or("framed incidence")?;
                assert!(!ports.fixed_disagreement);
                assert_eq!(ports.left, ports.right);
                assert_eq!(ports.unary_left, ports.unary_right);
            }
        }
        Ok(())
    }
}
