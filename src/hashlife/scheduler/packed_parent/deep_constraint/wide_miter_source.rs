//! Physical source binding for a one-tick 8×8 to 4×4 crop miter.
//!
//! This module does not itself certify a discrepancy count or publish a
//! successor. Both factor networks use the same four physical port IDs.

const PORTS: [usize; 4] = [9, 14, 49, 54];

pub(in crate::hashlife) fn with_assignment(mut word: u64, assignment: u8) -> u64 {
    for (id, bit) in PORTS.into_iter().enumerate() {
        word = (word & !(1 << bit)) | (u64::from((assignment >> id) & 1) << bit);
    }
    word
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
    factors: [[LifeFactor; 16]; 2],
}

pub(in crate::hashlife) struct Ports {
    pub(in crate::hashlife) left: [[bool; 2]; 4],
    pub(in crate::hashlife) right: [[bool; 2]; 4],
    pub(in crate::hashlife) fixed_disagreement: bool,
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
        if PORTS.iter().any(|&bit| ((left ^ right) >> bit) & 1 != 0) {
            return None;
        }
        let factors = [left, right].map(|word| {
            std::array::from_fn(|output| {
                let x = output % 4 + 2;
                let y = output / 4 + 2;
                let input = |index: usize| match PORTS.iter().position(|&port| port == index) {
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
            })
        });
        Some(Self { factors })
    }

    pub(in crate::hashlife) fn ports(&self) -> Option<Ports> {
        let mut outputs = [[[false; 2]; 4]; 2];
        let mut seen = [[None; 4]; 2];
        let mut fixed = [[false; 16]; 2];
        for side in 0..2 {
            for (receiver, factor) in self.factors[side].iter().enumerate() {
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
                    fixed[side][receiver] = eval(false);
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
    use super::{Input, PORTS, SourcePair, with_assignment};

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
            for assignment in 0..16_u8 {
                let mut crops = [0_u16; 2];
                for (side, original) in [left, right].into_iter().enumerate() {
                    let value = |input| match input {
                        Input::Fixed(bit) => bit,
                        Input::Shared(port) => assignment & (1 << port) != 0,
                    };
                    let actual =
                        pair.factors[side]
                            .iter()
                            .enumerate()
                            .fold(0_u16, |crop, (i, f)| {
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
        invalid.factors[0][0].center = Input::Shared(1);
        assert!(invalid.ports().is_none());
        invalid.factors[0][0].center = Input::Shared(0);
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
        let transform = |word: u64, frame: usize| {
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
        };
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
}
