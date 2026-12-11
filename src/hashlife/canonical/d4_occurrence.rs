//! Epoch-local D4 occurrence representation for the authoritative owner.
//!
//! The containing owner supplies the epoch and exact representative stabilizer;
//! this value must never survive a destructive owner rebuild.

use super::Symmetry;
use crate::RequiredExt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Occurrence(u64);

impl Occurrence {
    pub(super) fn new(orbit: u32, frame: Symmetry) -> Option<Self> {
        (orbit != u32::MAX).then(|| Self((u64::from(orbit) << 3) | frame.fingerprint_code()))
    }

    pub(super) fn raw(self) -> u64 {
        self.0
    }

    pub(super) fn orbit(self) -> u32 {
        u32::try_from(self.0 >> 3).or_invariant("validated orbit")
    }

    pub(super) fn frame(self) -> Symmetry {
        Symmetry::ALL[usize::try_from(self.0 & 7).or_invariant("bounded frame")]
    }

    pub(super) fn normalized(self, stabilizer: u8) -> Option<Self> {
        if stabilizer == 1 {
            return Some(self);
        }
        if stabilizer == u8::MAX {
            return Self::new(self.orbit(), Symmetry::Identity);
        }
        let frame = Symmetry::ALL
            .into_iter()
            .filter(|h| stabilizer & (1 << h.fingerprint_code()) != 0)
            .map(|h| self.frame().then(h))
            .min()?;
        Self::new(self.orbit(), frame)
    }

    pub(super) fn transform(self, action: Symmetry, stabilizer: u8) -> Option<Self> {
        Self::new(self.orbit(), action.then(self.frame()))?.normalized(stabilizer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn transformed(bits: u64, symmetry: Symmetry) -> u64 {
        let mut result = 0_u64;
        for y in 0..8 {
            for x in 0..8 {
                if bits & (1 << (8 * y + x)) != 0 {
                    let (tx, ty) = symmetry.transform_coords(x, y, 7);
                    result |= 1 << (8 * ty + tx);
                }
            }
        }
        result
    }

    #[test]
    fn occurrence_frames_match_independent_coordinate_transforms() {
        for bits in [
            0,
            u64::MAX,
            1,
            0x81,
            0x8000_0000_0000_0001,
            0x0000_0810_2040_0000,
        ] {
            let stabilizer = Symmetry::ALL.into_iter().fold(0_u8, |mask, s| {
                if transformed(bits, s) == bits {
                    mask | (1 << s.fingerprint_code())
                } else {
                    mask
                }
            });
            for frame in Symmetry::ALL {
                let occurrence = Occurrence::new(7, frame).or_invariant("valid fixture");
                let normalized = occurrence
                    .normalized(stabilizer)
                    .or_invariant("identity stabilizes");
                assert_eq!(
                    transformed(bits, normalized.frame()),
                    transformed(bits, frame)
                );
                for action in Symmetry::ALL {
                    let result = normalized
                        .transform(action, stabilizer)
                        .or_invariant("valid fixture");
                    assert_eq!(
                        transformed(bits, result.frame()),
                        transformed(transformed(bits, frame), action)
                    );
                }
            }
        }
        assert!(Occurrence::new(u32::MAX, Symmetry::Identity).is_none());
    }
}
