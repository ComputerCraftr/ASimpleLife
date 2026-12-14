//! Epoch-local D4 occurrence representation for the authoritative owner.
//!
//! The containing owner supplies the epoch and exact representative stabilizer;
//! this value must never survive a destructive owner rebuild.

use super::Symmetry;
use crate::RequiredExt;

// The table accepts only subgroups of D4. The sentinel rejects malformed
// masks without allocating or scanning at runtime.
const INVALID_FRAME: u8 = 255;

const fn normalization_table() -> [[u8; 8]; 256] {
    let mut table = [[INVALID_FRAME; 8]; 256];
    let mut mask = 0_usize;
    while mask < 256 {
        let mut valid = mask & 1 != 0;
        let mut a = 0;
        while a < 8 {
            let mut b = 0;
            while b < 8 {
                if mask & (1 << a) != 0 && mask & (1 << b) != 0 {
                    let product = Symmetry::ALL[a].then(Symmetry::ALL[b]) as usize;
                    if mask & (1 << product) == 0 {
                        valid = false;
                    }
                }
                b += 1;
            }
            a += 1;
        }
        if valid {
            let mut frame = 0;
            while frame < 8 {
                let mut h = 0;
                let mut best = INVALID_FRAME;
                while h < 8 {
                    if mask & (1 << h) != 0 {
                        let candidate = Symmetry::ALL[frame].then(Symmetry::ALL[h]) as u8;
                        if candidate < best {
                            best = candidate;
                        }
                    }
                    h += 1;
                }
                table[mask][frame] = best;
                frame += 1;
            }
        }
        mask += 1;
    }
    table
}

const NORMALIZED_FRAME: [[u8; 8]; 256] = normalization_table();

// Engine occurrences use pullbacks, the inverse convention of Occurrence.
// Precompute that conversion along with normalization rather than performing
// two inverse actions for every framed child visited by the parent cursor.
const fn pullback_normalization_table() -> [[u8; 8]; 256] {
    let mut table = [[INVALID_FRAME; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut frame = 0;
        while frame < 8 {
            let forward = Symmetry::ALL[frame].inverse() as usize;
            let normalized = NORMALIZED_FRAME[mask][forward];
            if normalized != INVALID_FRAME {
                table[mask][frame] = Symmetry::ALL[normalized as usize].inverse() as u8;
            }
            frame += 1;
        }
        mask += 1;
    }
    table
}

const NORMALIZED_PULLBACK: [[u8; 8]; 256] = pullback_normalization_table();

pub(super) fn normalized_pullback(frame: Symmetry, stabilizer: u8) -> Option<Symmetry> {
    let code = NORMALIZED_PULLBACK[usize::from(stabilizer)][frame as usize];
    Symmetry::ALL.get(usize::from(code)).copied()
}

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
        let code = NORMALIZED_FRAME[usize::from(stabilizer)][self.frame() as usize];
        let frame = *Symmetry::ALL.get(usize::from(code))?;
        Self::new(self.orbit(), frame)
    }

    pub(super) fn transform(self, action: Symmetry, stabilizer: u8) -> Option<Self> {
        Self::new(self.orbit(), action.then(self.frame()))?.normalized(stabilizer)
    }
}

#[cfg(test)]
mod tests {
    use super::{Occurrence, normalized_pullback};
    use crate::hashlife::{RequiredExt, Symmetry};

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
    fn direct_action_matches_engine_pullback_for_valid_stabilizers() {
        for mask in 0_u8..=u8::MAX {
            let subgroup = mask & 1 != 0
                && Symmetry::ALL.into_iter().all(|a| {
                    Symmetry::ALL.into_iter().all(|b| {
                        mask & (1 << a.fingerprint_code()) == 0
                            || mask & (1 << b.fingerprint_code()) == 0
                            || mask & (1 << a.then(b).fingerprint_code()) != 0
                    })
                });
            if !subgroup {
                continue;
            }
            for frame in Symmetry::ALL {
                let input = Occurrence::new(42, frame).or_invariant("valid test orbit");
                for action in Symmetry::ALL {
                    let old = if action == Symmetry::Identity {
                        Some(input)
                    } else {
                        let composed = frame.inverse().then(action.inverse());
                        normalized_pullback(composed, mask)
                            .and_then(|pullback| Occurrence::new(42, pullback.inverse()))
                    };
                    let direct = if action == Symmetry::Identity {
                        Some(input)
                    } else {
                        input.transform(action, mask)
                    };
                    assert_eq!(old, direct, "mask={mask} frame={frame:?} action={action:?}");
                }
            }
        }
    }

    #[test]
    fn lookup_matches_direct_group_oracle_and_rejects_malformed_masks() {
        for mask in 0_u8..=u8::MAX {
            let valid = mask & 1 != 0
                && Symmetry::ALL.into_iter().all(|a| {
                    Symmetry::ALL.into_iter().all(|b| {
                        let a_present = mask & (1 << a.fingerprint_code()) != 0;
                        let b_present = mask & (1 << b.fingerprint_code()) != 0;
                        !a_present || !b_present || mask & (1 << a.then(b).fingerprint_code()) != 0
                    })
                });
            for frame in Symmetry::ALL {
                let input = Occurrence::new(42, frame).or_invariant("valid orbit");
                let forward = Occurrence::new(42, frame.inverse()).or_invariant("valid orbit");
                assert_eq!(
                    normalized_pullback(frame, mask),
                    forward
                        .normalized(mask)
                        .map(|value| value.frame().inverse()),
                    "pullback mask={mask:#04x} frame={frame:?}"
                );
                let expected = valid.then(|| {
                    Symmetry::ALL
                        .into_iter()
                        .filter(|h| mask & (1 << h.fingerprint_code()) != 0)
                        .map(|h| frame.then(h))
                        .min()
                        .or_invariant("identity is present")
                });
                assert_eq!(
                    input.normalized(mask).map(Occurrence::frame),
                    expected,
                    "mask={mask:#04x} frame={frame:?}"
                );
            }
        }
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
