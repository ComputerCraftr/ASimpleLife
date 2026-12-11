use super::{CanonicalJumpKey, CanonicalStructKey};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(not(feature = "authoritative-d4"), repr(transparent))]
pub(super) struct TicketShapeKey {
    #[cfg(not(feature = "authoritative-d4"))]
    structural: CanonicalStructKey,
    #[cfg(feature = "authoritative-d4")]
    children: [u32; 4],
    #[cfg(feature = "authoritative-d4")]
    level: u32,
    #[cfg(feature = "authoritative-d4")]
    frames: u16,
}

impl From<CanonicalStructKey> for TicketShapeKey {
    fn from(key: CanonicalStructKey) -> Self {
        #[cfg(not(feature = "authoritative-d4"))]
        {
            Self { structural: key }
        }
        #[cfg(feature = "authoritative-d4")]
        {
            // Home-slot selection still uses the original key's fingerprint.
            // Equality needs only level and the four exact framed child IDs.
            let frames = key.children.iter().enumerate().fold(0, |word, (i, child)| {
                word | (u16::from(child.frame() as u8) << (3 * i))
            });
            Self {
                children: key.children.map(super::CanonicalNodeRef::raw),
                level: key.level,
                frames,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct TicketJumpKey {
    structural: TicketShapeKey,
    step_exp: u32,
    symmetry_admitted: bool,
}

impl From<CanonicalJumpKey> for TicketJumpKey {
    fn from(key: CanonicalJumpKey) -> Self {
        Self {
            structural: key.structural.into(),
            step_exp: key.step_exp,
            symmetry_admitted: key.symmetry_admitted,
        }
    }
}

#[cfg(all(test, feature = "authoritative-d4"))]
#[test]
fn ticket_storage_distinguishes_every_frame_and_jump() {
    use super::{CanonicalNodeRef, Symmetry};

    let key = CanonicalJumpKey {
        structural: CanonicalStructKey::synthetic(4, [CanonicalNodeRef::from_raw(91); 4]),
        step_exp: 2,
        symmetry_admitted: true,
    };
    let stored = TicketJumpKey::from(key);
    for slot in 0..4 {
        for frame in Symmetry::ALL {
            let mut candidate = key;
            candidate.structural.children[slot] =
                candidate.structural.children[slot].with_frame(frame);
            assert_eq!(stored == candidate.into(), candidate == key);
        }
    }
    let mut candidate = key;
    candidate.step_exp += 1;
    assert_ne!(stored, candidate.into());
    candidate.step_exp = key.step_exp;
    candidate.symmetry_admitted = false;
    assert_ne!(stored, candidate.into());
    assert!(std::mem::size_of::<TicketJumpKey>() < std::mem::size_of::<CanonicalJumpKey>());
}
