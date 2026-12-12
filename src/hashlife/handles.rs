use crate::RequiredExt;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct NodeId(u32);

impl NodeId {
    pub(super) const ZERO: Self = Self(0);
    pub(super) const MAX: Self = Self(u32::MAX);
    pub(super) const MAX_COUNT: usize = u32::MAX as usize;

    pub(super) fn index(self) -> usize {
        usize::try_from(self.0).or_invariant("node id exceeds usize")
    }

    #[cfg(test)]
    pub(super) const fn raw(self) -> u32 {
        self.0
    }

    pub(super) const fn precedes(self, parent: Self) -> bool {
        self.0 < parent.0
    }
}

impl TryFrom<usize> for NodeId {
    type Error = std::num::TryFromIntError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        u32::try_from(value).map(Self)
    }
}

impl From<NodeId> for u64 {
    fn from(value: NodeId) -> Self {
        value.0.into()
    }
}

impl From<bool> for NodeId {
    fn from(value: bool) -> Self {
        Self(u32::from(value))
    }
}

#[cfg(feature = "authoritative-d4")]
// A shape uses the full u32 orbit namespace. Keep the relative frame
// in its own byte so four labelled children require 20 bytes, with no
// alignment padding between references. Only the hash adapter widens it.
type CanonicalShapeWord = [u8; 5];
#[cfg(not(feature = "authoritative-d4"))]
type CanonicalShapeWord = u32;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct CanonicalShapeId(CanonicalShapeWord);

impl CanonicalShapeId {
    pub(super) const DEAD: Self = Self::from_raw(0);
    pub(super) const LIVE: Self = Self::from_raw(1);
    pub(super) const MAX_COUNT: usize = u32::MAX as usize;

    pub(super) const fn from_raw(value: u32) -> Self {
        #[cfg(feature = "authoritative-d4")]
        let value = {
            let [a, b, c, d] = value.to_le_bytes();
            [a, b, c, d, 0]
        };
        Self(value)
    }

    pub(super) fn index(self) -> usize {
        usize::try_from(self.raw()).or_invariant("canonical shape id exceeds usize")
    }

    pub(super) const fn raw(self) -> u32 {
        #[cfg(feature = "authoritative-d4")]
        {
            let [a, b, c, d, _] = self.0;
            u32::from_le_bytes([a, b, c, d])
        }
        #[cfg(not(feature = "authoritative-d4"))]
        {
            self.0
        }
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn frame(self) -> super::Symmetry {
        super::Symmetry::ALL[usize::from(self.0[4])]
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn with_frame(mut self, frame: super::Symmetry) -> Self {
        self.0[4] = frame as u8;
        self
    }
}

impl TryFrom<usize> for CanonicalShapeId {
    type Error = std::num::TryFromIntError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        u32::try_from(value).map(Self::from_raw)
    }
}

impl From<CanonicalShapeId> for u64 {
    fn from(value: CanonicalShapeId) -> Self {
        #[cfg(feature = "authoritative-d4")]
        {
            let [a, b, c, d, frame] = value.0;
            u64::from_le_bytes([a, b, c, d, frame, 0, 0, 0])
        }
        #[cfg(not(feature = "authoritative-d4"))]
        {
            value.0.into()
        }
    }
}

#[cfg(all(test, feature = "authoritative-d4"))]
#[test]
fn canonical_occurrences_keep_the_full_orbit_and_frame() {
    use super::Symmetry;

    assert_eq!(size_of::<[CanonicalShapeId; 4]>(), 20);
    assert!(size_of::<super::CanonicalShapeMeta>() <= 72);
    for raw in [0, 1, 0x0123_4567, 1 << 31, u32::MAX - 1, u32::MAX] {
        let orbit = CanonicalShapeId::from_raw(raw);
        for frame in Symmetry::ALL {
            let occurrence = orbit.with_frame(frame);
            assert_eq!(occurrence.raw(), raw);
            assert_eq!(occurrence.frame(), frame);
            assert_eq!(occurrence.with_frame(Symmetry::Identity), orbit);
            assert_eq!(occurrence == orbit, frame == Symmetry::Identity);
            assert_eq!(
                u64::from(occurrence),
                u64::from(raw) | (u64::from(frame as u8) << 32)
            );
        }
    }
}

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct PackedTransformId(u32);

impl PackedTransformId {
    pub(super) const ZERO: Self = Self(0);
    pub(super) const MAX_COUNT: usize = u32::MAX as usize;

    pub(super) fn index(self) -> usize {
        usize::try_from(self.0).or_invariant("packed transform id exceeds usize")
    }
}

impl TryFrom<usize> for PackedTransformId {
    type Error = std::num::TryFromIntError;

    fn try_from(value: usize) -> Result<Self, Self::Error> {
        u32::try_from(value).map(Self)
    }
}

impl From<bool> for PackedTransformId {
    fn from(value: bool) -> Self {
        Self(u32::from(value))
    }
}

impl From<PackedTransformId> for u64 {
    fn from(value: PackedTransformId) -> Self {
        value.0.into()
    }
}
