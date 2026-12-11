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
type CanonicalShapeWord = u64;
#[cfg(not(feature = "authoritative-d4"))]
type CanonicalShapeWord = u32;

#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(super) struct CanonicalShapeId(CanonicalShapeWord);

impl CanonicalShapeId {
    pub(super) const DEAD: Self = Self(0);
    pub(super) const LIVE: Self = Self(1);
    pub(super) const MAX_COUNT: usize = u32::MAX as usize;

    pub(super) fn from_raw(value: u32) -> Self {
        #[cfg(feature = "authoritative-d4")]
        let value = u64::from(value);
        Self(value)
    }

    pub(super) fn index(self) -> usize {
        usize::try_from(self.raw()).or_invariant("canonical shape id exceeds usize")
    }

    pub(super) const fn raw(self) -> u32 {
        #[cfg(feature = "authoritative-d4")]
        {
            let [a, b, c, d, ..] = self.0.to_le_bytes();
            u32::from_le_bytes([a, b, c, d])
        }
        #[cfg(not(feature = "authoritative-d4"))]
        {
            self.0
        }
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn frame(self) -> super::Symmetry {
        super::Symmetry::ALL[usize::from(self.0.to_le_bytes()[4])]
    }

    #[cfg(feature = "authoritative-d4")]
    pub(super) fn with_frame(self, frame: super::Symmetry) -> Self {
        Self(u64::from(self.raw()) | (u64::from(frame as u8) << 32))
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
            value.0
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

    let orbit = CanonicalShapeId::from_raw(u32::MAX - 1);
    for frame in Symmetry::ALL {
        let occurrence = orbit.with_frame(frame);
        assert_eq!(occurrence.raw(), u32::MAX - 1);
        assert_eq!(occurrence.frame(), frame);
        assert_eq!(occurrence.with_frame(Symmetry::Identity), orbit);
        assert_eq!(occurrence == orbit, frame == Symmetry::Identity);
        assert_eq!(
            u64::from(occurrence),
            u64::from(u32::MAX - 1) | (u64::from(frame as u8) << 32)
        );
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
