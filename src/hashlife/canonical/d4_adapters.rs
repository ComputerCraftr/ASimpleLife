//! Frame-aware access to the single authoritative orbit records.
#[cfg(feature = "authoritative-d4")]
use super::d4_occurrence::Occurrence;
use super::*;

impl HashLifeEngine {
    /// Apply an engine pullback action to an occurrence in the current epoch.
    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn apply_shape_frame(
        &self,
        shape: CanonicalNodeRef,
        engine_action: Symmetry,
    ) -> CanonicalNodeRef {
        if engine_action == Symmetry::Identity {
            return shape;
        }
        let stabilizer = self.canonical_caches.shapes[shape.index()].stabilizer;
        let composed = shape.frame().then(engine_action);
        if stabilizer == 1 {
            return shape.with_frame(composed);
        }
        if stabilizer == u8::MAX {
            return shape.with_frame(Symmetry::Identity);
        }
        let forward = Occurrence::new(shape.raw(), composed.inverse())
            .or_invariant("validated orbit reference");
        let result = forward
            .normalized(stabilizer)
            .or_invariant("representative stabilizer contains identity");
        CanonicalNodeRef::from_raw(result.orbit()).with_frame(result.frame().inverse())
    }

    #[cfg(feature = "authoritative-d4")]
    pub(in crate::hashlife) fn oriented_shape_children(
        &self,
        shape: CanonicalNodeRef,
    ) -> [CanonicalNodeRef; 4] {
        let key = self.canonical_caches.shapes[shape.index()].key;
        let frame = shape.frame();
        if frame == Symmetry::Identity {
            return key.children;
        }
        frame
            .quadrant_perm()
            .map(|index| self.apply_shape_frame(key.children[index], frame))
    }

    /// Reconstruct the physical immediate children for this occurrence.
    pub(in crate::hashlife) fn oriented_shape_key(
        &self,
        shape: CanonicalNodeRef,
    ) -> CanonicalStructKey {
        let key = self.canonical_caches.shapes[shape.index()].key;
        #[cfg(not(feature = "authoritative-d4"))]
        {
            key
        }
        #[cfg(feature = "authoritative-d4")]
        {
            if key.level == 0 || shape.frame() == Symmetry::Identity {
                return key;
            }
            self.canonical_parent_key(key.level, self.oriented_shape_children(shape))
        }
    }

    /// Stabilizers of this physical occurrence, in engine pullback convention.
    pub(in crate::hashlife) fn shape_stabilizer(&self, shape: CanonicalNodeRef) -> u8 {
        #[cfg(not(feature = "authoritative-d4"))]
        {
            self.canonical_caches.shapes[shape.index()].stabilizer
        }
        #[cfg(feature = "authoritative-d4")]
        {
            let stabilizer = self.canonical_caches.shapes[shape.index()].stabilizer;
            let frame = shape.frame();
            if frame == Symmetry::Identity || stabilizer == 1 || stabilizer == u8::MAX {
                return stabilizer;
            }
            let mut result = 0;
            for fixed in Symmetry::ALL {
                if stabilizer & (1 << fixed.fingerprint_code()) != 0 {
                    let physical = frame.inverse().then(fixed).then(frame);
                    result |= 1 << physical.fingerprint_code();
                }
            }
            result
        }
    }
}
