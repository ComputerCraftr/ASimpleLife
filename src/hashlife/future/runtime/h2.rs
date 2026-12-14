use super::{
    CanonicalJumpKey, ClassSignature, FUTURE_TRANSIENT_MAX_BYTES, Frame, FutureProofBudget,
    HashLifeEngine, hash_words, packed_h2, registry,
};

// Covers four children across seven exact orientation comparisons. Charge this
// before searching, and keep the charge separate from measured primitives.
pub(super) fn parent_credit() -> Option<usize> {
    usize::try_from(packed_h2::bounds().compare_work.checked_mul(28)?).ok()
}

impl HashLifeEngine {
    pub(super) fn resolve_packed_h2(&mut self, key: CanonicalJumpKey) -> Option<Frame> {
        let bounds = packed_h2::bounds();
        let work = bounds
            .build_work
            .checked_add(bounds.canonical_work)?
            .checked_add(bounds.materialize_work)?
            .checked_add(bounds.compare_work)?;
        let bound = usize::try_from(work).ok()?;
        let scratch = bounds
            .scratch_bytes
            .checked_add(bounds.contract_bytes.checked_mul(2)?)?;
        if scratch > FUTURE_TRANSIENT_MAX_BYTES || self.future_state.admission.available() < bound {
            return None;
        }
        self.with_transient_allocation_scope(|engine| {
            if !engine.reserve_optional_transient_bytes(scratch as u128)
                || !engine.debit_packed(key, bound)
            {
                return None;
            }
            let shape = engine.lookup_owned_shape(key.structural)?;
            let bits = engine.canonical_shape_bits_8x8(shape, &mut FutureProofBudget::default())?;
            engine.stats.scheduler.h2_guard.table_builds += 1;
            let mut table = packed_h2::PackedH2::new();
            table.build(bits, bounds.build_work).ok()?;
            let canonical = table.canonical(bounds.canonical_work).ok()?;
            let (packed, _) = table
                .canonical_packed_metered(canonical.symmetry, bounds.materialize_work)
                .ok()?;
            let fingerprint = hash_words(0x5041_434b_4544_4832, packed.words().iter().copied());
            let index = u32::try_from(engine.future_state.experimental.registry.h2.len()).ok()?;
            engine.publish_packed_class(
                key,
                ClassSignature::H2 { index, fingerprint },
                canonical.symmetry,
                registry::stabilizer(canonical.symmetry, canonical.aliases),
                Some(packed),
            )
        })
    }
}
