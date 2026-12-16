//! Exact typed source binding for the reviewed split-storage copy/write
//! bodies. Heap validity, initialized regions and ownership are separate.
use super::gc_reserved::method_item_with_attrs;
use syn::parse_quote;

pub(super) fn verify(file: &syn::File) -> Result<(), String> {
    let location = method_item_with_attrs(file, "NodeColumns", "location_mut", &[])?;
    let expected_location: syn::Block = parse_quote!({
        debug_assert!(index < self.capacity());
        (
            &mut self.segments[index >> NODE_SEGMENT_SHIFT],
            index & NODE_SEGMENT_MASK,
        )
    });
    if location.sig
        != parse_quote!(fn location_mut(&mut self, index: usize) -> (&mut NodeSegment, usize))
        || !matches!(location.vis, syn::Visibility::Inherited)
        || location.block != expected_location
    {
        return Err("split mutable location changed".into());
    }
    let write = method_item_with_attrs(file, "NodeColumns", "write_node", &[])?;
    let expected_write: syn::Block = parse_quote!({
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.set_population_word(index, false, population.lo);
            self.set_population_word(index, true, population.hi);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(index, which, child);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(
            index,
            false,
            u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity"),
        );
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(index, true, u8::from(population.saturated));
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location_mut(index);
        let [_nw, _ne, _sw, _se] = children;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.levels[row] =
                u8::try_from(level).or_invariant("HashLife node level exceeded u8 capacity");
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_los[row] = population.lo;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_his[row] = population.hi;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.flags[row] = u8::from(population.saturated);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nws[row] = _nw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nes[row] = _ne;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.sws[row] = _sw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.ses[row] = _se;
        }
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row] = if level == 0 {
                hash_leaf_population(population.lo)
            } else {
                hash_u64_words_with_level(level, [_nw, _ne, _sw, _se].map(u64::from))
            };
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        segment.set_identity_ref(row, identity_ref);
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_identity_ref(node_id(index), identity_ref);
    });
    if write.sig
        != parse_quote!(fn write_node(&mut self, index: usize, level: u32, population: PopulationStat, children: [NodeId; 4], identity_ref: CanonicalNodeRef,) )
        || !matches!(write.vis, syn::Visibility::Inherited)
        || write.block != expected_write
    {
        return Err("split node write changed".into());
    }
    let copy = method_item_with_attrs(file, "NodeColumns", "copy_node", &[])?;
    let expected_copy: syn::Block = parse_quote!({
        if source == target {
            return;
        }
        let source_id = node_id(source);
        let level = self.level(source_id);
        let population = self.population_stat(source_id);
        let children = self.quadrants(source_id);
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        let fingerprint = self.fingerprint(source_id);
        let identity = self.identity_ref(source_id);
        #[cfg(feature = "pooled-loader-scratch")]
        {
            self.set_population_word(target, false, population.lo);
            self.set_population_word(target, true, population.hi);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        for (which, child) in children.iter().copied().enumerate() {
            self.set_child_word(target, which, child);
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(
            target,
            false,
            u8::try_from(level).or_invariant("node level exceeds u8"),
        );
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_byte_word(target, true, u8::from(population.saturated));
        #[cfg(feature = "pooled-loader-scratch")]
        {
            let generation = self.u32_word(target, true);
            self.set_u32_word(target, true, generation & !SLOT_FREE);
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        let (segment, row) = self.location_mut(target);
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.levels[row] = u8::try_from(level).or_invariant("node level exceeds u8");
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_los[row] = population.lo;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.population_his[row] = population.hi;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.flags[row] = u8::from(population.saturated);
        }
        let [_nw, _ne, _sw, _se] = children;
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nws[row] = _nw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.nes[row] = _ne;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.sws[row] = _sw;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        {
            segment.ses[row] = _se;
        }
        #[cfg(not(feature = "compact-arena-fingerprint"))]
        {
            segment.fingerprints[row] = fingerprint;
        }
        #[cfg(not(feature = "pooled-loader-scratch"))]
        segment.set_identity_ref(row, identity);
        #[cfg(all(feature = "resumable-gc", not(feature = "pooled-loader-scratch")))]
        {
            segment.generations[row] &= !SLOT_FREE;
        }
        #[cfg(feature = "pooled-loader-scratch")]
        self.set_identity_ref(node_id(target), identity);
    });
    if copy.sig != parse_quote!(fn copy_node(&mut self, source: usize, target: usize))
        || (copy.vis != parse_quote!(pub(super))
            && copy.vis != parse_quote!(pub(in crate::hashlife)))
        || copy.block != expected_copy
    {
        return Err("split node copy changed".into());
    }
    Ok(())
}
