//! Budgeted immutable lookups for an exclusively owned source table.
use super::{EMPTY, GROUP_WIDTH, ProbeKey, ProbeTable, group_index, tag};

const GROUP_UNITS: usize = GROUP_WIDTH * 16;

pub(crate) struct ProbeLookupCursor<K> {
    key: K,
    fingerprint: u64,
    group: usize,
    remaining: usize,
    revision: u64,
}

impl<K: Copy + Eq + ProbeKey, V: Copy> ProbeTable<K, V> {
    pub(crate) fn begin_lookup_slice(&self, key: K) -> Option<ProbeLookupCursor<K>> {
        if self.mutation_revision == u64::MAX {
            return None;
        }
        let fingerprint = key.fingerprint();
        Some(ProbeLookupCursor {
            key,
            fingerprint,
            group: if self.controls.is_empty() {
                0
            } else {
                group_index(fingerprint, self.controls.len())
            },
            remaining: self.controls.len(),
            revision: self.mutation_revision,
        })
    }

    /// None is pending; Some(Err) means the source changed; Some(Ok) is the lookup result.
    pub(crate) fn lookup_slice(
        &self,
        cursor: &mut ProbeLookupCursor<K>,
        budget: &mut usize,
    ) -> Option<Result<Option<V>, ()>> {
        if cursor.revision != self.mutation_revision || self.mutation_revision == u64::MAX {
            return Some(Err(()));
        }
        while cursor.remaining != 0 && *budget >= GROUP_UNITS {
            *budget -= GROUP_UNITS;
            let controls = self.controls[cursor.group];
            let mut candidates = controls.matching(tag(cursor.fingerprint));
            while candidates != 0 {
                let lane = candidates.trailing_zeros() as usize;
                let entry = self.entry(cursor.group * GROUP_WIDTH + lane);
                if entry.fingerprint == cursor.fingerprint && entry.key == cursor.key {
                    return Some(Ok(Some(entry.value)));
                }
                candidates &= candidates - 1;
            }
            if controls.matching(EMPTY) != 0 {
                return Some(Ok(None));
            }
            cursor.group = (cursor.group + 1) & (self.controls.len() - 1);
            cursor.remaining -= 1;
        }
        if cursor.remaining == 0 {
            Some(Ok(None))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GROUP_UNITS, ProbeKey, ProbeTable};
    use crate::RequiredExt;
    use crate::probe_table::ProbeMode;

    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Colliding(u32);
    impl ProbeKey for Colliding {
        fn fingerprint(&self) -> u64 {
            17
        }
    }

    #[test]
    fn lookup_yields_per_group_and_rejects_source_mutation() {
        let mut table = ProbeTable::with_capacity(ProbeMode::Mutable, 64);
        for value in 0..40 {
            table
                .try_insert(Colliding(value), value)
                .or_invariant("insert");
        }
        let mut cursor = table
            .begin_lookup_slice(Colliding(39))
            .or_invariant("cursor");
        let mut short = GROUP_UNITS - 1;
        assert_eq!(table.lookup_slice(&mut cursor, &mut short), None);
        assert_eq!(short, GROUP_UNITS - 1);
        let mut polls = 0;
        let found = loop {
            polls += 1;
            let mut budget = GROUP_UNITS;
            if let Some(result) = table.lookup_slice(&mut cursor, &mut budget) {
                break result;
            }
            assert!(polls < 100);
        };
        assert!(polls > 1);
        assert_eq!(found, Ok(Some(39)));
        let mut stale = table
            .begin_lookup_slice(Colliding(39))
            .or_invariant("cursor");
        table.try_insert(Colliding(40), 40).or_invariant("mutation");
        let mut budget = GROUP_UNITS;
        assert_eq!(table.lookup_slice(&mut stale, &mut budget), Some(Err(())));
    }
}
