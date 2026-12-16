use super::{HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER, HashLifeEngine};
impl HashLifeEngine {
    fn dynamic_total_hot_budget(&self) -> usize {
        let canonical_entries = self.canonical_cache_entries().max(1);
        let transient_entries = self.transient_cache_entries().max(canonical_entries);
        let observed_before = self
            .stats
            .gc
            .gc_canonical_cache_entries_before
            .max(canonical_entries);
        let min_budget = (HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER / 1024).max(64);
        let max_budget = (HASHLIFE_TRANSIENT_CACHE_GROWTH_TRIGGER / 4).max(min_budget);
        (observed_before / 4 + transient_entries / 16).clamp(min_budget, max_budget)
    }

    pub(in crate::hashlife) fn rebalance_hot_canonical_budgets(&mut self) {
        let total_budget = self.dynamic_total_hot_budget();
        let packed_weight = self
            .stats
            .canonical_cache
            .canonical_packed_cache_hits
            .max(1);
        let oriented_weight = self
            .stats
            .canonical_cache
            .canonical_oriented_cache_hits
            .max(1);
        let direct_parent_weight = (self.stats.canonical_cache.direct_parent_cached_result_hits
            + self.stats.canonical_cache.direct_parent_winner_hits)
            .max(1);
        let total_weight = packed_weight + oriented_weight + direct_parent_weight;

        self.canonical_caches.hot_packed_budget =
            (total_budget * packed_weight / total_weight).max(1);
        self.canonical_caches.hot_oriented_budget =
            (total_budget * oriented_weight / total_weight).max(1);
        self.canonical_caches.hot_direct_parent_budget =
            (total_budget * direct_parent_weight / total_weight).max(1);

        let assigned = self.canonical_caches.hot_packed_budget
            + self.canonical_caches.hot_oriented_budget
            + self.canonical_caches.hot_direct_parent_budget;
        if assigned < total_budget {
            self.canonical_caches.hot_direct_parent_budget += total_budget - assigned;
        }

        self.trim_hot_canonical_caches_to_budget();
    }

    fn trim_hot_canonical_caches_to_budget(&mut self) {
        if self.canonical_caches.hot_packed.len() > self.canonical_caches.hot_packed_budget {
            self.canonical_caches.hot_packed.clear();
        }
        if self.canonical_caches.hot_oriented.len() > self.canonical_caches.hot_oriented_budget {
            self.canonical_caches.hot_oriented.clear();
        }
        if self.canonical_caches.hot_direct_parent.len()
            > self.canonical_caches.hot_direct_parent_budget
        {
            self.canonical_caches.hot_direct_parent.clear();
        }
    }
}
