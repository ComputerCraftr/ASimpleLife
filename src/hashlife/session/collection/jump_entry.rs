use super::{HashLifeOwnedAdvance, HashLifeSession, tail_advance};

impl HashLifeSession {
    /// Opt into reclamation polls between committed power-of-two jumps. Each
    /// individual jump still uses the synchronous scheduler.
    #[cfg(feature = "gc-between-jumps")]
    pub fn into_jump_polled_advance(self, generations: u64) -> HashLifeOwnedAdvance {
        let valid = self.current_root.is_some()
            && self.current_generation.checked_add(generations).is_some();
        let mut advance = tail_advance::begin(self, generations, None);
        advance.enable_jump_boundaries(valid);
        advance
    }

    /// Interruptible variant of committed-jump reclamation polling.
    #[cfg(feature = "gc-between-jumps")]
    pub(crate) fn into_jump_polled_advance_interruptible(
        self,
        generations: u64,
        pause: std::sync::Arc<std::sync::atomic::AtomicBool>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    ) -> HashLifeOwnedAdvance {
        let valid = self.current_root.is_some()
            && self.current_generation.checked_add(generations).is_some();
        let mut advance = tail_advance::begin(self, generations, Some([pause, stop]));
        advance.enable_jump_boundaries(valid);
        advance
    }
}
