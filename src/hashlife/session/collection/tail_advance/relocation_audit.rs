use super::{HashLifeOwnedAdvance, Ordering, Owner};

impl HashLifeOwnedAdvance {
    /// Begin a diagnostic relocation preflight on the actual suspended stream.
    /// No node or root is relocated; continuing the advance discards the plan.
    pub fn audit_begin_relocation_plan(&mut self) -> bool {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            cursor.begin_relocation_plan(&mut session.engine)
        } else {
            false
        }
    }

    /// Poll one bounded plan slice. `Some((true, live, spare))` means the
    /// mapping is ready and reports potential append slots after relocation.
    /// `Some((false, 0, 0))` is pending and `None` means refusal.
    pub fn audit_poll_relocation_plan(&mut self) -> Option<(bool, usize, usize)> {
        let cancelled = self
            .cancellation
            .as_ref()
            .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)));
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            if cancelled {
                cursor.abort_relocation_plan(&mut session.engine);
                None
            } else {
                cursor.poll_relocation_plan(&mut session.engine)
            }
        } else {
            None
        }
    }

    /// Bytes of physical node payload copied into each staged row. Index,
    /// marking, generation, and publication metadata are not included.
    pub fn audit_relocation_row_payload_bytes(&self) -> usize {
        2 * std::mem::size_of::<u8>()
            + 3 * std::mem::size_of::<u64>()
            + 4 * std::mem::size_of::<crate::hashlife::NodeId>()
            + std::mem::size_of::<u32>()
    }

    /// Start staging into already free physical rows. This does not publish
    /// any node or change the current root; normal polling discards the stage.
    pub fn audit_begin_relocation_stage(&mut self) -> bool {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            cursor.begin_relocation_stage(&mut session.engine)
        } else {
            false
        }
    }

    /// Poll a bounded staging slice: (complete, fixed, required, available,
    /// copied, candidate tail segments, live rows in the last segment).
    /// Completion is not publication and may represent only a partial suffix.
    pub fn audit_poll_relocation_stage(
        &mut self,
    ) -> Option<(bool, usize, usize, usize, usize, usize, usize)> {
        let cancelled = self
            .cancellation
            .as_ref()
            .is_some_and(|tokens| tokens.iter().any(|token| token.load(Ordering::Relaxed)));
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &mut self.owner) {
            if cancelled {
                cursor.abort_relocation_plan(&mut session.engine);
                None
            } else {
                cursor.poll_relocation_stage(&mut session.engine)
            }
        } else {
            None
        }
    }

    /// Topology obstructions in the completed low-first staged assignment.
    pub fn audit_relocation_stage_order_obstructions(&self) -> Option<(usize, usize)> {
        if let (Some(cursor), Owner::Session(session)) = (self.reserved.stream(), &self.owner) {
            cursor.relocation_stage_order_obstructions(&session.engine)
        } else {
            None
        }
    }
}
