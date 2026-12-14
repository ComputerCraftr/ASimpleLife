use super::bundle::PublishedRoots;
use super::{
    ApplyKey, BinaryOp, BranchKey, ContractScope, DecisionLimits, DecisionManager,
    DecisionWorkReceipt, Exhaustion, Frame, HARD_MAX_NODES, HARD_MAX_OPERATIONS,
    HARD_MAX_SCRATCH_BYTES, ImportEntry, ImportKey, ManagerToken, Node, NodeId, OperationAllowance,
    ProbeKey, Row, ScratchBudget, SlotId, accounting, new_template_token, next_scope_token,
    size_of, storage,
};
use crate::RequiredExt;

struct RootSlice<'a> {
    scope: ContractScope,
    roots: &'a mut [NodeId],
}

impl PublishedRoots for RootSlice<'_> {
    fn scope(&self) -> ContractScope {
        self.scope
    }

    fn root_count(&self) -> usize {
        self.roots.len()
    }

    fn visit_roots(&self, visitor: &mut dyn FnMut(NodeId)) {
        self.roots.iter().copied().for_each(visitor);
    }

    fn set_scope(&mut self, scope: ContractScope) {
        self.scope = scope;
    }

    fn visit_roots_mut(&mut self, visitor: &mut dyn FnMut(&mut NodeId)) {
        self.roots.iter_mut().for_each(visitor);
    }
}

impl DecisionManager {
    pub(in crate::hashlife::future::decision) fn import_substituted(
        &mut self,
        source: &Self,
        source_scope: ContractScope,
        roots: &[NodeId],
        replacements: &[NodeId],
        output: &mut [NodeId],
    ) -> Result<(), Exhaustion> {
        self.clear_import_scratch();
        let result =
            self.import_substituted_inner(source, source_scope, roots, replacements, output);
        self.clear_import_scratch();
        result
    }

    fn import_substituted_inner(
        &mut self,
        source: &Self,
        source_scope: ContractScope,
        roots: &[NodeId],
        replacements: &[NodeId],
        output: &mut [NodeId],
    ) -> Result<(), Exhaustion> {
        if !source.owns(source_scope)
            || roots.len() != output.len()
            || !self.storage.shares_allowance(&source.storage)
        {
            return Err(Exhaustion::ScopeMismatch);
        }
        for root in roots {
            source.node(*root)?;
        }
        for replacement in replacements {
            self.node(*replacement)?;
        }

        for &root in roots {
            self.touch_import_node(root)?;
        }
        let mut cursor = 0;
        while cursor < self.import_entries.len() {
            self.charge_operation()?;
            let id = self.import_entries[cursor].source;
            if let Node::Branch(key) = source.node(id)? {
                let low = key.low.index()?;
                let high = key.high.index()?;
                if low >= id.index()? || high >= id.index()? {
                    return Err(Exhaustion::ScopeMismatch);
                }
                source.node_by_slot(key.low)?;
                source.node_by_slot(key.high)?;
                self.touch_import_node(source.externalize(key.low))?;
                self.touch_import_node(source.externalize(key.high))?;
            }
            cursor += 1;
        }

        self.import_entries
            .sort_unstable_by_key(|entry| entry.source.slot());
        for index in 0..self.import_entries.len() {
            self.charge_operation()?;
            let source_id = self.import_entries[index].source;
            let result = match source.node(source_id)? {
                Node::Terminal(value) => self.constant(value)?,
                Node::Branch(key) => {
                    let condition = *replacements
                        .get(usize::from(key.variable))
                        .ok_or(Exhaustion::IdentifierSpace)?;
                    let low = self
                        .import_entry(source.externalize(key.low))?
                        .result
                        .ok_or(Exhaustion::ScopeMismatch)?;
                    let high = self
                        .import_entry(source.externalize(key.high))?
                        .result
                        .ok_or(Exhaustion::ScopeMismatch)?;
                    self.select(condition, high, low)?
                }
            };
            self.import_entries[index].result = Some(result);
        }
        for &root in roots {
            self.import_entry(root)?
                .result
                .ok_or(Exhaustion::ScopeMismatch)?;
        }
        for (&root, output) in roots.iter().zip(output) {
            *output = self
                .import_entry(root)?
                .result
                .or_invariant("preflighted output");
        }
        Ok(())
    }

    fn clear_import_scratch(&mut self) {
        self.import_entries.clear();
        self.import_index.clear();
    }

    fn touch_import_node(&mut self, source: NodeId) -> Result<(), Exhaustion> {
        let key = ImportKey(source);
        let fingerprint = key.fingerprint();
        self.preflight_primitives(accounting::lookup_envelope(self.import_index.capacity(), 1))?;
        let (existing, lookup_receipt) = self
            .import_index
            .get_with_fingerprint_metered(&key, fingerprint);
        self.record_work(lookup_receipt.into());
        if existing.is_some() {
            return Ok(());
        }
        self.reserve_import_entry()?;
        let table_bytes = self
            .import_index
            .reservation_bytes_for_insert_with_fingerprint(&key, fingerprint)
            .map_err(|_| Exhaustion::TableBudget)?;
        let reservation = self.storage.candidate_wide(table_bytes)?;
        let before = self.import_index.allocated_bytes();
        let remaining_work = self.remaining_primitive_work()?;
        let (reserved, reserve_receipt) = self
            .import_index
            .try_reserve_metered_bounded(1, remaining_work);
        self.record_work(reserve_receipt.into());
        reserved.map_err(|error| match error {
            crate::probe_table::ProbeReserveError::CapacityOverflow => Exhaustion::TableBudget,
            crate::probe_table::ProbeReserveError::WorkLimitExceeded => Exhaustion::OperationBudget,
            _ => Exhaustion::Allocation,
        })?;
        let inserted = self
            .import_index
            .try_insert_with_fingerprint(key, fingerprint, ());
        let additional = self.import_index.allocated_bytes() - before;
        reservation.commit(additional)?;
        self.allocated_charge += additional;
        inserted.map_err(|_| Exhaustion::Allocation)?;
        self.import_entries.push(ImportEntry {
            source,
            result: None,
        });
        Ok(())
    }

    fn reserve_import_entry(&mut self) -> Result<(), Exhaustion> {
        if self.import_entries.len() < self.import_entries.capacity() {
            return Ok(());
        }
        if self.import_entries.len() == HARD_MAX_NODES {
            return Err(Exhaustion::NodeBudget);
        }
        let capacity = self
            .import_entries
            .capacity()
            .max(2)
            .checked_mul(2)
            .map(|capacity| capacity.min(HARD_MAX_NODES))
            .ok_or(Exhaustion::ByteBudget)?;
        let reservation = self
            .storage
            .candidate(capacity * size_of::<ImportEntry>())?;
        self.preflight_primitives(accounting::copy_envelope::<ImportEntry>(
            self.import_entries.len(),
        ))?;
        let (candidate, allocation) = storage::try_vec_with_exact_capacity(capacity);
        self.record_work(allocation);
        let mut candidate = candidate?;
        candidate.extend_from_slice(&self.import_entries);
        let mut copy = DecisionWorkReceipt::default();
        copy.record_copy_bytes(self.import_entries.len() * size_of::<ImportEntry>());
        self.record_work(copy);
        let additional = (capacity - self.import_entries.capacity()) * size_of::<ImportEntry>();
        self.import_entries = candidate;
        reservation.commit(additional)?;
        self.allocated_charge += additional;
        Ok(())
    }

    fn import_entry(&self, source: NodeId) -> Result<&ImportEntry, Exhaustion> {
        self.import_entries
            .binary_search_by_key(&source.slot(), |entry| entry.source.slot())
            .ok()
            .and_then(|index| self.import_entries.get(index))
            .filter(|entry| entry.source == source)
            .ok_or(Exhaustion::ScopeMismatch)
    }

    fn select(
        &mut self,
        condition: NodeId,
        high: NodeId,
        low: NodeId,
    ) -> Result<NodeId, Exhaustion> {
        let condition_slot = self.owned_slot(condition)?;
        let high_slot = self.owned_slot(high)?;
        let low_slot = self.owned_slot(low)?;
        if high == low {
            return Ok(high);
        }
        if let Some(value) = self.terminal(condition_slot)? {
            return match value {
                0 => Ok(low),
                1 => Ok(high),
                _ => Err(Exhaustion::IdentifierSpace),
            };
        }
        if let Node::Branch(key) = self.node_by_slot(condition_slot)?
            && key.low == SlotId::FALSE
            && key.high == SlotId::TRUE
            && self
                .variable_of(high_slot)?
                .is_none_or(|variable| key.variable < variable)
            && self
                .variable_of(low_slot)?
                .is_none_or(|variable| key.variable < variable)
        {
            return self.branch(key.variable, low, high);
        }
        // Shannon cofactoring avoids materializing two products and a sum
        // solely to reorder a condition under the destination variable order.
        self.apply(BinaryOp::Select(condition_slot), high, low)
    }

    /// All externally retained roots not supplied here become stale. No node
    /// index is reused until every surviving reference has been remapped.
    pub(in crate::hashlife::future::decision) fn compact(
        &mut self,
        scope: ContractScope,
        roots: &mut [NodeId],
    ) -> Result<ContractScope, Exhaustion> {
        let mut published = RootSlice { scope, roots };
        self.compact_published_roots(&mut published)?;
        Ok(published.scope)
    }

    pub(in crate::hashlife::future::decision) fn compact_unpublished(
        &mut self,
    ) -> Result<(), Exhaustion> {
        let Some(scope) = self.current_scope() else {
            return Ok(());
        };
        self.compact(scope, &mut []).map(|_| ())
    }

    pub(in crate::hashlife::future::decision) fn validate_published_roots<R: PublishedRoots>(
        &self,
        published: &R,
    ) -> Result<(), Exhaustion> {
        if !self.owns(published.scope()) || !self.apply_stack.is_empty() {
            return Err(Exhaustion::ScopeMismatch);
        }
        let mut count = 0_usize;
        let mut validation = Ok(());
        published.visit_roots(&mut |root| {
            count = count.saturating_add(1);
            if validation.is_ok() {
                validation = self.node(root).map(|_| ());
            }
        });
        validation?;
        if count != published.root_count() {
            return Err(Exhaustion::ScopeMismatch);
        }
        for (index, row) in self.nodes.iter().enumerate() {
            if let Node::Branch(key) = row.node
                && (key.low.index()? >= index || key.high.index()? >= index)
            {
                return Err(Exhaustion::ScopeMismatch);
            }
        }
        Ok(())
    }

    pub(in crate::hashlife::future::decision) fn compact_published_roots<R: PublishedRoots>(
        &mut self,
        published: &mut R,
    ) -> Result<(), Exhaustion> {
        self.validate_published_roots(published)?;
        let token = ManagerToken(next_scope_token()?);
        for row in &mut self.nodes {
            row.marked = false;
        }
        self.nodes[0].marked = true;
        self.nodes[1].marked = true;
        published.visit_roots(&mut |root| {
            self.nodes[root.index().or_invariant("validated published root")].marked = true;
        });
        for index in (0..self.nodes.len()).rev() {
            if self.nodes[index].marked
                && let Node::Branch(key) = self.nodes[index].node
            {
                self.nodes[key.low.index()?].marked = true;
                self.nodes[key.high.index()?].marked = true;
            }
        }
        let mut live = 0;
        let mut branches = 0;
        for row in &mut self.nodes {
            if row.marked {
                row.remap = SlotId(u32::try_from(live).map_err(|_| Exhaustion::IdentifierSpace)?);
                live += 1;
                branches += usize::from(matches!(row.node, Node::Branch(_)));
            }
        }
        if !self.unique.can_rebuild_without_allocation(branches) {
            return Err(Exhaustion::TableBudget);
        }
        let mut remapped = 0_usize;
        published.visit_roots_mut(&mut |root| {
            *root = NodeId::new(
                self.nodes[root.index().or_invariant("validated published root")]
                    .remap
                    .0,
                token,
            );
            remapped += 1;
        });
        debug_assert_eq!(remapped, published.root_count());
        published.set_scope(ContractScope {
            manager: token,
            ..published.scope()
        });
        self.unique.clear();
        let old_computed = self.computed.allocated_bytes();
        self.computed.release_storage();
        self.storage.release(old_computed);
        self.allocated_charge -= old_computed;
        self.clear_import_scratch();
        self.terminals.fill(None);
        for index in 0..self.nodes.len() {
            if !self.nodes[index].marked {
                continue;
            }
            let target = self.nodes[index].remap;
            let node = match self.nodes[index].node {
                Node::Terminal(value) => {
                    self.terminals[usize::try_from(value).or_invariant("bounded terminal")] =
                        Some(target);
                    Node::Terminal(value)
                }
                Node::Branch(key) => {
                    let key = BranchKey {
                        variable: key.variable,
                        low: self.nodes[key.low.index().or_invariant("validated low")].remap,
                        high: self.nodes[key.high.index().or_invariant("validated high")].remap,
                    };
                    self.unique
                        .try_insert_with_fingerprint(key, key.fingerprint(), target)
                        .or_invariant("preflighted in-place decision index rebuild");
                    Node::Branch(key)
                }
            };
            // Do not overwrite old-ID mark/remap metadata while packing rows.
            self.nodes[target.index().or_invariant("bounded target")].node = node;
        }
        let dead = self.nodes.len() - live;
        self.nodes.truncate(live);
        self.storage.release_nodes(dead);
        self.token = token;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{
        ApplyKey, BranchKey, ContractScope, DecisionLimits, DecisionManager, Exhaustion, Frame,
        HARD_MAX_OPERATIONS, HARD_MAX_SCRATCH_BYTES, ManagerToken, Node, NodeId,
        OperationAllowance, ProbeKey, RequiredExt, Row, ScratchBudget, SlotId, new_template_token,
    };

    fn manager(budget: &mut ScratchBudget) -> (DecisionManager, ContractScope) {
        let mut manager = DecisionManager::new(DecisionLimits::DIAGNOSTIC, budget)
            .or_invariant("bounded test manager");
        let scope = manager
            .begin_contract(new_template_token().or_invariant("template"), 0)
            .or_invariant("manager scope");
        (manager, scope)
    }

    fn assert_send<T: Send>() {}

    #[test]
    fn manager_constructor_returns_the_same_receipt_it_retains_for_audit() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let (manager, receipt) =
            DecisionManager::new_metered(DecisionLimits::DIAGNOSTIC, &mut budget);
        let manager = manager.or_invariant("metered manager");

        assert_eq!(receipt, manager.accumulated_work_receipt());
        assert_eq!(receipt.allocator_calls(), 8);
        assert!(receipt.allocated_bytes() > 0);
        assert!(receipt.is_complete());
    }

    #[test]
    fn attempt_allowance_bounds_work_and_preserves_warm_retry_state() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let (mut manager, _) = manager(&mut budget);
        let x = manager.variable(0).or_invariant("x");
        let y = manager.variable(1).or_invariant("y");
        let before = manager.operation_count();

        let mut denied_budget = OperationAllowance::new(1, HARD_MAX_OPERATIONS);
        let denied = denied_budget.run(&mut manager, |manager| manager.xor(x, y));
        assert_eq!(denied.result, Err(Exhaustion::OperationBudget));
        assert_eq!(denied.operations, 1);
        assert!(!denied.receipt.is_complete());
        assert!(!denied.receipt.overflowed());
        assert_eq!(denied.receipt.primitives().checked_total(), Some(0));
        assert_eq!(denied_budget.primitive_used(), 0);
        assert_eq!(denied_budget.dispatch_used(), 1);
        assert_eq!(manager.operation_count(), before + 1);

        let mut retry_budget = OperationAllowance::new(4_096, HARD_MAX_OPERATIONS);
        let retry = retry_budget.run(&mut manager, |manager| manager.xor(x, y));
        let root = retry.result.or_invariant("bounded retry");
        assert!(retry.operations <= 4_096);
        let primitive_work = retry
            .receipt
            .primitives()
            .checked_total()
            .or_invariant("bounded primitive receipt");
        assert!(primitive_work <= 4_096);
        assert_eq!(retry_budget.primitive_used(), primitive_work);
        assert!(!retry.receipt.is_complete());
        assert_eq!(
            retry.receipt.allocator_calls() == 0,
            retry.receipt.allocated_bytes() == 0
        );
        assert!(manager.accumulated_work_receipt().allocator_calls() >= 5);
        assert_eq!(manager.evaluate(root, &[true, false]), Some(1));
        assert!(manager.operation_count() > before);
    }

    #[test]
    fn colliding_unique_probe_receipt_stays_within_primitive_allowance() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let (mut manager, _) = manager(&mut budget);
        let groups = manager.unique.capacity() * 8 / 7 / 16;
        assert!(groups <= 256);
        let mut buckets = vec![None; groups * 128];
        let (first, second) = (0..=u16::MAX)
            .find_map(|variable| {
                let key = BranchKey {
                    variable,
                    low: SlotId::FALSE,
                    high: SlotId::TRUE,
                };
                let fingerprint = key.fingerprint();
                let tag = usize::from(fingerprint.to_be_bytes()[0] >> 1);
                let group = usize::from(fingerprint.to_le_bytes()[0]) & (groups - 1);
                let bucket = tag * groups + group;
                buckets[bucket]
                    .replace(variable)
                    .map(|previous| (previous, variable))
            })
            .or_invariant("colliding branch fingerprints");
        manager.variable(first).or_invariant("first collision key");

        let mut allowance = OperationAllowance::new(4_096, HARD_MAX_OPERATIONS);
        let outcome = allowance.run(&mut manager, |manager| manager.variable(second));
        outcome.result.or_invariant("colliding branch insertion");
        let charged = outcome
            .receipt
            .primitive_total()
            .or_invariant("collision receipt");

        assert!(charged > 0);
        assert!(charged <= 4_096);
        assert_eq!(allowance.primitive_used(), charged);
    }

    #[test]
    fn one_allowance_aggregates_work_across_managers() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let (mut first, _) = manager(&mut budget);
        let (mut second, _) = manager(&mut budget);
        let mut allowance = OperationAllowance::new(1, 1);

        let first_outcome = allowance.run(&mut first, |manager| manager.variable(0));
        assert_eq!(first_outcome.result, Err(Exhaustion::OperationBudget));
        assert_eq!(first_outcome.operations, 1);
        let second_outcome = allowance.run(&mut second, |manager| manager.variable(0));
        assert_eq!(second_outcome.result, Err(Exhaustion::OperationBudget));
        assert_eq!(second_outcome.operations, 0);
        assert_eq!(allowance.dispatch_used(), 1);
        assert_eq!(allowance.remaining_dispatches(), 0);
        assert_eq!(allowance.remaining_primitives(), 1);
    }

    #[test]
    fn shared_allowance_aggregates_live_nodes_across_managers() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let limits = DecisionLimits {
            max_nodes: 6,
            ..DecisionLimits::DIAGNOSTIC
        };
        let mut first = DecisionManager::new(limits, &mut budget).or_invariant("first manager");
        let mut second = DecisionManager::new(limits, &mut budget).or_invariant("second manager");
        first.variable(0).or_invariant("fifth aggregate node");
        second.variable(0).or_invariant("sixth aggregate node");

        assert_eq!(first.variable(1), Err(Exhaustion::NodeBudget));
        assert_eq!(budget.usage().retained_nodes, 6);
        assert_eq!(budget.usage().transient_nodes, 0);
        assert_eq!(budget.usage().peak_nodes, 6);
        drop(first);
        assert_eq!(budget.usage().retained_nodes, 3);
        second.variable(1).or_invariant("released aggregate nodes");
    }

    #[test]
    fn hot_manager_storage_keeps_external_handles_out_of_internal_keys() {
        assert_eq!(std::mem::size_of::<SlotId>(), 4);
        assert_eq!(std::mem::size_of::<NodeId>(), 8);
        assert_eq!(std::mem::size_of::<BranchKey>(), 12);
        assert!(std::mem::size_of::<ApplyKey>() <= 24);
        assert!(std::mem::size_of::<Row>() <= 24);
        assert!(std::mem::size_of::<Frame>() <= 80);
    }

    #[test]
    fn node_handles_authenticate_full_32_bit_manager_owners() {
        assert_send::<DecisionManager>();
        let owner = ManagerToken(u32::from(u16::MAX) + 1);
        let other = ManagerToken(owner.0 + 1);
        let id = NodeId::new(u32::from(u16::MAX), owner);

        assert_eq!(id.slot(), SlotId(u32::from(u16::MAX)));
        assert!(id.belongs_to(owner));
        assert!(!id.belongs_to(other));
        assert_ne!(id, NodeId::new(id.slot().0, other));
        assert!(NodeId::FALSE.belongs_to(owner));
        assert!(NodeId::TRUE.belongs_to(other));
    }

    #[test]
    fn substitution_preserves_numeric_terminals_and_reorders_variables_exactly() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let (mut source, scope) = manager(&mut budget);
        let x = source.variable(0).or_invariant("x");
        let y = source.variable(1).or_invariant("y");
        let twice_y = source.add(y, y).or_invariant("twice y");
        let root = source.add(x, twice_y).or_invariant("numeric root");
        let (mut target, _) = manager(&mut budget);
        let b = target.variable(1).or_invariant("b");
        let a = target.variable(0).or_invariant("a");
        let mut imported = [NodeId::FALSE];
        target
            .import_substituted(&source, scope, &[root], &[b, a], &mut imported)
            .or_invariant("simultaneous substitution");
        for bits in 0..4 {
            let assignment = [bits & 1 != 0, bits & 2 != 0];
            assert_eq!(
                target.evaluate(imported[0], &assignment),
                Some(u64::from(assignment[1]) + 2 * u64::from(assignment[0]))
            );
        }
        assert!(budget.owned() < 1024 * 1024);
    }

    #[test]
    fn tiny_reachable_import_reuses_scratch_despite_large_source_residue() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let (mut source, source_scope) = manager(&mut budget);
        let root = source.variable(0).or_invariant("tiny root");
        for variable in 1..4096 {
            source.variable(variable).or_invariant("unrelated node");
        }
        assert!(source.node_count() > 4096);

        let (mut target, _) = manager(&mut budget);
        let replacement = target.variable(0).or_invariant("replacement");
        let mut output = [NodeId::FALSE];
        let operations_before = target.operation_count();
        target
            .import_substituted(&source, source_scope, &[root], &[replacement], &mut output)
            .or_invariant("first tiny import");
        assert_eq!(output, [replacement]);
        assert!(target.operation_count() - operations_before < 32);
        assert!(target.import_entries.capacity() <= 4);
        assert!(target.import_entries.is_empty());
        assert_eq!(target.import_index.len(), 0);

        let retained = budget.owned();
        let peak = budget.peak();
        let capacity = target.import_entries.capacity();
        for _ in 0..16 {
            output = [NodeId::FALSE];
            target
                .import_substituted(&source, source_scope, &[root], &[replacement], &mut output)
                .or_invariant("repeated tiny import");
            assert_eq!(output, [replacement]);
            assert_eq!(target.import_entries.capacity(), capacity);
            assert!(target.import_entries.is_empty());
            assert_eq!(target.import_index.len(), 0);
            assert_eq!(budget.owned(), retained);
            assert_eq!(budget.peak(), peak);
        }
    }

    #[test]
    fn quiescent_compaction_reclaims_residue_and_invalidates_old_scopes() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let baseline = budget.owned();
        let (mut source, scope) = manager(&mut budget);
        let x = source.variable(0).or_invariant("x");
        let y = source.variable(1).or_invariant("y");
        let root = source.xor(x, y).or_invariant("xor");
        for index in 2..128 {
            source.variable(index).or_invariant("dead residue");
        }
        let before = source.node_count();
        let mut roots = [root];
        let next = source
            .compact(scope, &mut roots)
            .or_invariant("in-place collection");
        assert!(source.node_count() * 4 < before);
        assert!(!source.owns(scope));
        assert!(source.owns(next));
        assert_eq!(source.evaluate(roots[0], &[true, false]), Some(1));
        assert_eq!(source.evaluate(roots[0], &[true, true]), Some(0));
        for (index, row) in source.nodes.iter().enumerate() {
            if let Node::Branch(key) = row.node {
                assert!(key.low.index().or_invariant("low") < index);
                assert!(key.high.index().or_invariant("high") < index);
            }
        }
        let (mut target, _) = manager(&mut budget);
        let mut output = [NodeId::FALSE];
        assert_eq!(
            target.import_substituted(&source, scope, &roots, &[NodeId::FALSE; 2], &mut output),
            Err(Exhaustion::ScopeMismatch)
        );
        drop(target);
        drop(source);
        assert_eq!(budget.owned(), baseline);
    }

    #[test]
    fn hard_pressure_collection_and_next_node_need_no_second_arena() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let limits = DecisionLimits {
            max_nodes: 128,
            ..DecisionLimits::DIAGNOSTIC
        };
        let mut source = DecisionManager::new(limits, &mut budget).or_invariant("manager");
        let scope = source
            .begin_contract(new_template_token().or_invariant("template"), 0)
            .or_invariant("scope");
        let root = source.variable(0).or_invariant("live node");
        for variable in 1..126 {
            source
                .variable(variable)
                .or_invariant("unreachable residue");
        }
        assert_eq!(source.variable(127), Err(Exhaustion::NodeBudget));
        let pressure = budget
            .hold(budget.limit() - budget.owned())
            .or_invariant("hard pressure");
        let peak = budget.peak();
        let mut roots = [root];
        let next = source
            .compact(scope, &mut roots)
            .or_invariant("allocation-free recovery");
        assert_eq!(source.node_count(), 3);
        assert!(source.owns(next));
        let new = source.variable(127).or_invariant("reclaimed tail slot");
        assert_eq!(source.node_count(), 4);
        assert_eq!(source.evaluate(new, &[true; 128]), Some(1));
        assert_eq!(budget.peak(), peak);
        drop(pressure);
    }

    #[test]
    fn failed_apply_releases_transient_frames_before_reclamation() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let limits = DecisionLimits {
            max_nodes: 8,
            ..DecisionLimits::DIAGNOSTIC
        };
        let mut source = DecisionManager::new(limits, &mut budget).or_invariant("manager");
        let scope = source
            .begin_contract(new_template_token().or_invariant("template"), 0)
            .or_invariant("scope");
        let x = source.variable(0).or_invariant("live variable");
        let y = source.variable(1).or_invariant("live variable");
        for variable in 2..6 {
            source.variable(variable).or_invariant("residue");
        }
        assert_eq!(source.xor(x, y), Err(Exhaustion::NodeBudget));
        assert!(source.apply_stack.is_empty());
        let mut roots = [x, y];
        source
            .compact(scope, &mut roots)
            .or_invariant("collect after failure");
        let result = source
            .xor(roots[0], roots[1])
            .or_invariant("retry after recovery");
        assert_eq!(source.evaluate(result, &[true, false]), Some(1));
        assert_eq!(source.evaluate(result, &[true, true]), Some(0));
    }

    #[test]
    fn denied_import_publishes_nothing_and_retry_preserves_existing_roots() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let (mut source, source_scope) = manager(&mut budget);
        let root = source.variable(0).or_invariant("source variable");
        let (mut target, target_scope) = manager(&mut budget);
        let input = target.variable(1).or_invariant("retained target variable");
        let before = target.node_count();
        let pressure = budget
            .hold(budget.limit() - budget.owned())
            .or_invariant("hard pressure");
        let mut output = [NodeId::TRUE];
        assert_eq!(
            target.import_substituted(&source, source_scope, &[root], &[input], &mut output),
            Err(Exhaustion::ByteBudget)
        );
        assert_eq!(output, [NodeId::TRUE]);
        assert_eq!(target.node_count(), before);
        assert!(target.import_entries.is_empty());
        assert_eq!(target.import_index.len(), 0);
        assert!(target.owns(target_scope));
        assert_eq!(target.evaluate(input, &[false, true]), Some(1));
        drop(pressure);
        target
            .import_substituted(&source, source_scope, &[root], &[input], &mut output)
            .or_invariant("retry without unpublished cache entries");
        assert_eq!(output, [input]);
        assert_eq!(target.evaluate(input, &[true, false]), Some(0));
    }

    #[test]
    fn coincident_foreign_ids_cannot_be_used_as_substitution_inputs() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let (mut source, source_scope) = manager(&mut budget);
        let foreign = source.variable(0).or_invariant("source variable");
        let (mut target, _) = manager(&mut budget);
        let local = target.variable(1).or_invariant("target variable");
        assert_eq!(foreign.index(), local.index());
        assert_ne!(foreign, local);
        let mut output = [NodeId::TRUE];
        assert_eq!(
            target.import_substituted(&source, source_scope, &[foreign], &[foreign], &mut output),
            Err(Exhaustion::ScopeMismatch)
        );
        assert_eq!(output, [NodeId::TRUE]);
        assert_eq!(target.evaluate(foreign, &[true, false]), None);
        assert_eq!(target.xor(foreign, local), Err(Exhaustion::ScopeMismatch));
        target
            .import_substituted(&source, source_scope, &[foreign], &[local], &mut output)
            .or_invariant("owned replacement");
        assert_eq!(output, [local]);
    }

    #[test]
    fn ternary_cofactoring_matches_numeric_oracle_for_every_variable_order() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("shared budget");
        let (mut target, _) = manager(&mut budget);
        let variables = [
            target.variable(0).or_invariant("first variable"),
            target.variable(1).or_invariant("middle variable"),
            target.variable(2).or_invariant("last variable"),
        ];
        let twice = target
            .add(variables[2], variables[2])
            .or_invariant("twice last");
        let high = target
            .add(variables[0], twice)
            .or_invariant("numeric high branch");
        let low = target
            .xor(variables[0], variables[1])
            .or_invariant("low branch");
        let compound = target
            .xor(variables[0], variables[2])
            .or_invariant("compound condition");
        for (index, condition) in variables.into_iter().chain([compound]).enumerate() {
            let result = target
                .select(condition, high, low)
                .or_invariant("ordered ternary function");
            for bits in 0_u8..8 {
                let assignment = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
                let truth = if index < 3 {
                    assignment[index]
                } else {
                    assignment[0] ^ assignment[2]
                };
                let high_value = u64::from(assignment[0]) + 2 * u64::from(assignment[2]);
                let low_value = u64::from(assignment[0] ^ assignment[1]);
                assert_eq!(
                    target.evaluate(result, &assignment),
                    Some(if truth { high_value } else { low_value })
                );
            }
        }
        assert_eq!(target.select(NodeId::FALSE, high, low), Ok(low));
        assert_eq!(target.select(NodeId::TRUE, high, low), Ok(high));
        let invalid = target.constant(2).or_invariant("non-Boolean condition");
        assert_eq!(
            target.select(invalid, high, low),
            Err(Exhaustion::IdentifierSpace)
        );
    }
}
