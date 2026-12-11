use std::ops::{Deref, DerefMut};

use super::{DecisionManager, DecisionWorkReceipt, Exhaustion};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future::decision) struct OperationAllowance {
    primitive_limit: u128,
    dispatch_limit: usize,
    dispatch_used: usize,
    primitive_used: u128,
}

impl OperationAllowance {
    pub(in crate::hashlife::future::decision) const fn new(
        primitive_limit: u128,
        dispatch_limit: usize,
    ) -> Self {
        Self {
            primitive_limit,
            dispatch_limit,
            dispatch_used: 0,
            primitive_used: 0,
        }
    }

    pub(in crate::hashlife::future::decision) const fn dispatch_used(self) -> usize {
        self.dispatch_used
    }

    pub(in crate::hashlife::future::decision) const fn remaining_dispatches(self) -> usize {
        self.dispatch_limit.saturating_sub(self.dispatch_used)
    }

    pub(in crate::hashlife::future::decision) const fn remaining_primitives(self) -> u128 {
        self.primitive_limit.saturating_sub(self.primitive_used)
    }

    /// Logical primitive work charged by completed receipt-emitting operations.
    pub(in crate::hashlife::future::decision) const fn primitive_used(self) -> u128 {
        self.primitive_used
    }

    pub(in crate::hashlife::future::decision) fn run<T>(
        &mut self,
        manager: &mut DecisionManager,
        operation: impl FnOnce(&mut DecisionManager) -> Result<T, Exhaustion>,
    ) -> OperationOutcome<T> {
        let before = self.dispatch_used;
        let receipt_before = manager.work_receipt;
        let mut result = match manager.begin_operation_attempt(self) {
            Ok(mut attempt) => operation(&mut attempt),
            Err(error) => Err(error),
        };
        if self.primitive_used > self.primitive_limit || self.dispatch_used > self.dispatch_limit {
            result = Err(Exhaustion::OperationBudget);
        }
        OperationOutcome {
            result,
            operations: self.dispatch_used - before,
            receipt: manager.work_receipt.since(receipt_before),
        }
    }
}

#[derive(Debug)]
pub(in crate::hashlife::future::decision) struct OperationOutcome<T> {
    pub(in crate::hashlife::future::decision) result: Result<T, Exhaustion>,
    pub(in crate::hashlife::future::decision) operations: usize,
    pub(in crate::hashlife::future::decision) receipt: DecisionWorkReceipt,
}

pub(in crate::hashlife::future::decision) struct OperationAttempt<'manager, 'allowance> {
    pub(super) manager: &'manager mut DecisionManager,
    pub(super) allowance: &'allowance mut OperationAllowance,
    pub(super) start: usize,
    pub(super) receipt_start: DecisionWorkReceipt,
}

impl Deref for OperationAttempt<'_, '_> {
    type Target = DecisionManager;

    fn deref(&self) -> &Self::Target {
        self.manager
    }
}

impl DerefMut for OperationAttempt<'_, '_> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.manager
    }
}

impl Drop for OperationAttempt<'_, '_> {
    fn drop(&mut self) {
        let dispatches = self.manager.operations - self.start;
        self.allowance.dispatch_used = self.allowance.dispatch_used.saturating_add(dispatches);
        let primitives = self
            .manager
            .work_receipt
            .since(self.receipt_start)
            .primitive_total()
            .unwrap_or(u128::MAX);
        self.allowance.primitive_used = self.allowance.primitive_used.saturating_add(primitives);
        self.manager.attempt_limit = None;
        self.manager.attempt_primitive_limit = None;
    }
}
