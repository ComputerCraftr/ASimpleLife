use std::mem::size_of;
use std::sync::atomic::{AtomicU32, Ordering};

use crate::hashing::hash_words;
use crate::probe_table::{
    ProbeKey, ProbeKeyEqualityReceipt, ProbeMode, ProbePrimitiveReceipt, ProbeTable,
};

mod accounting;
mod allowance;
mod bundle;
mod lifecycle;
mod storage;
pub(in crate::hashlife::future::decision) use allowance::{OperationAllowance, OperationAttempt};
#[allow(
    unused_imports,
    reason = "production symbolic candidates consume this lifecycle boundary incrementally"
)]
pub(super) use bundle::{ManagerBundle, PublishedRoots};
pub(in crate::hashlife::future::decision) use storage::try_vec_with_exact_capacity;
pub(in crate::hashlife::future) use storage::{CapacityUsage, DecisionWorkReceipt};
pub(super) use storage::{ScratchBudget, ScratchCharge};

pub(super) const HARD_MAX_NODES: usize = 65_536;
pub(super) const HARD_MAX_OPERATIONS: usize = 1_000_000;
// Optional per-attempt ceiling, not a guarantee that any derivation fits.
// Keep this representable on 32-bit hosts; dynamic credits normally bind first.
pub(super) const HARD_MAX_PRIMITIVE_WORK: usize = 1_000_000_000;
pub(super) const HARD_MAX_SCRATCH_BYTES: usize = 8 * 1024 * 1024;

const INITIAL_CAPACITY: usize = 256;
const APPLY_STACK_CAPACITY: usize = 512;
const COMPUTED_HIGH_WATER: usize = 48_000;
const BRANCH_DOMAIN: u64 = 0x4445_4349_5349_4f4e;
const APPLY_DOMAIN: u64 = 0x4445_4349_5349_4f41;
const IMPORT_DOMAIN: u64 = 0x4445_4349_4d50_4f52;
static NEXT_SCOPE_TOKEN: AtomicU32 = AtomicU32::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecisionLimits {
    pub(super) max_nodes: usize,
    pub(super) max_operations: usize,
    pub(super) max_scratch_bytes: usize,
}

impl DecisionLimits {
    pub(super) const DIAGNOSTIC: Self = Self {
        max_nodes: HARD_MAX_NODES,
        max_operations: HARD_MAX_OPERATIONS,
        max_scratch_bytes: HARD_MAX_SCRATCH_BYTES,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Exhaustion {
    Allocation,
    ByteBudget,
    NodeBudget,
    OperationBudget,
    TableBudget,
    IdentifierSpace,
    ScopeMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TemplateToken(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ManagerToken(u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ContractScope {
    manager: ManagerToken,
    template: TemplateToken,
    variant: u8,
}

pub(super) fn new_template_token() -> Result<TemplateToken, Exhaustion> {
    next_scope_token().map(TemplateToken)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
// Equality authenticates a checked 32-bit manager epoch. Probe fingerprints
// intentionally use only the 32-bit slot because each table is manager-scoped.
pub(super) struct NodeId(u64);

impl NodeId {
    pub(super) const FALSE: Self = Self(0);
    pub(super) const TRUE: Self = Self(1);

    fn new(index: u32, owner: ManagerToken) -> Self {
        Self(if index < 2 {
            u64::from(index)
        } else {
            (u64::from(owner.0) << u32::BITS) | u64::from(index)
        })
    }

    fn belongs_to(self, owner: ManagerToken) -> bool {
        let index = self.slot();
        self.0 >> u32::BITS == if index.0 < 2 { 0 } else { u64::from(owner.0) }
    }

    fn slot(self) -> SlotId {
        let bytes = self.0.to_le_bytes();
        SlotId(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn index(self) -> Result<usize, Exhaustion> {
        self.slot().index()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SlotId(u32);

impl SlotId {
    const FALSE: Self = Self(0);
    const TRUE: Self = Self(1);

    fn index(self) -> Result<usize, Exhaustion> {
        usize::try_from(self.0).map_err(|_| Exhaustion::IdentifierSpace)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BranchKey {
    variable: u16,
    low: SlotId,
    high: SlotId,
}

impl ProbeKey for BranchKey {
    fn fingerprint(&self) -> u64 {
        hash_words(
            BRANCH_DOMAIN,
            [
                u64::from(self.variable),
                u64::from(self.low.0),
                u64::from(self.high.0),
            ],
        )
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        if self.variable != other.variable {
            return equality_receipt(false, 1);
        }
        if self.low != other.low {
            return equality_receipt(false, 2);
        }
        equality_receipt(self.high == other.high, 3)
    }
}

#[derive(Clone, Copy, Debug)]
enum Node {
    Terminal(u64),
    Branch(BranchKey),
}

#[derive(Clone, Copy, Debug)]
struct Row {
    node: Node,
    marked: bool,
    remap: SlotId,
}

impl Row {
    fn new(node: Node) -> Self {
        Self {
            node,
            marked: false,
            remap: SlotId::FALSE,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BinaryOp {
    Add,
    And,
    Equal(u64),
    Or,
    Xor,
    Select(SlotId),
}

impl BinaryOp {
    fn code(self) -> (u64, u64) {
        match self {
            Self::Add => (0, 0),
            Self::And => (1, 0),
            Self::Equal(value) => (2, value),
            Self::Or => (3, 0),
            Self::Xor => (4, 0),
            Self::Select(condition) => (5, u64::from(condition.0)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ApplyKey {
    operation: BinaryOp,
    left: SlotId,
    right: SlotId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ImportKey(NodeId);

impl ProbeKey for ImportKey {
    fn fingerprint(&self) -> u64 {
        hash_words(IMPORT_DOMAIN, [u64::from(self.0.slot().0)])
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        equality_receipt(self.0 == other.0, 1)
    }
}

#[derive(Clone, Copy)]
struct ImportEntry {
    source: NodeId,
    result: Option<NodeId>,
}

impl ProbeKey for ApplyKey {
    fn fingerprint(&self) -> u64 {
        let (operation, parameter) = self.operation.code();
        hash_words(
            APPLY_DOMAIN,
            [
                operation,
                parameter,
                u64::from(self.left.0),
                u64::from(self.right.0),
            ],
        )
    }

    fn equality_receipt(&self, other: &Self) -> ProbeKeyEqualityReceipt {
        if self.operation != other.operation {
            return equality_receipt(false, 1);
        }
        if self.left != other.left {
            return equality_receipt(false, 2);
        }
        equality_receipt(self.right == other.right, 3)
    }
}

fn equality_receipt(equal: bool, comparisons: u128) -> ProbeKeyEqualityReceipt {
    ProbeKeyEqualityReceipt {
        equal,
        primitives: ProbePrimitiveReceipt {
            logical_compare: comparisons,
            ..ProbePrimitiveReceipt::default()
        },
        complete: true,
    }
}

#[derive(Clone, Copy)]
enum Frame {
    Enter(ApplyKey),
    Finish(ApplyKey, u16, ApplyKey, ApplyKey),
}

pub(super) struct DecisionManager {
    limits: DecisionLimits,
    nodes: Vec<Row>,
    terminals: [Option<SlotId>; 9],
    unique: ProbeTable<BranchKey, SlotId>,
    computed: ProbeTable<ApplyKey, SlotId>,
    apply_stack: Vec<Frame>,
    import_index: ProbeTable<ImportKey, ()>,
    import_entries: Vec<ImportEntry>,
    operations: usize,
    expanded_apply_operations: usize,
    attempt_limit: Option<usize>,
    attempt_primitive_limit: Option<u128>,
    token: ManagerToken,
    binding: Option<(TemplateToken, u8)>,
    storage: ScratchBudget,
    allocated_charge: usize,
    work_receipt: DecisionWorkReceipt,
}

impl DecisionManager {
    pub(super) fn new(
        limits: DecisionLimits,
        scratch: &mut ScratchBudget,
    ) -> Result<Self, Exhaustion> {
        Self::new_metered(limits, scratch).0
    }

    pub(in crate::hashlife::future::decision) fn new_metered(
        limits: DecisionLimits,
        scratch: &mut ScratchBudget,
    ) -> (Result<Self, Exhaustion>, DecisionWorkReceipt) {
        let mut work_receipt = DecisionWorkReceipt::default();
        let result = (|| {
            if limits.max_nodes > HARD_MAX_NODES
                || limits.max_operations > HARD_MAX_OPERATIONS
                || limits.max_scratch_bytes > HARD_MAX_SCRATCH_BYTES
                || limits.max_scratch_bytes != scratch.limit()
                || limits.max_nodes < 2
            {
                return Err(Exhaustion::ByteBudget);
            }
            let initial = limits.max_nodes.min(INITIAL_CAPACITY);
            let node_reservation = scratch.candidate_nodes(2, limits.max_nodes)?;
            let fixed = size_of::<Self>() + APPLY_STACK_CAPACITY * size_of::<Frame>();
            let table_bytes = ProbeTable::<BranchKey, SlotId>::allocation_bytes_for_capacity(16)
                .map_err(|_| Exhaustion::ByteBudget)?
                + ProbeTable::<ApplyKey, SlotId>::allocation_bytes_for_capacity(16)
                    .map_err(|_| Exhaustion::ByteBudget)?
                + ProbeTable::<ImportKey, ()>::allocation_bytes_for_capacity(16)
                    .map_err(|_| Exhaustion::ByteBudget)?;
            let reservation = scratch
                .candidate_wide((fixed + initial * size_of::<Row>()) as u128 + table_bytes)?;
            let token = ManagerToken(next_scope_token()?);
            let (nodes, receipt) = storage::try_vec_with_exact_capacity(initial);
            work_receipt.merge(receipt);
            let mut nodes = nodes?;
            let (unique, receipt) = ProbeTable::try_with_capacity_metered(ProbeMode::Scratch, 16);
            work_receipt.merge(receipt.into());
            let unique = unique.map_err(probe_allocation_error)?;
            let (computed, receipt) = ProbeTable::try_with_capacity_metered(ProbeMode::Scratch, 16);
            work_receipt.merge(receipt.into());
            let computed = computed.map_err(probe_allocation_error)?;
            let (import_index, receipt) =
                ProbeTable::try_with_capacity_metered(ProbeMode::Scratch, 16);
            work_receipt.merge(receipt.into());
            let import_index = import_index.map_err(probe_allocation_error)?;
            let (apply_stack, receipt) = storage::try_vec_with_exact_capacity(APPLY_STACK_CAPACITY);
            work_receipt.merge(receipt);
            let apply_stack = apply_stack?;
            let allocated_charge = size_of::<Self>()
                + nodes.capacity() * size_of::<Row>()
                + apply_stack.capacity() * size_of::<Frame>()
                + unique.allocated_bytes()
                + computed.allocated_bytes()
                + import_index.allocated_bytes();
            reservation.commit(allocated_charge)?;
            nodes.push(Row::new(Node::Terminal(0)));
            nodes.push(Row::new(Node::Terminal(1)));
            node_reservation.commit();
            let mut terminals = [None; 9];
            terminals[0] = Some(SlotId::FALSE);
            terminals[1] = Some(SlotId::TRUE);
            Ok(Self {
                limits,
                nodes,
                terminals,
                unique,
                computed,
                apply_stack,
                import_index,
                import_entries: Vec::new(),
                operations: 0,
                expanded_apply_operations: 0,
                attempt_limit: None,
                attempt_primitive_limit: None,
                token,
                binding: None,
                storage: scratch.clone(),
                allocated_charge,
                work_receipt,
            })
        })();
        (result, work_receipt)
    }

    pub(super) fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[cfg(test)]
    pub(in crate::hashlife::future::decision) fn node_capacity(&self) -> usize {
        self.nodes.capacity()
    }

    pub(super) fn shares_budget(&self, budget: &ScratchBudget) -> bool {
        self.storage.shares_allowance(budget)
    }

    pub(super) fn operation_count(&self) -> usize {
        self.operations
    }

    pub(in crate::hashlife::future::decision) const fn accumulated_work_receipt(
        &self,
    ) -> DecisionWorkReceipt {
        self.work_receipt
    }

    pub(super) fn capacity_usage(&self) -> CapacityUsage {
        self.storage.usage()
    }

    pub(super) fn expanded_apply_count(&self) -> usize {
        self.expanded_apply_operations
    }

    pub(in crate::hashlife::future::decision) fn begin_operation_attempt<'manager, 'allowance>(
        &'manager mut self,
        allowance: &'allowance mut OperationAllowance,
    ) -> Result<OperationAttempt<'manager, 'allowance>, Exhaustion> {
        if self.attempt_limit.is_some() {
            return Err(Exhaustion::ScopeMismatch);
        }
        // Probe and allocation receipts are exact components, but manager
        // control flow is not yet fully decomposed into WorkCost primitives.
        let receipt_start = self.work_receipt;
        let primitive_start = receipt_start
            .primitive_total()
            .ok_or(Exhaustion::OperationBudget)?;
        self.attempt_primitive_limit = Some(
            primitive_start
                .checked_add(allowance.remaining_primitives())
                .ok_or(Exhaustion::OperationBudget)?,
        );
        self.work_receipt.mark_incomplete();
        let start = self.operations;
        self.attempt_limit = Some(
            start
                .saturating_add(allowance.remaining_dispatches())
                .min(self.limits.max_operations),
        );
        Ok(OperationAttempt {
            manager: self,
            allowance,
            start,
            receipt_start,
        })
    }

    pub(super) fn begin_contract(
        &mut self,
        template: TemplateToken,
        variant: u8,
    ) -> Result<ContractScope, Exhaustion> {
        if self
            .binding
            .is_some_and(|binding| binding != (template, variant))
        {
            return Err(Exhaustion::ScopeMismatch);
        }
        self.charge_operation()?;
        self.binding = Some((template, variant));
        // Clearing is safe only between complete derivations. Resolved entries
        // remain shared across concrete tiles until this pressure boundary.
        if self.computed.len() >= COMPUTED_HIGH_WATER {
            self.computed.clear();
        }
        self.apply_stack.clear();
        Ok(ContractScope {
            manager: self.token,
            template,
            variant,
        })
    }

    pub(super) fn owns(&self, scope: ContractScope) -> bool {
        scope.manager == self.token && self.binding == Some((scope.template, scope.variant))
    }

    fn current_scope(&self) -> Option<ContractScope> {
        self.binding.map(|(template, variant)| ContractScope {
            manager: self.token,
            template,
            variant,
        })
    }

    pub(super) fn variable(&mut self, variable: u16) -> Result<NodeId, Exhaustion> {
        self.branch(variable, NodeId::FALSE, NodeId::TRUE)
    }

    pub(super) fn constant(&mut self, value: u64) -> Result<NodeId, Exhaustion> {
        self.constant_slot(value).map(|slot| self.externalize(slot))
    }

    fn constant_slot(&mut self, value: u64) -> Result<SlotId, Exhaustion> {
        self.charge_operation()?;
        let index = usize::try_from(value).map_err(|_| Exhaustion::IdentifierSpace)?;
        let slot = self
            .terminals
            .get(index)
            .ok_or(Exhaustion::IdentifierSpace)?;
        if let Some(id) = slot {
            return Ok(*id);
        }
        let node_reservation = self.reserve_node()?;
        let id = self.next_slot()?;
        self.nodes.push(Row::new(Node::Terminal(value)));
        node_reservation.commit();
        self.terminals[index] = Some(id);
        Ok(id)
    }

    pub(super) fn add(&mut self, left: NodeId, right: NodeId) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::Add, left, right)
    }

    pub(super) fn and(&mut self, left: NodeId, right: NodeId) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::And, left, right)
    }

    pub(super) fn or(&mut self, left: NodeId, right: NodeId) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::Or, left, right)
    }

    pub(super) fn xor(&mut self, left: NodeId, right: NodeId) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::Xor, left, right)
    }

    pub(super) fn not(&mut self, value: NodeId) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::Equal(0), value, NodeId::FALSE)
    }

    pub(super) fn equals(&mut self, value: NodeId, expected: u64) -> Result<NodeId, Exhaustion> {
        self.apply(BinaryOp::Equal(expected), value, NodeId::FALSE)
    }

    pub(super) fn evaluate(&self, id: NodeId, assignment: &[bool]) -> Option<u64> {
        let mut slot = self.owned_slot(id).ok()?;
        loop {
            match self.node_by_slot(slot).ok()? {
                Node::Terminal(value) => return Some(value),
                Node::Branch(branch) => {
                    slot = if *assignment.get(usize::from(branch.variable))? {
                        branch.high
                    } else {
                        branch.low
                    };
                }
            }
        }
    }

    fn apply(
        &mut self,
        operation: BinaryOp,
        left: NodeId,
        right: NodeId,
    ) -> Result<NodeId, Exhaustion> {
        // A warm root lookup is still analysis work. Each dispatched frame
        // below also pays for its bounded cofactor/probe/assembly operations.
        let left = self.owned_slot(left)?;
        let right = self.owned_slot(right)?;
        self.charge_operation()?;
        let root = ApplyKey {
            operation,
            left,
            right,
        };
        if let Some(result) = self.computed_get(root)? {
            return Ok(self.externalize(result));
        }
        let result = self.apply_uncached(root);
        self.apply_stack.clear();
        result.map(|slot| self.externalize(slot))
    }

    fn apply_uncached(&mut self, root: ApplyKey) -> Result<SlotId, Exhaustion> {
        self.apply_stack.clear();
        self.push_frame(Frame::Enter(root))?;
        while let Some(frame) = self.apply_stack.pop() {
            self.charge_operation()?;
            match frame {
                Frame::Enter(key) => self.enter_apply(key)?,
                Frame::Finish(key, variable, low_key, high_key) => {
                    let low = self.computed_get(low_key)?.ok_or(Exhaustion::TableBudget)?;
                    let high = self
                        .computed_get(high_key)?
                        .ok_or(Exhaustion::TableBudget)?;
                    let result = self.branch_slots(variable, low, high)?;
                    self.computed_insert(key, result)?;
                }
            }
        }
        self.computed_get(root)?.ok_or(Exhaustion::TableBudget)
    }

    fn enter_apply(&mut self, key: ApplyKey) -> Result<(), Exhaustion> {
        if self.computed_get(key)?.is_some() {
            return Ok(());
        }
        self.expanded_apply_operations += 1;
        if let Some(result) = self.terminal_result(key)? {
            return self.computed_insert(key, result);
        }
        let variable = if let BinaryOp::Select(condition) = key.operation {
            self.variable_of(condition)?
                .into_iter()
                .chain(self.variable_of(key.left)?)
                .chain(self.variable_of(key.right)?)
                .min()
                .ok_or(Exhaustion::IdentifierSpace)?
        } else {
            self.top_variable(key.left, key.right)?
        };
        let (low_left, high_left) = self.cofactors(key.left, variable)?;
        let (low_right, high_right) = self.cofactors(key.right, variable)?;
        let (low_operation, high_operation) = if let BinaryOp::Select(condition) = key.operation {
            let (low, high) = self.cofactors(condition, variable)?;
            (BinaryOp::Select(low), BinaryOp::Select(high))
        } else {
            (key.operation, key.operation)
        };
        let high = ApplyKey {
            operation: high_operation,
            left: high_left,
            right: high_right,
        };
        let low = ApplyKey {
            operation: low_operation,
            left: low_left,
            right: low_right,
        };
        self.push_frame(Frame::Finish(key, variable, low, high))?;
        if self.computed_get(high)?.is_none() {
            self.push_frame(Frame::Enter(high))?;
        }
        if self.computed_get(low)?.is_none() {
            self.push_frame(Frame::Enter(low))?;
        }
        Ok(())
    }

    fn terminal_result(&mut self, key: ApplyKey) -> Result<Option<SlotId>, Exhaustion> {
        if let BinaryOp::Select(condition) = key.operation {
            if key.left == key.right {
                return Ok(Some(key.left));
            }
            return match self.terminal(condition)? {
                Some(0) => Ok(Some(key.right)),
                Some(1) => Ok(Some(key.left)),
                Some(_) => Err(Exhaustion::IdentifierSpace),
                None => Ok(None),
            };
        }
        let (Some(left), Some(right)) = (self.terminal(key.left)?, self.terminal(key.right)?)
        else {
            return Ok(None);
        };
        let value = match key.operation {
            BinaryOp::Add => left.checked_add(right).ok_or(Exhaustion::IdentifierSpace)?,
            BinaryOp::And => u64::from(left != 0 && right != 0),
            BinaryOp::Equal(expected) => u64::from(left == expected),
            BinaryOp::Or => u64::from(left != 0 || right != 0),
            BinaryOp::Xor => u64::from((left != 0) ^ (right != 0)),
            BinaryOp::Select(_) => return Err(Exhaustion::IdentifierSpace),
        };
        self.constant_slot(value).map(Some)
    }

    fn top_variable(&self, left: SlotId, right: SlotId) -> Result<u16, Exhaustion> {
        self.variable_of(left)?
            .into_iter()
            .chain(self.variable_of(right)?)
            .min()
            .ok_or(Exhaustion::IdentifierSpace)
    }

    fn variable_of(&self, id: SlotId) -> Result<Option<u16>, Exhaustion> {
        Ok(match self.node_by_slot(id)? {
            Node::Terminal(_) => None,
            Node::Branch(branch) => Some(branch.variable),
        })
    }

    fn cofactors(&self, id: SlotId, variable: u16) -> Result<(SlotId, SlotId), Exhaustion> {
        Ok(match self.node_by_slot(id)? {
            Node::Branch(branch) if branch.variable == variable => (branch.low, branch.high),
            _ => (id, id),
        })
    }

    fn terminal(&self, id: SlotId) -> Result<Option<u64>, Exhaustion> {
        Ok(match self.node_by_slot(id)? {
            Node::Terminal(value) => Some(value),
            Node::Branch(_) => None,
        })
    }

    fn node(&self, id: NodeId) -> Result<Node, Exhaustion> {
        self.node_by_slot(self.owned_slot(id)?)
    }

    fn node_by_slot(&self, id: SlotId) -> Result<Node, Exhaustion> {
        self.nodes
            .get(id.index()?)
            .map(|row| row.node)
            .ok_or(Exhaustion::IdentifierSpace)
    }

    fn owned_slot(&self, id: NodeId) -> Result<SlotId, Exhaustion> {
        if !id.belongs_to(self.token) {
            return Err(Exhaustion::ScopeMismatch);
        }
        let slot = id.slot();
        self.nodes
            .get(slot.index()?)
            .map(|_| slot)
            .ok_or(Exhaustion::IdentifierSpace)
    }

    fn externalize(&self, slot: SlotId) -> NodeId {
        NodeId::new(slot.0, self.token)
    }

    fn computed_get(&mut self, key: ApplyKey) -> Result<Option<SlotId>, Exhaustion> {
        self.preflight_primitives(accounting::lookup_envelope(self.computed.capacity(), 3))?;
        let (value, receipt) = self
            .computed
            .get_with_fingerprint_metered(&key, key.fingerprint());
        self.record_work(receipt.into());
        Ok(value)
    }

    fn computed_insert(&mut self, key: ApplyKey, result: SlotId) -> Result<(), Exhaustion> {
        let bytes = self
            .computed
            .reservation_bytes_for_insert_with_fingerprint(&key, key.fingerprint())
            .map_err(|_| Exhaustion::TableBudget)?;
        let reservation = self.storage.candidate_wide(bytes)?;
        let before = self.computed.allocated_bytes();
        let remaining_work = self.remaining_primitive_work()?;
        let (reserved, reserve_receipt) =
            self.computed.try_reserve_metered_bounded(1, remaining_work);
        self.record_work(reserve_receipt.into());
        reserved.map_err(|error| match error {
            crate::probe_table::ProbeReserveError::CapacityOverflow => Exhaustion::TableBudget,
            crate::probe_table::ProbeReserveError::WorkLimitExceeded => Exhaustion::OperationBudget,
            _ => Exhaustion::Allocation,
        })?;
        let inserted = self
            .computed
            .try_insert_with_fingerprint(key, key.fingerprint(), result);
        let additional = self.computed.allocated_bytes() - before;
        reservation.commit(additional)?;
        self.allocated_charge += additional;
        inserted.map(|_| ()).map_err(|_| Exhaustion::Allocation)
    }

    fn branch(&mut self, variable: u16, low: NodeId, high: NodeId) -> Result<NodeId, Exhaustion> {
        let low = self.owned_slot(low)?;
        let high = self.owned_slot(high)?;
        self.branch_slots(variable, low, high)
            .map(|slot| self.externalize(slot))
    }

    fn branch_slots(
        &mut self,
        variable: u16,
        low: SlotId,
        high: SlotId,
    ) -> Result<SlotId, Exhaustion> {
        self.node_by_slot(low)?;
        self.node_by_slot(high)?;
        self.charge_operation()?;
        if low == high {
            return Ok(low);
        }
        let key = BranchKey {
            variable,
            low,
            high,
        };
        self.preflight_primitives(accounting::lookup_envelope(self.unique.capacity(), 3))?;
        let (existing, lookup_receipt) = self
            .unique
            .get_with_fingerprint_metered(&key, key.fingerprint());
        self.record_work(lookup_receipt.into());
        if let Some(id) = existing {
            return Ok(id);
        }
        let bytes = self
            .unique
            .reservation_bytes_for_insert_with_fingerprint(&key, key.fingerprint())
            .map_err(|_| Exhaustion::TableBudget)?;
        let node_reservation = self.reserve_node()?;
        let reservation = self.storage.candidate_wide(bytes)?;
        let before = self.unique.allocated_bytes();
        let remaining_work = self.remaining_primitive_work()?;
        let (reserved, reserve_receipt) =
            self.unique.try_reserve_metered_bounded(1, remaining_work);
        self.record_work(reserve_receipt.into());
        reserved.map_err(|error| match error {
            crate::probe_table::ProbeReserveError::CapacityOverflow => Exhaustion::TableBudget,
            crate::probe_table::ProbeReserveError::WorkLimitExceeded => Exhaustion::OperationBudget,
            _ => Exhaustion::Allocation,
        })?;
        let id = self.next_slot()?;
        let inserted = self
            .unique
            .try_insert_with_fingerprint(key, key.fingerprint(), id);
        let additional = self.unique.allocated_bytes() - before;
        reservation.commit(additional)?;
        self.allocated_charge += additional;
        inserted.map_err(|_| Exhaustion::Allocation)?;
        self.nodes.push(Row::new(Node::Branch(key)));
        node_reservation.commit();
        Ok(id)
    }

    fn reserve_node(&mut self) -> Result<storage::NodeReservation, Exhaustion> {
        if self.nodes.len() == self.limits.max_nodes {
            return Err(Exhaustion::NodeBudget);
        }
        let node_reservation = self.storage.candidate_nodes(1, self.limits.max_nodes)?;
        if self.nodes.len() == self.nodes.capacity() {
            let capacity = (self.nodes.capacity() * 2).min(self.limits.max_nodes);
            let reservation = self.storage.candidate(capacity * size_of::<Row>())?;
            self.preflight_primitives(accounting::copy_envelope::<Row>(self.nodes.len()))?;
            let (candidate, allocation) = storage::try_vec_with_exact_capacity(capacity);
            self.record_work(allocation);
            let mut candidate = candidate?;
            candidate.extend_from_slice(&self.nodes);
            let mut copy = DecisionWorkReceipt::default();
            copy.record_copy_bytes(self.nodes.len() * size_of::<Row>());
            self.record_work(copy);
            let additional = (capacity - self.nodes.capacity()) * size_of::<Row>();
            self.nodes = candidate;
            reservation.commit(additional)?;
            self.allocated_charge += additional;
        }
        Ok(node_reservation)
    }

    fn next_slot(&self) -> Result<SlotId, Exhaustion> {
        u32::try_from(self.nodes.len())
            .map(SlotId)
            .map_err(|_| Exhaustion::IdentifierSpace)
    }

    fn charge_operation(&mut self) -> Result<(), Exhaustion> {
        if self.operations == self.limits.max_operations
            || self
                .attempt_limit
                .is_some_and(|limit| self.operations >= limit)
        {
            return Err(Exhaustion::OperationBudget);
        }
        self.operations += 1;
        Ok(())
    }

    pub(super) fn record_work(&mut self, receipt: DecisionWorkReceipt) {
        self.work_receipt.merge(receipt);
        debug_assert!(self.attempt_primitive_limit.is_none_or(|limit| {
            self.work_receipt
                .primitive_total()
                .is_some_and(|used| used <= limit)
        }));
    }

    pub(super) fn preflight_primitives(&self, envelope: Option<u128>) -> Result<(), Exhaustion> {
        let Some(limit) = self.attempt_primitive_limit else {
            return Ok(());
        };
        let current = self
            .work_receipt
            .primitive_total()
            .ok_or(Exhaustion::OperationBudget)?;
        let envelope = envelope.ok_or(Exhaustion::OperationBudget)?;
        current
            .checked_add(envelope)
            .filter(|required| *required <= limit)
            .map(|_| ())
            .ok_or(Exhaustion::OperationBudget)
    }

    pub(super) fn remaining_primitive_work(&self) -> Result<u128, Exhaustion> {
        let Some(limit) = self.attempt_primitive_limit else {
            return Ok(u128::MAX);
        };
        let used = self
            .work_receipt
            .primitive_total()
            .ok_or(Exhaustion::OperationBudget)?;
        limit.checked_sub(used).ok_or(Exhaustion::OperationBudget)
    }

    fn push_frame(&mut self, frame: Frame) -> Result<(), Exhaustion> {
        if self.apply_stack.len() == self.apply_stack.capacity() {
            return Err(Exhaustion::TableBudget);
        }
        self.apply_stack.push(frame);
        Ok(())
    }
}

fn next_scope_token() -> Result<u32, Exhaustion> {
    let mut current = NEXT_SCOPE_TOKEN.load(Ordering::Relaxed);
    loop {
        let next = current.checked_add(1).ok_or(Exhaustion::IdentifierSpace)?;
        match NEXT_SCOPE_TOKEN.compare_exchange_weak(
            current,
            next,
            Ordering::Relaxed,
            Ordering::Relaxed,
        ) {
            Ok(_) => return Ok(current),
            Err(observed) => current = observed,
        }
    }
}

fn probe_allocation_error(error: crate::probe_table::ProbeReserveError) -> Exhaustion {
    match error {
        crate::probe_table::ProbeReserveError::CapacityOverflow => Exhaustion::ByteBudget,
        _ => Exhaustion::Allocation,
    }
}

impl Drop for DecisionManager {
    fn drop(&mut self) {
        self.storage.release_nodes(self.nodes.len());
        self.storage.release(self.allocated_charge);
    }
}
