use std::mem::size_of;
use std::sync::{Arc, Mutex, PoisonError};

use super::{Exhaustion, HARD_MAX_SCRATCH_BYTES};
use crate::hashlife::work::PrimitiveWorkV1;
use crate::probe_table::ProbeWorkReceipt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) struct DecisionWorkReceipt {
    primitives: PrimitiveWorkV1,
    allocator_calls: u128,
    allocated_bytes: u128,
    complete: bool,
    overflowed: bool,
}

impl Default for DecisionWorkReceipt {
    fn default() -> Self {
        Self {
            primitives: PrimitiveWorkV1::default(),
            allocator_calls: 0,
            allocated_bytes: 0,
            complete: true,
            overflowed: false,
        }
    }
}

impl DecisionWorkReceipt {
    pub(in crate::hashlife::future::decision) fn primitive_total(self) -> Option<u128> {
        self.primitives.checked_total()
    }
    pub(in crate::hashlife::future) const fn primitives(self) -> PrimitiveWorkV1 {
        self.primitives
    }

    pub(in crate::hashlife::future) const fn allocator_calls(self) -> u128 {
        self.allocator_calls
    }

    pub(in crate::hashlife::future) const fn allocated_bytes(self) -> u128 {
        self.allocated_bytes
    }

    pub(in crate::hashlife::future) const fn is_complete(self) -> bool {
        self.complete && !self.overflowed
    }

    pub(in crate::hashlife::future) const fn overflowed(self) -> bool {
        self.overflowed
    }

    pub(in crate::hashlife::future::decision) fn mark_incomplete(&mut self) {
        self.complete = false;
    }

    pub(super) fn record_allocation(&mut self, calls: u128, bytes: u128) {
        merge_counter(&mut self.allocator_calls, calls, &mut self.overflowed);
        merge_counter(&mut self.allocated_bytes, bytes, &mut self.overflowed);
    }

    pub(super) fn record_copy_bytes(&mut self, bytes: usize) {
        merge_counter(
            &mut self.primitives.copy_word,
            bytes.div_ceil(size_of::<u64>()) as u128,
            &mut self.overflowed,
        );
    }

    pub(in crate::hashlife::future::decision) fn merge(&mut self, other: Self) {
        macro_rules! merge_primitive {
            ($field:ident) => {
                merge_counter(
                    &mut self.primitives.$field,
                    other.primitives.$field,
                    &mut self.overflowed,
                );
            };
        }
        merge_primitive!(logical_scalar_arithmetic);
        merge_primitive!(logical_boolean);
        merge_primitive!(logical_compare);
        merge_primitive!(word_load_64);
        merge_primitive!(word_store_64);
        merge_primitive!(control_byte_compare);
        merge_primitive!(init_word);
        merge_primitive!(copy_word);
        merge_counter(
            &mut self.allocator_calls,
            other.allocator_calls,
            &mut self.overflowed,
        );
        merge_counter(
            &mut self.allocated_bytes,
            other.allocated_bytes,
            &mut self.overflowed,
        );
        self.complete &= other.complete;
        self.overflowed |= other.overflowed;
    }

    pub(in crate::hashlife::future) fn since(self, before: Self) -> Self {
        let Some(primitives) = checked_sub_primitives(self.primitives, before.primitives) else {
            return Self::overflow();
        };
        let (Some(allocator_calls), Some(allocated_bytes)) = (
            self.allocator_calls.checked_sub(before.allocator_calls),
            self.allocated_bytes.checked_sub(before.allocated_bytes),
        ) else {
            return Self::overflow();
        };
        Self {
            primitives,
            allocator_calls,
            allocated_bytes,
            complete: self.complete && before.complete,
            overflowed: self.overflowed || before.overflowed,
        }
    }

    fn overflow() -> Self {
        Self {
            complete: false,
            overflowed: true,
            ..Self::default()
        }
    }
}

impl From<ProbeWorkReceipt> for DecisionWorkReceipt {
    fn from(receipt: ProbeWorkReceipt) -> Self {
        Self {
            primitives: PrimitiveWorkV1 {
                logical_scalar_arithmetic: receipt.primitives.logical_scalar_arithmetic,
                logical_boolean: receipt.primitives.logical_boolean,
                logical_compare: receipt.primitives.logical_compare,
                word_load_64: receipt.primitives.word_load_64,
                word_store_64: receipt.primitives.word_store_64,
                control_byte_compare: receipt.primitives.control_byte_compare,
                init_word: receipt.primitives.init_word,
                copy_word: receipt.primitives.copy_word,
            },
            allocator_calls: receipt.allocator_calls,
            allocated_bytes: receipt.allocated_bytes,
            complete: receipt.key_equality_complete,
            overflowed: receipt.overflowed,
        }
    }
}

pub(in crate::hashlife::future::decision) fn try_vec_with_exact_capacity<T>(
    capacity: usize,
) -> (Result<Vec<T>, Exhaustion>, DecisionWorkReceipt) {
    let mut receipt = DecisionWorkReceipt::default();
    receipt.record_allocation(1, 0);
    let mut values = Vec::new();
    if values.try_reserve_exact(capacity).is_err() {
        return (Err(Exhaustion::Allocation), receipt);
    }
    let Some(bytes) = values.capacity().checked_mul(size_of::<T>()) else {
        receipt.overflowed = true;
        return (Err(Exhaustion::ByteBudget), receipt);
    };
    receipt.allocated_bytes = bytes as u128;
    if values.capacity() != capacity {
        return (Err(Exhaustion::ByteBudget), receipt);
    }
    (Ok(values), receipt)
}

fn merge_counter(target: &mut u128, amount: u128, overflowed: &mut bool) {
    if let Some(value) = target.checked_add(amount) {
        *target = value;
    } else {
        *overflowed = true;
    }
}

fn checked_sub_primitives(
    value: PrimitiveWorkV1,
    before: PrimitiveWorkV1,
) -> Option<PrimitiveWorkV1> {
    Some(PrimitiveWorkV1 {
        logical_scalar_arithmetic: value
            .logical_scalar_arithmetic
            .checked_sub(before.logical_scalar_arithmetic)?,
        logical_boolean: value.logical_boolean.checked_sub(before.logical_boolean)?,
        logical_compare: value.logical_compare.checked_sub(before.logical_compare)?,
        word_load_64: value.word_load_64.checked_sub(before.word_load_64)?,
        word_store_64: value.word_store_64.checked_sub(before.word_store_64)?,
        control_byte_compare: value
            .control_byte_compare
            .checked_sub(before.control_byte_compare)?,
        init_word: value.init_word.checked_sub(before.init_word)?,
        copy_word: value.copy_word.checked_sub(before.copy_word)?,
    })
}

#[derive(Clone, Copy)]
struct Usage {
    limit: usize,
    owned: usize,
    reserved: usize,
    nodes_owned: usize,
    nodes_reserved: usize,
    peak: usize,
    peak_nodes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife::future) struct CapacityUsage {
    pub(in crate::hashlife::future) limit_bytes: usize,
    pub(in crate::hashlife::future) retained_bytes: usize,
    pub(in crate::hashlife::future) transient_bytes: usize,
    pub(in crate::hashlife::future) retained_nodes: usize,
    pub(in crate::hashlife::future) transient_nodes: usize,
    pub(in crate::hashlife::future) peak_bytes: usize,
    pub(in crate::hashlife::future) peak_nodes: usize,
}

/// Clones share one allowance; they never create independent allocation credit.
#[derive(Clone)]
pub(crate) struct ScratchBudget {
    usage: Arc<Mutex<Usage>>,
}

impl ScratchBudget {
    pub(crate) fn new(limit: usize) -> Result<Self, Exhaustion> {
        Self::new_metered(limit).map(|(budget, _)| budget)
    }

    pub(crate) fn new_metered(limit: usize) -> Result<(Self, DecisionWorkReceipt), Exhaustion> {
        let metadata = size_of::<Mutex<Usage>>() + 2 * size_of::<usize>();
        if !(metadata..=HARD_MAX_SCRATCH_BYTES).contains(&limit) {
            return Err(Exhaustion::ByteBudget);
        }
        let mut receipt = DecisionWorkReceipt::default();
        receipt.record_allocation(1, metadata as u128);
        Ok((
            Self {
                // Stable Rust has no Arc::try_new; this allocation remains
                // process-aborting on allocator exhaustion rather than typed.
                usage: Arc::new(Mutex::new(Usage {
                    limit,
                    owned: metadata,
                    reserved: 0,
                    nodes_owned: 0,
                    nodes_reserved: 0,
                    peak: metadata,
                    peak_nodes: 0,
                })),
            },
            receipt,
        ))
    }

    pub(crate) fn limit(&self) -> usize {
        self.with_usage(|usage| usage.limit)
    }

    pub(crate) fn shares_allowance(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.usage, &other.usage)
    }

    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<(), Exhaustion> {
        self.candidate(bytes)?.commit(bytes)
    }

    pub(crate) fn hold(&self, bytes: usize) -> Result<ScratchCharge, Exhaustion> {
        self.candidate(bytes)?.commit(bytes)?;
        Ok(ScratchCharge {
            budget: self.clone(),
            bytes,
        })
    }

    pub(crate) fn try_hold_vec_exact<T>(
        &self,
        capacity: usize,
    ) -> (
        Result<(Vec<T>, ScratchCharge), Exhaustion>,
        DecisionWorkReceipt,
    ) {
        let bytes = match capacity.checked_mul(size_of::<T>()) {
            Some(bytes) => bytes,
            None => return (Err(Exhaustion::ByteBudget), DecisionWorkReceipt::default()),
        };
        let charge = match self.hold(bytes) {
            Ok(charge) => charge,
            Err(error) => return (Err(error), DecisionWorkReceipt::default()),
        };
        let (values, receipt) = try_vec_with_exact_capacity(capacity);
        (values.map(|values| (values, charge)), receipt)
    }

    pub(crate) fn peak(&self) -> usize {
        self.with_usage(|usage| usage.peak)
    }

    pub(crate) fn owned(&self) -> usize {
        self.with_usage(|usage| usage.owned)
    }

    pub(in crate::hashlife::future) fn usage(&self) -> CapacityUsage {
        self.with_usage(|usage| CapacityUsage {
            limit_bytes: usage.limit,
            retained_bytes: usage.owned,
            transient_bytes: usage.reserved,
            retained_nodes: usage.nodes_owned,
            transient_nodes: usage.nodes_reserved,
            peak_bytes: usage.peak,
            peak_nodes: usage.peak_nodes,
        })
    }

    pub(super) fn candidate_nodes(
        &self,
        count: usize,
        limit: usize,
    ) -> Result<NodeReservation, Exhaustion> {
        self.with_usage(|usage| {
            let reserved = usage
                .nodes_reserved
                .checked_add(count)
                .ok_or(Exhaustion::NodeBudget)?;
            let total = usage
                .nodes_owned
                .checked_add(reserved)
                .ok_or(Exhaustion::NodeBudget)?;
            if total > limit {
                return Err(Exhaustion::NodeBudget);
            }
            usage.nodes_reserved = reserved;
            usage.peak_nodes = usage.peak_nodes.max(total);
            Ok(())
        })?;
        Ok(NodeReservation {
            budget: self.clone(),
            count,
        })
    }

    pub(super) fn release(&self, bytes: usize) {
        self.with_usage(|usage| {
            debug_assert!(bytes <= usage.owned);
            usage.owned = usage.owned.saturating_sub(bytes);
        });
    }

    pub(super) fn release_nodes(&self, count: usize) {
        self.with_usage(|usage| {
            debug_assert!(count <= usage.nodes_owned);
            usage.nodes_owned = usage.nodes_owned.saturating_sub(count);
        });
    }

    pub(super) fn candidate(&self, bytes: usize) -> Result<Reservation, Exhaustion> {
        self.with_usage(|usage| {
            let reserved = usage
                .reserved
                .checked_add(bytes)
                .ok_or(Exhaustion::ByteBudget)?;
            let total = usage
                .owned
                .checked_add(reserved)
                .ok_or(Exhaustion::ByteBudget)?;
            if total > usage.limit {
                return Err(Exhaustion::ByteBudget);
            }
            usage.reserved = reserved;
            usage.peak = usage.peak.max(total);
            Ok(())
        })?;
        Ok(Reservation {
            budget: self.clone(),
            bytes,
        })
    }

    #[doc = "source-policy: checked-narrowing-boundary"]
    pub(super) fn candidate_wide(&self, bytes: u128) -> Result<Reservation, Exhaustion> {
        self.candidate(usize::try_from(bytes).map_err(|_| Exhaustion::ByteBudget)?)
    }

    fn with_usage<T>(&self, operation: impl FnOnce(&mut Usage) -> T) -> T {
        let mut usage = self.usage.lock().unwrap_or_else(PoisonError::into_inner);
        operation(&mut usage)
    }
}

pub(crate) struct ScratchCharge {
    budget: ScratchBudget,
    bytes: usize,
}

impl Drop for ScratchCharge {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

pub(super) struct Reservation {
    budget: ScratchBudget,
    bytes: usize,
}

pub(super) struct NodeReservation {
    budget: ScratchBudget,
    count: usize,
}

impl NodeReservation {
    pub(super) fn commit(mut self) {
        self.budget.with_usage(|usage| {
            usage.nodes_reserved -= self.count;
            usage.nodes_owned += self.count;
        });
        self.count = 0;
    }
}

impl Drop for NodeReservation {
    fn drop(&mut self) {
        self.budget
            .with_usage(|usage| usage.nodes_reserved -= self.count);
    }
}

impl Reservation {
    /// Old storage is already charged. Commit only the net retained increase.
    pub(super) fn commit(mut self, additional: usize) -> Result<(), Exhaustion> {
        if additional > self.bytes {
            return Err(Exhaustion::ByteBudget);
        }
        self.budget.with_usage(|usage| {
            usage.owned = usage
                .owned
                .checked_add(additional)
                .ok_or(Exhaustion::ByteBudget)?;
            usage.reserved -= self.bytes;
            Ok(())
        })?;
        self.bytes = 0;
        Ok(())
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.with_usage(|usage| usage.reserved -= self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::{CapacityUsage, Exhaustion, Mutex, ScratchBudget, ScratchCharge, Usage, size_of};
    use crate::RequiredExt;

    fn assert_send<T: Send>() {}

    #[test]
    fn constructors_return_physical_allocation_receipts_at_the_allocation_boundary() {
        let (budget, metadata) = ScratchBudget::new_metered(1024).or_invariant("metered budget");
        assert_eq!(metadata.allocator_calls(), 1);
        assert_eq!(metadata.allocated_bytes(), budget.owned() as u128);
        assert!(metadata.is_complete());

        let baseline = budget.owned();
        let (records, receipt) = budget.try_hold_vec_exact::<u64>(16);
        let (values, charge) = records.or_invariant("metered records");
        assert_eq!(values.capacity(), 16);
        assert_eq!(receipt.allocator_calls(), 1);
        assert_eq!(receipt.allocated_bytes(), 16 * size_of::<u64>() as u128);
        assert_eq!(budget.owned(), baseline + 16 * size_of::<u64>());
        drop(values);
        drop(charge);
        assert_eq!(budget.owned(), baseline);
    }

    #[test]
    fn denied_vec_storage_is_rejected_before_the_allocator_attempt() {
        let metadata = size_of::<Mutex<Usage>>() + 2 * size_of::<usize>();
        let budget = ScratchBudget::new(metadata + 64).or_invariant("tight budget");
        let baseline = budget.usage();
        let (result, receipt) = budget.try_hold_vec_exact::<u64>(16);

        assert_eq!(result.err(), Some(Exhaustion::ByteBudget));
        assert_eq!(receipt.allocator_calls(), 0);
        assert_eq!(receipt.allocated_bytes(), 0);
        assert_eq!(budget.usage(), baseline);
    }

    #[test]
    fn shared_budget_is_naturally_send_and_recovers_a_poisoned_lock() {
        assert_send::<ScratchBudget>();
        assert_send::<ScratchCharge>();

        let budget = ScratchBudget::new(1024).or_invariant("test budget");
        let peer = budget.clone();
        assert!(
            std::thread::spawn(move || {
                let _usage = peer.usage.lock().or_invariant("usage lock");
                std::panic::resume_unwind(Box::new("injected budget-lock unwind"));
            })
            .join()
            .is_err()
        );
        assert_eq!(budget.limit(), 1024);
        assert!(budget.hold(64).is_ok());
    }

    #[test]
    fn clones_share_limit_and_failed_candidates_release_reservations() {
        let mut budget = ScratchBudget::new(1024).or_invariant("test budget");
        let peer = budget.clone();
        let baseline = budget.owned();
        budget.reserve(400).or_invariant("retained capacity");
        let reservation = peer.candidate(500).or_invariant("replacement peak");
        assert!(budget.candidate(200).is_err());
        drop(reservation);
        assert_eq!(peer.owned(), baseline + 400);
        peer.candidate(500)
            .or_invariant("retry peak")
            .commit(200)
            .or_invariant("net growth");
        assert_eq!(budget.owned(), baseline + 600);
        peer.release(600);
        assert_eq!(budget.owned(), baseline);
    }

    #[test]
    fn usage_reports_aggregate_retained_and_transient_capacity() {
        let mut budget = ScratchBudget::new(1024).or_invariant("test budget");
        let peer = budget.clone();
        let baseline = budget.owned();
        budget.reserve(128).or_invariant("retained capacity");
        let transient = peer.candidate(256).or_invariant("transient capacity");
        assert_eq!(
            budget.usage(),
            CapacityUsage {
                limit_bytes: 1024,
                retained_bytes: baseline + 128,
                transient_bytes: 256,
                retained_nodes: 0,
                transient_nodes: 0,
                peak_bytes: baseline + 128 + 256,
                peak_nodes: 0,
            }
        );
        drop(transient);
        assert_eq!(budget.usage().transient_bytes, 0);
        budget.release(128);
    }
}
