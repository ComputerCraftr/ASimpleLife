use super::storage::CapacityUsage;
use super::{ContractScope, DecisionManager, Exhaustion, NodeId};
use crate::hashlife::future::decision::contract::{BoundaryCellContract, CountRoots};

/// Complete inventory of manager-owned roots retained across operations.
///
/// Implementations must visit every retained `NodeId` exactly once in both
/// methods and in the same order. `scope` represents every listed root, and
/// `set_scope` must update every dependent scope after remapping. References
/// omitted here are deliberately invalidated when the manager compacts and
/// rotates its owner token.
pub(in crate::hashlife::future::decision) trait PublishedRoots {
    fn scope(&self) -> ContractScope;

    fn root_count(&self) -> usize;

    fn visit_roots(&self, visitor: &mut dyn FnMut(NodeId));

    fn set_scope(&mut self, scope: ContractScope);

    fn visit_roots_mut(&mut self, visitor: &mut dyn FnMut(&mut NodeId));
}

impl PublishedRoots for BoundaryCellContract {
    fn scope(&self) -> ContractScope {
        self.scope
    }

    fn root_count(&self) -> usize {
        self.outgoing[..self.outgoing_len]
            .iter()
            .map(|roots| match roots {
                CountRoots::Boolean(_) => 2,
                CountRoots::Integer(_) => 1,
            })
            .sum::<usize>()
            + self.boundary_len
            + self.terminal_len
    }

    fn visit_roots(&self, visitor: &mut dyn FnMut(NodeId)) {
        for roots in &self.outgoing[..self.outgoing_len] {
            match *roots {
                CountRoots::Boolean(bits) => bits.into_iter().for_each(&mut *visitor),
                CountRoots::Integer(root) => visitor(root),
            }
        }
        self.boundary[..self.boundary_len]
            .iter()
            .copied()
            .for_each(&mut *visitor);
        self.terminal[..self.terminal_len]
            .iter()
            .copied()
            .for_each(visitor);
    }

    fn set_scope(&mut self, scope: ContractScope) {
        self.scope = scope;
    }

    fn visit_roots_mut(&mut self, visitor: &mut dyn FnMut(&mut NodeId)) {
        for roots in &mut self.outgoing[..self.outgoing_len] {
            match roots {
                CountRoots::Boolean(bits) => bits.iter_mut().for_each(&mut *visitor),
                CountRoots::Integer(root) => visitor(root),
            }
        }
        self.boundary[..self.boundary_len]
            .iter_mut()
            .for_each(&mut *visitor);
        self.terminal[..self.terminal_len]
            .iter_mut()
            .for_each(visitor);
    }
}

/// Couples one manager to the complete set of references that may outlive an
/// operation. This is the production lifecycle boundary for safe compaction.
pub(in crate::hashlife::future::decision) struct ManagerBundle<R: PublishedRoots> {
    manager: DecisionManager,
    published: R,
}

impl<R: PublishedRoots> ManagerBundle<R> {
    pub(in crate::hashlife::future::decision) fn new(
        manager: DecisionManager,
        published: R,
    ) -> Result<Self, Exhaustion> {
        manager.validate_published_roots(&published)?;
        Ok(Self { manager, published })
    }

    pub(in crate::hashlife::future::decision) fn manager(&self) -> &DecisionManager {
        &self.manager
    }

    pub(in crate::hashlife::future::decision) fn manager_mut(&mut self) -> &mut DecisionManager {
        &mut self.manager
    }

    pub(in crate::hashlife::future::decision) fn published(&self) -> &R {
        &self.published
    }

    #[allow(
        dead_code,
        reason = "candidate owners append published records between compaction boundaries"
    )]
    pub(in crate::hashlife::future::decision) fn published_mut(&mut self) -> &mut R {
        &mut self.published
    }

    /// Aggregate usage of the shared allowance, including templates,
    /// contracts, peer managers, and reservations currently in flight.
    pub(in crate::hashlife::future::decision) fn capacity_usage(&self) -> CapacityUsage {
        self.manager.capacity_usage()
    }

    pub(in crate::hashlife::future::decision) fn compact(&mut self) -> Result<(), Exhaustion> {
        self.manager.compact_published_roots(&mut self.published)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RequiredExt;
    use crate::hashlife::future::decision::manager::{
        DecisionLimits, HARD_MAX_SCRATCH_BYTES, ScratchBudget, new_template_token,
    };

    struct Roots {
        scope: ContractScope,
        roots: [NodeId; 2],
    }

    impl PublishedRoots for Roots {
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
            for root in &mut self.roots {
                visitor(root);
            }
        }
    }

    #[test]
    fn bundle_compacts_every_published_root_under_hard_pressure() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let limits = DecisionLimits {
            max_nodes: 128,
            ..DecisionLimits::DIAGNOSTIC
        };
        let mut manager = DecisionManager::new(limits, &mut budget).or_invariant("manager");
        let scope = manager
            .begin_contract(new_template_token().or_invariant("template"), 0)
            .or_invariant("scope");
        let x = manager.variable(0).or_invariant("x");
        let y = manager.variable(1).or_invariant("y");
        let xor = manager.xor(x, y).or_invariant("xor");
        let stale_x = x;
        let stale_y = y;
        let mut variable = 2;
        while manager.node_count() < limits.max_nodes {
            manager.variable(variable).or_invariant("dead residue");
            variable += 1;
        }
        let mut bundle = ManagerBundle::new(
            manager,
            Roots {
                scope,
                roots: [x, xor],
            },
        )
        .or_invariant("bundle");
        let pressure = budget
            .hold(budget.limit() - budget.owned())
            .or_invariant("hard pressure");

        bundle.compact().or_invariant("in-place compaction");
        assert_eq!(
            bundle
                .manager()
                .evaluate(bundle.published().roots[0], &[true]),
            Some(1)
        );
        assert_eq!(
            bundle
                .manager()
                .evaluate(bundle.published().roots[1], &[true, false]),
            Some(1)
        );
        assert_eq!(bundle.capacity_usage().transient_bytes, 0);
        assert_eq!(bundle.manager().evaluate(stale_x, &[true]), None);
        assert_eq!(bundle.manager().evaluate(stale_y, &[true, true]), None);
        assert_eq!(bundle.manager.computed.len(), 0);
        let published_x = bundle.published().roots[0];
        assert_eq!(bundle.manager_mut().variable(0), Ok(published_x));
        drop(pressure);

        let x = bundle.published().roots[0];
        assert_eq!(bundle.manager_mut().not(x).map(|_| ()), Ok(()));
    }

    #[test]
    fn bundle_rejects_a_foreign_root_inventory() {
        let mut budget = ScratchBudget::new(HARD_MAX_SCRATCH_BYTES).or_invariant("budget");
        let mut first = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut budget)
            .or_invariant("first manager");
        let first_scope = first
            .begin_contract(new_template_token().or_invariant("first template"), 0)
            .or_invariant("first scope");
        let first_root = first.variable(0).or_invariant("first root");
        let mut second = DecisionManager::new(DecisionLimits::DIAGNOSTIC, &mut budget)
            .or_invariant("second manager");
        let second_scope = second
            .begin_contract(new_template_token().or_invariant("second template"), 0)
            .or_invariant("second scope");
        let foreign = second.variable(0).or_invariant("foreign root");

        assert!(matches!(
            ManagerBundle::new(
                first,
                Roots {
                    scope: first_scope,
                    roots: [first_root, foreign],
                },
            ),
            Err(Exhaustion::ScopeMismatch)
        ));
        assert!(second.owns(second_scope));
    }
}
