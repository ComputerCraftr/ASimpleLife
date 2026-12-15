//! Exact order-zero test for an authenticated all-dead peer.
use super::super::deep_constraint::compact_miter::hermite_wire::correlated::CorrelatedPorts;

/// `None` refuses on cancellation, insufficient work, or a nonempty peer.
/// `Some(false)` is a distinguishing local response; `Some(true)` is zero.
pub(super) fn check<F: FnMut() -> bool>(
    ports: &CorrelatedPorts,
    limit: usize,
    mut cancel: F,
) -> (Option<bool>, usize) {
    let mut work = 0;
    let mut step = || {
        if work >= limit || cancel() {
            return false;
        }
        work += 1;
        true
    };
    if !step() || ports.fixed_disagreement {
        return (None, work);
    }
    for row in ports.right.iter().chain(&ports.unary_right) {
        for &bit in row {
            if !step() || bit {
                return (None, work);
            }
        }
    }
    for row in ports.left.iter().chain(&ports.unary_left) {
        for &bit in row {
            if !step() {
                return (None, work);
            }
            if bit {
                return (Some(false), work);
            }
        }
    }
    (Some(true), work)
}

#[cfg(test)]
mod tests {
    use super::{CorrelatedPorts, check};

    #[test]
    fn zero_predicate_matches_all_four_port_assignments() {
        for bits in 0_u16..4096 {
            let mut ports = CorrelatedPorts {
                left: [[false; 2]; 4],
                right: [[false; 2]; 4],
                unary_left: [[false; 2]; 2],
                unary_right: [[false; 2]; 2],
                fixed_disagreement: false,
            };
            for (i, bit) in ports
                .left
                .iter_mut()
                .flatten()
                .chain(ports.unary_left.iter_mut().flatten())
                .enumerate()
            {
                *bit = bits & (1 << i) != 0;
            }
            let literal = (0..16).all(|a| {
                !ports.left[a & 3].into_iter().any(|value| value)
                    && !ports.unary_left[0][(a >> 2) & 1]
                    && !ports.unary_left[1][(a >> 3) & 1]
            });
            let (actual, work) = check(&ports, 25, || false);
            assert_eq!(actual, Some(literal), "{bits}");
            assert!(work <= 25);
        }
    }

    #[test]
    fn refuses_nonempty_peer_budget_and_cancellation() {
        let mut ports = CorrelatedPorts {
            left: [[false; 2]; 4],
            right: [[false; 2]; 4],
            unary_left: [[false; 2]; 2],
            unary_right: [[false; 2]; 2],
            fixed_disagreement: false,
        };
        assert_eq!(check(&ports, 24, || false), (None, 24));
        assert_eq!(check(&ports, 25, || false), (Some(true), 25));
        assert_eq!(check(&ports, 25, || true), (None, 0));
        ports.right[2][1] = true;
        assert!(check(&ports, 25, || false).0.is_none());
        ports.right[2][1] = false;
        ports.fixed_disagreement = true;
        assert!(check(&ports, 25, || false).0.is_none());
    }
}
