//! Bounded joint factor construction over the same four exterior inputs.
use super::super::deep_constraint::compact_miter::hermite_wire::correlated::CorrelatedPorts;

struct Meter<F> {
    limit: usize,
    work: usize,
    cancel: F,
}
impl<F: FnMut() -> bool> Meter<F> {
    fn charge(&mut self) -> Option<()> {
        if self.work >= self.limit || (self.work.is_multiple_of(64) && (self.cancel)()) {
            return None;
        }
        self.work += 1;
        Some(())
    }
}

fn source_bit(words: [u64; 2], level: u32, x: usize, y: usize) -> bool {
    let x = x % 16;
    let mut y = y % 16;
    if level == 4 {
        y %= 8;
    } else if y >= 8 {
        y = 15 - y;
    }
    let spread = |v: usize| (v & 1) | ((v & 2) << 1) | ((v & 4) << 2);
    let offset = spread(x & 7) | (spread(y) << 1);
    words[x >> 3] & (1_u64 << (63 - offset)) != 0
}

#[inline]
fn receiver_live(neighbors: u32, center: bool) -> bool {
    neighbors == 3 || (neighbors == 2 && center)
}

fn find_port<F: FnMut() -> bool>(
    ports: &[(usize, usize); 4],
    position: (usize, usize),
    meter: &mut Meter<F>,
) -> Option<Option<usize>> {
    for (index, &candidate) in ports.iter().enumerate() {
        meter.charge()?;
        if candidate == position {
            return Some(Some(index));
        }
    }
    Some(None)
}

fn accumulate_receiver<F: FnMut() -> bool>(
    result: &mut CorrelatedPorts,
    shared: u8,
    fixed: u32,
    center: bool,
    right: bool,
    meter: &mut Meter<F>,
) -> Option<()> {
    match shared {
        0 if receiver_live(fixed, center) => return None,
        0 => {}
        1..=3 => {
            for (bits, pair) in (0_u8..4).zip(&mut result.left) {
                meter.charge()?; // one joint receiver evaluation
                pair[usize::from(right)] |=
                    receiver_live(fixed + (shared & bits).count_ones(), center);
            }
        }
        4 | 8 => {
            meter.charge()?;
            meter.charge()?;
            let i = usize::from(shared == 8);
            result.unary_left[i] = [
                receiver_live(fixed, center),
                receiver_live(fixed + 1, center),
            ];
        }
        _ => return None,
    }
    Some(())
}

#[inline]
fn receiver_mask(x: usize, y: usize, start: usize, end: usize, middle: usize) -> u8 {
    if y == start {
        if x == middle - 2 {
            1
        } else if x == middle - 1 || x == middle {
            3
        } else if x == middle + 1 {
            2
        } else {
            0
        }
    } else if y + 1 == end {
        if x == start {
            4
        } else if x + 1 == end {
            8
        } else {
            0
        }
    } else {
        0
    }
}

fn construct<F: FnMut() -> bool>(
    words: [u64; 2],
    level: u32,
    meter: &mut Meter<F>,
) -> Option<CorrelatedPorts> {
    let (start, end, middle, ports) = match level {
        4 => (4, 12, 8, [(7, 3), (8, 3), (3, 12), (12, 12)]),
        5 => (8, 24, 16, [(15, 7), (16, 7), (7, 24), (24, 24)]),
        _ => return None,
    };
    let mut result = CorrelatedPorts {
        left: [[false; 2]; 4],
        right: [[false; 2]; 4],
        unary_left: [[false; 2]; 2],
        unary_right: [[false; 2]; 2],
        fixed_disagreement: false,
    };
    for y in start..end {
        for x in start..end {
            meter.charge()?; // receiver and its source center
            let mut fixed = 0;
            meter.charge()?; // classify receiver incidence
            let shared = receiver_mask(x, y, start, end, middle);
            for v in y - 1..=y + 1 {
                for u in x - 1..=x + 1 {
                    if (u, v) == (x, y) {
                        continue;
                    }
                    // Only the six receivers with nonzero incidence need
                    // physical-port lookups; the other neighborhoods are fixed.
                    let is_port = shared != 0 && find_port(&ports, (u, v), meter)?.is_some();
                    if !is_port {
                        meter.charge()?; // one fixed source bit
                        fixed += u32::from(source_bit(words, level, u, v));
                    }
                }
            }
            let center = source_bit(words, level, x, y);
            accumulate_receiver(&mut result, shared, fixed, center, x >= middle, meter)?;
        }
    }
    if (meter.cancel)() {
        return None;
    }
    Some(result)
}

/// Reports construction work even for a rejected, cancelled, or capped build.
pub(super) fn factors<F: FnMut() -> bool>(
    words: [u64; 2],
    level: u32,
    limit: usize,
    cancel: F,
) -> (Option<CorrelatedPorts>, usize) {
    let mut meter = Meter {
        limit,
        work: 0,
        cancel,
    };
    let result = construct(words, level, &mut meter);
    (result, meter.work)
}

#[cfg(test)]
mod tests {
    use super::{Meter, accumulate_receiver, factors, receiver_mask};
    use crate::hashlife::scheduler::packed_parent::deep_constraint::compact_miter::hermite_wire::correlated::CorrelatedPorts;
    use crate::hashlife::kernels::d4_tile::row_major_to_morton;

    fn board(top: [u64; 2]) -> [[bool; 32]; 32] {
        let mut board = [[false; 32]; 32];
        for (y, row) in board.iter_mut().enumerate() {
            let cy = y % 16;
            let sy = cy.min(15 - cy);
            for (x, cell) in row.iter_mut().enumerate() {
                let cx = x % 16;
                *cell = top[cx / 8] & (1_u64 << (sy * 8 + cx % 8)) != 0;
            }
        }
        board
    }

    fn any_centre(board: &[[bool; 32]; 32]) -> bool {
        for y in 8..24 {
            for x in 8..24 {
                let mut count = 0_u8;
                for row in &board[y - 1..=y + 1] {
                    for &cell in &row[x - 1..=x + 1] {
                        count += u8::from(cell);
                    }
                }
                count -= u8::from(board[y][x]);
                if count == 3 || (count == 2 && board[y][x]) {
                    return true;
                }
            }
        }
        false
    }

    #[test]
    fn physical_32_shared_exterior_matches_literal_life() {
        let ports = [(15, 7), (16, 7), (7, 24), (24, 24)];
        let mut state = 0x1234_5678_9abc_def0_u64;
        let mut admitted = 0;
        let mut refused = 0;
        for case in 0..384 {
            let mut top = [0_u64; 2];
            for _ in 0..(case % 12) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let bit = usize::from(state.to_le_bytes()[0] & 127);
                top[bit / 64] |= 1_u64 << (bit % 64);
            }
            let (factor, work) = factors(top.map(row_major_to_morton), 5, 32_768, || false);
            assert!(work <= 32_768);
            admitted += usize::from(factor.is_some());
            refused += usize::from(factor.is_none());
            for assignment in 0..16 {
                let mut physical = board(top);
                for (index, &(x, y)) in ports.iter().enumerate() {
                    physical[y][x] = assignment & (1 << index) != 0;
                }
                let actual = any_centre(&physical);
                let predicted = factor.as_ref().is_none_or(|p| {
                    p.left[assignment & 3].into_iter().any(|bit| bit)
                        || p.unary_left[0][(assignment >> 2) & 1]
                        || p.unary_left[1][(assignment >> 3) & 1]
                });
                assert_eq!(actual, predicted, "case {case} assignment {assignment}");
            }
        }
        assert!(admitted > 0 && refused > 0);
    }

    #[test]
    fn receiver_masks_match_literal_port_incidence() {
        for (start, end, middle, ports) in [
            (4_usize, 12, 8, [(7, 3), (8, 3), (3, 12), (12, 12)]),
            (8_usize, 24, 16, [(15, 7), (16, 7), (7, 24), (24, 24)]),
        ] {
            for y in start..end {
                for x in start..end {
                    let mut literal = 0;
                    for (i, &(u, v)) in ports.iter().enumerate() {
                        if x.abs_diff(u) <= 1 && y.abs_diff(v) <= 1 && (x, y) != (u, v) {
                            literal |= 1 << i;
                        }
                    }
                    assert_eq!(receiver_mask(x, y, start, end, middle), literal);
                }
            }
        }
    }

    #[test]
    fn receiver_accumulator_refuses_bad_masks_and_deadlines() {
        let empty = CorrelatedPorts {
            left: [[false; 2]; 4],
            right: [[false; 2]; 4],
            unary_left: [[false; 2]; 2],
            unary_right: [[false; 2]; 2],
            fixed_disagreement: false,
        };
        for shared in [5, 6, 7, 9, 10, 11, 12, 13, 14, 15] {
            let mut result = empty;
            let mut meter = Meter {
                limit: 100,
                work: 0,
                cancel: || false,
            };
            assert!(
                accumulate_receiver(&mut result, shared, 0, false, false, &mut meter).is_none()
            );
        }
        let mut result = empty;
        let mut meter = Meter {
            limit: 0,
            work: 0,
            cancel: || false,
        };
        assert!(accumulate_receiver(&mut result, 3, 0, false, false, &mut meter).is_none());
    }

    #[test]
    fn budget_and_cancellation_refuse_without_exceeding_work() {
        let (answer, work) = factors([0, 0], 5, 12, || false);
        assert!(answer.is_none());
        assert_eq!(work, 12);
        let (answer, work) = factors([0, 0], 5, 32_768, || true);
        assert!(answer.is_none());
        assert_eq!(work, 0);
    }
}
