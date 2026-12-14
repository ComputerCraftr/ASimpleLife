//! Finite-field coefficient demands on a repeated open pair. This domain is
//! independent of the chronological receiver over Z/25Z. Each exponent counts
//! live marks at tick six, with weight one per mark. The matrix indices are the
//! ordered left and right boundary bits. Matrix multiplication sums over ONE
//! shared bit, including at the seam between consecutive pairs.
use super::marked_parent::{MarkedParent, MarkedParentHandle, ParentAction};

const P: u64 = 65_537;
const MAX_PAIRS: usize = 512;
const MAX_ORDER: usize = 1024;
type Matrix = [u64; 4];
type Jets = [Matrix; 3];
const ID: Matrix = [1, 0, 0, 1];

fn jets(child: &ParentAction) -> Jets {
    let mut result = [[0; 4]; 3];
    for (i, case) in child.cases.iter().enumerate() {
        let entry = ((i >> 4) & 1) * 2 + (i >> 5);
        let [x, y] = case[2];
        result[0][entry] += 1;
        result[1][entry] += u64::from(x) + u64::from(y);
        result[2][entry] += u64::from(x && y);
    }
    result
}

// Every entry is reduced before the next multiply, so each dot product
// is at most 2 * 65536^2. Products keep their physical left-to-right order.
fn multiply(a: Matrix, b: Matrix) -> Matrix {
    std::array::from_fn(|i| {
        let row = i & 2;
        let col = i & 1;
        (a[row] * b[col] + a[row + 1] * b[col + 2]) % P
    })
}

fn power(mut base: u64, mut n: usize) -> u64 {
    let mut result = 1;
    while n > 0 {
        if n & 1 != 0 {
            result = result * base % P;
        }
        base = base * base % P;
        n >>= 1;
    }
    result
}

fn evaluate(a: &Jets, z: u64) -> Matrix {
    std::array::from_fn(|i| (a[0][i] + z * ((a[1][i] + z * a[2][i]) % P)) % P)
}

fn ordered_power(mut a: Matrix, mut n: usize) -> Matrix {
    let mut result = ID;
    while n > 0 {
        if n & 1 != 0 {
            result = multiply(result, a);
        }
        n >>= 1;
        if n != 0 {
            a = multiply(a, a);
        }
    }
    result
}

fn cauchy(
    a: &Jets,
    b: &Jets,
    pairs: usize,
    order: usize,
    mut cancel: impl FnMut() -> bool,
) -> Option<Matrix> {
    // Each pair has degree at most four. A strictly larger transform avoids
    // aliasing even at degree zero. The order test suffices for powers of two.
    let degree = pairs.checked_mul(4)?;
    let size = degree.checked_add(1)?.checked_next_power_of_two()?;
    if !(2..=65536).contains(&size) || order > degree {
        return None;
    }
    let root = power(3, 65536 / size);
    let inverse = power(u64::try_from(size).ok()?, 65535);
    if power(root, size) != 1
        || power(root, size / 2) != P - 1
        || u64::try_from(size).ok()? * inverse % P != 1
    {
        return None;
    }
    let step = power(root, size - order);
    let (mut z, mut weight) = (1, 1);
    let mut sum = [0; 4];
    for sample in 0..size {
        if sample % 64 == 0 && cancel() {
            return None;
        }
        let value = ordered_power(multiply(evaluate(a, z), evaluate(b, z)), pairs);
        for (slot, entry) in sum.iter_mut().zip(value) {
            *slot = (*slot + weight * entry) % P;
        }
        z = z * root % P;
        weight = weight * step % P;
    }
    Some(sum.map(|x| x * inverse % P))
}

fn convolve(
    a: &[Matrix],
    b: &[Matrix],
    out: &mut [Matrix],
    cancel: &mut impl FnMut() -> bool,
) -> Option<usize> {
    let len = out.len().min(a.len() + b.len() - 1);
    out[..len].fill([0; 4]);
    for (i, &x) in a.iter().take(len).enumerate() {
        if i % 4 == 0 && cancel() {
            return None;
        }
        for (slot, &y) in out[i..len].iter_mut().zip(b) {
            for (dst, term) in slot.iter_mut().zip(multiply(x, y)) {
                *dst = (*dst + term) % P;
            }
        }
    }
    Some(len)
}

fn direct(
    a: &Jets,
    b: &Jets,
    mut pairs: usize,
    order: usize,
    scratch: &mut [Matrix],
    mut cancel: impl FnMut() -> bool,
) -> Option<Matrix> {
    let (mut base, tail) = scratch.split_at_mut(order + 1);
    let (mut answer, mut temp) = tail.split_at_mut(order + 1);
    let mut m = convolve(a, b, base, &mut cancel)?;
    let mut n = 1;
    answer[0] = ID;
    while pairs > 0 {
        if pairs & 1 != 0 {
            n = convolve(&answer[..n], &base[..m], temp, &mut cancel)?;
            std::mem::swap(&mut answer, &mut temp);
        }
        pairs >>= 1;
        if pairs != 0 {
            m = convolve(&base[..m], &base[..m], temp, &mut cancel)?;
            std::mem::swap(&mut base, &mut temp);
        }
    }
    answer[..n].get(order).copied()
}

impl MarkedParent<'_> {
    /// At tick six, sum (1+Z)^k over the four private bits of each child
    /// and the one shared bit, where k counts live marks. Return the requested
    /// coefficient modulo 65537 for each exterior pair in 00,01,10,11 order.
    pub fn pair_tick_six_coefficient(
        &mut self,
        pair: [MarkedParentHandle; 2],
        order: usize,
    ) -> Option<[u64; 4]> {
        self.repeated_pair_coefficient(pair, 1, order, false)
    }

    /// Explicit repeated open-action grammar (AB)^pairs, with the same
    /// coefficient convention as [Self::pair_tick_six_coefficient]. Repetition
    /// constructs a new strip from this pair. It does not certify that any
    /// further copy occurs on the current board. Each copy has fresh private
    /// bits and shares one bit with each neighbor.
    ///
    /// Supports 1..=512 pairs and orders through min(1024,4*pairs).
    /// Set project to request finite-field projection for large orders.
    /// The mod-25 chronological receiver remains a separate query.
    pub fn repeated_pair_coefficient(
        &mut self,
        pair: [MarkedParentHandle; 2],
        pairs: usize,
        order: usize,
        project: bool,
    ) -> Option<[u64; 4]> {
        if !(1..=MAX_PAIRS).contains(&pairs) || order > MAX_ORDER || order > pairs * 4 {
            return None;
        }
        let left = self.checked_action(pair[0])?;
        let right = self.checked_action(pair[1])?;
        super::marked_parent::geometry(left, right)?;
        // Geometry fixes the longitudinal axis. Any remaining frame
        // difference reverses the 13 transverse cells. Check every fixed
        // boundary bit before constructing the virtual B-to-A seam.
        if pairs > 1 {
            let end = right.west_east[1];
            let aligned = if left.frame == right.frame {
                end
            } else {
                end.reverse_bits() >> 3
            };
            if left.west_east[0] != aligned {
                return None;
            }
        }
        let (a, b) = (jets(&left), jets(&right));
        let result = if order <= 4 {
            let mut work = [[0; 4]; 15];
            direct(&a, &b, pairs, order, &mut work[..3 * (order + 1)], || {
                self.poll()
            })
        } else if project && order >= 128 && order >= pairs {
            cauchy(&a, &b, pairs, order, || self.poll())
        } else {
            let cancelled = self.cancelled;
            self.session
                .engine
                .with_transient_allocation_scope(|engine| {
                    let capacity = 3 * (order + 1);
                    let mut work = engine.try_query_buffer(capacity)?;
                    work.resize(capacity, [0; 4]);
                    direct(&a, &b, pairs, order, &mut work, || {
                        engine.poll_advance_cancellation() || cancelled.is_some_and(|check| check())
                    })
                })
        }?;
        (!self.poll()).then_some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::{Jets, Matrix, P, cauchy, direct, power};

    #[test]
    fn finite_projection_covers_boundary_orders_and_refuses_short_roots() {
        assert_eq!(power(3, 32768), P - 1);
        assert_eq!(power(3, 65536), 1);
        let a: Jets = [[16; 4], [2, 4, 1, 7], [1, 2, 0, 3]];
        let b: Jets = [[16; 4], [19, 21, 3, 2], [5, 9, 1, 0]];
        for pairs in [1, 2, 3, 5, 16, 64, 127, 256, 512] {
            for d in [0, 1, 2, pairs, 4 * pairs - 1, 4 * pairs] {
                let mut work = vec![[0; 4]; 3 * (d + 1)];
                let exact = direct(&a, &b, pairs, d, &mut work, || false);
                assert!(exact.is_some());
                assert_eq!(cauchy(&a, &b, pairs, d, || false), exact);
            }
        }
        assert_eq!(cauchy(&a, &b, 1, 5, || false), None);
        assert_eq!(cauchy(&a, &b, 16384, 2, || false), None);
        assert_eq!(cauchy(&a, &b, usize::MAX, 2, || false), None);
        assert_eq!(cauchy(&a, &b, 2, 2, || true), None);
        let mut work = [[0; 4]; 9];
        assert_eq!(direct(&a, &b, 2, 2, &mut work, || true), None);
        // An independent single degree-four witness. Only the two leading
        // coefficients can contribute. Both shared bit assignments count.
        let leading: Matrix = [7, 9, 3, 0];
        assert_eq!(cauchy(&a, &b, 1, 4, || false), Some(leading));
        assert_ne!(cauchy(&b, &a, 1, 4, || false), Some(leading));
    }

    fn source() -> crate::bitgrid::BitGrid {
        let mut board = crate::bitgrid::BitGrid::empty();
        for x in 0..=28 {
            for y in 0..13 {
                let live = if x % 14 == 0 {
                    matches!(y, 3 | 9)
                } else if x < 14 {
                    matches!(
                        (x, y),
                        (5, 6) | (5, 7) | (6, 7) | (7, 6) | (8, 5) | (8, 6) | (8, 8) | (11, 7)
                    )
                } else {
                    let local = x - 14;
                    (local * 13 + y * 19 + local * y * 7 + 13) % 31 < 8
                };
                if live {
                    board.set(x, y, true);
                }
            }
        }
        board
    }

    #[test]
    fn periodic_grammar_refuses_unbound_or_misplaced_charts() -> Result<(), String> {
        let mut session = crate::hashlife::HashLifeSession::new();
        session
            .try_load_grid(&source())
            .map_err(|e| format!("{e:?}"))?;
        let stale = session
            .marked_parent()
            .ok_or("context")?
            .bind((0, 0), 0, 1_000_000)
            .ok_or("stale")?;
        let mut graph = session.marked_parent().ok_or("context")?;
        let left = graph.bind((0, 0), 0, 1_000_000).ok_or("left")?;
        let right = graph.bind((14, 0), 0, 1_000_000).ok_or("right")?;
        let off = graph.bind((14, 1), 0, 1_000_000).ok_or("off")?;
        for pair in [[stale, right], [left, off], [right, left], [left, left]] {
            assert_eq!(graph.repeated_pair_coefficient(pair, 128, 128, true), None);
        }
        let pair = [left, right];
        assert_eq!(graph.pair_tick_six_coefficient(pair, 0), Some([512; 4]));
        for (n, d) in [(0, 0), (1, 5), (513, 0), (512, 1025), (usize::MAX, 1)] {
            assert_eq!(graph.repeated_pair_coefficient(pair, n, d, true), None);
        }
        for (n, d) in [(1, 2), (64, 128), (128, 256), (512, 1024)] {
            let direct = graph
                .repeated_pair_coefficient(pair, n, d, false)
                .ok_or("direct")?;
            assert_eq!(
                graph.repeated_pair_coefficient(pair, n, d, true),
                Some(direct)
            );
        }
        Ok(())
    }

    #[test]
    fn periodic_closure_requires_the_full_outer_column() -> Result<(), String> {
        let mut mismatched = source();
        mismatched.set(28, 2, true);
        let mut session = crate::hashlife::HashLifeSession::new();
        session
            .try_load_grid(&mismatched)
            .map_err(|e| format!("{e:?}"))?;
        let mut graph = session.marked_parent().ok_or("context")?;
        let pair = [
            graph.bind((0, 0), 0, 1_000_000).ok_or("left")?,
            graph.bind((14, 0), 0, 1_000_000).ok_or("right")?,
        ];
        assert_eq!(graph.pair_tick_six_coefficient(pair, 0), Some([512; 4]));
        for project in [false, true] {
            assert_eq!(
                graph.repeated_pair_coefficient(pair, 128, 256, project),
                None
            );
        }
        Ok(())
    }

    #[test]
    #[ignore = "non-release benchmark: acquisition and repeated projected parent coefficient"]
    fn measure_periodic_parent() -> Result<(), String> {
        use std::time::Instant;
        let project = match std::env::var("ASL_PARENT_METHOD").as_deref() {
            Ok("direct") => false,
            Ok("project") => true,
            _ => return Err("choose direct or project".into()),
        };
        for (n, d) in [(512, 2), (64, 128), (128, 256), (512, 1024)] {
            let tic = Instant::now();
            let mut session = crate::hashlife::HashLifeSession::new();
            session
                .try_load_grid(&source())
                .map_err(|e| format!("{e:?}"))?;
            let mut graph = session.marked_parent().ok_or("context")?;
            let pair = [
                graph.bind((0, 0), 0, 1_000_000).ok_or("left")?,
                graph.bind((14, 0), 0, 1_000_000).ok_or("right")?,
            ];
            let acquired = tic.elapsed().as_nanos();
            let value = graph
                .repeated_pair_coefficient(pair, n, d, project)
                .ok_or("cold")?;
            let cold = tic.elapsed().as_nanos();
            let again = Instant::now();
            let iterations = if d == 2 { 1000 } else { 8 };
            for _ in 0..iterations {
                assert_eq!(
                    graph.repeated_pair_coefficient(pair, n, d, project),
                    Some(value)
                );
            }
            let warm = again.elapsed().as_nanos() / iterations;
            println!(
                "PARENT {}",
                serde_json::json!({"pairs":n,"order":d,"project":project,"acquired":acquired,"cold":cold,"reused":warm,"result":value})
            );
        }
        Ok(())
    }
}
