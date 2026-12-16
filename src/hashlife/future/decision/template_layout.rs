//! Square cells and their one-cell exterior. Storage is row-major, while
//! perimeter variables walk clockwise starting at the northwest corner.
use super::{CellTopology, Exhaustion, Neighbor, ObservationTopology, VariableOrder};
use Exhaustion::IdentifierSpace;

#[derive(Clone, Copy)]
pub(super) struct Square(pub(super) u8);

impl Square {
    fn cell_index(self, x: i16, y: i16) -> Option<u8> {
        let x = u8::try_from(x).ok()?;
        let y = u8::try_from(y).ok()?;
        if x >= self.0 || y >= self.0 {
            return None;
        }
        y.checked_mul(self.0)?.checked_add(x)
    }

    pub(super) fn ring_index(self, x: i16, y: i16) -> Result<u8, Exhaustion> {
        let w = i16::from(self.0);
        if !(-1..=w).contains(&x) || !(-1..=w).contains(&y) {
            return Err(IdentifierSpace);
        }
        let index = if y == -1 {
            x + 1
        } else if y == w {
            3 * w + 3 + x
        } else if x == -1 {
            w + 2 + 2 * y
        } else if x == w {
            w + 3 + 2 * y
        } else {
            return Err(IdentifierSpace);
        };
        u8::try_from(index).map_err(|_| IdentifierSpace)
    }

    fn perimeter(self, (x, y): (i16, i16)) -> Result<usize, Exhaustion> {
        self.ring_index(x, y)?;
        let last = i16::from(self.0) + 1;
        let (u, v) = (x + 1, y + 1);
        let rank = if v == 0 {
            u
        } else if u == last {
            last + v
        } else if v == last {
            3 * last - u
        } else {
            4 * last - v
        };
        usize::try_from(rank).map_err(|_| IdentifierSpace)
    }

    pub(super) fn initialize(
        self,
        ring: &mut [(i16, i16)],
        cells: &mut [CellTopology],
        observations: &mut [ObservationTopology],
        mut boundary: impl FnMut(u8),
    ) -> Result<usize, Exhaustion> {
        let w = i16::from(self.0);
        let mut len = 0;
        for y in -1..=w {
            for x in -1..=w {
                if let Some(cell) = self.cell_index(x, y) {
                    if x == 0 || y == 0 || x + 1 == w || y + 1 == w {
                        boundary(cell);
                    }
                    let topology = &mut cells[usize::from(cell)];
                    let mut i = 0;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let (nx, ny) = (x + dx, y + dy);
                            topology.neighbors[i] = match self.cell_index(nx, ny) {
                                Some(id) => Neighbor::Interior(id),
                                None => Neighbor::Exterior(self.ring_index(nx, ny)?),
                            };
                            i += 1;
                        }
                    }
                } else {
                    *ring.get_mut(len).ok_or(IdentifierSpace)? = (x, y);
                    let topology = &mut observations[len];
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if let Some(cell) = self.cell_index(x + dx, y + dy) {
                                topology.cells[usize::from(topology.len)] = cell;
                                topology.len += 1;
                            }
                        }
                    }
                    len += 1;
                }
            }
        }
        Ok(len)
    }

    pub(super) fn variables(
        self,
        ring: &[(i16, i16)],
        horizon: u8,
        order: VariableOrder,
        variables: &mut [u16],
    ) -> Result<(), Exhaustion> {
        let ticks = usize::from(horizon);
        for (i, &coordinate) in ring.iter().enumerate() {
            let rank = match order {
                #[cfg(test)]
                VariableOrder::TimeMajorRowMajor => i,
                #[cfg(test)]
                VariableOrder::MortonWithTimeCopies => {
                    let target = morton(coordinate)?;
                    let mut count = 0;
                    for &point in ring {
                        count += usize::from(morton(point)? < target);
                    }
                    count
                }
                VariableOrder::PerimeterWithTimeCopies => self.perimeter(coordinate)?,
            };
            for t in 0..ticks {
                let logical = t * ring.len() + i;
                let index = match order {
                    #[cfg(test)]
                    VariableOrder::TimeMajorRowMajor => logical,
                    _ => rank * ticks + t,
                };
                variables[logical] = u16::try_from(index).map_err(|_| IdentifierSpace)?;
            }
        }
        Ok(())
    }
}
#[cfg(test)]
fn morton((x, y): (i16, i16)) -> Result<u16, Exhaustion> {
    let shift = |v: i16| u16::try_from(i32::from(v) + 1).map_err(|_| IdentifierSpace);
    Ok(super::morton(shift(x)?, shift(y)?))
}

#[cfg(test)]
mod tests {
    use super::super::MAX_WIDTH;
    use super::Square;
    use crate::RequiredExt;
    #[test]
    fn local_cells_and_ring_reject_outside_coordinates_without_wrapping() {
        for w in 2..=i16::try_from(MAX_WIDTH).or_invariant("template bound") {
            let layout = Square(u8::try_from(w).or_invariant("template width"));
            let points: Vec<_> = (0..w).flat_map(|y| (0..w).map(move |x| (x, y))).collect();
            for y in -2..=w + 1 {
                for x in -2..=w + 1 {
                    let cell = points.iter().position(|p| *p == (x, y));
                    assert_eq!(layout.cell_index(x, y).map(usize::from), cell);
                    let exterior = cell.is_none() && (-1..=w).contains(&x) && (-1..=w).contains(&y);
                    assert_eq!(layout.ring_index(x, y).is_ok(), exterior);
                    assert_eq!(layout.perimeter((x, y)).is_ok(), exterior);
                }
            }
            for p in [(i16::MIN, 0), (i16::MAX, -1), (-1, i16::MAX), (0, i16::MIN)] {
                assert!(layout.cell_index(p.0, p.1).is_none());
                assert!(layout.perimeter(p).is_err());
            }
        }
        assert_eq!(Square(8).cell_index(8, 0), None);
        assert_eq!(Square(16).cell_index(8, 0), Some(8));
    }
}
