//! Width-bounded Boolean factor elimination over physical port identities.
use super::{Coord, PlanarTickContext, PlanarTickHandle, demanded_assignments};

type Point = (Coord, Coord);
const WIDTH: usize = 4;
const CAPACITY: usize = 8;

#[derive(Clone, Copy)]
struct Factor {
    ports: [Point; WIDTH],
    len: usize,
    table: u16,
}

impl Factor {
    fn contains(self, port: Point) -> bool {
        self.ports[..self.len].contains(&port)
    }

    fn permits(self, ports: &[Point], assignment: usize) -> Option<bool> {
        let mut local = 0;
        for (i, p) in self.ports[..self.len].iter().enumerate() {
            let index = ports.iter().position(|v| v == p)?;
            local |= ((assignment >> index) & 1) << i;
        }
        Some(self.table & (1 << local) != 0)
    }
}

impl PlanarTickContext<'_> {
    /// Join authenticated local factors and existentially eliminate every
    /// port other than `retained`. Result bit i corresponds to assignment i in
    /// retained order. Refuses when an elimination bucket exceeds four ports;
    /// no source is opened during projection. This is bounded-width Boolean
    /// support, not an integer count or unrestricted planar guarantee.
    pub fn project(
        &mut self,
        demands: &[(PlanarTickHandle, [Option<bool>; 4])],
        retained: &[Point],
    ) -> Option<u16> {
        if retained.len() > WIDTH || demands.len() > CAPACITY {
            return None;
        }
        for i in 0..retained.len() {
            if retained[..i].contains(&retained[i]) {
                return None;
            }
        }
        // A port varied by another factor may not be silently treated as a
        // fixed source cell inside this factor's dependency halo.
        for (left, _) in demands {
            if left.context != self.context {
                return None;
            }
            let source = self.factors.get(usize::from(left.slot))?.as_ref()?;
            for (right, _) in demands {
                if right.context != self.context {
                    return None;
                }
                let other = self.factors.get(usize::from(right.slot))?.as_ref()?;
                for &port in &other.ports {
                    if !source.ports.contains(&port)
                        && source.marks.iter().any(|mark| {
                            mark.0.abs_diff(port.0) <= 1 && mark.1.abs_diff(port.1) <= 1
                        })
                    {
                        return None;
                    }
                }
            }
        }
        // Retained coordinates must really be symbolic ports of a demanded
        // factor; otherwise a physical fixed cell would become a free bit.
        for port in retained {
            let mut found = false;
            for (handle, _) in demands {
                let source = self.factors.get(usize::from(handle.slot))?.as_ref()?;
                found |= source.ports.contains(port);
            }
            if !found {
                return None;
            }
        }
        let mut factors = [None; CAPACITY];
        for (dst, (handle, wants)) in factors.iter_mut().zip(demands) {
            if handle.context != self.context {
                return None;
            }
            let source = self.factors.get(usize::from(handle.slot))?.as_ref()?;
            let table = demanded_assignments(source.action.marks, wants);
            *dst = Some(Factor {
                ports: source.ports,
                len: WIDTH,
                table,
            });
        }
        // At most 32 distinct ports can occur initially; every pass removes
        // one, so bounded work and cancellation do not depend on live cells.
        for _ in 0..(CAPACITY * WIDTH) {
            if self.session.engine.poll_advance_cancellation() {
                return None;
            }
            let mut choice = None;
            for factor in factors.iter().flatten() {
                for &variable in &factor.ports[..factor.len] {
                    if retained.contains(&variable) {
                        continue;
                    }
                    let mut scope = [(0, 0); WIDTH];
                    let mut len = 0;
                    let mut overflow = false;
                    for member in factors.iter().flatten().filter(|f| f.contains(variable)) {
                        for &port in &member.ports[..member.len] {
                            if !scope[..len].contains(&port) {
                                if len == WIDTH {
                                    overflow = true;
                                    break;
                                }
                                scope[len] = port;
                                len += 1;
                            }
                        }
                        if overflow {
                            break;
                        }
                    }
                    if !overflow {
                        choice = Some((variable, scope, len));
                        break;
                    }
                }
                if choice.is_some() {
                    break;
                }
            }
            let Some((variable, scope, len)) = choice else {
                if factors
                    .iter()
                    .flatten()
                    .any(|f| f.ports[..f.len].iter().any(|p| !retained.contains(p)))
                {
                    return None;
                }
                break;
            };
            let mut result = Factor {
                ports: [(0, 0); WIDTH],
                len: 0,
                table: 0,
            };
            for &p in &scope[..len] {
                if p != variable {
                    result.ports[result.len] = p;
                    result.len += 1;
                }
            }
            for assignment in 0..(1_usize << len) {
                let mut live = true;
                for factor in factors.iter().flatten().filter(|f| f.contains(variable)) {
                    live &= factor.permits(&scope[..len], assignment)?;
                }
                if live {
                    let mut projected = 0;
                    for (i, p) in result.ports[..result.len].iter().enumerate() {
                        let from = scope[..len].iter().position(|v| v == p)?;
                        projected |= ((assignment >> from) & 1) << i;
                    }
                    result.table |= 1 << projected;
                }
            }
            let mut destination = None;
            for (i, factor) in factors.iter_mut().enumerate() {
                if factor.is_some_and(|f| f.contains(variable)) {
                    *factor = None;
                    destination = Some(i);
                }
            }
            factors[destination?] = Some(result);
        }
        // Refuse if a future edit changes the fixed elimination bound.
        if factors
            .iter()
            .flatten()
            .any(|f| f.ports[..f.len].iter().any(|p| !retained.contains(p)))
        {
            return None;
        }
        let mut result = 0_u16;
        for assignment in 0..(1_usize << retained.len()) {
            let mut live = true;
            for factor in factors.iter().flatten() {
                live &= factor.permits(retained, assignment)?;
            }
            if live {
                result |= 1 << assignment;
            }
        }
        Some(result)
    }
}
