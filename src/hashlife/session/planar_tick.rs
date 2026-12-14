//! Exact one-tick joint response for a bounded physical port chart.
use super::HashLifeSession;
use crate::bitgrid::Coord;
use std::sync::atomic::{AtomicU64, Ordering};

mod project;

static NEXT_PLANAR_CONTEXT: AtomicU64 = AtomicU64::new(1);

/// One bit per assignment to the four ports, in low-port-first order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanarTickResponse {
    /// Assignments satisfying every requested mark simultaneously.
    pub assignments: u16,
    /// The four marked Life outputs for all assignments.
    pub marks: [u16; 4],
    /// Number of fixed physical cells read from the session.
    pub source_reads: usize,
}

fn demanded_assignments(marks: [u16; 4], demand: &[Option<bool>; 4]) -> u16 {
    demand
        .iter()
        .zip(marks)
        .fold(u16::MAX, |bits, (wanted, observed)| {
            bits & match wanted {
                None => u16::MAX,
                Some(true) => observed,
                Some(false) => !observed,
            }
        })
}

impl HashLifeSession {
    /// Evaluate four physical marked cells one tick after varying four distinct
    /// input cells. Coordinates are in the current physical frame. Returns None
    /// on cancellation, duplicate ports, overflow, absent source, or inadequate
    /// source-read budget; an admitted but impossible demand has zero assignments.
    /// This bounded query does not mutate or advance the session.
    pub fn planar_tick_one(
        &mut self,
        ports: [(Coord, Coord); 4],
        marks: [(Coord, Coord); 4],
        demand: [Option<bool>; 4],
        budget: usize,
    ) -> Option<PlanarTickResponse> {
        for i in 0..4 {
            if ports[..i].contains(&ports[i]) {
                return None;
            }
        }
        let root = self.current_root?;
        let level = usize::try_from(self.engine.node_columns.level(root)).ok()?;
        let work = 36_usize.checked_mul(level.checked_add(1)?)?;
        if work > budget || self.engine.poll_advance_cancellation() {
            return None;
        }
        let epoch = self.engine.arena_epoch;
        let lanes = [0xaaaa_u16, 0xcccc, 0xf0f0, 0xff00];
        let mut reads = 0;
        let mut output = [0_u16; 4];
        for (m, &(x, y)) in marks.iter().enumerate() {
            if self.engine.poll_advance_cancellation() {
                return None;
            }
            let mut count = [0_u16; 4];
            let mut center = 0;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let point = (x.checked_add(dx)?, y.checked_add(dy)?);
                    let bits = if let Some(i) = ports.iter().position(|&p| p == point) {
                        lanes[i]
                    } else {
                        reads += 1;
                        if self.engine.node_cell_alive(
                            root,
                            self.current_origin_x,
                            self.current_origin_y,
                            point.0,
                            point.1,
                        ) {
                            u16::MAX
                        } else {
                            0
                        }
                    };
                    if dx == 0 && dy == 0 {
                        center = bits;
                    } else {
                        let mut carry = bits;
                        for plane in &mut count {
                            let next = *plane & carry;
                            *plane ^= carry;
                            carry = next;
                        }
                    }
                }
            }
            let two = !count[0] & count[1] & !count[2] & !count[3];
            let three = count[0] & count[1] & !count[2] & !count[3];
            output[m] = three | (center & two);
        }
        if self.engine.arena_epoch != epoch || self.engine.poll_advance_cancellation() {
            return None;
        }
        let assignments = demanded_assignments(output, &demand);
        Some(PlanarTickResponse {
            assignments,
            marks: output,
            source_reads: reads,
        })
    }
}
/// An opaque handle for an action bound to one exclusive session context.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanarTickHandle {
    context: u64,
    slot: u8,
}

#[derive(Clone, Copy)]
struct BoundFactor {
    ports: [(Coord, Coord); 4],
    marks: [(Coord, Coord); 4],
    action: PlanarTickResponse,
}

/// Source-bound actions share one exclusive session borrow. No cached node IDs
/// outlive this context; each action records its own physical port tuple.
pub struct PlanarTickContext<'a> {
    context: u64,
    session: &'a mut HashLifeSession,
    ports: [(Coord, Coord); 4],
    factors: [Option<BoundFactor>; 8],
}

impl HashLifeSession {
    pub fn planar_tick_context(
        &mut self,
        ports: [(Coord, Coord); 4],
    ) -> Option<PlanarTickContext<'_>> {
        for i in 0..4 {
            if ports[..i].contains(&ports[i]) {
                return None;
            }
        }
        self.current_root?;
        let context = NEXT_PLANAR_CONTEXT
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
            .ok()?;
        Some(PlanarTickContext {
            context,
            session: self,
            ports,
            factors: [None; 8],
        })
    }
}

impl PlanarTickContext<'_> {
    /// Bind one physical action before any join, refusing when the budget is
    /// too small or every context slot is occupied.
    pub fn bind(&mut self, marks: [(Coord, Coord); 4], budget: usize) -> Option<PlanarTickHandle> {
        self.bind_ports(self.ports, marks, budget)
    }

    /// Bind another local factor using its own ordered physical ports.
    pub fn bind_ports(
        &mut self,
        ports: [(Coord, Coord); 4],
        marks: [(Coord, Coord); 4],
        budget: usize,
    ) -> Option<PlanarTickHandle> {
        let slot = self.factors.iter().position(Option::is_none)?;
        let action = self
            .session
            .planar_tick_one(ports, marks, [None; 4], budget)?;
        self.factors[slot] = Some(BoundFactor {
            ports,
            marks,
            action,
        });
        Some(PlanarTickHandle {
            context: self.context,
            slot: u8::try_from(slot).ok()?,
        })
    }

    /// Join stored factors over the same physical inlet variables. This does
    /// not acquire the source or reopen children. Each pair is a factor slot
    /// and its demanded outputs; each shared assignment is counted only once.
    pub fn join(&mut self, demands: &[(PlanarTickHandle, [Option<bool>; 4])]) -> Option<u16> {
        if demands.len() > self.factors.len() || self.session.engine.poll_advance_cancellation() {
            return None;
        }
        let mut allowed = u16::MAX;
        for (handle, wants) in demands {
            if handle.context != self.context {
                return None;
            }
            let factor = self.factors.get(usize::from(handle.slot))?.as_ref()?;
            if factor.ports != self.ports {
                return None;
            }
            allowed &= demanded_assignments(factor.action.marks, wants);
        }
        Some(allowed)
    }
}
