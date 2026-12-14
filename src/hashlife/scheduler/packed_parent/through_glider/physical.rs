//! Guarded physical D4 seam between two four-tick glider intervals.
//!
//! The four-entry seam maps each original patch center to its destination.
//! Encoded label powers remain separate from this physical transformation.
use super::{
    Continuation, Demand, FirstHit, PORTS, apply_interval, authenticate_demand, chart_frame,
};
use crate::symmetry::D4Symmetry;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::hashlife) struct PhysicalSeam {
    pub(in crate::hashlife) action: D4Symmetry,
    pub(in crate::hashlife) inverse: [u8; 4],
}

/// Accept exactly the eight square symmetries on the four physical centers.
pub(in crate::hashlife) fn admit_seam(seam: [u8; 4]) -> Option<PhysicalSeam> {
    let centers = PORTS.map(|(x, y)| (x + 2, y + 2));
    for action in D4Symmetry::ALL {
        let mut map = [0_u8; 4];
        let mut inverse = [0_u8; 4];
        for (source, center) in centers.into_iter().enumerate() {
            let transformed = action.transform_coords(center.0, center.1, 31);
            let destination = centers.iter().position(|&point| point == transformed)?;
            map[source] = u8::try_from(destination).ok()?;
            inverse[destination] = u8::try_from(source).ok()?;
        }
        if map == seam {
            return Some(PhysicalSeam { action, inverse });
        }
    }
    None
}

/// Compute the two ordered observations after applying the physical seam at
/// tick four. Reuse the source/observer guard with its identity seam only
/// after the physical permutation itself has been checked.
pub(in crate::hashlife) fn first_hit(words: [u64; 16], demand: Demand) -> Option<FirstHit> {
    let physical = admit_seam(demand.physical_seam)?;
    let mut source_demand = demand;
    source_demand.physical_seam = [0, 1, 2, 3];
    let source_mask = authenticate_demand(words, source_demand)?;
    let frames = [
        chart_frame(demand.frames[0])?,
        chart_frame(demand.frames[1])?,
    ];
    let composed = std::array::from_fn(|i| {
        physical.inverse[usize::from(frames[0][usize::from(frames[1][i])])]
    });
    let mut no_hit_masks = [0_u16; 2];
    let mut source_values = None;
    for mask in 0_u8..16 {
        let first = apply_interval(
            Continuation {
                channels: mask,
                prior: demand.prior,
            },
            frames[0],
            demand,
        );
        if first.prior == 0 || mask == source_mask {
            let second = apply_interval(
                Continuation {
                    channels: mask,
                    prior: first.prior,
                },
                composed,
                demand,
            );
            if first.prior == 0 {
                no_hit_masks[0] |= 1_u16 << mask;
                if second.prior == 0 {
                    no_hit_masks[1] |= 1_u16 << mask;
                }
            }
            if mask == source_mask {
                source_values = Some([first.prior, second.prior]);
            }
        }
    }
    let values = source_values?;
    Some(FirstHit {
        source_mask,
        values,
        no_hit_masks,
        first_hit: values
            .iter()
            .position(|&v| v != 0)
            .and_then(|v| u8::try_from(v).ok()),
        encoded_powers: match demand
            .frames
            .map(super::super::port_transport::encoded_chart)
        {
            [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
            _ => None,
        },
    })
}
