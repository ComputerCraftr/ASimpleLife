//! Opt-in no-hit mask shortcut for one authenticated four-channel sector.
use super::{port_transport, through_glider};

const CHANNEL_TRUTH: [u16; 4] = [0xaaaa, 0xcccc, 0xf0f0, 0xff00];

#[cfg(test)]
thread_local! {
    pub(in crate::hashlife) static FAST_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Return a complete exact receipt only on the bounded modulus-eight,
/// difference-covector sector. Other requests retain the original fallback.
pub(super) fn first_hit(
    words: [u64; 16],
    demand: through_glider::Demand,
) -> Option<through_glider::FirstHit> {
    if demand.modulus != 8 || demand.covector != [1, -1, 0, 0] {
        return None;
    }
    let source_mask = through_glider::authenticate_demand(words, demand)?;
    let encoded = demand.frames.map(port_transport::encoded_chart);
    let first = encoded[0].map_or(demand.frames[0], |(_, chart)| chart);
    let second = encoded[1].map_or(demand.frames[1], |(_, chart)| chart);
    let pos = usize::from(*first.first()?);
    let neg = usize::from(*first.get(1)?);
    let pos2 = usize::from(*first.get(usize::from(*second.first()?))?);
    let neg2 = usize::from(*first.get(usize::from(*second.get(1)?))?);
    let p = *CHANNEL_TRUTH.get(pos)?;
    let n = *CHANNEL_TRUTH.get(neg)?;
    let p2 = *CHANNEL_TRUTH.get(pos2)?;
    let n2 = *CHANNEL_TRUTH.get(neg2)?;
    let first_no_hit = match demand.prior {
        1 => !p & n,
        7 => p & !n,
        _ => 0,
    };
    let second_no_hit = first_no_hit & !(p2 ^ n2);
    let selected = 1_u16 << source_mask;
    let delta = i16::from(u8::from(p & selected != 0)) - i16::from(u8::from(n & selected != 0));
    let delta2 = i16::from(u8::from(p2 & selected != 0)) - i16::from(u8::from(n2 & selected != 0));
    let first_value = (i16::try_from(demand.prior).ok()? + delta).rem_euclid(8);
    let second_value = (first_value + delta2).rem_euclid(8);
    let values = [
        u16::try_from(first_value).ok()?,
        u16::try_from(second_value).ok()?,
    ];
    let first_hit = if values[0] != 0 {
        Some(0)
    } else if values[1] != 0 {
        Some(1)
    } else {
        None
    };
    let encoded_powers = match encoded {
        [Some((a, _)), Some((b, _))] => Some([a, b, (a + b) % 12]),
        _ => None,
    };
    #[cfg(test)]
    FAST_HITS.with(|hits| hits.set(hits.get().saturating_add(1)));
    Some(through_glider::FirstHit {
        source_mask,
        values,
        no_hit_masks: [first_no_hit, second_no_hit],
        first_hit,
        encoded_powers,
    })
}

pub(super) fn first_hit_or_fallback(
    words: [u64; 16],
    demand: through_glider::Demand,
) -> Option<(through_glider::FirstHit, bool)> {
    first_hit(words, demand)
        .map(|hit| (hit, true))
        .or_else(|| through_glider::first_hit(words, demand).map(|hit| (hit, false)))
}

#[cfg(test)]
mod tests {
    use super::{first_hit, first_hit_or_fallback};
    use crate::hashlife::scheduler::packed_parent::through_glider::{self, GLIDER, PORTS};

    const CYCLE: [u8; 12] = [0, 20, 13, 17, 8, 22, 3, 19, 16, 15, 23, 1];

    fn words(mask: u8) -> [u64; 16] {
        let mut out = [0_u64; 16];
        for (i, (x, y)) in PORTS.into_iter().enumerate() {
            if mask & (1 << i) != 0 {
                for (dx, dy) in GLIDER {
                    let col = x + dx;
                    let row = y + dy;
                    out[(row / 8) * 4 + col / 8] |= 1_u64 << ((row % 8) * 8 + col % 8);
                }
            }
        }
        out
    }

    fn chart(action: usize) -> [u8; 4] {
        let rotation = action % 4;
        std::array::from_fn(|i| {
            let value = if action < 4 {
                (rotation + i) % 4
            } else {
                (rotation + 4 - i) % 4
            };
            u8::try_from(value).unwrap_or(u8::MAX)
        })
    }

    fn demand(frames: [[u8; 4]; 2], prior: u16) -> through_glider::Demand {
        through_glider::Demand {
            frames,
            covector: [1, -1, 0, 0],
            modulus: 8,
            prior,
            physical_seam: [0, 1, 2, 3],
        }
    }

    #[test]
    fn masks_match_original_for_all_sources_priors_and_chart_pairs() {
        for mask in 0..16_u8 {
            for prior in 1..8 {
                for a in 0..8 {
                    for b in 0..8 {
                        let request = demand([chart(a), chart(b)], prior);
                        assert_eq!(
                            first_hit(words(mask), request),
                            through_glider::first_hit(words(mask), request),
                            "mask {mask}, prior {prior}, charts {a}/{b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn encoded_sectors_and_unsupported_demands_preserve_exact_fallback() {
        for mask in 0..16_u8 {
            for prior in 1..8 {
                for a in 0..12 {
                    for b in 0..12 {
                        let frame_a = std::array::from_fn(|i| CYCLE[(a + i) % 12]);
                        let frame_b = std::array::from_fn(|i| CYCLE[(b + i) % 12]);
                        let request = demand([frame_a, frame_b], prior);
                        assert_eq!(
                            first_hit(words(mask), request),
                            through_glider::first_hit(words(mask), request),
                            "mask {mask}, prior {prior}, sectors {a}/{b}"
                        );
                    }
                }
            }
        }
        let mut request = demand([chart(0), chart(1)], 3);
        request.covector = [2, -2, 0, 0];
        assert_eq!(first_hit(words(5), request), None);
        assert_eq!(
            first_hit_or_fallback(words(5), request),
            through_glider::first_hit(words(5), request).map(|hit| (hit, false))
        );
        request.physical_seam = [1, 0, 2, 3];
        assert_eq!(first_hit_or_fallback(words(5), request), None);
    }
}
