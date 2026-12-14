//! Common control-group traversal for inline keys and exact arena handles.
use super::{ControlGroup, EMPTY, GROUP_WIDTH, RequiredExt, group_index, tag};

pub(super) fn lookup<K: Eq, V: Copy, const N: usize>(
    groups_data: &[ControlGroup],
    keys: &[K; N],
    fingerprints: &[u64; N],
    active_lanes: usize,
    mut match_controls: impl FnMut(&[u8; GROUP_WIDTH], &[u8; N], usize) -> [u16; N],
    mut resolve: impl FnMut(usize, usize) -> Option<V>,
) -> [Option<V>; N] {
    assert!(active_lanes <= N, "active lane count exceeds batch width");
    let mut values = [None; N];
    if groups_data.is_empty() {
        return values;
    }
    let mut groups = fingerprints.map(|hash| group_index(hash, groups_data.len()));
    let mut probes = [0_usize; N];
    let mut pending = [false; N];
    pending[..active_lanes].fill(true);
    let mut remaining = active_lanes;

    while remaining != 0 {
        let leader = pending
            .iter()
            .position(|&is_pending| is_pending)
            .or_invariant("pending probe batch lost its leader");
        let group = groups[leader];
        let controls = groups_data[group];
        let has_empty = controls.matching(EMPTY) != 0;
        let mut grouped_lanes = [0_usize; N];
        let mut grouped_query = [0_usize; N];
        let mut grouped_tags = [0_u8; N];
        let mut grouped_count = 0;

        for lane in 0..active_lanes {
            if !pending[lane] || groups[lane] != group {
                continue;
            }
            let query = (0..grouped_count).find(|&query| {
                let representative = grouped_lanes[query];
                fingerprints[representative] == fingerprints[lane]
                    && keys[representative] == keys[lane]
            });
            grouped_query[lane] = query.unwrap_or_else(|| {
                let query = grouped_count;
                grouped_lanes[query] = lane;
                grouped_tags[query] = tag(fingerprints[lane]);
                grouped_count += 1;
                query
            });
        }
        let grouped_matches = match_controls(&controls.0, &grouped_tags, grouped_count);
        let mut grouped_values = [None; N];

        for query in 0..grouped_count {
            let lane = grouped_lanes[query];
            let mut candidates = grouped_matches[query];
            while candidates != 0 {
                let control_lane = candidates.trailing_zeros() as usize;
                let index = group * GROUP_WIDTH + control_lane;
                // A callback must never authorize reading an uninitialized slot.
                if controls.0[control_lane] == grouped_tags[query]
                    && let Some(value) = resolve(index, lane)
                {
                    grouped_values[query] = Some(value);
                    break;
                }
                candidates &= candidates - 1;
            }
        }

        for lane in 0..active_lanes {
            if !pending[lane] || groups[lane] != group {
                continue;
            }
            values[lane] = grouped_values[grouped_query[lane]];
            probes[lane] += 1;
            if values[lane].is_some() || has_empty || probes[lane] == groups_data.len() {
                pending[lane] = false;
                remaining -= 1;
            } else {
                groups[lane] = (group + 1) & (groups_data.len() - 1);
            }
        }
    }
    values
}
