use std::mem::size_of;

const GROUP_WIDTH: u128 = 16;

pub(super) fn lookup_envelope(capacity: usize, equality_comparisons: u128) -> Option<u128> {
    let groups = groups_for_capacity(capacity)?;
    // get_with_fingerprint_core: fixed setup plus every control lane colliding.
    let per_group = 256_u128.checked_add(GROUP_WIDTH.checked_mul(equality_comparisons)?)?;
    4_u128.checked_add(groups.checked_mul(per_group)?)
}

pub(super) fn copy_envelope<T>(len: usize) -> Option<u128> {
    let bytes = len.checked_mul(size_of::<T>())?;
    Some(bytes.div_ceil(size_of::<u64>()) as u128)
}

fn groups_for_capacity(capacity: usize) -> Option<u128> {
    // ProbeTable capacity is exactly slots * 7 / 8 for power-of-two slots.
    let slots = capacity.checked_mul(8)?.checked_div(7)?;
    Some((slots / GROUP_WIDTH as usize) as u128)
}

#[cfg(test)]
mod tests {
    use super::lookup_envelope;

    #[test]
    fn initial_collision_envelopes_fit_a_small_ticket() {
        assert_eq!(lookup_envelope(14, 3), Some(308));
    }
}
