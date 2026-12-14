//! A jump starts and ends with no pending analysis tickets. A cache hit
//! often uses neither table, so avoid rewriting the slots on a clean reset.
use std::ops::{Index, IndexMut};

#[derive(Debug)]
pub(super) struct Tickets<T, const N: usize> {
    slots: [Option<T>; N],
    dirty: bool,
}

impl<T: Copy, const N: usize> Tickets<T, N> {
    pub(super) fn new() -> Self {
        Self {
            slots: [None; N],
            dirty: false,
        }
    }

    pub(super) fn clear(&mut self) {
        if self.dirty {
            self.slots.fill(None);
            self.dirty = false;
        }
    }

    #[cfg(any(test, feature = "experimental-future"))]
    pub(super) fn iter(&self) -> std::slice::Iter<'_, Option<T>> {
        self.slots.iter()
    }
}

impl<T, const N: usize> Index<usize> for Tickets<T, N> {
    type Output = Option<T>;

    fn index(&self, index: usize) -> &Self::Output {
        &self.slots[index]
    }
}

impl<T, const N: usize> IndexMut<usize> for Tickets<T, N> {
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        // Mark before lending a slot. Even a failed or abandoned operation
        // must not leave a ticket visible to the next scheduler invocation.
        self.dirty = true;
        &mut self.slots[index]
    }
}

#[cfg(test)]
mod tests {
    use super::Tickets;

    #[test]
    fn every_mutable_slot_is_cleared_even_after_an_abandoned_write() {
        let mut slots = Tickets::<u32, 256>::new();
        for i in 0..256 {
            assert_eq!(slots[i], None);
            assert!(!slots.dirty);
            slots[i] = Some(1);
            assert!(slots.dirty);
            slots[i].replace(2);
            assert_eq!(slots[i], Some(2));
            slots.clear();
            assert!(!slots.dirty);
            slots.clear();
            assert!(slots.iter().all(Option::is_none));
        }
    }
}
