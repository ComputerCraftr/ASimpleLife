use super::CanonicalShapeMeta;
use crate::RequiredExt;
use std::ops::{Index, IndexMut};
#[cfg(feature = "reserved-gc-step")]
mod preparation;
#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) use preparation::PreparedRows;

const ROWS_PER_SEGMENT: usize = 4096;
pub(super) const COMPACT_ROWS_PER_SEGMENT: usize = 4096;
pub(super) const COMPACT_FIRST_ROWS: usize = 32;

/// Epoch-local metadata slots. Segments remain owned on clear so GC can rebuild
/// without allocating; the logical length hides rows from the prior epoch.
#[derive(Debug)]
pub(super) struct SegmentedRows<
    T: Copy,
    const PAGE: usize = ROWS_PER_SEGMENT,
    const FIRST: usize = PAGE,
> {
    segments: Vec<Vec<T>>,
    len: usize,
    segment_bytes: usize,
}

pub(super) type ShapeRows =
    SegmentedRows<CanonicalShapeMeta, COMPACT_ROWS_PER_SEGMENT, COMPACT_FIRST_ROWS>;

#[cfg(feature = "segmented-transform-storage")]
pub(super) type CompactTransformNodes =
    SegmentedRows<super::PackedTransformNode, COMPACT_ROWS_PER_SEGMENT, COMPACT_FIRST_ROWS>;
#[cfg(feature = "segmented-transform-storage")]
pub(super) type CompactTransformRoots =
    SegmentedRows<super::TransformRootSlot, COMPACT_ROWS_PER_SEGMENT, COMPACT_FIRST_ROWS>;

impl<T: Copy, const PAGE: usize, const FIRST: usize> Default for SegmentedRows<T, PAGE, FIRST> {
    fn default() -> Self {
        const {
            assert!(FIRST > 0 && FIRST <= PAGE && FIRST.is_power_of_two() && PAGE.is_power_of_two())
        };
        Self {
            segments: Vec::new(),
            len: 0,
            segment_bytes: 0,
        }
    }
}

impl<T: Copy, const PAGE: usize, const FIRST: usize> SegmentedRows<T, PAGE, FIRST> {
    pub(super) fn new() -> Self {
        Self::default()
    }
    pub(super) fn len(&self) -> usize {
        self.len
    }
    #[cfg(any(
        feature = "segmented-transform-storage",
        feature = "pressure-dense-active"
    ))]
    pub(super) fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub(super) fn capacity(&self) -> usize {
        match self.segments.len() {
            0 => 0,
            1 if std::mem::size_of::<T>() != 0 => self.segments[0].capacity().min(PAGE),
            count => count * PAGE,
        }
    }
    pub(super) fn allocated_bytes(&self) -> usize {
        self.segments.capacity() * std::mem::size_of::<Vec<T>>() + self.segment_bytes
    }
    // The only partial page is the first; all subsequent pages are full.
    fn growth_plan(&self, additional: usize) -> Option<(usize, usize, usize, bool)> {
        let required = self.len.checked_add(additional)?;
        if required <= self.capacity() {
            return Some((self.segments.len(), 0, 0, false));
        }
        let target = required.div_ceil(PAGE).max(self.segments.len());
        let missing = target.checked_sub(self.segments.len())?;
        let first_old = self
            .segments
            .first()
            .map_or(0, |page| page.capacity().min(PAGE));
        let first_new = if self.segments.len() <= 1 {
            FIRST
                .max(required.min(PAGE).checked_next_power_of_two()?)
                .min(PAGE)
        } else {
            PAGE
        };
        let replace_first = !self.segments.is_empty() && first_new > first_old;
        let directory = target > self.segments.capacity() || (replace_first && missing > 0);
        Some((target, missing, first_new, directory))
    }
    pub(super) fn growth_reservation_bytes(&self, additional: usize) -> Option<u128> {
        let (target, missing, first_new, directory) = self.growth_plan(additional)?;
        let first_old = self
            .segments
            .first()
            .map_or(0, |page| page.capacity().min(PAGE));
        let first_alloc = if first_new > first_old { first_new } else { 0 };
        let full_new = missing.checked_sub(usize::from(self.segments.is_empty() && missing > 0))?;
        let rows = first_alloc.checked_add(full_new.checked_mul(PAGE)?)?;
        let directory_bytes = if directory {
            target.checked_mul(std::mem::size_of::<Vec<T>>())?
        } else {
            0
        };
        (directory_bytes as u128)
            .checked_add((rows as u128).checked_mul(std::mem::size_of::<T>() as u128)?)
    }
    #[cfg(feature = "reserved-gc-step")]
    pub(super) fn staged_growth_reservation_bytes(&self, additional: usize) -> Option<u128> {
        let (target, missing, first_new, directory) = self.growth_plan(additional)?;
        let ordinary = self.growth_reservation_bytes(additional)?;
        if (missing != 0 || first_new != 0) && !directory {
            ordinary
                .checked_add((target as u128).checked_mul(std::mem::size_of::<Vec<T>>() as u128)?)
        } else {
            Some(ordinary)
        }
    }

    pub(super) fn try_reserve_exact(&mut self, additional: usize) -> Result<(), ()> {
        #[cfg(feature = "reserved-gc-step")]
        if let Some(mut preparation) = preparation::PreparedRows::begin(self, additional)? {
            loop {
                let mut budget = 4096;
                if preparation.poll(self, &mut budget)? {
                    break;
                }
            }
            let mut budget = 4096;
            return preparation
                .commit(self, &mut budget)?
                .then_some(())
                .ok_or(());
        }
        self.try_reserve_with(
            additional,
            |directory, count| directory.try_reserve_exact(count).map_err(|_| ()),
            |segment, count| segment.try_reserve_exact(count).map_err(|_| ()),
        )
    }

    fn try_reserve_with(
        &mut self,
        additional: usize,
        reserve_directory: impl FnOnce(&mut Vec<Vec<T>>, usize) -> Result<(), ()>,
        mut reserve_segment: impl FnMut(&mut Vec<T>, usize) -> Result<(), ()>,
    ) -> Result<(), ()> {
        let (target, missing, first_new, directory) = self.growth_plan(additional).ok_or(())?;
        if missing == 0 && first_new == 0 {
            return Ok(());
        }
        let first_old = self
            .segments
            .first()
            .map_or(0, |page| page.capacity().min(PAGE));
        let replace_first = first_old > 0 && first_new > first_old;
        let full_new = missing
            .checked_sub(usize::from(self.segments.is_empty() && missing > 0))
            .ok_or(())?;
        let added = full_new
            .checked_mul(PAGE)
            .ok_or(())?
            .checked_add(first_new.saturating_sub(first_old))
            .ok_or(())?;
        let new_bytes = self
            .segment_bytes
            .checked_add(added.checked_mul(std::mem::size_of::<T>()).ok_or(())?)
            .ok_or(())?;
        let mut first_replacement = None;
        if replace_first {
            let mut page = Vec::new();
            reserve_segment(&mut page, first_new)?;
            if std::mem::size_of::<T>() != 0 && page.capacity() != first_new {
                return Err(());
            }
            page.extend_from_slice(&self.segments[0]);
            first_replacement = Some(page);
        }
        if directory {
            let mut replacement = Vec::new();
            reserve_directory(&mut replacement, target)?;
            if replacement.capacity() != target {
                return Err(());
            }
            for offset in 0..missing {
                let size = if self.segments.is_empty() && offset == 0 {
                    first_new
                } else {
                    PAGE
                };
                let mut page = Vec::new();
                reserve_segment(&mut page, size)?;
                if std::mem::size_of::<T>() != 0 && page.capacity() != size {
                    return Err(());
                }
                replacement.push(page);
            }
            replacement.append(&mut self.segments);
            replacement.rotate_left(missing);
            if let Some(page) = first_replacement {
                replacement[0] = page;
            }
            self.segments = replacement;
        } else {
            let old_len = self.segments.len();
            for offset in 0..missing {
                let size = if old_len == 0 && offset == 0 {
                    first_new
                } else {
                    PAGE
                };
                let mut page = Vec::new();
                if reserve_segment(&mut page, size).is_err()
                    || (std::mem::size_of::<T>() != 0 && page.capacity() != size)
                {
                    self.segments.truncate(old_len);
                    return Err(());
                }
                self.segments.push(page);
            }
            if let Some(page) = first_replacement {
                self.segments[0] = page;
            }
        }
        self.segment_bytes = new_bytes;
        Ok(())
    }
    pub(super) fn get(&self, index: usize) -> Option<&T> {
        if index >= self.len {
            return None;
        }
        self.segments.get(index / PAGE)?.get(index % PAGE)
    }
    #[cfg(test)]
    pub(super) fn iter(&self) -> impl Iterator<Item = &T> {
        self.segments
            .iter()
            .flat_map(|segment| segment.iter())
            .take(self.len)
    }
    pub(super) fn push(&mut self, row: T) {
        let index = self.len;
        let segment = &mut self.segments[index / PAGE];
        let offset = index % PAGE;
        if offset == segment.len() {
            segment.push(row);
        } else {
            segment[offset] = row;
        }
        self.len += 1;
    }
    pub(super) fn pop(&mut self) -> Option<T> {
        let index = self.len.checked_sub(1)?;
        let value = *self.get(index)?;
        self.len = index;
        Some(value)
    }
    pub(super) fn clear(&mut self) {
        self.len = 0;
    }

    /// Release only segments wholly beyond the published logical rows.
    /// Each segment removal consumes one unit; allocator latency is external.
    #[cfg(any(
        feature = "pressure-shape-trim",
        all(
            feature = "resumable-gc",
            any(
                feature = "segmented-transform-storage",
                feature = "pressure-dense-active"
            )
        )
    ))]
    pub(super) fn release_unused_tail_slice(&mut self, budget: &mut usize) -> bool {
        let required = self.len.div_ceil(PAGE);
        while *budget != 0 && self.segments.len() > required {
            *budget -= 1;
            let segment = self.segments.pop().or_invariant("unused shape segment");
            self.segment_bytes -= segment.capacity() * std::mem::size_of::<T>();
        }
        self.segments.len() == required
    }
}
impl<T: Copy, const PAGE: usize, const FIRST: usize> Index<usize>
    for SegmentedRows<T, PAGE, FIRST>
{
    type Output = T;
    fn index(&self, index: usize) -> &Self::Output {
        self.get(index).or_invariant("shape row out of bounds")
    }
}
impl<T: Copy, const PAGE: usize, const FIRST: usize> IndexMut<usize>
    for SegmentedRows<T, PAGE, FIRST>
{
    fn index_mut(&mut self, index: usize) -> &mut Self::Output {
        assert!(index < self.len, "shape row out of bounds");
        &mut self.segments[index / PAGE][index % PAGE]
    }
}

#[cfg(test)]
mod tests {
    use super::{
        COMPACT_FIRST_ROWS, COMPACT_ROWS_PER_SEGMENT, CanonicalShapeMeta, ROWS_PER_SEGMENT,
        RequiredExt, SegmentedRows, ShapeRows,
    };
    use crate::hashlife::{CanonicalStructKey, SemanticPrefix};

    fn row(alive: bool) -> CanonicalShapeMeta {
        CanonicalShapeMeta {
            key: CanonicalStructKey::leaf(alive),
            prefix: SemanticPrefix::leaf(alive).stored(),
            stabilizer: 255,
            h2_empty: false,
        }
    }

    #[cfg(feature = "segmented-transform-storage")]
    #[test]
    fn transform_roots_grow_from_a_compact_first_page() {
        let mut roots = super::CompactTransformRoots::new();
        roots.try_reserve_exact(1).or_invariant("first page");
        assert_eq!(roots.capacity(), COMPACT_FIRST_ROWS);
        for _ in 0..(COMPACT_FIRST_ROWS + 1) {
            roots.try_reserve_exact(1).or_invariant("grow page");
            roots.push(None);
        }
        assert!(roots.capacity() > COMPACT_FIRST_ROWS);
        assert!((0..roots.len()).all(|index| roots[index].is_none()));
    }

    #[test]
    fn compact_first_page_has_bounded_storage() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(1).or_invariant("initial shape page");
        assert_eq!(rows.capacity(), COMPACT_FIRST_ROWS);
        assert_eq!(rows.segments.len(), 1);
        assert_eq!(
            rows.segment_bytes,
            COMPACT_FIRST_ROWS * std::mem::size_of::<CanonicalShapeMeta>()
        );
        rows.push(row(false));
        assert_eq!(rows[0], row(false));
    }

    #[test]
    fn compact_first_backing_grows_atomically_across_logical_page() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(COMPACT_FIRST_ROWS)
            .or_invariant("first backing");
        for index in 0..COMPACT_FIRST_ROWS {
            rows.push(row(index % 2 != 0));
        }
        let old_page = rows.segments[0].as_ptr();
        let old_bytes = rows.allocated_bytes();
        let budget = rows
            .growth_reservation_bytes(COMPACT_ROWS_PER_SEGMENT + 1)
            .or_invariant("growth budget");
        let mut calls = 0;
        let result = rows.try_reserve_with(
            COMPACT_ROWS_PER_SEGMENT + 1,
            |directory, count| directory.try_reserve_exact(count).map_err(|_| ()),
            |segment, count| {
                calls += 1;
                if calls == 2 {
                    Err(())
                } else {
                    segment.try_reserve_exact(count).map_err(|_| ())
                }
            },
        );
        assert!(result.is_err());
        assert_eq!(rows.segments[0].as_ptr(), old_page);
        assert_eq!(rows.allocated_bytes(), old_bytes);
        assert_eq!(rows.len(), COMPACT_FIRST_ROWS);
        for index in 0..COMPACT_FIRST_ROWS {
            assert_eq!(rows[index], row(index % 2 != 0));
        }
        rows.try_reserve_exact(COMPACT_ROWS_PER_SEGMENT + 1)
            .or_invariant("atomic growth");
        assert!(rows.allocated_bytes() as u128 <= old_bytes as u128 + budget);
        for index in COMPACT_FIRST_ROWS..COMPACT_ROWS_PER_SEGMENT + 1 {
            rows.push(row(index % 2 != 0));
        }
        for index in 0..COMPACT_ROWS_PER_SEGMENT + 1 {
            assert_eq!(rows[index], row(index % 2 != 0));
        }
        rows.clear();
        rows.push(row(true));
        assert_eq!(rows[0], row(true));
    }

    #[test]
    fn compact_first_backing_grows_by_powers_of_two() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(1).or_invariant("initial");
        let mut expected = COMPACT_FIRST_ROWS;
        loop {
            assert_eq!(rows.capacity(), expected);
            while rows.len() < expected {
                rows.push(row(false));
            }
            if expected == COMPACT_ROWS_PER_SEGMENT {
                break;
            }
            {
                let old = rows.allocated_bytes();
                let bound = rows
                    .growth_reservation_bytes(1)
                    .or_invariant("replacement budget");
                rows.try_reserve_exact(1).or_invariant("grow first backing");
                assert!(rows.allocated_bytes() as u128 <= old as u128 + bound);
                expected *= 2;
            }
        }
    }

    #[test]
    fn page_boundary_clear_and_rollback_preserve_rows_and_capacity() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(COMPACT_ROWS_PER_SEGMENT + 1)
            .or_invariant("shape rows test reservation");
        let allocated = rows.allocated_bytes();
        for _ in 0..COMPACT_ROWS_PER_SEGMENT {
            rows.push(row(false));
        }
        rows.push(row(true));
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT], row(true));
        assert_eq!(rows.pop(), Some(row(true)));
        rows.push(row(false));
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT], row(false));
        rows.clear();
        assert_eq!(rows.get(0), None);
        assert_eq!(rows.allocated_bytes(), allocated);
        rows.push(row(true));
        assert_eq!(rows[0], row(true));
        assert_eq!(rows.iter().count(), 1);
    }

    #[test]
    fn page_growth_reservation_covers_new_storage_and_retains_existing_rows() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(COMPACT_ROWS_PER_SEGMENT)
            .or_invariant("shape rows test reservation");
        for _ in 0..COMPACT_ROWS_PER_SEGMENT {
            rows.push(row(true));
        }
        let before = rows.allocated_bytes();
        let reserved = rows
            .growth_reservation_bytes(1)
            .or_invariant("shape rows test reservation");
        rows.try_reserve_exact(1)
            .or_invariant("shape rows test reservation");
        assert!(rows.allocated_bytes() as u128 <= before as u128 + reserved);
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT - 1], row(true));
        assert_eq!(rows.capacity(), 2 * COMPACT_ROWS_PER_SEGMENT);
    }
    #[cfg(all(
        feature = "resumable-gc",
        any(
            feature = "segmented-transform-storage",
            feature = "pressure-dense-active"
        )
    ))]
    #[test]
    fn empty_workspace_release_yields_at_the_exact_page_budget() {
        // Zero-sized rows exercise more than one full slice without allocating
        // multi-gigabyte page contents.
        let mut rows = SegmentedRows::<()>::new();
        rows.try_reserve_exact(4097 * ROWS_PER_SEGMENT)
            .or_invariant("page directory");
        let mut zero = 0;
        assert!(!rows.release_unused_tail_slice(&mut zero));
        assert_eq!(rows.segments.len(), 4097);
        let mut full = 4096;
        assert!(!rows.release_unused_tail_slice(&mut full));
        assert_eq!(full, 0);
        assert_eq!(rows.segments.len(), 1);
        let mut one = 1;
        assert!(rows.release_unused_tail_slice(&mut one));
        assert_eq!(one, 0);
        assert_eq!(rows.segments.len(), 0);
        rows.try_reserve_exact(1)
            .or_invariant("regrow after release");
        rows.push(());
        assert_eq!(rows.len(), 1);
    }

    #[cfg(feature = "pressure-shape-trim")]
    #[test]
    fn unused_tail_release_is_sliced_and_preserves_published_rows() {
        let mut rows = ShapeRows::new();
        rows.try_reserve_exact(5 * COMPACT_ROWS_PER_SEGMENT)
            .or_invariant("reserve rows");
        for _ in 0..=COMPACT_ROWS_PER_SEGMENT {
            rows.push(row(true));
        }
        let before = rows.allocated_bytes();
        let mut zero = 0;
        assert!(!rows.release_unused_tail_slice(&mut zero));
        assert_eq!(rows.allocated_bytes(), before);
        for remaining in [4, 3] {
            let mut one = 1;
            assert!(!rows.release_unused_tail_slice(&mut one));
            assert_eq!(one, 0);
            assert_eq!(rows.capacity(), remaining * COMPACT_ROWS_PER_SEGMENT);
        }
        let mut one = 1;
        assert!(rows.release_unused_tail_slice(&mut one));
        assert_eq!(one, 0);
        assert_eq!(rows.capacity(), 2 * COMPACT_ROWS_PER_SEGMENT);
        assert!(rows.allocated_bytes() < before);
        assert_eq!(rows[0], row(true));
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT], row(true));
        rows.try_reserve_exact(COMPACT_ROWS_PER_SEGMENT)
            .or_invariant("regrow");
        rows.push(row(false));
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT + 1], row(false));
        assert_eq!(rows[COMPACT_ROWS_PER_SEGMENT], row(true));
    }
    #[test]
    fn oversized_directory_or_page_never_replaces_live_owners() {
        let mut rows = SegmentedRows::<u64>::new();
        rows.try_reserve_exact(1).or_invariant("initial page");
        rows.push(123);
        let directory = rows.segments.as_ptr();
        let page = rows.segments[0].as_ptr();
        let bytes = rows.allocated_bytes();
        let oversized_directory = rows.try_reserve_with(
            ROWS_PER_SEGMENT,
            |v, n| v.try_reserve_exact(n + 1).map_err(|_| ()),
            |v, n| v.try_reserve_exact(n).map_err(|_| ()),
        );
        assert!(oversized_directory.is_err());
        assert_eq!(rows.segments.as_ptr(), directory);
        assert_eq!(rows.segments[0].as_ptr(), page);
        assert_eq!(rows.allocated_bytes(), bytes);
        assert_eq!(rows[0], 123);
        let oversized_page = rows.try_reserve_with(
            ROWS_PER_SEGMENT,
            |v, n| v.try_reserve_exact(n).map_err(|_| ()),
            |v, n| v.try_reserve_exact(n + 1).map_err(|_| ()),
        );
        assert!(oversized_page.is_err());
        assert_eq!(rows.segments.as_ptr(), directory);
        assert_eq!(rows.segments[0].as_ptr(), page);
        assert_eq!(rows.allocated_bytes(), bytes);
        assert_eq!(rows[0], 123);
    }

    #[test]
    fn failed_later_page_rolls_back_in_place_directory_growth() {
        let mut rows = SegmentedRows::<u64>::new();
        rows.try_reserve_exact(3 * ROWS_PER_SEGMENT)
            .or_invariant("initial pages");
        rows.push(123);
        rows.segments.pop();
        rows.segments.pop();
        rows.segment_bytes = ROWS_PER_SEGMENT * std::mem::size_of::<u64>();
        let directory = rows.segments.as_ptr();
        let bytes = rows.allocated_bytes();
        let mut calls = 0;
        let result = rows.try_reserve_with(
            2 * ROWS_PER_SEGMENT,
            |_, _| Err(()),
            |v, n| {
                calls += 1;
                v.try_reserve_exact(n + usize::from(calls == 2))
                    .map_err(|_| ())
            },
        );
        assert!(result.is_err());
        assert_eq!(calls, 2);
        assert_eq!(rows.segments.as_ptr(), directory);
        assert_eq!(rows.segments.len(), 1);
        assert_eq!(rows.allocated_bytes(), bytes);
        assert_eq!(rows[0], 123);
    }
    #[test]
    fn directory_growth_keeps_existing_pages_in_order() {
        for (old_pages, new_pages) in [(2, 3), (3, 5)] {
            let mut rows = SegmentedRows::<u64>::new();
            rows.try_reserve_exact(old_pages * ROWS_PER_SEGMENT)
                .or_invariant("old pages");
            for index in 0..old_pages * ROWS_PER_SEGMENT {
                rows.push(u64::try_from(index).or_invariant("row value"));
            }
            let pointers: Vec<_> = rows.segments.iter().map(Vec::as_ptr).collect();
            rows.try_reserve_exact((new_pages - old_pages) * ROWS_PER_SEGMENT)
                .or_invariant("new pages");
            assert_eq!(rows.segments.len(), new_pages);
            for (page, pointer) in pointers.iter().enumerate() {
                assert_eq!(rows.segments[page].as_ptr(), *pointer);
                let index = page * ROWS_PER_SEGMENT;
                assert_eq!(rows[index], u64::try_from(index).or_invariant("row value"));
                assert_eq!(
                    rows[index + ROWS_PER_SEGMENT - 1],
                    u64::try_from(index + ROWS_PER_SEGMENT - 1).or_invariant("row value")
                );
            }
            rows.push(77);
            assert_eq!(rows[old_pages * ROWS_PER_SEGMENT], 77);
        }
    }
}
