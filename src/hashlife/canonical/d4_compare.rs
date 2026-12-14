//! Resumable exact Morton comparison for normalized D4 occurrences.
//!
//! The opt-in D4 owner compares children up to the first difference. Visits must
//! perform bounded work and expose physical children in Morton order. Equality
//! of occurrences must already mean equality of their complete contents.

use std::cmp::Ordering;

#[derive(Clone, Copy)]
pub(super) enum Expanded<T> {
    Leaf(bool),
    Children([T; 4]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum CompareError {
    InvalidOccurrence,
    MismatchedLevel,
    InvalidEquality,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum CompareVisit<T> {
    Leaves(bool, bool),
    FirstDifference(T, T),
    EqualChildren,
    MismatchedLevel,
}

pub(super) struct MortonCompare<T> {
    left: T,
    right: T,
}

impl<T: Copy + Eq> MortonCompare<T> {
    pub(super) fn new(left: T, right: T) -> Self {
        Self { left, right }
    }

    /// An expansion pair costs ten units: two record visits and up to eight
    /// physical child transforms. Leave a smaller budget untouched and retry
    /// with a fresh slice; no expansion crosses a slice boundary.
    pub(super) fn step_with(
        &mut self,
        budget: &mut usize,
        mut visit: impl FnMut(T, T) -> Result<CompareVisit<T>, CompareError>,
    ) -> Result<Option<Ordering>, CompareError> {
        if self.left == self.right {
            return Ok(Some(Ordering::Equal));
        }
        while *budget >= 10 {
            *budget -= 10;
            match visit(self.left, self.right)? {
                CompareVisit::Leaves(a, b) => {
                    return match a.cmp(&b) {
                        Ordering::Equal => Err(CompareError::InvalidEquality),
                        result => Ok(Some(result)),
                    };
                }
                CompareVisit::FirstDifference(left, right) => {
                    self.left = left;
                    self.right = right;
                }
                CompareVisit::EqualChildren => return Err(CompareError::InvalidEquality),
                CompareVisit::MismatchedLevel => return Err(CompareError::MismatchedLevel),
            }
        }
        Ok(None)
    }
}

#[cfg(test)]
mod tests {
    use super::{CompareError, CompareVisit, MortonCompare, Ordering};

    #[test]
    fn resumes_at_the_first_differing_child_and_rejects_bad_identity() {
        // A pair cannot start without all ten units in the current slice.
        let mut cursor = MortonCompare::new(10_u32, 20);
        let mut budget = 9;
        let visit = |left, right| match (left, right) {
            (10, 20) => Ok(CompareVisit::FirstDifference(11, 21)),
            (11, 21) => Ok(CompareVisit::FirstDifference(0, 1)),
            (0, 1) => Ok(CompareVisit::Leaves(false, true)),
            _ => Err(CompareError::InvalidOccurrence),
        };
        assert_eq!(cursor.step_with(&mut budget, visit), Ok(None));
        assert_eq!(budget, 9);
        budget = 10;
        assert_eq!(cursor.step_with(&mut budget, visit), Ok(None));
        assert_eq!(budget, 0);
        budget = 10;
        assert_eq!(cursor.step_with(&mut budget, visit), Ok(None));
        budget = 10;
        assert_eq!(
            cursor.step_with(&mut budget, visit),
            Ok(Some(Ordering::Less))
        );
        assert_eq!(budget, 0);
        let mut invalid = MortonCompare::new(1, 2);
        let mut budget = 10;
        assert_eq!(
            invalid.step_with(&mut budget, |_, _| Ok(CompareVisit::Leaves(true, true))),
            Err(CompareError::InvalidEquality)
        );
    }
}
