//! Allocation-site tags for the optional, armed process allocator audit.
use std::cell::Cell;

thread_local! {
    static SITE: Cell<usize> = const { Cell::new(0) };
}

/// The allocator calls this only while its audit window is armed.
pub fn allocation_audit_site() -> usize {
    SITE.try_with(Cell::get).unwrap_or(0)
}

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) struct SiteGuard(Option<usize>);

#[cfg(feature = "reserved-gc-step")]
impl Drop for SiteGuard {
    fn drop(&mut self) {
        if let Some(previous) = self.0 {
            // Entry already initialized this thread's const, destructor-free Cell.
            SITE.set(previous);
        }
    }
}

#[cfg(feature = "reserved-gc-step")]
pub(in crate::hashlife) fn enter(site: usize) -> SiteGuard {
    SiteGuard(SITE.try_with(|current| current.replace(site)).ok())
}

#[cfg(all(test, feature = "reserved-gc-step"))]
mod tests {
    use super::{allocation_audit_site, enter};

    #[test]
    fn nested_site_guards_restore_the_previous_tag() {
        assert_eq!(allocation_audit_site(), 0);
        {
            let _outer = enter(1);
            assert_eq!(allocation_audit_site(), 1);
            {
                let _inner = enter(7);
                assert_eq!(allocation_audit_site(), 7);
            }
            assert_eq!(allocation_audit_site(), 1);
        }
        assert_eq!(allocation_audit_site(), 0);
    }
}
