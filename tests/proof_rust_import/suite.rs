//! Register donor regressions once, even when other targets share the lowering code.
pub(super) use crate::lowering::*;

#[path = "encoded/encoded_port_tests.rs"]
pub(super) mod encoded_port;
#[path = "gc/gc_pages_tests.rs"]
pub(super) mod gc_pages;
#[path = "gc/gc_pressure_tests.rs"]
pub(super) mod gc_pressure;
#[path = "gc/gc_shape_tail_tests.rs"]
pub(super) mod gc_shape_tail;
#[path = "gc/gc_slot_tests.rs"]
pub(super) mod gc_slot;
