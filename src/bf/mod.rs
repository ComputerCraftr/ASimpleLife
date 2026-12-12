mod c_backend;
mod c_super_backend;
mod c_support;
mod cli;
pub(crate) mod coefficient_kernels;
mod ir;
mod ir_format;
mod ir_report;
mod life_assets;
mod life_backend;
mod life_macro_library;
mod life_register;
mod life_slots;
mod lowered_ir;
mod optimizer;
mod polynomial_emit;
pub(crate) mod qft_board;
mod qft_read;
mod qftasm;
mod summary;
mod symbolic;
mod tape;
#[cfg(test)]
mod tests;

pub(super) const BF_C_TAPE_LEN: usize = 30_000;
pub(super) const BF_LIFE_TAPE_LEN: usize = 64;

pub use c_backend::emit_c;
pub use c_super_backend::emit_c_super;
pub use cli::run;
pub use ir::{BfIr, BfOffset, Parser, ShiftDir};
pub use ir_format::format_ir;
pub use life_assets::{
    AssetBlocker, AssetBounds, AssetComponent, AssetManifest, AssetPattern, AssetPort,
    AssetRegistry, ComponentKind, Isolation, LifeAssetError, PatternFormat, PortDirection,
    PortRole, Provenance, REQUIRED_V1_COMPONENT_KINDS, VerificationRecord, VerifiedAssetRegistry,
};
#[cfg(test)]
pub(crate) use life_backend::compile_life_scaffold;
pub use life_backend::{
    BfLifeCircuit, BfLifeCircuitError, BfLifeCircuitState, CircuitPhase, HashLifeProgramSession,
    HashLifeProgramSessionError, LifePortSample, LifeProgramSession, LifeProgramSessionError,
    LifeProgramValidationError, MacroTimingSpec, PlacedLifeMachine, RailGroup, RoutedRail,
    compile_to_life_circuit, serialize_life_circuit, serialize_life_circuit_hashlife,
    serialize_life_circuit_hashlife_binary,
};
pub use life_macro_library::{
    LifeMacroInstance, LifeMacroKind, LifeMacroOrientation, LifeMacroPort, LifeMacroTemplate,
    instantiate_macro_cells, life_macro_template, life_macro_templates, transform_cell,
};
pub use life_register::{
    LIFE_REGISTER_FIRST_READY, LIFE_REGISTER_LAST_READY, LIFE_REGISTER_SCHEMA,
    compile_life_register, read_life_register,
};
pub use life_slots::{
    LIFE_SLOTS_SCHEMA, LifeSlotsReadout, build_life_slots, compile_life_slots, read_life_slots,
};
pub use lowered_ir::{PhysicalBfInstr, expand_distribute_to_primitive, lower_bf_control_flow};
pub use optimizer::{
    CellSign, CodegenOpts, CodegenOptsError, IoMode, MAX_CELL_BITS, optimize_with_opts,
};
pub use qftasm::emit_qftasm;
pub use summary::{
    DynamicLoopMetadata, LoopId, LoopSummary, SummaryEffect, SummaryGuard, SummaryProvenance,
};
