theory Rust_Separator_Acceptance
  imports Rust_Separator_Proof
begin

text \<open>The full build requires the scalar source contracts, including guarded
composition and the action on the resulting center.\<close>

thm rust_packed_parent_refines
    rust_separator_step_refines
    rust_joined_step_refines
    rust_separator_crop_matches_layout
    rust_separator_center_refines
    rust_separator_center_d4_transport
    rust_separator_repeated_join_congruence
    rust_separator_supported_input_bounds
    imported_unsupported_horizon

end
