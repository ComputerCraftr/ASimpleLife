theory Rust_Separator_Acceptance
  imports Rust_Separator_Proof
begin

text \<open>The full build requires the scalar source contracts, including guarded
composition and the action on the resulting center.\<close>

thm rust_candidate_joined_step_matches_ordered
    rust_candidate_center_refines
    rust_candidate_crop_input_bounds
    rust_candidate_center_rejects_unsupported
    rust_candidate_center_d4_transport
    rust_candidate_repeated_join_congruence
    rust_candidate_onehot_external_count
    rust_candidate_neighbors_union
    rust_candidate_wiring_union
    rust_candidate_add_refines_circuit
    rust_candidate_tile_saturated_fold
    rust_candidate_crop_matches_ordered
    rust_candidate_center_rejects_unsupported
    rust_candidate_center_agrees_if_join_refines
    rust_occurrence_transform_valid
    rust_occurrence_transform_malformed
    rust_occurrence_normalized_malformed
    rust_occurrence_normalized_valid
    rust_occurrence_transform_refines
    rust_occurrence_constructor_accessor_roundtrip
    rust_occurrence_orbit_accessor
    rust_occurrence_frame_accessor
    rust_occurrence_new_refines
    d4_valid_masks_have_inverses
    rust_d4_malformed_mask_rejected
    rust_d4_valid_mask_least_representative
    rust_d4_normalized_row_refines
    rust_d4_source_codes_agree
    rust_d4_coordinate_refines
    rust_d4_composition_matches_geometry
    rust_packed_parent_refines
    rust_separator_step_refines
    rust_joined_step_refines
    rust_separator_crop_matches_layout
    rust_separator_center_refines
    rust_separator_center_d4_transport
    rust_separator_repeated_join_congruence
    rust_separator_supported_input_bounds
    imported_unsupported_horizon
    producer_owner_invariant
    published_result_invariant
    producer_transition_preserves_owner
    producer_transition_preserves_published_value
    authoritative_owner_unique
    certified_action_result_transport
    authoritative_producer_sound_transport

end
