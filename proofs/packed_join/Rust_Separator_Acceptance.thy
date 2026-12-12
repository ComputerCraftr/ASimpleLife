theory Rust_Separator_Acceptance
  imports Rust_Separator_Proof Rust_Encoded_Cycle Rust_Encoded_Continuation Rust_Monge_Lane Rust_Monge_Certificate
    Rust_Faq_Circuit Rust_Faq_Trace Rust_Sat_Packed Rust_GC_Mark
begin

text \<open>The full build requires the scalar source contracts, including guarded
composition and the action on the resulting center.\<close>

rust_checked rust_faq_trace_matches_ordered_reference rust_faq_trace_order_witness
    rust_sat_scalar_center_refines
    rust_sat_packed_model_matches_scalar
    rust_sat_dispatch_agrees
    rust_sat_dispatch_center_refines
    rust_candidate_joined_step_matches_ordered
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
    rust_h2_guard_certificate
    h2_certified_power_crop
    rust_encoded_cycle_refines_projective
    encoded_lift_projects_to_order_four
    rust_encoded_decoder_matches_all_powers
    rust_encoded_decoder_rejects_stale_labels
    rust_encoded_decode_binds_complete_frame
    rust_interval_source_bit
    rust_interval_step_source_bit
    rust_interval_signed_covector_bounds
    rust_interval_modulus_bounds
    rust_interval_remainder_bounds
    rust_apply_interval_admitted
    rust_two_value_first_hit_chronological
    rust_encoded_seam_rejects_mismatch
    rust_first_interval_source_prior
    rust_nohit_branch_stops_on_prior_hit
    rust_nohit_branch_carries_prior_and_masks
    rust_monge_lane_label
    rust_monge_lane_label_bound
    rust_monge_schedule_refines_ordered_minima
    rust_monge_scan_probes
    rust_monge_scan_leftmost
    rust_monge_certify_global
    rust_monge_certify_orders_leftmost
    rust_monge_all_completions
    rust_monge_labelled_completions
    rust_monge_certified_matches_full_scan
    birth_cost_not_monge
    rust_faq_next_cell_life
    rust_sat_isolated_phase_step
    rust_sat_scalar_phase_lookup
    rust_sat_scalar_center_rejects_unsupported
    rust_gc_mark_clear_step_exact
    rust_gc_mark_clear_slice_at_most_4096_writes

end
