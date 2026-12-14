theory Rust_D4_Group_Probe
  imports Rust_D4_Physical Rust_D4_Math
begin

text \<open>The checked source projects the owner hit, canonical fallback and
frame adapter. Correct owner keys, exact cache lookups, valid occurrence
frames, stable nodes and faithful materialization remain independent runtime
contracts. Missing results and allocation failure are not a liveness proof.\<close>

text \<open>The identity and trivial-stabilizer shortcuts and the minimum scan
are checked against the same independent criterion: applying the occurrence
frame and then the chosen action fixes the representative. No earlier action
does so. A valid stabilizer guarantees the minimum exists, excluding the
sentinel used to initialize the fold.\<close>

lemma group_owner_minimum_finite:
  "list_all (\<lambda>stabs. d4_mask_is_subgroup stabs \<longrightarrow>
    list_all (\<lambda>frame. let a = rust_group_owner_representative frame stabs in
      a < 8 \<and> rust_d4_composition_table ! frame ! a \<in> set (d4_mask_members stabs) \<and>
      list_all (\<lambda>b. rust_d4_composition_table ! frame ! b \<notin> set (d4_mask_members stabs))
        [0..<a]) [0..<8]) [0..<256]"
  by eval

theorem rust_group_owner_least_transport:
  assumes stabs: "stabs < 256" and frame: "frame < 8" and valid: "d4_mask_is_subgroup stabs"
  defines "a \<equiv> rust_group_owner_representative frame stabs"
  shows "a < 8 \<and> rust_d4_composition_table ! frame ! a \<in> set (d4_mask_members stabs) \<and>
    (\<forall>b<a. rust_d4_composition_table ! frame ! b \<notin> set (d4_mask_members stabs))"
  using group_owner_minimum_finite stabs frame valid
  by (auto simp: list_all_iff Let_def a_def)

lemma rust_group_owner_hit:
  "rust_group_owner_lookup True key frame (Some value) fallback = Some (key,frame,Some value)"
  by (simp add: rust_group_owner_lookup_def)

lemma rust_group_owner_miss_uses_fallback:
  "rust_group_owner_lookup True key frame None fallback = fallback"
  by (simp add: rust_group_owner_lookup_def)

lemma rust_group_disallowed_uses_fallback:
  "rust_group_owner_lookup False key frame owner_hit fallback = fallback"
  by (simp add: rust_group_owner_lookup_def)

lemma rust_group_miss_does_not_fabricate_value:
  "rust_group_owner_lookup True key frame None (Some (legacy_key,legacy_frame,None)) = Some (legacy_key,legacy_frame,None)"
  by (simp add: rust_group_owner_lookup_def)

text \<open>Fast-hit equivalence requires the exact owner key, transported frame and
payload to agree with the canonical lookup. The fallback branch does not need
that premise because it uses the canonical lookup directly.\<close>

lemma rust_group_owner_refines_legacy_lookup:
  assumes exact: "\<And>value. allowed \<Longrightarrow> owner_hit = Some value \<Longrightarrow>
    fallback = Some (owner_key, inverse_frame, Some value)"
  shows "rust_group_owner_lookup allowed owner_key inverse_frame owner_hit fallback = fallback"
  using exact by (cases owner_hit) (auto simp: rust_group_owner_lookup_def)

lemma rust_group_adapter_identity_cache:
  assumes "requested < 8"
  shows "rust_group_adapter 0 requested = requested"
proof -
  have cases: "requested=0 \<or> requested=1 \<or> requested=2 \<or> requested=3 \<or> requested=4 \<or> requested=5 \<or> requested=6 \<or> requested=7" using assms by arith
  show ?thesis using cases by (auto simp: rust_group_adapter_def rust_d4_inverse_code_def rust_d4_composition_table_def)
qed

lemma rust_group_adapter_geometry:
  fixes side x y :: int
  assumes "cached < 8" "requested < 8"
  shows "integer_square_map (rust_d4_action (rust_group_adapter cached requested)) side (x,y) =
    integer_square_map (rust_d4_action (rust_d4_inverse_code cached)) side
      (integer_square_map (rust_d4_action requested) side (x,y))"
proof -
  have cases: "cached=0 \<or> cached=1 \<or> cached=2 \<or> cached=3 \<or> cached=4 \<or> cached=5 \<or> cached=6 \<or> cached=7" using assms by arith
  have inverse: "rust_d4_inverse_code cached < 8" using cases by (auto simp: rust_d4_inverse_code_def)
  show ?thesis unfolding rust_group_adapter_def
    by (rule rust_d4_composition_matches_geometry[OF inverse assms(2)])
qed

theorem rust_group_adapter_life_transport:
  fixes physical moved :: "(int \<times> int) \<Rightarrow> bool"
  assumes relation: "\<And>q. moved (integer_square_map (rust_d4_action (rust_group_adapter cached requested)) side q) = physical q"
  shows "synchronous_ticks ticks moved (integer_square_map (rust_d4_action (rust_group_adapter cached requested)) side p) =
    synchronous_ticks ticks physical p"
  by (rule separator_synchronous_ticks_d4[where s="rust_d4_action (rust_group_adapter cached requested)" and l=side and moved_world=moved and world=physical and ticks=ticks and p=p, OF relation])

end
