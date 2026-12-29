theory Rust_D4_Physical
  imports Rust_D4_Normalization
begin

text \<open>The imported source checks the authoritative stabilizer loop and the
live-node guarded return in result adaptation. These lemmas assume that the
live node resolves to its actual owner and every recorded owner stabilizer
fixes that owner. They do not prove node-index liveness, GC epochs, or the
correctness of the fallback that realizes an orientation.\<close>

lemma rust_d4_physical_shortcuts_finite:
  "list_all (\<lambda>stabs. list_all (\<lambda>frame. list_all (\<lambda>action.
    (action \<in> rust_d4_physical_members stabs frame) \<longleftrightarrow>
      (\<exists>fixed \<in> set (d4_mask_members stabs).
        action = rust_d4_composition_table !
          (rust_d4_composition_table ! (rust_d4_inverse_code frame) ! fixed) ! frame))
    [0..<8]) [0..<8]) [0..<256]"
  by eval

lemma rust_d4_physical_member_conjugate:
  assumes "stabs < 256" "frame < 8" "action < 8"
  shows "action \<in> rust_d4_physical_members stabs frame \<longleftrightarrow>
    (\<exists>fixed \<in> set (d4_mask_members stabs).
      action = rust_d4_composition_table !
        (rust_d4_composition_table ! (rust_d4_inverse_code frame) ! fixed) ! frame)"
  using rust_d4_physical_shortcuts_finite assms by (auto simp: list_all_iff)

lemma rust_d4_conjugation_matches_physical_action:
  fixes l :: int and p :: "int \<times> int"
  assumes "frame < 8" "fixed < 8"
  defines "physical \<equiv> rust_d4_composition_table !
    (rust_d4_composition_table ! (rust_d4_inverse_code frame) ! fixed) ! frame"
  shows "integer_square_map (rust_d4_action frame) l
      (integer_square_map (rust_d4_action physical) l p) =
    integer_square_map (rust_d4_action fixed) l
      (integer_square_map (rust_d4_action frame) l p)"
proof -
  have f: "frame=0 \<or> frame=1 \<or> frame=2 \<or> frame=3 \<or> frame=4 \<or> frame=5 \<or> frame=6 \<or> frame=7"
    using assms(1) by arith
  have h: "fixed=0 \<or> fixed=1 \<or> fixed=2 \<or> fixed=3 \<or> fixed=4 \<or> fixed=5 \<or> fixed=6 \<or> fixed=7"
    using assms(2) by arith
  show ?thesis using f h
    by (cases p; auto simp: physical_def rust_d4_inverse_code_def rust_d4_action_def
        rust_d4_composition_table_def integer_square_map_def Let_def algebra_simps)
qed

theorem rust_d4_guarded_identity_reuse:
  fixes owner :: "(int \<times> int) \<Rightarrow> bool" and l :: int and p :: "int \<times> int"
  assumes bound: "stabs < 256" "frame < 8" "action < 8"
    and reuse: "rust_d4_reuse_allowed live stabs frame action"
    and owner_fix: "\<And>fixed q. live \<Longrightarrow> fixed \<in> set (d4_mask_members stabs) \<Longrightarrow>
      owner (integer_square_map (rust_d4_action fixed) l q) = owner q"
  shows "owner (integer_square_map (rust_d4_action frame) l
      (integer_square_map (rust_d4_action action) l p)) =
    owner (integer_square_map (rust_d4_action frame) l p)"
proof (cases "action = 0")
  case True
  then show ?thesis by (simp add: rust_d4_action_def integer_square_map_def Let_def)
next
  case False
  with reuse have live: live and member: "action \<in> rust_d4_physical_members stabs frame"
    by (auto simp: rust_d4_reuse_allowed_def)
  obtain fixed where fixed: "fixed \<in> set (d4_mask_members stabs)"
    "action = rust_d4_composition_table !
      (rust_d4_composition_table ! (rust_d4_inverse_code frame) ! fixed) ! frame"
    using rust_d4_physical_member_conjugate[OF bound] member by blast
  have fixed_bound: "fixed < 8" using fixed(1) unfolding d4_mask_members_def
    by (simp only: set_filter; auto)
  have transport: "integer_square_map (rust_d4_action frame) l
      (integer_square_map (rust_d4_action action) l p) =
    integer_square_map (rust_d4_action fixed) l
      (integer_square_map (rust_d4_action frame) l p)"
    using rust_d4_conjugation_matches_physical_action[OF bound(2) fixed_bound, of l p] fixed(2) by simp
  show ?thesis using transport owner_fix[OF live fixed(1), of "integer_square_map (rust_d4_action frame) l p"] by simp
qed

text \<open>The snapshot shortcut is source-bound by the same importer. Its
semantic conclusion still assumes a live physical node, a valid occurrence
frame and a correct owner stabilizer. It does not establish snapshot parsing,
allocation accounting, GC liveness or the fallback materialization.\<close>

lemma rust_d4_snapshot_full_mask_members:
  "rust_d4_physical_members 255 frame = set [0..<8]"
proof (rule set_eqI)
  fix x
  show "x \<in> rust_d4_physical_members 255 frame \<longleftrightarrow> x \<in> set [0..<8]"
  proof (cases "x < 8")
    case True
    have cases: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3 \<or>
        x = 4 \<or> x = 5 \<or> x = 6 \<or> x = 7"
      using True by arith
    show ?thesis using cases by (elim disjE; simp add: rust_d4_physical_members_def)
  next
    case False
    then show ?thesis by (simp add: rust_d4_physical_members_def)
  qed
qed

theorem rust_d4_snapshot_shortcut_preserves_owner:
  fixes owner :: "(int \<times> int) \<Rightarrow> bool" and l :: int and p :: "int \<times> int"
  assumes bounds: "stabs < 256" "frame < 8" "action < 8"
    and live: live
    and shortcut: "rust_d4_snapshot_reuse action allocation_failed stabs"
    and owner_fix: "\<And>fixed q. live \<Longrightarrow> fixed \<in> set (d4_mask_members stabs) \<Longrightarrow>
      owner (integer_square_map (rust_d4_action fixed) l q) = owner q"
  shows "owner (integer_square_map (rust_d4_action frame) l
      (integer_square_map (rust_d4_action action) l p)) =
    owner (integer_square_map (rust_d4_action frame) l p)"
proof -
  have reuse: "rust_d4_reuse_allowed live stabs frame action"
    using bounds live shortcut
    by (auto simp: rust_d4_snapshot_reuse_def rust_d4_reuse_allowed_def
        rust_d4_snapshot_full_mask_members)
  show ?thesis
    by (rule rust_d4_guarded_identity_reuse[OF bounds reuse owner_fix])
qed

end
