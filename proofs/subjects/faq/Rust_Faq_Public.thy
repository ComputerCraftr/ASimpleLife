theory Rust_Faq_Public
  imports Rust_Faq_Caller_Exact
begin

text \<open>The borrowed context has one private memo and the Rust caller is
checked against the shared source. These theorems state only the guarded
four-tick marked query; no ordinary Life successor is implied. The fallback
is the checked literal chart and may do more work than the fast-path budget.\<close>

theorem rust_faq_public_query_fast:
  "rust_faq_public_query True True (Some value) before_ok literal after_ok = Some value"
  by (simp add: rust_faq_public_query_def)

theorem rust_faq_public_query_literal_fallback:
  "rust_faq_public_query True True None True (Some value) True = Some value"
  by (simp add: rust_faq_public_query_def)

theorem rust_faq_public_query_refuses_invalid_or_cancelled:
  "rust_faq_public_query False valid fast before_ok literal after_ok = None"
  "rust_faq_public_query origin_ok False fast before_ok literal after_ok = None"
  "rust_faq_public_query True True None False literal after_ok = None"
  "rust_faq_public_query True True None True literal False = None"
  by (simp_all add: rust_faq_public_query_def)


theorem rust_faq_public_query_exact_same_sample:
  fixes wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and words: "length words = 4"
    and input: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow>
      reader (x,y) = rust_literal_initial words (x,y)"
  shows "rust_faq_public_query True True None True
      (rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb)) True =
    Some (faq_physical_table frame reader wa wb)"
    and "rust_faq_public_query True True (Some (faq_physical_table frame reader wa wb))
      before_ok literal after_ok = Some (faq_physical_table frame reader wa wb)"
  using rust_faq_literal_optimized_same_sample[OF valid words input, where wa=wa and wb=wb]
  by (simp_all add: rust_faq_public_query_def)


text \<open>Keys below are placements and complete demands within one borrowed
session. Its reader, arena and slot identity remain fixed. The fresh candidate
comes from the same checked packed caller with no memo and a reduced budget.
The equality projection contains both traces and both coefficients, including
the excluded lanes. It does not equate successor boards.\<close>

theorem rust_faq_binding_guard:
  assumes "rust_faq_bind weights valid budget (Some (other,used)) cancelled payload = Some cost"
    "used \<le> budget - 256"
  shows "weights \<and> valid \<and> \<not> cancelled \<and> other = payload \<and> cost = used + 256 \<and> cost \<le> budget"
  using assms by (auto simp: rust_faq_bind_def split: if_splits; arith)

theorem rust_faq_binding_exact_life:
  fixes wa wb :: "8 word" and root :: nat and ox oy cx cy :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy
    (cx + int (fst p)) (cy + int (snd p))"
    and "world \<equiv> \<lambda>a. faq_chart_world frame a
      (\<lambda>p. faq_tree_world pop child level root ox oy (cx + int (fst p)) (cy + int (snd p))) outside"
  assumes accepted: "rust_faq_bind True True budget
    (Some (faq_physical_table frame reader wa wb,used)) False payload = Some cost"
  shows "payload = map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
proof -
  have same: "payload = faq_physical_table frame reader wa wb"
    using accepted by (auto simp: rust_faq_bind_def split: if_splits)
  show ?thesis unfolding same reader_def world_def
    by (rule rust_faq_complete_physical_table[OF valid level, where pop=pop and child=child]; rule children; assumption)
qed

theorem rust_faq_rekey_preserves_observation:
  assumes "observe primary = payload"
    "\<And>k. alias = Some k \<Longrightarrow> observe k = payload"
    "rust_faq_rekey primary alias requested = (current,secondary)"
  shows "observe current = payload"
    "secondary = Some k \<Longrightarrow> observe k = payload"
    "alias = Some requested \<Longrightarrow> current = requested"
  using assms by (auto simp: rust_faq_rekey_def split: if_splits)

theorem rust_faq_binding_invalidation:
  "rust_faq_keep_alias False alias = None"
  "rust_faq_keep_alias True alias = alias"
  "rust_faq_bind weights valid budget None cancelled payload = None"
  "rust_faq_bind weights valid budget candidate True payload = None"
  by (simp_all add: rust_faq_keep_alias_def rust_faq_bind_def split: option.splits prod.splits)

end
