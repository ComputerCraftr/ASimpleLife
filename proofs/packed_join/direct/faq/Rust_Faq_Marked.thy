theory Rust_Faq_Marked
  imports Rust_Faq_Masks Rust_Faq_Observations Rust_Faq_Trace Rust_Monge_Certificate
begin

unbundle bit_operations_syntax

text \<open>This combines the source-derived assignment masks, physical chart
initialization, Life cone, and the two imported marked observation addresses.
The reader is an immutable mathematical function. The premise states its
agreement with a world at the finitely required inputs; mutable session reads,
the caller's return value and its fallback remain separate obligations.\<close>

lemma faq_expected_port_bound:
  "faq_expected_port x y = Some p \<Longrightarrow> p < 6"
  by (auto simp: faq_expected_port_def split: if_splits)

lemma faq_mask_count: "length rust_faq_assignment_masks = 6"
  by (simp add: rust_faq_assignment_masks_def)

lemma faq_marked_source_membership:
  "118 \<in> set (rust_faq_required ! 2) \<and>
   120 \<in> set (rust_faq_required ! 2) \<and>
   118 \<in> set (rust_faq_required ! 4) \<and>
   120 \<in> set (rust_faq_required ! 4)"
  by eval

theorem rust_faq_marked_lanes_from_physical_reader:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and lane: "a < 64"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    and selected: "(time, mark, k) \<in> set (rust_faq_observation_sources ! tick)"
    and tick: "tick < 5"
  shows "bit (faq_packed tick
      (\<lambda>j. the (rust_faq_init_value frame j rust_faq_assignment_masks None reader)) k) a =
    synchronous_ticks tick world (faq_xy k)"
proof -
  have needed: "k \<in> set (rust_faq_required ! tick)"
    using selected rust_faq_observation_selection_refines[OF tick] faq_marked_source_membership tick
    by (auto simp: faq_expected_observation_sources_def split: if_splits)
  have input: "world (faq_xy j) =
      (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit (rust_faq_assignment_masks ! p) a
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    if "j \<in> set (rust_faq_required ! 0)" for j
  proof (cases "faq_expected_port (j mod 16) (j div 16)")
    case None
    then show ?thesis using world[OF that] by simp
  next
    case (Some p)
    have "p < 6" by (rule faq_expected_port_bound[OF Some])
    then show ?thesis using world[OF that] Some rust_faq_assignment_mask_bit[of p a] lane by simp
  qed
  show ?thesis
    by (rule rust_faq_from_physical_reader[OF valid faq_mask_count lane tick needed input])
qed


lemma faq_observation_selection_at_marks:
  assumes "tick = 2 \<or> tick = 4"
  shows "(if tick = 2 then 0 else 1, 0, 118) \<in> set (rust_faq_observation_sources ! tick)"
    and "(if tick = 2 then 0 else 1, 1, 120) \<in> set (rust_faq_observation_sources ! tick)"
  using assms by (auto simp: rust_faq_observation_sources_def)

text \<open>The cost is the actual imported completion_cost, applied to the
two packed observations. The right hand side is the independent Life rule at
physical chart coordinates with the same receiver weights.\<close>

theorem rust_faq_marked_cost_from_physical_reader:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
    and time: "tick = 2 \<or> tick = 4"
  defines "src \<equiv> \<lambda>j. the (rust_faq_init_value frame j rust_faq_assignment_masks None reader)"
  shows "rust_monge_cost (faq_packed tick src 118) (faq_packed tick src 120) wa wb a =
    (if synchronous_ticks tick world (faq_xy 118) then unat wa else 0) +
    (if synchronous_ticks tick world (faq_xy 120) then unat wb else 0)"
proof -
  have sel0: "(if tick = 2 then 0 else 1, 0, 118) \<in> set (rust_faq_observation_sources ! tick)"
    by (rule faq_observation_selection_at_marks(1)[OF time])
  have sel1: "(if tick = 2 then 0 else 1, 1, 120) \<in> set (rust_faq_observation_sources ! tick)"
    by (rule faq_observation_selection_at_marks(2)[OF time])
  have bound: "tick < 5" using time by auto
  have b0: "bit (faq_packed tick src 118) a = synchronous_ticks tick world (faq_xy 118)"
    unfolding src_def by (rule rust_faq_marked_lanes_from_physical_reader[OF valid lane world sel0 bound])
  have b1: "bit (faq_packed tick src 120) a = synchronous_ticks tick world (faq_xy 120)"
    unfolding src_def by (rule rust_faq_marked_lanes_from_physical_reader[OF valid lane world sel1 bound])
  show ?thesis by (simp add: rust_monge_cost_def b0 b1)
qed

text \<open>This is the observation cone with a caller-supplied latent mask,
as used by the cost caller. It does not claim that the ordinary marked response
entry point accepts a latent input.\<close>
theorem rust_faq_latent_marked_cost_from_physical_reader:
  fixes masks :: "64 word list" and latent_mask :: "64 word"
    and reader :: "nat \<times> nat \<Rightarrow> bool" and wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and size: "length masks = 6"
    and lane: "a < 64" and time: "tick = 2 \<or> tick = 4"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit (masks ! p) a
      | None \<Rightarrow> if latent_pos = (j mod 16,j div 16) then bit latent_mask a
          else reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  defines "src \<equiv> \<lambda>j. the (rust_faq_init_value frame j masks (Some (latent_pos,latent_mask)) reader)"
  shows "rust_monge_cost (faq_packed tick src 118) (faq_packed tick src 120) wa wb a =
    (if synchronous_ticks tick world (faq_xy 118) then unat wa else 0) +
    (if synchronous_ticks tick world (faq_xy 120) then unat wb else 0)"
proof -
  have needed: "118 \<in> set (rust_faq_required ! tick)" "120 \<in> set (rust_faq_required ! tick)"
    using faq_marked_source_membership time by auto
  have bound: "tick < 5" using time by auto
  have b0: "bit (faq_packed tick src 118) a = synchronous_ticks tick world (faq_xy 118)"
    unfolding src_def by (rule rust_faq_latent_from_physical_reader[OF valid size lane bound needed(1) world])
  have b1: "bit (faq_packed tick src 120) a = synchronous_ticks tick world (faq_xy 120)"
    unfolding src_def by (rule rust_faq_latent_from_physical_reader[OF valid size lane bound needed(2) world])
  show ?thesis by (simp add: rust_monge_cost_def b0 b1)
qed

end
