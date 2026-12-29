theory Rust_Faq_Factor_Step
  imports Rust_Faq_Contraction Rust_Separator_Step
begin

text \<open>The source-extracted ordered factor table is interpreted as writes
into a zero-initialized next array. This is a local factor theorem; initialization,
marked observation and the guarded physical caller are separate obligations.\<close>

definition faq_factor_value :: "64 word list \<Rightarrow> (nat \<times> nat \<times> nat option list) \<Rightarrow> 64 word" where
  "faq_factor_value current factor = (case factor of (dst,center,inputs) \<Rightarrow>
    rust_faq_next_cell (current ! center) (map (\<lambda>input. case input of None \<Rightarrow> 0 | Some i \<Rightarrow> current ! i) inputs))"

definition faq_factor_step :: "nat \<Rightarrow> 64 word list \<Rightarrow> 64 word list" where
  "faq_factor_step tick current = foldl (\<lambda>row factor. row[fst factor := faq_factor_value current factor])
    (replicate 256 0) (rust_faq_factors ! tick)"

lemma faq_factor_selected_value:
  assumes tick: "1 \<le> tick" "tick < 5"
    and member: "i \<in> set (rust_faq_required ! tick)" and bound: "i < 256"
  shows "faq_factor_step tick current ! i = faq_factor_value current (faq_geometric_factor i)"
proof -
  let ?factors = "rust_faq_factors ! tick"
  let ?factor = "faq_geometric_factor i"
  let ?update = "\<lambda>row factor. row[fst factor := faq_factor_value current factor]"
  have geometry: "?factors = map faq_geometric_factor (rust_faq_required ! tick)"
    by (rule rust_faq_forward_factors_refine[OF tick])
  have distinct: "distinct (map fst ?factors)"
    using faq_all_addresses tick by (cases tick; auto simp: list_all_iff)
  have member_factor: "?factor \<in> set ?factors" using member by (simp add: geometry)
  obtain before after where split: "?factors = before @ ?factor # after"
    using member_factor by (metis split_list)
  have absent: "i \<notin> set (map fst after)"
    using distinct split by (simp add: faq_geometric_factor_def)
  have others: "\<And>item. item \<in> set after \<Longrightarrow> fst item \<noteq> i"
    using absent by auto
  let ?prefix = "foldl ?update (replicate 256 0) before"
  have preserve: "length (?update row item) = length row" for row item by simp
  have prefix_length: "length ?prefix = 256"
    using foldl_preserves_list_length[OF preserve, where initial="replicate 256 0" and items=before] by simp
  have after_index: "i < length (?prefix[i := faq_factor_value current ?factor])"
    using bound prefix_length by simp
  have tail: "foldl ?update (?prefix[i := faq_factor_value current ?factor]) after ! i =
      (?prefix[i := faq_factor_value current ?factor]) ! i"
    by (rule foldl_updates_preserve_other_index[OF after_index others])
  show ?thesis using tail prefix_length bound
    by (simp add: faq_factor_step_def split foldl_append faq_geometric_factor_def)
qed

theorem rust_faq_forward_factor_life:
  assumes tick: "1 \<le> tick" "tick < 5"
    and member: "i \<in> set (rust_faq_required ! tick)" and bounds: "i < 256" "k < 64"
  shows "bit (faq_factor_step tick current ! i) k =
    life_rule (bit (current ! i) k)
      (map (\<lambda>j. bit (current ! j) k)
        [i-17,i-16,i-15,i-1,i+1,i+15,i+16,i+17])"
proof -
  have selected: "faq_factor_step tick current ! i = faq_factor_value current (faq_geometric_factor i)"
    by (rule faq_factor_selected_value[OF tick member bounds(1)])
  show ?thesis using selected rust_faq_next_cell_life[OF bounds(2), where center="current ! i"
      and n0="current ! (i-17)" and n1="current ! (i-16)" and n2="current ! (i-15)"
      and n3="current ! (i-1)" and n4="current ! (i+1)" and n5="current ! (i+15)"
      and n6="current ! (i+16)" and n7="current ! (i+17)"]
    by (simp add: faq_factor_value_def faq_geometric_factor_def)
qed

end
