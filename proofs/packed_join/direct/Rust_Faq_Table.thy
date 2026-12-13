theory Rust_Faq_Table
  imports Rust_Faq_Chart_World Rust_Faq_Memo
begin

unbundle bit_operations_syntax

text \<open>Compare the three public arrays lane by lane, including their
sentinels. The reference uses ordinary synchronous Life on a tree-derived
chart and an integer binomial coefficient. Counters are not part of the
cached payload. The source is immutable for the lifetime of its key.\<close>

type_synonym faq_lane_payload = "nat \<times> nat \<times> (8 word \<times> 8 word)"

definition faq_physical_table ::
  "nat \<Rightarrow> (nat \<times> nat \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> faq_lane_payload list" where
  "faq_physical_table frame reader wa wb = map (\<lambda>a.
    rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb))) [0..<64]"

definition faq_life_lane ::
  "nat \<Rightarrow> (int \<times> int \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> faq_lane_payload" where
  "faq_life_lane a world wa wb =
    (let live = length (filter (bit a) [0..<6]);
         first = (faq_life_marked_cost 2 world wa wb choose 2) mod 25;
         second = (faq_life_marked_cost 4 world wa wb choose 2) mod 25
     in if 2 \<le> live \<and> live \<le> 4 then
       (faq_ordered_reference first second, faq_ordered_reference second first,
        (of_nat first, of_nat second))
     else (255,255,(0,0)))"

text \<open>The source starts with three sentinel-filled arrays, visits each
assignment once and writes the coefficient and both trace fields together.
The list of triples below is a projection of those separate arrays. It assumes
ordinary Rust array indexing and does not model counters or allocation.\<close>
lemma faq_response_write_length [simp]:
  "length (rust_faq_response_write c0 c1 out a) = length out"
  by (simp add: rust_faq_response_write_def)

lemma faq_response_fold_length [simp]:
  "length (foldl (rust_faq_response_write c0 c1) out xs) = length out"
  by (induction xs arbitrary: out) simp_all

lemma faq_response_fold_nth:
  assumes "distinct xs" "k < length out"
  shows "foldl (rust_faq_response_write c0 c1) out xs ! k =
    (if k \<in> set xs \<and> rust_faq_admissible_lanes ! k
     then rust_faq_response_lane k (c0 k) (c1 k) else out ! k)"
  using assms
proof (induction xs arbitrary: out)
  case Nil
  then show ?case by simp
next
  case (Cons a xs)
  have rest: "distinct xs" using Cons.prems by simp
  have bound: "k < length (rust_faq_response_write c0 c1 out a)" using Cons.prems by simp
  show ?case
    unfolding foldl_Cons Cons.IH[OF rest bound]
    using Cons.prems by (cases "a = k"; auto simp: rust_faq_response_write_def)
qed

theorem rust_faq_response_arrays_refine_lanes:
  "rust_faq_response_arrays c0 c1 = map (\<lambda>a. rust_faq_response_lane a (c0 a) (c1 a)) [0..<64]"
proof (rule nth_equalityI)
  show "length (rust_faq_response_arrays c0 c1) =
      length (map (\<lambda>a. rust_faq_response_lane a (c0 a) (c1 a)) [0..<64])"
    by (simp add: rust_faq_response_arrays_def)
  fix k assume "k < length (rust_faq_response_arrays c0 c1)"
  then have k: "k < 64" by (simp add: rust_faq_response_arrays_def)
  have lookup: "rust_faq_response_arrays c0 c1 ! k =
      (if rust_faq_admissible_lanes ! k then rust_faq_response_lane k (c0 k) (c1 k)
       else (255,255,(0,0)))"
    unfolding rust_faq_response_arrays_def
    using k by (simp add: faq_response_fold_nth)
  show "rust_faq_response_arrays c0 c1 ! k =
      map (\<lambda>a. rust_faq_response_lane a (c0 a) (c1 a)) [0..<64] ! k"
    using lookup k by (auto simp: rust_faq_response_lane_def)
qed

lemma faq_marked_as_word:
  "rust_marked_coefficient n = of_nat ((n choose 2) mod 25)"
  by (simp add: rust_marked_coefficient_def choose_two)

theorem rust_faq_complete_physical_table:
  fixes wa wb :: "8 word" and root :: nat and ox oy cx cy :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy
    (cx + int (fst p)) (cy + int (snd p))"
    and "world \<equiv> \<lambda>a. faq_chart_world frame a
      (\<lambda>p. faq_tree_world pop child level root ox oy
        (cx + int (fst p)) (cy + int (snd p))) outside"
  shows "faq_physical_table frame reader wa wb =
    map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
proof (unfold faq_physical_table_def, rule map_cong[OF refl])
  fix a assume mem: "a \<in> set [0..<64]"
  have lane: "a < 64" using mem by simp
  have empty: "\<And>l n x y. pop n = 0 \<Longrightarrow> \<not> faq_tree_cell pop child l n x y"
    apply (rule faq_tree_empty_from_child_populations)
     apply (rule children)
      apply assumption
     apply assumption
    apply assumption
    done
  show "rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb)) =
    faq_life_lane a (world a) wa wb"
  proof (cases "rust_faq_admissible_lanes ! a")
    case False
    then show ?thesis using rust_faq_admissible_context[OF lane]
      by (auto simp: rust_faq_response_rejected[OF lane False] faq_life_lane_def Let_def)
  next
    case True
    note admitted = rust_faq_admissible_context[OF lane, THEN iffD1, OF True]
    note result = rust_faq_constructed_physical_chart_matches_life[OF valid lane True
      order_refl level empty, where root=root and ox=ox and oy=oy and chart_x=cx and
      chart_y=cy and outside=outside and wa=wa and wb=wb]
    have co: "\<And>n. unat (of_nat ((n choose 2) mod 25) :: 8 word) = (n choose 2) mod 25"
      using rust_marked_coefficient_choose by (simp only: faq_marked_as_word)
    show ?thesis
      using result valid admitted
      by (simp add: rust_faq_guarded_schedule_def rust_faq_preflight_def
        reader_def world_def faq_life_lane_def Let_def faq_marked_as_word co)
  qed
qed

theorem rust_faq_response_arrays_match_life:
  fixes wa wb :: "8 word" and root :: nat and ox oy cx cy :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy
    (cx + int (fst p)) (cy + int (snd p))"
    and "world \<equiv> \<lambda>a. faq_chart_world frame a
      (\<lambda>p. faq_tree_world pop child level root ox oy (cx + int (fst p)) (cy + int (snd p))) outside"
  shows "rust_faq_response_arrays
      (\<lambda>a. rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (\<lambda>a. rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb)) =
    map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
proof -
  have table: "faq_physical_table frame reader wa wb = map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
    unfolding reader_def world_def
    by (rule rust_faq_complete_physical_table[OF valid level, where pop=pop and child=child]; rule children; assumption)
  show ?thesis using table by (simp add: rust_faq_response_arrays_refine_lanes faq_physical_table_def)
qed

theorem rust_faq_physical_session_roundtrip:
  fixes wa wb :: "8 word" and root :: nat and ox oy cx cy :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
    and reader :: "nat \<times> nat \<Rightarrow> bool"
    and world :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool"
    and fresh :: "faq_lane_payload list"
    and epoch generation owner_generation :: nat
    and key :: "(nat, int \<times> int, nat \<times> nat list \<times> (nat \<times> nat) list \<times> 8 word \<times> 8 word) rust_faq_memo_key"
  assumes valid: "rust_valid_chart frame seam marks"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and space: "budget \<le> limit" "budget \<le> usize_max" "level \<le> usize_max"
      "rust_faq_required_budget + rust_faq_fixed_reads * level \<le> budget"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy
    (cx + int (fst p)) (cy + int (snd p))"
    and "world \<equiv> \<lambda>a. faq_chart_world frame a
      (\<lambda>p. faq_tree_world pop child level root ox oy
        (cx + int (fst p)) (cy + int (snd p))) outside"
    and "answer \<equiv> map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
    and "fresh \<equiv> faq_physical_table frame reader wa wb"
    and "key \<equiv> \<lparr>faq_owner = root, faq_owner_generation = owner_generation, faq_epoch = epoch, faq_generation = generation,
      faq_source_origin = (ox,oy), faq_chart_origin = (cx,cy),
      faq_demand = (frame,seam,marks,wa,wb)\<rparr>"
    and "stored \<equiv> rust_faq_memo_publish None key fresh True False"
  shows "rust_faq_session_caller True budget limit False True True False False
      level usize_max (rust_valid_chart frame seam marks) False True unused fresh = Some answer"
    and "rust_faq_memo_lookup stored key False = Some answer"
    and "rust_faq_session_caller True 1 limit False True True True False
      level usize_max valid_on_hit post_cancel epoch_ok (the (rust_faq_memo_lookup stored key False))
      arbitrary_fresh = Some answer"
    and "other \<noteq> key \<Longrightarrow> rust_faq_memo_lookup stored other False = None"
    and "rust_faq_memo_lookup stored key True = None"
proof -
  have payload: "fresh = answer"
    unfolding fresh_def answer_def reader_def world_def
    by (rule rust_faq_complete_physical_table[OF valid level, where pop=pop and child=child]; rule children; assumption)
  have positive: "0 < budget" using space(4) rust_faq_required_budget_exact by arith
  show "rust_faq_session_caller True budget limit False True True False False
      level usize_max (rust_valid_chart frame seam marks) False True unused fresh = Some answer"
    unfolding payload
    by (rule rust_faq_session_cold_accepts; use space valid positive in simp_all)
  have hit: "rust_faq_memo_lookup stored key False = Some answer"
    by (simp add: stored_def rust_faq_memo_publish_def rust_faq_memo_lookup_def payload)
  then show "rust_faq_memo_lookup stored key False = Some answer" .
  have one: "1 \<le> limit" "1 \<le> usize_max" using positive space by arith+
  show "rust_faq_session_caller True 1 limit False True True True False
      level usize_max valid_on_hit post_cancel epoch_ok (the (rust_faq_memo_lookup stored key False))
      arbitrary_fresh = Some answer"
    using one by (simp add: hit rust_faq_session_caller_def)
  show "other \<noteq> key \<Longrightarrow> rust_faq_memo_lookup stored other False = None"
    by (auto simp: stored_def rust_faq_memo_publish_def rust_faq_memo_lookup_def)
  show "rust_faq_memo_lookup stored key True = None" by (simp add: rust_faq_memo_lookup_def)
qed

end
