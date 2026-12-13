theory Rust_Faq_Caller_Exact
  imports Rust_Faq_Fallback
begin

text \<open>This composes the source-checked row-major sampler, cold solver and
fallback with the independent Life table. It describes one stable tree/root
snapshot: it does not establish that a later session operation preserves that
snapshot or validates an existing memo. The coordinate bounds model the
checked physical chart origin before Rust adds offsets 0 through 15. The
payload has 64 lanes and each lane contains both ordered trace fields.\<close>

theorem rust_faq_cold_sample_and_fallback_life:
  fixes wa wb :: "8 word" and root :: nat and ox oy cx cy :: int
    and outside :: "int \<times> int \<Rightarrow> bool"
    and reader :: "nat \<times> nat \<Rightarrow> bool"
    and world :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool"
  assumes valid: "rust_valid_chart frame seam marks"
    and level: "level < 127"
    and children: "\<And>node i. pop node = 0 \<Longrightarrow> i < 4 \<Longrightarrow> pop (child node i) = 0"
    and coords: "-(2^63) \<le> cx" "cx + 15 < 2^63" "-(2^63) \<le> cy" "cy + 15 < 2^63"
    and space: "budget \<le> limit" "budget \<le> usize_max" "level \<le> usize_max"
      "rust_faq_required_budget + rust_faq_fixed_reads * level \<le> budget"
  defines "reader \<equiv> \<lambda>p. rust_faq_node_sample pop child level root ox oy
    (cx + int (fst p)) (cy + int (snd p))"
    and "world \<equiv> \<lambda>a. faq_chart_world frame a
      (\<lambda>p. faq_tree_world pop child level root ox oy
        (cx + int (fst p)) (cy + int (snd p))) outside"
    and "words \<equiv> rust_faq_sample_words reader"
    and "answer \<equiv> map (\<lambda>a. faq_life_lane a (world a) wa wb) [0..<64]"
  shows "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) = Some answer"
    and "rust_faq_session_caller True budget limit False True True False False level usize_max
      (rust_valid_chart frame seam marks) False True unused (faq_physical_table frame reader wa wb) = Some answer"
    and "rust_faq_fallback enabled None (Some words) sample
      (\<lambda>w. rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame w a) wa wb)) = Some (answer,Some words)"
    and "rust_faq_fallback True (Some answer) (Some words) sample literal = Some (answer,Some words)"
    and "rust_faq_public_sample (Some root) (\<lambda>r x y. rust_faq_node_sample pop child level r ox oy x y)
      (cx + int x) (cy + int y) = Some (reader (x,y))"
proof -
  have table: "faq_physical_table frame reader wa wb = answer"
    unfolding reader_def world_def answer_def
    by (rule rust_faq_complete_physical_table[OF valid level, where pop=pop and child=child]; rule children; assumption)
  have len: "length words = 4"
    by (simp add: words_def rust_faq_sample_words_def faq_sample_fold_length)
  have input: "reader (x,y) = rust_literal_initial words (x,y)" if "x < 16" "y < 16" for x y
    using rust_faq_sample_words_exact[OF that, where reader=reader] by (simp add: words_def)
  have literal: "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) = Some answer"
    using rust_faq_literal_optimized_same_sample[OF valid len input, where wa=wa and wb=wb] table by simp
  show "rust_literal_checked_result frame seam marks
      (\<lambda>a. literal_marked_readout frame (rust_literal_board frame words a) wa wb) = Some answer"
    by (rule literal)
  have positive: "0 < budget" using space(4) rust_faq_required_budget_exact by arith
  have cold: "rust_faq_session_caller True budget limit False True True False False level usize_max
      (rust_valid_chart frame seam marks) False True unused (faq_physical_table frame reader wa wb) =
      Some (faq_physical_table frame reader wa wb)"
    by (rule rust_faq_session_cold_accepts; use space valid positive in simp_all)
  show "rust_faq_session_caller True budget limit False True True False False level usize_max
      (rust_valid_chart frame seam marks) False True unused (faq_physical_table frame reader wa wb) = Some answer"
    using cold table by simp
  show "rust_faq_fallback enabled None (Some words) sample
      (\<lambda>w. rust_literal_checked_result frame seam marks
        (\<lambda>a. literal_marked_readout frame (rust_literal_board frame w a) wa wb)) = Some (answer,Some words)"
    using literal by (simp add: rust_faq_fallback_def)
  show "rust_faq_fallback True (Some answer) (Some words) sample literal = Some (answer,Some words)"
    by (simp add: rust_faq_fallback_def)
  show "rust_faq_public_sample (Some root) (\<lambda>r x y. rust_faq_node_sample pop child level r ox oy x y)
      (cx + int x) (cy + int y) = Some (reader (x,y))"
    by (simp add: rust_faq_public_sample_def reader_def)
qed

end
