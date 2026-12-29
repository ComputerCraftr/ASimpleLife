theory Rust_Faq_Schedule
  imports Rust_Faq_Response
begin

unbundle bit_operations_syntax

text \<open>The existing typed importers extract the ordered writes in each
source tick. This array-level model applies those writes to a fresh 256-word
array while every right-hand side reads the preceding array. The source
schedule checker rejects extra outer statements and changed pre-read guards.
The budget and reader count below are evaluated from the checked Rust syntax.
The successful-result refinement assumes a stable pure reader.\<close>

definition faq_schedule_write :: "64 word list \<Rightarrow> 64 word list \<Rightarrow> (nat \<times> nat \<times> nat option list) \<Rightarrow> 64 word list" where
  "faq_schedule_write current buf entry = (case entry of (dst, center, neighbours) \<Rightarrow>
    buf[dst := rust_faq_next_cell (current ! center) (map (\<lambda>j. current ! the j) neighbours)])"

fun faq_schedule_arrays :: "nat \<Rightarrow> (nat \<Rightarrow> 64 word) \<Rightarrow> 64 word list" where
  "faq_schedule_arrays 0 src = map src [0..<256]"
| "faq_schedule_arrays (Suc t) src =
    foldl (faq_schedule_write (faq_schedule_arrays t src)) (replicate 256 0)
      (rust_faq_factors ! Suc t)"

theorem rust_faq_schedule_starts_with_initial_array:
  "faq_schedule_arrays 0
    (\<lambda>j. if j \<in> set (rust_faq_required ! 0)
      then the (rust_faq_init_value frame j masks latent reader) else 0) =
    faq_initial_array frame masks latent reader"
  by (simp add: rust_faq_initial_array_as_map)

lemma faq_schedule_write_length [simp]:
  "length (faq_schedule_write current buf entry) = length buf"
  by (cases entry; simp add: faq_schedule_write_def split: prod.splits)

lemma faq_schedule_fold_length [simp]:
  "length (foldl (faq_schedule_write current) buf entries) = length buf"
  by (induction entries arbitrary: buf) simp_all

lemma faq_schedule_arrays_length [simp]: "length (faq_schedule_arrays t src) = 256"
  by (induction t) simp_all

lemma faq_schedule_fold_untouched:
  assumes "k < length buf" "k \<notin> set (map fst entries)"
  shows "foldl (faq_schedule_write current) buf entries ! k = buf ! k"
  using assms
  by (induction entries arbitrary: buf) (auto simp: faq_schedule_write_def split: prod.splits)

lemma faq_schedule_fold_lookup:
  assumes distinct: "distinct (map fst entries)" and bound: "k < length buf"
  shows "foldl (faq_schedule_write current) buf entries ! k =
    (case map_of entries k of None \<Rightarrow> buf ! k
     | Some (center,neighbours) \<Rightarrow>
        rust_faq_next_cell (current ! center) (map (\<lambda>j. current ! the j) neighbours))"
  using distinct bound
proof (induction entries arbitrary: buf)
  case Nil
  then show ?case by simp
next
  case (Cons entry entries)
  obtain dst rest where e: "entry = (dst,rest)" by (cases entry) auto
  obtain center neighbours where r: "rest = (center,neighbours)" by (cases rest) auto
  have entry: "entry = (dst,center,neighbours)" using e r by simp
  show ?case
  proof (cases "dst = k")
    case True
    have absent: "k \<notin> set (map fst entries)" using Cons.prems True by (simp add: entry)
    have len: "k < length (faq_schedule_write current buf entry)" using Cons.prems by simp
    have keep: "foldl (faq_schedule_write current) (faq_schedule_write current buf entry) entries ! k =
      faq_schedule_write current buf entry ! k"
      by (rule faq_schedule_fold_untouched[OF len absent])
    show ?thesis using True Cons.prems by (simp only: foldl_Cons keep, simp add: entry faq_schedule_write_def)
  next
    case False
    have tail: "distinct (map fst entries)" using Cons.prems by simp
    have len: "k < length (faq_schedule_write current buf entry)" using Cons.prems by simp
    show ?thesis using False Cons.prems
      by (simp only: foldl_Cons Cons.IH[OF tail len], simp add: entry faq_schedule_write_def split: option.splits)
  qed
qed

lemma faq_schedule_required_bounds:
  "list_all (\<lambda>t. list_all (\<lambda>k. k < 256) (rust_faq_required ! t)) [0..<5]"
  by eval

theorem rust_faq_sequential_arrays_match_packed:
  assumes "t < 5" "k \<in> set (rust_faq_required ! t)"
  shows "faq_schedule_arrays t src ! k = faq_packed t src k"
  using assms
proof (induction t arbitrary: k)
  case 0
  have "k < 256" using faq_schedule_required_bounds "0.prems" by (auto simp: list_all_iff)
  then show ?case by simp
next
  case (Suc t)
  have bound: "t < 4" using Suc.prems by simp
  have facts: "distinct (map fst (rust_faq_factors ! Suc t)) \<and>
      map_of (rust_faq_factors ! Suc t) k = Some (k, map Some (faq_indices k)) \<and>
      (\<forall>j\<in>set (k # faq_indices k). j \<in> set (rust_faq_required ! t))"
    using faq_all_addresses bound Suc.prems(2) unfolding list_all_iff by auto
  have kb: "k < 256" using faq_schedule_required_bounds Suc.prems by (auto simp: list_all_iff)
  have prev: "faq_schedule_arrays t src ! j = faq_packed t src j"
    if "j \<in> set (k # faq_indices k)" for j
    by (rule Suc.IH) (use bound facts that in auto)
  have centre: "faq_schedule_arrays t src ! k = faq_packed t src k" by (rule prev) simp
  have ns: "map (\<lambda>j. faq_schedule_arrays t src ! j) (faq_indices k) =
      map (faq_packed t src) (faq_indices k)"
    by (rule map_cong[OF refl]) (rule prev, simp)
  have distinct: "distinct (map fst (rust_faq_factors ! Suc t))" using facts by simp
  have fold: "faq_schedule_arrays (Suc t) src ! k =
      rust_faq_next_cell (faq_schedule_arrays t src ! k)
        (map (\<lambda>j. faq_schedule_arrays t src ! j) (faq_indices k))"
    using faq_schedule_fold_lookup[OF distinct, where k=k and buf="replicate 256 0" and current="faq_schedule_arrays t src"] facts kb
    by (simp add: comp_def)
  show ?case using fold facts centre ns by (simp add: comp_def)
qed

definition faq_scheduled_marked_cost :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> ((nat \<times> nat) \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "faq_scheduled_marked_cost tick frame a reader wa wb =
    (let src = \<lambda>j. the (rust_faq_init_value frame j rust_faq_assignment_masks None reader);
         current = faq_schedule_arrays tick src
     in rust_monge_cost (current ! 118) (current ! 120) wa wb a)"

lemma faq_scheduled_marked_cost_refines:
  assumes "tick = 2 \<or> tick = 4"
  shows "faq_scheduled_marked_cost tick frame a reader wa wb =
    faq_imported_marked_cost tick frame a reader wa wb"
proof -
  have bounds: "tick < 5" using assms by auto
  have m0: "118 \<in> set (rust_faq_required ! tick)"
    and m1: "120 \<in> set (rust_faq_required ! tick)"
    using assms faq_marked_source_membership by auto
  have a0: "faq_schedule_arrays tick src ! 118 = faq_packed tick src 118" for src
    by (rule rust_faq_sequential_arrays_match_packed[OF bounds m0])
  have a1: "faq_schedule_arrays tick src ! 120 = faq_packed tick src 120" for src
    by (rule rust_faq_sequential_arrays_match_packed[OF bounds m1])
  show ?thesis by (simp add: faq_scheduled_marked_cost_def faq_imported_marked_cost_def Let_def a0 a1)
qed

theorem rust_faq_scheduled_response_matches_life:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  shows "rust_faq_response_lane a
      (rust_marked_coefficient (faq_scheduled_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_scheduled_marked_cost 4 frame a reader wa wb)) =
    (faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb)))
         (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb))),
     faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))
         (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb))),
     (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb),
      rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))"
  using rust_faq_response_matches_marked_life[OF valid lane admissible world]
    faq_scheduled_marked_cost_refines[where tick=2 and frame=frame and a=a and reader=reader and wa=wa and wb=wb]
    faq_scheduled_marked_cost_refines[where tick=4 and frame=frame and a=a and reader=reader and wa=wa and wb=wb]
  by simp

definition faq_scheduled_observation :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<Rightarrow> 64 word) \<Rightarrow> 64 word" where
  "faq_scheduled_observation tick mark src =
    (case List.find (\<lambda>(row,col,k). row = tick div 2 - 1 \<and> col = mark)
        (rust_faq_observation_sources ! tick) of
      None \<Rightarrow> 0 | Some (row,col,k) \<Rightarrow> faq_schedule_arrays tick src ! k)"

lemma rust_faq_selected_observation_addresses:
  "faq_scheduled_observation 2 0 src = faq_schedule_arrays 2 src ! 118"
  "faq_scheduled_observation 2 (Suc 0) src = faq_schedule_arrays 2 src ! 120"
  "faq_scheduled_observation 4 0 src = faq_schedule_arrays 4 src ! 118"
  "faq_scheduled_observation 4 (Suc 0) src = faq_schedule_arrays 4 src ! 120"
  by (simp_all add: faq_scheduled_observation_def rust_faq_observation_sources_def)

definition faq_selected_marked_cost :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> ((nat \<times> nat) \<Rightarrow> bool) \<Rightarrow> 8 word \<Rightarrow> 8 word \<Rightarrow> nat" where
  "faq_selected_marked_cost tick frame a reader wa wb =
    (let src = \<lambda>j. the (rust_faq_init_value frame j rust_faq_assignment_masks None reader)
     in rust_monge_cost (faq_scheduled_observation tick 0 src)
         (faq_scheduled_observation tick 1 src) wa wb a)"

lemma rust_faq_selected_marked_cost:
  assumes "tick = 2 \<or> tick = 4"
  shows "faq_selected_marked_cost tick frame a reader wa wb =
    faq_scheduled_marked_cost tick frame a reader wa wb"
  using assms by (auto simp: faq_selected_marked_cost_def faq_scheduled_marked_cost_def
      Let_def rust_faq_selected_observation_addresses)

lemma rust_faq_preflight_counts_certificate:
  "rust_faq_source_reads = 99 \<and> rust_faq_fixed_reads = 93 \<and>
   rust_faq_actual_reads = rust_faq_fixed_reads \<and> rust_faq_factor_count = 115 \<and>
   rust_faq_required_budget = rust_faq_source_reads + 18 * rust_faq_factor_count +
     6 * 64 + 64 * 32 + 5 * 256 * 2"
  by eval

theorem rust_faq_context_guard_counts:
  "length (filter id rust_faq_admissible_lanes) = 50 \<and>
   length (filter Not rust_faq_admissible_lanes) = 14"
  by eval

theorem rust_faq_required_budget_exact:
  "rust_faq_required_budget = 7161"
  by eval

theorem rust_faq_schedule_invalid_chart_refuses:
  "rust_faq_guarded_schedule False budget output = None \<and>
   rust_faq_reader_calls False budget = 0"
  by (simp add: rust_faq_guarded_schedule_def rust_faq_reader_calls_def rust_faq_preflight_def)

theorem rust_faq_schedule_insufficient_budget_refuses_before_read:
  assumes "budget < rust_faq_required_budget"
  shows "rust_faq_guarded_schedule valid budget output = None \<and>
    rust_faq_reader_calls valid budget = 0"
  using assms by (simp add: rust_faq_guarded_schedule_def rust_faq_reader_calls_def rust_faq_preflight_def)

theorem rust_faq_schedule_sufficient_budget_reads:
  assumes "rust_faq_required_budget \<le> budget"
  shows "rust_faq_guarded_schedule True budget output = Some output \<and>
    rust_faq_reader_calls True budget = rust_faq_fixed_reads"
  using assms rust_faq_preflight_counts_certificate
  by (simp add: rust_faq_guarded_schedule_def rust_faq_reader_calls_def rust_faq_preflight_def)

lemma rust_faq_monge_latent_position:
  "6 * 16 + 6 \<in> set (rust_faq_required ! 0) \<and>
   6 * 16 + 6 \<notin> set rust_faq_latent_port_indices \<and> 0 < rust_faq_fixed_reads"
  by eval

theorem rust_faq_latent_refusals:
  "fst pos \<ge> 16 \<Longrightarrow> rust_faq_latent_schedule valid budget pos output = None"
  "snd pos \<ge> 16 \<Longrightarrow> rust_faq_latent_schedule valid budget pos output = None"
  "snd pos * 16 + fst pos \<in> set rust_faq_latent_port_indices \<Longrightarrow>
     rust_faq_latent_schedule valid budget pos output = None"
  "budget < rust_faq_required_budget \<Longrightarrow>
     rust_faq_latent_schedule valid budget pos output = None"
  by (simp_all add: rust_faq_latent_schedule_def rust_faq_latent_preflight_def rust_faq_preflight_def)

theorem rust_faq_monge_latent_schedule:
  assumes valid: "rust_valid_chart frame seam marks"
    and budget: "rust_faq_required_budget \<le> budget"
  shows "rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) output = Some output"
    and "rust_faq_latent_reader_calls (rust_valid_chart frame seam marks) budget (6,6) = 92"
proof -
  have pos: "rust_faq_latent_preflight True rust_faq_required_budget (6,6)"
    by eval
  have accepted: "rust_faq_latent_preflight (rust_valid_chart frame seam marks) budget (6,6)"
    using pos valid budget by (simp add: rust_faq_latent_preflight_def rust_faq_preflight_def)
  show "rust_faq_latent_schedule (rust_valid_chart frame seam marks) budget (6,6) output = Some output"
    by (simp only: rust_faq_latent_schedule_def accepted if_True)
  have read_count: "rust_faq_actual_reads - 1 = 92" by eval
  show "rust_faq_latent_reader_calls (rust_valid_chart frame seam marks) budget (6,6) = 92"
    by (simp only: rust_faq_latent_reader_calls_def accepted if_True read_count)
qed

theorem rust_faq_scheduled_caller_matches_life:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and budget: "rust_faq_required_budget \<le> budget"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  shows "rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget
    (rust_faq_response_lane a
      (rust_marked_coefficient (faq_scheduled_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_scheduled_marked_cost 4 frame a reader wa wb))) =
    Some (faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb))),
          faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb))),
          (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb),
           rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))"
  using rust_faq_scheduled_response_matches_life[OF valid lane admissible world] valid budget
  by (simp add: rust_faq_guarded_schedule_def rust_faq_preflight_def)

theorem rust_faq_selected_caller_matches_life:
  fixes reader :: "nat \<times> nat \<Rightarrow> bool" and wa wb :: "8 word"
  assumes valid: "rust_valid_chart frame seam marks" and lane: "a < 64"
    and admissible: "rust_faq_admissible_lanes ! a"
    and budget: "rust_faq_required_budget \<le> budget"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit a p
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  shows "rust_faq_guarded_schedule (rust_valid_chart frame seam marks) budget
    (rust_faq_response_lane a
      (rust_marked_coefficient (faq_selected_marked_cost 2 frame a reader wa wb))
      (rust_marked_coefficient (faq_selected_marked_cost 4 frame a reader wa wb))) =
    Some (faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb))),
          faq_ordered_reference (unat (rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))
            (unat (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb))),
          (rust_marked_coefficient (faq_life_marked_cost 2 world wa wb),
           rust_marked_coefficient (faq_life_marked_cost 4 world wa wb)))"
  using rust_faq_scheduled_caller_matches_life[OF valid lane admissible budget world]
    rust_faq_selected_marked_cost[where tick=2 and frame=frame and a=a and reader=reader and wa=wa and wb=wb]
    rust_faq_selected_marked_cost[where tick=4 and frame=frame and a=a and reader=reader and wa=wa and wb=wb]
  by simp

end
