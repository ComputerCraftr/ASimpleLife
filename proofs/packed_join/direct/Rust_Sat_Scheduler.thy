theory Rust_Sat_Scheduler
  imports Rust_Sat_Caller Rust_GC_Pressure
begin

unbundle bit_operations_syntax

text \<open>The imported root-discovery branch returns a successful packed
result and otherwise falls through to ordinary discovery. Cache publication,
allocation, task expansion, and earlier cache or H2 exits remain outside this
small control-flow model. The test-only poison can deliberately interrupt the
fall-through and is not modelled.\<close>

theorem rust_sat_scheduler_fast_exit:
  "rust_sat_scheduler_root (Some result) continuation = result"
  by (simp add: rust_sat_scheduler_root_def)

theorem rust_sat_scheduler_refusal_continues:
  "rust_sat_scheduler_root None continuation = continuation"
  by (simp add: rust_sat_scheduler_root_def)

theorem rust_sat_scheduler_caller_refusal_continues:
  assumes "\<not> before" "rust_sat_scalar_center words 4 = None"
  shows "rust_sat_scheduler_root
    (rust_sat_caller words scalar before after dead materialize) continuation = continuation"
  by (simp only: rust_sat_caller_refusal[OF assms] rust_sat_scheduler_refusal_continues)

text \<open>The checked root branch can return its result even when a later
allocation or cancellation flag is set. The checked insertion code stops
before the publication helper if failure is present at entry or after the
canonical probe; the helper checks again after result canonicalization before
attempting an active pin. These
projections assume the flag remains set between checks and that the abstract
table operations implement their advertised transactions. They do not prove
the allocation, the materialized tile, or a complete session rollback.\<close>
theorem rust_sat_fast_failure_blocks_publication:
  assumes "failed_at_result \<or> failed_at_probe \<or> failed_at_canonical"
  shows "\<not> rust_sat_fast_publication_gate failed_at_result failed_at_probe failed_at_canonical"
  using assms by (auto simp: rust_sat_fast_publication_gate_def)

theorem rust_sat_fast_cancel_blocks_publication:
  assumes "cancelled"
  shows "\<not> rust_sat_fast_publication_gate (rust_sat_poll_failed cancelled prior_failure) probe canonical"
  using assms by (simp add: rust_sat_poll_failed_def rust_sat_fast_publication_gate_def)

theorem rust_sat_fast_failed_result_is_not_a_cache_commit:
  assumes "failed"
  shows "rust_sat_scheduler_root (Some result) continuation = result \<and>
    \<not> rust_sat_fast_publication_gate failed probe canonical \<and>
    rust_pressure_delivery failed pin resident after = (False,False,False)"
  using assms by (simp add: rust_sat_scheduler_root_def rust_sat_fast_publication_gate_def
    rust_pressure_delivery_def)

theorem rust_sat_cancelled_crop_returns_sentinel_without_publication:
  assumes "rust_sat_scalar_center words 4 = Some crop"
  shows "rust_sat_scheduler_root (rust_sat_caller words scalar False True dead materialize) continuation = dead \<and>
    \<not> rust_sat_fast_publication_gate (rust_sat_poll_failed True prior_failure) probe canonical"
proof -
  have result: "rust_sat_caller words scalar False True dead materialize = Some dead"
    by (rule rust_sat_caller_cancel_after[where crop=crop]) (use assms in auto)
  show ?thesis using result by (simp add: rust_sat_scheduler_root_def rust_sat_poll_failed_def rust_sat_fast_publication_gate_def)
qed

lemma sat_tile_miss:
  "rust_sat_advance_tile tile odd_phase = None \<longleftrightarrow> tile \<notin> set sat_phase_keys"
proof -
  have "rust_sat_advance_tile tile odd_phase = None \<longleftrightarrow>
      List.find (\<lambda>p. fst p = tile) rust_sat_phases = None"
    unfolding rust_sat_advance_tile_def by (simp split: option.splits)
  then show ?thesis by (auto simp: find_None_iff sat_phase_keys_def image_iff)
qed

lemma sat_fold_miss:
  "rust_sat_advance_scalar tiles odd_phase = None \<longleftrightarrow> \<not> set tiles \<subseteq> set sat_phase_keys"
proof (induction tiles)
  case Nil
  then show ?case by (simp add: rust_sat_advance_scalar_def)
next
  case (Cons x xs)
  have step: "rust_sat_advance_scalar (x#xs) odd_phase = None \<longleftrightarrow>
    rust_sat_advance_tile x odd_phase = None \<or> rust_sat_advance_scalar xs odd_phase = None"
    unfolding rust_sat_advance_scalar_def by (simp split: option.splits)
  show ?case by (simp add: step sat_tile_miss Cons.IH)
qed

theorem rust_sat_dispatch_miss_exact:
  "rust_sat_dispatch_center words 4 scalar = None \<longleftrightarrow>
    words \<notin> set sat_parent_cases"
proof -
  have miss: "rust_sat_scalar_center words 4 = None \<longleftrightarrow>
    length words \<noteq> 4 \<or> rust_sat_advance_scalar words ((4 AND 1 :: 64 word) \<noteq> 0) = None"
    by (simp add: rust_sat_scalar_center_def split: option.splits)
  show ?thesis by (simp add: rust_sat_dispatch_agrees miss sat_fold_miss sat_parent_cases_iff)
qed

text \<open>Compose the two source branches at their Option boundary. The
continuation includes all remaining root work when the guarded call refuses.
Materialization is parameterized so that the statement remains independent
of allocation and of the node identity assigned to the exact crop.\<close>

definition sat_root_read where
  "sat_root_read exponent level population words scalar dead materialize continuation =
     rust_sat_scheduler_root
       (rust_sat_caller_or_continue exponent level population
         (rust_sat_caller words scalar False False (Some dead) (\<lambda>w. Some (materialize w))) None)
       continuation"

theorem rust_sat_root_exact_fallback:
  assumes "\<not> rust_sat_dispatch_guard exponent level population \<or> words \<notin> set sat_parent_cases"
  shows "sat_root_read exponent level population words scalar dead materialize continuation = continuation"
proof (cases "rust_sat_dispatch_guard exponent level population")
  case False
  then show ?thesis by (simp add: sat_root_read_def rust_sat_caller_or_continue_def rust_sat_scheduler_root_def)
next
  case True
  have "rust_sat_dispatch_center words 4 scalar = None"
    using True assms rust_sat_dispatch_miss_exact by blast
  then show ?thesis by (simp add: sat_root_read_def rust_sat_caller_or_continue_def
      rust_sat_caller_def rust_sat_scheduler_root_def)
qed

theorem rust_sat_root_crop_dispatch:
  assumes pop: "1 \<le> population" "population \<le> 16"
    and admitted: "children \<in> set sat_parent_cases"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> world p = packed_parent_grid children p"
  shows "\<exists>crop. (\<forall>scalar. sat_root_read 2 4 population children scalar dead materialize continuation =
      materialize crop) \<and>
    (\<forall>x<8. \<forall>y<8. bit crop (y*8+x) = synchronous_ticks 4 world (int (x+4), int (y+4)))"
proof -
  obtain crop where packed: "rust_sat_dispatch_center children 4 True = Some crop"
    and cells: "\<forall>x<8. \<forall>y<8. bit crop (y*8+x) = synchronous_ticks 4 world (int (x+4), int (y+4))"
    using rust_sat_dispatch_center_refines[OF admitted, where ticks=4 and scalar=True and world=world] exterior by auto
  have scalar: "rust_sat_scalar_center children 4 = Some crop"
    using packed by (simp only: rust_sat_dispatch_agrees)
  show ?thesis
    apply (rule exI[where x=crop])
    using cells pop by (simp add: sat_root_read_def rust_sat_caller_or_continue_def
        rust_sat_dispatch_guard_def rust_sat_caller_def rust_sat_dispatch_agrees scalar rust_sat_scheduler_root_def)
qed

end
