theory Rust_GC_Spare
  imports Rust_Import
begin

text \<open>The imported transition covers the activation guard and saturating
  length arithmetic. Tile variants, initialized payloads, ownership and
  cancellation remain separate invariants.\<close>

lemma rust_gc_spare_unloaded_preserves:
  "rust_gc_spare_activate False legacy logical initialized headers width max_usize = logical"
  by (simp add: rust_gc_spare_activate_def)

lemma rust_gc_spare_legacy_preserves:
  "rust_gc_spare_activate loaded True logical initialized headers width max_usize = logical"
  by (simp add: rust_gc_spare_activate_def)

lemma rust_gc_spare_typed_bounded:
  "rust_gc_spare_activate True False logical initialized headers width max_usize \<le> max_usize"
  by (simp add: rust_gc_spare_activate_def)

text \<open>The following invariant concerns only typed block order. Each
  \<open>GcTiles\<close> block is created by the checked Rust array constructor;
  the model does not establish ownership or concurrent access discipline. A
  partially initialized audit header is allowed between bounded polls.\<close>

inductive rust_gc_initialized_prefix :: "bool \<Rightarrow> rust_gc_block_kind list \<Rightarrow> bool" where
  empty: "rust_gc_initialized_prefix audit []"
| join: "rust_gc_initialized_prefix audit [GcJoin]"
| relocation: "rust_gc_initialized_prefix True [GcJoin, GcRelocation]"
| tiles: "rust_gc_initialized_prefix audit blocks \<Longrightarrow>
    (if audit then 2 else 1) \<le> length blocks \<Longrightarrow>
    rust_gc_initialized_prefix audit (blocks @ [GcTiles])"

lemma rust_gc_initialized_singleton:
  assumes "rust_gc_initialized_prefix audit blocks" "length blocks = 1"
  shows "blocks = [GcJoin]"
  using assms by (cases rule: rust_gc_initialized_prefix.cases) (auto split: if_splits)

lemma rust_gc_initialized_header_complete:
  assumes "rust_gc_initialized_prefix audit blocks" "blocks \<noteq> []"
    "\<not> (audit \<and> length blocks = 1)"
  shows "(if audit then 2 else 1) \<le> length blocks"
  using assms by (cases rule: rust_gc_initialized_prefix.cases) (auto split: if_splits)

theorem rust_gc_init_step_preserves_prefix:
  assumes prefix: "rust_gc_initialized_prefix audit blocks"
    and step: "rust_gc_init_step audit needed units budget blocks = Some (budget', blocks')"
  shows "rust_gc_initialized_prefix audit blocks' \<and> budget' = budget - units \<and> units \<le> budget"
proof (cases "blocks = []")
  case True
  then show ?thesis using step
    by (auto simp: rust_gc_init_step_def intro: rust_gc_initialized_prefix.join split: if_splits)
next
  case False
  show ?thesis
  proof (cases "audit \<and> length blocks = 1")
    case True
    then have "blocks = [GcJoin]" using rust_gc_initialized_singleton[OF prefix] by simp
    with True False step show ?thesis
      by (auto simp: rust_gc_init_step_def intro: rust_gc_initialized_prefix.relocation split: if_splits)
  next
    case False
    have bound: "(if audit then 2 else 1) \<le> length blocks"
      using rust_gc_initialized_header_complete[OF prefix \<open>blocks \<noteq> []\<close> False] .
    show ?thesis using step \<open>blocks \<noteq> []\<close> False prefix bound
      by (auto simp: rust_gc_init_step_def intro: rust_gc_initialized_prefix.tiles split: if_splits)
  qed
qed

lemma rust_gc_prefix_payload_is_tile:
  assumes prefix: "rust_gc_initialized_prefix audit blocks"
    and lower: "(if audit then 2 else 1) \<le> index"
    and upper: "index < length blocks"
  shows "blocks ! index = GcTiles"
  using prefix lower upper
  by (induction arbitrary: index rule: rust_gc_initialized_prefix.induct)
     (auto simp: nth_append split: if_splits)

theorem rust_gc_initialized_index_is_tile:
  assumes prefix: "rust_gc_initialized_prefix audit blocks"
    and positive: "0 < tiles_per_block"
    and inside: "rust_gc_block_index (if audit then 2 else 1) tiles_per_block index < length blocks"
  shows "blocks ! rust_gc_block_index (if audit then 2 else 1) tiles_per_block index = GcTiles"
  by (rule rust_gc_prefix_payload_is_tile[OF prefix _ inside])
     (simp add: rust_gc_block_index_def)

definition rust_gc_init_steps :: "bool \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow>
    (nat \<times> rust_gc_block_kind list) \<Rightarrow> (nat \<times> rust_gc_block_kind list) \<Rightarrow> bool" where
  "rust_gc_init_steps audit needed units from_state to_state \<longleftrightarrow>
    rust_gc_init_step audit needed units (fst from_state) (snd from_state) = Some to_state"

theorem rust_gc_init_steps_preserve_prefix:
  assumes prefix: "rust_gc_initialized_prefix audit (snd initial)"
    and steps: "(rust_gc_init_steps audit needed units)\<^sup>*\<^sup>* initial final"
  shows "rust_gc_initialized_prefix audit (snd final)"
  using steps prefix
proof (induction rule: rtranclp_induct)
  case base then show ?case by simp
next
  case (step middle final)
  then show ?case
    using rust_gc_init_step_preserves_prefix[of audit "snd middle" needed units "fst middle" "fst final" "snd final"]
    by (cases final) (auto simp: rust_gc_init_steps_def)
qed

corollary rust_gc_init_steps_from_empty:
  assumes "(rust_gc_init_steps audit needed units)\<^sup>*\<^sup>* (budget, []) final"
  shows "rust_gc_initialized_prefix audit (snd final)"
  by (rule rust_gc_init_steps_preserve_prefix[OF _ assms])
     (simp add: rust_gc_initialized_prefix.empty)

end
