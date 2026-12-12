theory Rust_GC_Reserved
  imports Rust_GC_Mark
begin

text \<open>The input ready value is the pending or completed producer result.
The exclusive owner may cancel before starting the next poll. The theorem
assumes the transaction and producer preserve the retained root and the
engine flag until the imported publication point. Allocation, table probes
and tile semantics are outside this control-flow refinement.\<close>

theorem rust_reserved_pending_excludes_collection:
  assumes "rust_reserved_poll False False None root gen ep = (active,r,g,e)"
  shows "\<not> rust_reserved_safe active tx" "r = root" "g = gen" "e = ep"
  using assms by (simp_all add: rust_reserved_poll_def rust_reserved_safe_def)

theorem rust_reserved_resume_identity:
  assumes "rust_reserved_resume active (r,ep,slot) (r',ep',slot')"
  shows "\<not> rust_reserved_safe active tx" "r' = r" "ep' = ep" "slot' = slot"
  using assms by (simp_all add: rust_reserved_safe_def rust_reserved_resume_def)

theorem rust_reserved_cancel_or_failure:
  "cancelled \<or> failed \<Longrightarrow> rust_reserved_poll cancelled failed ready root gen ep =
    (False,root,gen,ep)"
  by (auto simp: rust_reserved_poll_def)

theorem rust_reserved_publication:
  "rust_reserved_poll False False (Some result) root gen ep = (False,result,Suc gen,ep+1)"
  by (simp add: rust_reserved_poll_def)

theorem rust_reserved_pending_sequence:
  assumes "list_all (\<lambda>state. state = rust_reserved_poll False False None root gen ep) states"
    and "state \<in> set states"
  shows "\<not> rust_reserved_safe (fst state) tx \<and> snd state = (root,gen,ep)"
  using assms by (auto simp: list_all_iff rust_reserved_poll_def rust_reserved_safe_def)

text \<open>Trace entries describe one attempted producer stage. A true flag
selects a tile or zero-block stage. The second component records units
consumed by nested joins, assuming they never overdraw the passed balance.
This is a bound on charged work, not a bound on rehash or wall time.\<close>

fun gc_stage_prefix :: "nat \<Rightarrow> nat \<Rightarrow> (bool \<times> nat) list \<Rightarrow> bool" where
  "gc_stage_prefix n b [] = True"
| "gc_stage_prefix 0 b (x # xs) = False"
| "gc_stage_prefix (Suc n) b ((tile,j) # xs) =
   (rust_reserved_cost tile + j \<le> b \<and>
     gc_stage_prefix n (b - (rust_reserved_cost tile + j)) xs)"

lemma gc_stage_prefix_bound:
  assumes "gc_stage_prefix n b xs"
  shows "length xs \<le> n \<and> sum_list (map (\<lambda>(tile,j). rust_reserved_cost tile + j) xs) \<le> b"
  using assms
  by (induction n b xs rule: gc_stage_prefix.induct) (auto; arith)

theorem rust_reserved_stage_debits:
  assumes "gc_stage_prefix rust_reserved_stages rust_gc_slice_units xs"
  shows "length xs \<le> 64 \<and>
    sum_list (map (\<lambda>(tile,j). (if tile then 1024 else 32) + j) xs) \<le> 4096"
  using gc_stage_prefix_bound[OF assms]
  by (simp add: rust_reserved_stages_def rust_gc_slice_units_def rust_reserved_cost_def)

end
