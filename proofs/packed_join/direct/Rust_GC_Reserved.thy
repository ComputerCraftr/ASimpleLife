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

end

