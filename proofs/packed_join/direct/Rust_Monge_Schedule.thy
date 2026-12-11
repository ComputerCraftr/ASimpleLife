theory Rust_Monge_Schedule
  imports Rust_Import
begin

text \<open>The imported outer schedule treats the scanner as a parameter. These
lemmas therefore do not yet verify the Rust closure, its strict comparison,
probe count, or the production guard.\<close>

lemma rust_monge_schedule_refines_ordered_minima:
  fixes scan :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat"
    and winner :: "nat \<Rightarrow> nat"
  assumes bounds: "winner 0 < 4" "winner 1 < 4" "winner 2 < 4" "winner 3 < 4"
    and ordered: "winner 0 \<le> winner 1" "winner 1 \<le> winner 2" "winner 2 \<le> winner 3"
    and scan: "\<And>r lo hi. r < 4 \<Longrightarrow> lo \<le> winner r \<Longrightarrow>
      winner r \<le> hi \<Longrightarrow> hi < 4 \<Longrightarrow> scan r lo hi = winner r"
  shows "rust_monge_schedule scan = [winner 0, winner 1, winner 2, winner 3]"
  using bounds ordered by (simp add: rust_monge_schedule_def Let_def scan)

definition birth_cost :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "birth_cost r c = (if r = 1 \<and> c = 1 then 1 else 0)"

lemma birth_cost_not_monge:
  "birth_cost 0 0 + birth_cost 1 1 > birth_cost 0 1 + birth_cost 1 0"
  by (simp add: birth_cost_def)


lemma rust_monge_scan_probes:
  "snd (rust_monge_scan cost row low_col high_col) = high_col - low_col + 1"
  by (simp add: rust_monge_scan_def; presburger)


end
