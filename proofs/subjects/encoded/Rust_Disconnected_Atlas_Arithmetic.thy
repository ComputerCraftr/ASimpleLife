theory Rust_Disconnected_Atlas_Arithmetic
  imports Rust_Encoded_Cycle "Packed_Join.Packed_Join"
begin

text \<open>These facts concern the source-derived arithmetic, individual collar and Life
predicates, and the ordered readout fold. They assume the supplied marks
and weights. Session sampling, cancellation and publication remain outside
these facts.\<close>

lemma rust_atlas_border_exact:
  "rust_atlas_border x y \<longleftrightarrow> x = 0 \<or> y = 0 \<or> x = 6 \<or> y = 6"
  by (simp add: rust_atlas_border_def)

lemma rust_atlas_life_matches_rule:
  "rust_atlas_life alive (length (filter id neighbors)) = life_rule alive neighbors"
  by (auto simp: rust_atlas_life_def life_rule_def)

lemma rust_atlas_destination_bounded:
  "rust_atlas_destination source shift < 12"
  by (simp add: rust_atlas_destination_def)

lemma rust_atlas_destination_add_safe:
  assumes "source < 12" "shift < 12"
  shows "source + shift < (4294967296::nat)"
  using assms by linarith

lemma rust_atlas_step_bounded:
  "rust_atlas_step value mark weight < 8"
  by (simp add: rust_atlas_step_def)

lemma rust_atlas_step_rust_u8_safe:
  assumes "value < 8" "weight < 8"
  shows "value + (if mark then weight else 0) < (256::nat)"
  using assms by (cases mark; simp; linarith)

lemma rust_atlas_destination_h_and_square:
  "list_all (\<lambda>i. projective_h (unat (rust_encoded_cycle ! i)) =
       unat (rust_encoded_cycle ! rust_atlas_destination i 1) \<and>
     projective_h (projective_h (unat (rust_encoded_cycle ! i))) =
       unat (rust_encoded_cycle ! rust_atlas_destination i 2)) [0..<12]"
  by eval

text \<open>The independent recursive specification below processes the same
ordered list of event indices. The reverse list is observation order, not
reverse Life evolution.\<close>

fun disconnected_trace_spec :: "bool list \<Rightarrow> nat list \<Rightarrow> bool \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> nat option \<times> nat" where
  "disconnected_trace_spec marks weights reverse [] value = (None, value)"
| "disconnected_trace_spec marks weights reverse (t # ts) value =
    (let i = (if reverse then 11 - t else t);
         next = (value + (if marks ! i then weights ! i else 0)) mod 8;
         (first, final) = disconnected_trace_spec marks weights reverse ts next
     in (if next \<noteq> 0 then Some (t + 1) else first, final))"

lemma disconnected_trace_fold_spec:
  "foldl (\<lambda>(first, value) t.
     let i = (if reverse then 11 - t else t);
         next = rust_atlas_step value (marks ! i) (weights ! i)
     in (if next \<noteq> 0 \<and> first = None then Some (t + 1) else first, next))
     (first, value) ts =
   (case first of None \<Rightarrow> disconnected_trace_spec marks weights reverse ts value
    | Some n \<Rightarrow> (Some n, snd (disconnected_trace_spec marks weights reverse ts value)))"
  by (induction ts arbitrary: first value) (auto simp: Let_def rust_atlas_step_def split: option.splits prod.splits)

theorem rust_atlas_trace_matches_chronology:
  "rust_atlas_trace marks weights prior reverse =
    disconnected_trace_spec marks weights reverse [0..<12] prior"
  using disconnected_trace_fold_spec[where first=None and value=prior and ts="[0..<12]" and marks=marks and weights=weights and reverse=reverse]
  by (simp add: rust_atlas_trace_def)

end
