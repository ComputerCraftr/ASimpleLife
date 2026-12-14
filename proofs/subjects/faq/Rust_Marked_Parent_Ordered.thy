theory Rust_Marked_Parent_Ordered
  imports Rust_Import
begin

text \<open>The generated definitions represent the admitted bounded calls to
ordered. The result describes the complete final pair as well as the earliest
one-based hit. Chart admission and Life evolution are separate obligations.\<close>

fun parent_final_reference :: "nat \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> nat \<times> nat" where
  "parent_final_reference a b [] = (a,b)"
| "parent_final_reference a b (c#cs) = parent_final_reference ((a * unat c + b) mod 25) a cs"

fun parent_first_reference :: "nat \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 8 word list \<Rightarrow> nat option" where
  "parent_first_reference i a b [] = None"
| "parent_first_reference i a b (c#cs) = (let next = (a * unat c + b) mod 25 in if next = 3 then Some (i+1) else parent_first_reference (i+1) next a cs)"

lemma parent_fold_keeps_recorded_hit:
  "fst (rust_parent_fold i a b (Some h) cs) = Some h"
  by (induction cs arbitrary: i a b) (simp_all add: Let_def)

lemma parent_fold_terminal:
  "snd (rust_parent_fold i a b hit cs) = parent_final_reference a b cs"
  by (induction cs arbitrary: i a b hit) (simp_all add: rust_parent_step_def Let_def)

lemma parent_fold_first:
  "fst (rust_parent_fold i a b None cs) = parent_first_reference i a b cs"
  by (induction cs arbitrary: i a b) (simp_all add: rust_parent_step_def Let_def parent_fold_keeps_recorded_hit)

theorem rust_parent_ordered_forward_reverse:
  assumes "unat a < 25" "unat b < 25" "length cs = 6 \<or> length cs = 12"
  shows "rust_parent_ordered cs a b reverse =
   (parent_first_reference 0 (unat a) (unat b) (if reverse then rev cs else cs),
    parent_final_reference (unat a) (unat b) (if reverse then rev cs else cs))"
  by (metis parent_fold_first parent_fold_terminal prod.collapse rust_parent_ordered_def)

lemma parent_first_index_bound:
  assumes "parent_first_reference i a b cs = Some h"
  shows "i < h \<and> h \<le> i + length cs"
  using assms
proof (induction cs arbitrary: i a b)
  case Nil then show ?case by simp
next
  case (Cons c cs)
  let ?next = "(a * unat c + b) mod 25"
  show ?case
  proof (cases "?next = 3")
    case True
    have "i + 1 = h" using Cons.prems by (simp only: parent_first_reference.simps Let_def True if_True option.inject)
    then show ?thesis by simp
  next
    case False
    have hit: "parent_first_reference (i+1) ?next a cs = Some h"
      using Cons.prems by (simp only: parent_first_reference.simps Let_def False if_False)
    have bounds: "i+1 < h \<and> h \<le> i+1 + length cs"
      using Cons.IH[OF hit] .
    then show ?thesis by (simp; arith)
  qed
qed

lemma parent_step_u16_product:
  fixes a b c :: nat
  assumes "a < 25" "b < 25" "c < 256"
  shows "a * c + b < 65536"
proof -
  have left: "a \<le> 24" and right: "c \<le> 255" using assms by arith+
  have product: "a * c \<le> 24 * 255" by (rule mult_le_mono[OF left right])
  show "a * c + b < 65536" using assms product by (simp; arith)
qed

lemma parent_step_mod_bound:
  "(a*c+b :: nat) mod 25 < 25" by simp

lemma parent_reference_final_bounds:
  assumes "a < 25" "b < 25"
  shows "fst (parent_final_reference a b cs) < 25 \<and> snd (parent_final_reference a b cs) < 25"
  using assms by (induction cs arbitrary: a b) auto

lemma parent_admitted_hit_index:
  assumes "length cs = 6 \<or> length cs = 12"
      and "parent_first_reference 0 a b (if reverse then rev cs else cs) = Some h"
  shows "0 < h \<and> h < 256"
  using parent_first_index_bound[OF assms(2)] assms(1) by (simp split: if_splits; arith)

lemma parent_reverse_index_bound:
  fixes i n :: nat
  assumes "i < n"
  shows "n - 1 - i < n"
  using assms by arith

lemma parent_index_u8_bound:
  fixes i n :: nat
  assumes "i < n" "n = 6 \<or> n = 12"
  shows "i + 1 < 256"
  using assms by (simp; arith)

end
