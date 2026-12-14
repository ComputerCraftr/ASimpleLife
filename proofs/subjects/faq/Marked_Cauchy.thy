theory Marked_Cauchy
  imports Main
begin

text \<open>A single entry of an ordered matrix product is a scalar polynomial.
  Recover that entry's coefficient only when the full degree fits, the roots
  are distinct and the length is invertible in the coefficient field.
  This algebraic law does not transport a residue to a different ring.\<close>

lemma marked_root_swap:
  fixes w :: "'a::field"
  shows "(w ^ i) ^ j = (w ^ j) ^ i"
  by (metis mult.commute power_mult)

lemma marked_root_filter:
  fixes w :: "'a::field"
  assumes root: "w ^ n = 1"
    and distinct: "inj_on (\<lambda>i. w ^ i) {..<n}"
    and d: "d < n" and j: "j < n"
  shows "(\<Sum>i<n. (w ^ i) ^ j * (w ^ (n - d)) ^ i) =
    (if j = d then of_nat n else 0)"
proof -
  let ?x = "w ^ j * w ^ (n - d)"
  have factor: "w ^ d * w ^ (n - d) = 1"
    using less_imp_le[OF d] root by (simp flip: power_add)
  have convert: "\<And>i. (w ^ i) ^ j * (w ^ (n - d)) ^ i = ?x ^ i"
    by (metis marked_root_swap power_mult_distrib)
  show ?thesis
  proof (cases "j = d")
    case True
    then have eq: "?x = 1" using factor by simp
    show ?thesis unfolding convert using True eq by simp
  next
    case False
    have neq: "?x \<noteq> 1"
    proof
      assume eq: "?x = 1"
      have "w ^ j = w ^ d"
        by (metis eq factor mult.assoc mult.commute mult.right_neutral)
      then show False using distinct d j False by (auto simp: inj_on_def)
    qed
    have one: "?x ^ n = 1"
      unfolding power_mult_distrib
      by (simp add: marked_root_swap[of w j n] marked_root_swap[of w "n-d" n] root)
    show ?thesis unfolding convert using False geometric_sum[OF neq, of n] one by simp
  qed
qed

theorem marked_cauchy_extract:
  fixes w :: "'a::field" and c :: "nat \<Rightarrow> 'a"
  assumes root: "w ^ n = 1"
    and distinct: "inj_on (\<lambda>i. w ^ i) {..<n}"
    and invertible: "(of_nat n :: 'a) \<noteq> 0" and d: "d < n"
  shows "(\<Sum>i<n. (\<Sum>j<n. c j * (w ^ i) ^ j) * (w ^ (n-d)) ^ i) / of_nat n = c d"
proof -
  have per_degree: "\<And>j. j < n \<Longrightarrow>
    (\<Sum>i<n. c j * (w ^ i) ^ j * (w ^ (n-d)) ^ i) =
    (if j = d then c d * of_nat n else 0)"
    using marked_root_filter[OF root distinct d]
    by (simp add: mult.assoc sum_distrib_left[symmetric] split: if_splits)
  have "(\<Sum>i<n. (\<Sum>j<n. c j * (w ^ i) ^ j) * (w ^ (n-d)) ^ i) =
    (\<Sum>j<n. \<Sum>i<n. c j * (w ^ i) ^ j * (w ^ (n-d)) ^ i)"
    unfolding sum_distrib_right by (rule sum.swap)
  also have "... = (\<Sum>j<n. if j = d then c d * of_nat n else 0)"
    by (rule sum.cong, rule refl, rule per_degree, simp)
  also have "... = c d * of_nat n" using d by simp
  finally show ?thesis using invertible by simp
qed

end
