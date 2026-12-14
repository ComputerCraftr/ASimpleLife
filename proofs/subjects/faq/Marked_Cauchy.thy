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

text \<open>For a power-of-two transform, checking the halfway power against
  minus one rules out every shorter period in odd characteristic.\<close>

lemma marked_no_short_period:
  fixes w :: "'a::field"
  assumes odd_field: "(-1::'a) \<noteq> 1"
    and half: "w ^ (2^k) = -1"
    and short: "i < 2 * 2^k" and period: "w ^ i = 1"
  shows "i = 0"
proof -
  have even_period: "\<And>x::'a. \<And>m j. x ^ m = -1 \<Longrightarrow> x ^ j = 1 \<Longrightarrow> even j"
  proof -
    fix x :: 'a and m j :: nat
    assume h: "x ^ m = -1" and p: "x ^ j = 1"
    have "(-1::'a) ^ j = 1"
      using marked_root_swap[of x m j] by (simp only: h p power_one)
    then show "even j" using odd_field by (metis minus_one_power_iff)
  qed
  from half short period show ?thesis
  proof (induction k arbitrary: w i)
    case 0
    have "even i" by (rule even_period[OF "0.prems"(1) "0.prems"(3)])
    then obtain j where "i = 2*j" by (elim evenE)
    with "0.prems"(2) show ?case by simp
  next
    case (Suc k)
    have "even i" by (rule even_period[OF Suc.prems(1) Suc.prems(3)])
    then obtain j where ij: "i = 2*j" by (elim evenE)
    have squared: "(w^2) ^ (2^k) = -1"
      using Suc.prems(1) by (simp only: power_mult[symmetric] power_Suc)
    have bound: "j < 2 * 2^k" using Suc.prems(2) by (simp add: ij power_Suc)
    have cycle: "(w^2) ^ j = 1" using Suc.prems(3) by (simp only: ij power_mult[symmetric])
    show ?case using Suc.IH[OF squared bound cycle] ij by simp
  qed
qed

theorem marked_checked_root_distinct:
  fixes w :: "'a::field"
  assumes odd_field: "(-1::'a) \<noteq> 1" and size: "n = 2 * 2^k"
    and half: "w ^ (n div 2) = -1" and full: "w ^ n = 1"
  shows "inj_on (\<lambda>i. w ^ i) {..<n}"
proof -
  have h: "w ^ (2^k) = -1" using half size by simp
  have nz: "w \<noteq> 0" using full size by (auto simp: power_0_left)
  have same: "\<And>i j. i \<le> j \<Longrightarrow> j < n \<Longrightarrow> w ^ i = w ^ j \<Longrightarrow> i = j"
  proof -
    fix i j :: nat
    assume le: "i \<le> j" and bound: "j < n" and eq: "w ^ i = w ^ j"
    have "w ^ i * w ^ (j - i) = w ^ j" using le by (simp flip: power_add)
    also have "... = w ^ i * 1" by (simp only: eq mult.right_neutral)
    finally have "w ^ i * w ^ (j - i) = w ^ i * 1" .
    then have period: "w ^ (j - i) = 1" using nz by simp
    have "j - i < 2 * 2^k" using bound size by arith
    then have "j - i = 0" by (rule marked_no_short_period[OF odd_field h _ period])
    then show "i = j" using le by arith
  qed
  show ?thesis unfolding inj_on_def using same by (metis lessThan_iff linear)
qed

theorem marked_checked_projection:
  fixes w inv :: "'a::field" and c :: "nat \<Rightarrow> 'a"
  assumes odd_field: "(-1::'a) \<noteq> 1" and size: "n = 2 * 2^k"
    and half: "w ^ (n div 2) = -1" and full: "w ^ n = 1"
    and inverse: "of_nat n * inv = 1" and d: "d < n"
  shows "(\<Sum>i<n. (\<Sum>j<n. c j * (w ^ i) ^ j) * (w ^ (n-d)) ^ i) * inv = c d"
proof -
  have nz: "(of_nat n :: 'a) \<noteq> 0" using inverse by auto
  have inj: "inj_on (\<lambda>i. w ^ i) {..<n}"
    by (rule marked_checked_root_distinct[OF odd_field size half full])
  have eq: "inv = 1 / of_nat n" by (rule eq_divide_imp[OF nz]) (simp only: mult.commute[of inv] inverse)
  show ?thesis using marked_cauchy_extract[OF full inj nz d, of c] by (simp add: eq)
qed

end
