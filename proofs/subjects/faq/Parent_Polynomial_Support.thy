theory Parent_Polynomial_Support
  imports Main
begin

text \<open>A bounded coefficient witness, not a claim that every field function is polynomial.\<close>

definition parent_degree :: "nat \<Rightarrow> ('a::field \<Rightarrow> 'a) \<Rightarrow> bool" where
  "parent_degree d f \<longleftrightarrow>
    (\<exists>c. \<forall>x. f x = (\<Sum>i\<le>d. c i * x ^ i))"

lemma parent_degree_const:
  "parent_degree d (\<lambda>_. a::'a::field)"
  unfolding parent_degree_def
  by (rule exI[of _ "\<lambda>i. if i = 0 then a else 0"]) (simp add: if_distrib[where f="\<lambda>v. v * y" for y] sum.If_cases)

lemma parent_degree_X:
  "parent_degree 1 (\<lambda>x::'a::field. x)"
  unfolding parent_degree_def
  by (rule exI[of _ "\<lambda>i. if i = 1 then 1 else 0"]) simp

lemma parent_degree_add:
  assumes "parent_degree d f" "parent_degree d g"
  shows "parent_degree d (\<lambda>x. f x + g x)"
proof -
  obtain a b where ab:
    "\<forall>x. f x = (\<Sum>i\<le>d. a i * x ^ i)"
    "\<forall>x. g x = (\<Sum>i\<le>d. b i * x ^ i)"
    using assms unfolding parent_degree_def by blast
  show ?thesis unfolding parent_degree_def
    by (rule exI[of _ "\<lambda>i. a i + b i"]) (simp add: ab algebra_simps sum.distrib)
qed

lemma parent_degree_mono:
  assumes "parent_degree d f" "d \<le> e"
  shows "parent_degree e f"
proof -
  obtain a where a: "\<forall>x. f x = (\<Sum>i\<le>d. a i * x ^ i)"
    using assms unfolding parent_degree_def by blast
  define b where "b i = (if i \<le> d then a i else 0)" for i
  have sums: "(\<Sum>i\<le>e. b i * x ^ i) = (\<Sum>i\<le>d. a i * x ^ i)" for x
  proof -
    have "(\<Sum>i\<le>e. b i * x ^ i) = (\<Sum>i\<le>d. b i * x ^ i)"
      by (rule sum.mono_neutral_right) (use assms in \<open>auto simp: b_def\<close>)
    also have "... = (\<Sum>i\<le>d. a i * x ^ i)"
      by (rule sum.cong) (auto simp: b_def)
    finally show ?thesis .
  qed
  show ?thesis unfolding parent_degree_def by (rule exI[of _ b]) (simp add: a sums)
qed

lemma parent_degree_mul:
  assumes "parent_degree d f" "parent_degree e g"
  shows "parent_degree (d + e) (\<lambda>x. f x * g x)"
proof -
  obtain a b where ab:
    "\<forall>x. f x = (\<Sum>i\<le>d. a i * x ^ i)"
    "\<forall>x. g x = (\<Sum>i\<le>e. b i * x ^ i)"
    using assms unfolding parent_degree_def by blast
  define A where "A i = (if i \<le> d then a i else 0)" for i
  define B where "B i = (if i \<le> e then b i else 0)" for i
  define c where "c k = (\<Sum>i\<le>k. A i * B (k - i))" for k
  have inner: "(\<Sum>j\<le>d + e - i. B j * x ^ j) =
      (\<Sum>j\<le>e. b j * x ^ j)" if "i \<le> d" for i x
  proof -
    have "(\<Sum>j\<le>d + e - i. B j * x ^ j) = (\<Sum>j\<le>e. B j * x ^ j)"
      by (rule sum.mono_neutral_right) (use that in \<open>auto simp: B_def\<close>)
    also have "... = (\<Sum>j\<le>e. b j * x ^ j)"
      by (rule sum.cong) (auto simp: B_def)
    finally show ?thesis .
  qed
  have convolution:
    "(\<Sum>k\<le>d + e. c k * x ^ k) = f x * g x" for x
  proof -
    have "(\<Sum>k\<le>d + e. c k * x ^ k) =
        (\<Sum>k\<le>d + e. \<Sum>i\<le>k. (A i * x ^ i) * (B (k-i) * x ^ (k-i)))"
      unfolding c_def sum_distrib_right
    proof (intro sum.cong refl)
      fix k i assume "k \<in> {..d + e}" "i \<in> {..k}"
      then have eq: "i + (k - i) = k" by simp
      have pw: "x^i * x^(k-i) = x^k" by (simp only: power_add[symmetric] eq)
      show "A i * B (k - i) * x ^ k = (A i * x ^ i) * (B (k - i) * x ^ (k - i))"
        by (subst pw[symmetric]) (simp only: mult.assoc mult.commute mult.left_commute)
    qed
    also have "... = (\<Sum>i\<le>d + e. \<Sum>j\<le>d + e - i. (A i * x ^ i) * (B j * x ^ j))"
      by (rule sum_triangle_exchange)
    also have "... = (\<Sum>i\<le>d. \<Sum>j\<le>d + e - i. (A i * x ^ i) * (B j * x ^ j))"
      by (rule sum.mono_neutral_right) (auto simp: A_def)
    also have "... = (\<Sum>i\<le>d. (a i * x ^ i) * (\<Sum>j\<le>e. b j * x ^ j))"
      by (rule sum.cong, rule refl) (simp add: A_def sum_distrib_left[symmetric] inner)
    also have "... = f x * g x"
      using ab by (simp add: sum_distrib_right)
    finally show ?thesis .
  qed
  show ?thesis unfolding parent_degree_def by (rule exI[of _ c]) (simp add: convolution)
qed

lemma parent_degree_coefficients:
  assumes "parent_degree d f" "d < n"
  shows "\<exists>c. \<forall>x. f x = (\<Sum>i<n. c i * x ^ i)"
proof -
  have "parent_degree (n - 1) f"
    using assms by (intro parent_degree_mono[of d f "n - 1"]) auto
  then obtain c where c: "\<forall>x. f x = (\<Sum>i\<le>n - 1. c i * x ^ i)"
    unfolding parent_degree_def by blast
  have eq: "{..<n} = {..n - 1}" using assms by (auto; arith)
  show ?thesis using c by (auto simp: eq)
qed

end
