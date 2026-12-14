theory Rust_Parent_Power
  imports Rust_Parent_Polynomial
begin

text \<open>Rows and columns are physical exterior bits. The middle bit is
  summed once in a product. Only associativity and identity are used for
  the matrix laws. Different child matrices need not commute.\<close>

type_synonym 'a parent_matrix = "bool \<Rightarrow> bool \<Rightarrow> 'a"

definition pm_lane :: "bool \<Rightarrow> bool \<Rightarrow> nat" where
  "pm_lane x y = (if x then 2 else 0) + (if y then 1 else 0)"

definition pm_read :: "nat list \<Rightarrow> 'a::field parent_matrix" where
  "pm_read a x y = of_nat (a ! pm_lane x y)"

definition pm_one :: "'a::field parent_matrix" where
  "pm_one x y = (if x = y then 1 else 0)"

definition pm_join :: "'a::field parent_matrix \<Rightarrow> 'a parent_matrix \<Rightarrow> 'a parent_matrix" where
  "pm_join a b x y = a x False * b False y + a x True * b True y"

lemma pm_left [simp]: "pm_join pm_one a = a"
  by (rule ext)+ (auto simp: pm_join_def pm_one_def split: if_splits)

lemma pm_right [simp]: "pm_join a pm_one = a"
  by (rule ext)+ (auto simp: pm_join_def pm_one_def split: if_splits)

lemma pm_assoc: "pm_join (pm_join a b) c = pm_join a (pm_join b c)"
  by (rule ext)+ (simp add: pm_join_def algebra_simps)

primrec pm_repeat :: "'a::field parent_matrix \<Rightarrow> nat \<Rightarrow> 'a parent_matrix" where
  "pm_repeat a 0 = pm_one"
| "pm_repeat a (Suc n) = pm_join a (pm_repeat a n)"

lemma pm_double: "pm_repeat a (2 * n) = pm_repeat (pm_join a a) n"
  by (induction n) (simp_all add: pm_assoc)

lemma pm_binary:
  "pm_repeat a n = pm_join (if odd n then a else pm_one)
     (pm_repeat (pm_join a a) (n div 2))"
proof (cases "even n")
  case True
  then obtain j where "n = 2*j" by (elim evenE)
  then show ?thesis by (simp add: pm_double)
next
  case False
  then obtain j where "n = 2*j+1" by (elim oddE)
  then show ?thesis by (simp add: pm_double)
qed

lemma pm_read_id: "pm_read rust_pm_id = pm_one"
  by (rule ext)+ (simp add: pm_read_def pm_lane_def rust_pm_id_def pm_one_def split: if_splits)

lemma pm_two: "(2::nat) = Suc (Suc 0)" by simp
lemma pm_three: "(3::nat) = Suc (Suc (Suc 0))" by simp

lemma pm_read_mul:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "pm_read (rust_pm_mul a b) = (pm_join (pm_read a) (pm_read b) :: 'a parent_matrix)"
proof (rule ext, rule ext)
  fix x y
  show "pm_read (rust_pm_mul a b) x y = (pm_join (pm_read a) (pm_read b) x y :: 'a)"
    by (cases x; cases y; simp add: pm_read_def pm_join_def pm_lane_def
      rust_pm_mul_def rust_parent_poly_multiply_def parent_poly_mod[OF field]; simp only: pm_two pm_three; rule disjI2; rule refl)
qed

lemma pm_loop_correct:
  assumes field: "(65537 :: 'a::field) = 0" and bound: "n \<le> fuel"
  shows "pm_read (rust_pm_loop fuel a n acc) =
    (pm_join (pm_read acc) (pm_repeat (pm_read a) n) :: 'a parent_matrix)"
  using bound
proof (induction fuel arbitrary: a n acc)
  case 0 then show ?case by simp
next
  case (Suc fuel)
  show ?case
  proof (cases "n = 0")
    case True then show ?thesis by simp
  next
    case False
    have smaller: "n div 2 \<le> fuel" using Suc.prems False by arith
    let ?next = "if n div 2 = 0 then a else rust_pm_mul a a"
    let ?acc = "if odd n then rust_pm_mul acc a else acc"
    have advance: "rust_pm_loop (Suc fuel) a n acc = rust_pm_loop fuel ?next (n div 2) ?acc"
      by (simp add: False Let_def)
    have sq: "(pm_repeat (pm_read ?next) (n div 2) :: 'a parent_matrix) =
        pm_repeat (pm_join (pm_read a) (pm_read a)) (n div 2)"
      by (cases "n div 2 = 0") (simp_all add: pm_read_mul[OF field])
    have mul: "(pm_read ?acc :: 'a parent_matrix) =
        pm_join (pm_read acc) (if odd n then pm_read a else pm_one)"
      by (cases "odd n") (simp_all add: pm_read_mul[OF field])
    show ?thesis
      by (simp only: advance Suc.IH[OF smaller] sq mul pm_assoc pm_binary[where n=n, symmetric])
  qed
qed

theorem rust_parent_ordered_power:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "pm_read (rust_pm_power a n) = (pm_repeat (pm_read a) n :: 'a parent_matrix)"
  unfolding rust_pm_power_def
  by (simp only: pm_loop_correct[OF field order_refl] pm_read_id pm_left)

definition pm_jet :: "nat list list \<Rightarrow> 'a::field \<Rightarrow> 'a parent_matrix" where
  "pm_jet a z x y = pm_read (a ! 0) x y + pm_read (a ! 1) x y * z +
     pm_read (a ! 2) x y * (z * z)"

lemma pm_read_eval:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "pm_read (rust_pm_eval a z) = (pm_jet a (of_nat z) :: 'a parent_matrix)"
proof (rule ext, rule ext)
  fix x y
  show "pm_read (rust_pm_eval a z) x y = (pm_jet a (of_nat z) x y :: 'a)"
    by (cases x; cases y; simp add: pm_two pm_three pm_jet_def pm_read_def pm_lane_def rust_pm_eval_def
      rust_parent_poly_evaluate_def parent_poly_mod[OF field] algebra_simps)
qed

theorem rust_parent_ordered_sample:
  assumes field: "(65537 :: 'a::field) = 0"
  shows "pm_read (rust_pm_sample a b p z) =
    (pm_repeat (pm_join (pm_jet a (of_nat z)) (pm_jet b (of_nat z))) p :: 'a parent_matrix)"
  unfolding rust_pm_sample_def
  by (simp only: rust_parent_ordered_power[OF field] pm_read_mul[OF field] pm_read_eval[OF field])


definition pm_valid :: "nat list \<Rightarrow> bool" where
  "pm_valid a = (length a = 4 \<and> (\<forall>v\<in>set a. v < 65537))"

text \<open>Both additions and both products must fit before reduction.
  A small final residue alone would not establish that fact.\<close>

theorem rust_parent_evaluate_bounds:
  fixes a :: "nat list list" and z i :: nat and x y :: bool
  assumes jets: "length a = 3" "\<forall>row\<in>set a. pm_valid row"
    and point: "z < 65537"
  defines "i \<equiv> pm_lane x y"
  shows "(\<forall>r<3. i < length (a ! r)) \<and>
    a ! 1 ! i + z * (a ! 2 ! i) < 18446744073709551616 \<and>
    a ! 0 ! i + z * ((a ! 1 ! i + z * (a ! 2 ! i)) mod 65537) < 18446744073709551616"
proof -
  have lane: "i < 4" by (cases x; cases y; simp add: i_def pm_lane_def)
  have row: "pm_valid (a ! r)" if "r < 3" for r
    by (rule bspec[OF jets(2)], rule nth_mem) (simp add: jets(1) that)
  have len: "i < length (a ! r)" if "r < 3" for r
    using row[OF that] lane by (simp add: pm_valid_def)
  have small: "a ! r ! i < 65537" if "r < 3" for r
    using row[OF that] nth_mem[OF len[OF that]] unfolding pm_valid_def by blast
  show ?thesis
    apply (intro conjI)
      apply (intro allI impI, rule len, assumption)
     apply (rule parent_poly_madd_u64[OF small point small]; simp)
    apply (rule parent_poly_madd_u64[OF small point]; simp)
    done
qed

lemma pm_valid_mul: "pm_valid (rust_pm_mul a b)"
  by (simp add: pm_valid_def rust_pm_mul_def rust_parent_poly_multiply_def)

lemma pm_valid_eval: "pm_valid (rust_pm_eval a z)"
  by (simp add: pm_valid_def rust_pm_eval_def rust_parent_poly_evaluate_def)

lemma pm_valid_step:
  assumes "pm_valid a" "pm_valid acc"
  shows "pm_valid (if n div (2::nat) = 0 then a else rust_pm_mul a a) \<and>
    pm_valid (if odd n then rust_pm_mul acc a else acc)"
  using assms by (simp add: pm_valid_mul split: if_splits)

lemma pm_valid_loop:
  assumes "pm_valid a" "pm_valid acc"
  shows "pm_valid (rust_pm_loop fuel a n acc)"
  using assms
proof (induction fuel arbitrary: a n acc)
  case 0 then show ?case by simp
next
  case (Suc fuel)
  note valid = pm_valid_step[OF Suc.prems, of n]
  note ih = Suc.IH[OF valid[THEN conjunct1] valid[THEN conjunct2], of "n div 2"]
  show ?case by (cases "n = 0") (simp_all add: Let_def Suc.prems ih)
qed

theorem rust_parent_sample_bounds: "pm_valid (rust_pm_sample a b p z)"
  unfolding rust_pm_sample_def rust_pm_power_def
  by (rule pm_valid_loop[OF pm_valid_mul]) (simp add: pm_valid_def rust_pm_id_def)

end
