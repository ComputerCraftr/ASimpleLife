theory Rust_Encoded_Weighted
  imports Rust_Encoded_Square_Seam
begin

text \<open>Physical admissibility is exact. The label cycle is used only to
decode the two charts. The seam itself must be a symmetry of the square.\<close>

theorem rust_physical_admit_exact:
  "rust_physical_admit seam = None \<longleftrightarrow> seam \<notin> set encoded_square_seams"
proof -
  have actions: "rust_d4_all = [0..<8]" by eval
  have size: "length encoded_square_seams = 8" by eval
  have lookup: "\<And>a. a < 8 \<Longrightarrow> rust_physical_map a = Some (encoded_square_seams ! a)"
    using rust_physical_seam_enumeration by (auto simp: list_all_iff)
  have member: "seam \<in> set encoded_square_seams \<longleftrightarrow>
      (\<exists>a<8. rust_physical_map a = Some seam)"
    using lookup by (auto simp: in_set_conv_nth size)
  have missing: "rust_physical_admit seam = None \<longleftrightarrow>
      List.find (\<lambda>a. rust_physical_map a = Some seam) rust_d4_all = None"
    unfolding rust_physical_admit_def by (auto split: option.splits)
  show ?thesis using missing by (simp add: actions find_None_iff member)
qed

text \<open>Read signed weights directly at the requested source indices.
This formula does not build the interval accumulator or a channel word.\<close>

definition encoded_weight :: "8 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> nat \<Rightarrow> int" where
  "encoded_weight m f w i = (if bit m (unat (f ! i)) then sint (w ! i) else 0)"

definition encoded_dot :: "8 word \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 16 word" where
  "encoded_dot m p f w d = of_int ((int (unat p) +
      sum_list (map (encoded_weight m f w) [0..<4])) mod int (unat d))"

lemma encoded_weight_fold:
  assumes indices: "\<forall>i\<in>set xs. i < length f \<and> i < length w"
  shows "snd (foldl (\<lambda>s i. rust_interval_step m f w i s) (channels,acc_sum) xs) =
    acc_sum + sum_list (map (encoded_weight m f w) xs)"
  using indices
proof (induction xs arbitrary: channels acc_sum)
  case Nil
  then show ?case by simp
next
  case (Cons i xs)
  have step: "i < length f" "i < length w" using Cons.prems by auto
  have tail: "\<forall>j\<in>set xs. j < length f \<and> j < length w" using Cons.prems by auto
  show ?case by (simp add: rust_interval_step_source_bit[OF step] Cons.IH[OF tail]
      encoded_weight_def add.assoc)
qed

lemma rust_weighted_interval:
  assumes f: "length f = 4" and w: "length w = 4" and d: "unat d > 0"
    and safe: "\<forall>i<4. unat (f ! i) < 8"
  shows "\<exists>out. rust_apply_interval m p f w d = Some (out, encoded_dot m p f w d)"
proof -
  let ?s = "sum_list (map (encoded_weight m f w) [0..<4])"
  obtain out acc_sum where folded:
    "foldl (\<lambda>s i. rust_interval_step m f w i s) (0,0) [0..<4] = (out,acc_sum)"
    by (cases "foldl (\<lambda>s i. rust_interval_step m f w i s) (0,0) [0..<4]") auto
  have indices: "\<forall>i\<in>set [0..<4]. i < length f \<and> i < length w" using f w by simp
  have exact: "acc_sum = ?s"
    using encoded_weight_fold[OF indices, where m=m and channels=0 and acc_sum=0] by (simp add: folded)
  have bounds: "0 \<le> (int (unat p) + ?s) mod int (unat d)"
    "(int (unat p) + ?s) mod int (unat d) < 65536"
    using rust_interval_remainder_bounds[OF d, of "int (unat p) + ?s"] by auto
  show ?thesis using f w d safe bounds
    by (simp add: rust_apply_interval_def folded exact encoded_dot_def Let_def not_le)
qed

definition encoded_pullback :: "nat list \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 8 word list" where
  "encoded_pullback back f g = map (\<lambda>j. of_nat (back ! unat (f ! unat j))) g"

lemma encoded_pullback_finite:
  "list_all (\<lambda>a. list_all (\<lambda>f. list_all (\<lambda>g.
      let back = encoded_inverse_seam (encoded_square_seams ! a);
          frame = encoded_pullback back f g
      in rust_physical_composed back f g = frame \<and>
         length frame = 4 \<and> length f = 4 \<and>
         list_all (\<lambda>i. unat (frame ! i) < 8 \<and> unat (f ! i) < 8) [0..<4])
     encoded_legal_charts) encoded_legal_charts) [0..<8]"
  by eval

theorem rust_physical_weighted_values:
  fixes m :: "8 word" and p :: "16 word"
  assumes action: "a < 8" and first: "f \<in> set encoded_legal_charts"
    and second: "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
  defines "back \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "v \<equiv> encoded_dot m p f w d"
  shows "rust_physical_values m p f g back w d =
    Some (v, encoded_dot m v (encoded_pullback back f g) w d)"
proof -
  let ?h = "encoded_pullback back f g"
  have facts: "rust_physical_composed back f g = ?h \<and>
       length ?h = 4 \<and> length f = 4 \<and>
       (\<forall>i<4. unat (?h ! i) < 8 \<and> unat (f ! i) < 8)"
    using encoded_pullback_finite action first second
    unfolding back_def by (auto simp: list_all_iff Let_def)
  obtain x where left: "rust_apply_interval m p f w d = Some (x,v)"
    unfolding v_def using rust_weighted_interval[where f=f and w=w and d=d and m=m and p=p] facts weights modulus by blast
  obtain y where right: "rust_apply_interval m v ?h w d = Some (y, encoded_dot m v ?h w d)"
    using rust_weighted_interval[where f="?h" and w=w and d=d and m=m and p=v] facts weights modulus by blast
  show ?thesis using facts by (simp add: rust_physical_values_def left right)
qed

theorem rust_physical_observation_masks:
  assumes pos: "i < 16"
    and residues_eq: "rust_physical_values (of_nat i) prior f g back w d = Some (x,y)"
  shows "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i
           \<longleftrightarrow> x = 0"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i
           \<longleftrightarrow> rust_physical_first_hit (x,y) = None"
proof -
  have first_zero: "rust_physical_first_nohit prior f w d (of_nat i) \<longleftrightarrow> x = 0"
    using residues_eq
    by (auto simp: rust_physical_first_nohit_def rust_physical_values_def
        split: option.splits prod.splits)
  have both_zero: "rust_physical_second_nohit prior f g back w d (of_nat i)
      \<longleftrightarrow> rust_physical_first_hit (x,y) = None"
    by (simp add: rust_physical_second_nohit_def residues_eq rust_physical_first_hit_def)
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i
      \<longleftrightarrow> x = 0"
    by (simp only: rust_physical_nohit_mask_complete(1)[OF pos] first_zero)
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i
      \<longleftrightarrow> rust_physical_first_hit (x,y) = None"
    by (simp only: rust_physical_nohit_mask_complete(2)[OF pos] both_zero)
qed

end
