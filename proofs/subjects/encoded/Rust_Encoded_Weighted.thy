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

text \<open>Apply the physical seam to the entire tick-four board. The second
sample is one step from the destination port centre, along the transformed
east direction. Its position uses only the forward action, independently
of the inverse table used by the Rust weight calculation.\<close>

definition seam_inside :: "int \<Rightarrow> int \<times> int \<Rightarrow> bool" where
  "seam_inside k p \<longleftrightarrow> k \<le> fst p \<and> fst p < 32-k \<and> k \<le> snd p \<and> snd p < 32-k"

lemma seam_inside_action:
  "seam_inside k (encoded_square_action a p) = seam_inside k p"
proof -
  have flip: "(k \<le> 31-z \<and> 31-z < 32-k) = (k \<le> z \<and> z < 32-k)" for z :: int
    by arith
  have rotate: "seam_inside k (encoded_square_rotate q) = seam_inside k q" for q
    using flip[of "snd q"] by (simp only: seam_inside_def encoded_square_rotate_def fst_conv snd_conv; blast)
  have mirror: "seam_inside k (encoded_square_mirror q) = seam_inside k q" for q
    using flip[of "fst q"] by (simp only: seam_inside_def encoded_square_mirror_def fst_conv snd_conv; blast)
  have turn: "seam_inside k ((encoded_square_rotate ^^ n) q) = seam_inside k q" for n q
    by (induction n) (simp_all add: rotate)
  show ?thesis unfolding encoded_square_action_def by (simp add: turn mirror split: if_splits)
qed

definition seam_continue :: "nat \<Rightarrow> (int \<times> int \<Rightarrow> bool) \<Rightarrow> int \<times> int \<Rightarrow> bool" where
  "seam_continue a world = synchronous_ticks 4
    (\<lambda>p. \<exists>q. encoded_square_action a q = p \<and> synchronous_ticks 4 world q)"

lemma seam_continue_local:
  assumes action: "a < 8" and inlet: "i < 16" and inside: "seam_inside 8 p"
    and agrees: "\<And>q. seam_inside 0 q \<Longrightarrow> world q = (q \<in> set (rust_source_cells (of_nat i)))"
  shows "seam_continue a world p =
    (p \<in> set (map (encoded_square_action a) (encoded_shift_cells 2 (rust_source_cells (of_nat i)))))"
proof -
  let ?cells = "rust_source_cells (of_nat i)"
  let ?four = "encoded_shift_cells 1 ?cells"
  have local4: "synchronous_ticks 4 world q = (q \<in> set ?four)" if inner: "seam_inside 4 q" for q
  proof -
    have "synchronous_ticks 4 world q = synchronous_ticks 4 (\<lambda>r. r \<in> set ?cells) q"
    proof (rule h2_ticks_locality)
      fix r assume span: "h2_span 4 q r"
      show "world r = (r \<in> set ?cells)"
        by (rule agrees; use inner span in \<open>auto simp: seam_inside_def h2_span_def; arith\<close>)
    qed
    then show ?thesis using rust_encoded_physical_glider_endpoints(1)[OF inlet, of q] by simp
  qed
  have "seam_continue a world p = synchronous_ticks 4
        (\<lambda>r. r \<in> set (map (encoded_square_action a) ?four)) p"
    unfolding seam_continue_def
  proof (rule h2_ticks_locality)
    fix r assume span: "h2_span 4 p r"
    have inner: "seam_inside 4 r" using inside span by (auto simp: seam_inside_def h2_span_def; arith)
    have local_at: "synchronous_ticks 4 world q = (q \<in> set ?four)"
      if "encoded_square_action a q = r" for q
      by (rule local4) (use seam_inside_action[of 4 a q] inner that in blast)
    show "(\<exists>q. encoded_square_action a q = r \<and> synchronous_ticks 4 world q) =
        (r \<in> set (map (encoded_square_action a) ?four))"
    proof (rule iffI)
      assume "\<exists>q. encoded_square_action a q = r \<and> synchronous_ticks 4 world q"
      then obtain q where route: "encoded_square_action a q = r" and live: "synchronous_ticks 4 world q" by blast
      have member: "q \<in> set ?four" using local_at[OF route] live by blast
      show "r \<in> set (map (encoded_square_action a) ?four)"
        unfolding set_map using imageI[OF member, of "encoded_square_action a"] route by simp
    next
      assume "r \<in> set (map (encoded_square_action a) ?four)"
      then obtain q where route: "encoded_square_action a q = r" and member: "q \<in> set ?four"
        unfolding set_map by blast
      show "\<exists>q. encoded_square_action a q = r \<and> synchronous_ticks 4 world q"
        by (rule exI[of _ q]) (simp only: local_at[OF route] route member simp_thms)
    qed
  qed
  then show ?thesis using encoded_square_physical_continuation[OF action inlet, of p] by simp
qed

definition seam_sample :: "nat \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> nat \<Rightarrow> int \<times> int" where
  "seam_sample a f g j = (let centre = encoded_port_centres ! unat (f ! unat (g ! j));
      east = encoded_square_action a (1,0); origin = encoded_square_action a (0,0)
    in (fst centre + fst east - fst origin, snd centre + snd east - snd origin))"

lemma seam_sample_certificate:
  "list_all (\<lambda>a. list_all (\<lambda>i. list_all (\<lambda>f. list_all (\<lambda>g.
    let cells = rust_source_cells (of_nat i);
        back = encoded_inverse_seam (encoded_square_seams ! a);
        moved = map (encoded_square_action a) (encoded_shift_cells 2 cells)
    in list_all (\<lambda>j. seam_inside 8 (seam_sample a f g j) \<and>
      (encoded_marker f j 1 \<in> set (encoded_shift_cells 1 cells) \<longleftrightarrow>
        bit (of_nat i :: 8 word) (unat (f ! j))) \<and>
      (seam_sample a f g j \<in> set moved \<longleftrightarrow>
        bit (of_nat i :: 8 word) (unat (encoded_pullback back f g ! j))))
      [0..<4]) encoded_legal_charts) encoded_legal_charts) [0..<16]) [0..<8]"
  by eval

definition seam_read :: "(nat \<Rightarrow> bool) \<Rightarrow> 16 word \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> 16 word" where
  "seam_read live prior w d = of_int ((int (unat prior) +
    sum_list (map (\<lambda>j. if live j then sint (w ! j) else 0) [0..<4])) mod int (unat d))"

lemma seam_read_dot:
  assumes "\<And>j. j < 4 \<Longrightarrow> live j = bit m (unat (frame ! j))"
  shows "seam_read live prior w d = encoded_dot m prior frame w d"
proof -
  have eq: "map (\<lambda>j. if live j then sint (w ! j) else 0) [0..<4] = map (encoded_weight m frame w) [0..<4]"
    by (rule map_cong; simp add: encoded_weight_def assms)
  show ?thesis by (simp only: seam_read_def encoded_dot_def eq)
qed

theorem rust_physical_weighted_life:
  fixes prior :: "16 word"
  assumes source: "rust_source_authenticate words = Some (of_nat i)"
    and inlet: "i < 16" and action: "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
    and ambient: "\<And>q. seam_inside 0 q \<Longrightarrow>
      world q = encoded_parent_read words (nat (fst q)) (nat (snd q))"
  defines "back \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "x \<equiv> seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker f j 1)) prior w d"
    and "y \<equiv> seam_read (\<lambda>j. seam_continue a world (seam_sample a f g j))
       (seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker f j 1)) prior w d) w d"
  shows "rust_physical_values (of_nat i) prior f g back w d = Some (x,y)"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i = (x = 0)"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i = (x = 0 \<and> y = 0)"
    and "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (x,y)) =
      (if x \<noteq> 0 then Some 4 else if y \<noteq> 0 then Some 8 else None)"
proof -
  let ?cells = "rust_source_cells (of_nat i)"
  have agrees: "world q = (q \<in> set ?cells)" if inside: "seam_inside 0 q" for q
  proof -
    have b: "nat (fst q) < 32" "nat (snd q) < 32" "(int (nat (fst q)), int (nat (snd q))) = q"
      using inside by (auto simp: seam_inside_def)
    show ?thesis using ambient[OF inside]
      rust_encoded_authenticated_parent_read[OF source inlet b(1,2)] b(3) by simp
  qed
  have samples: "seam_inside 8 (seam_sample a f g j) \<and>
      (encoded_marker f j 1 \<in> set (encoded_shift_cells 1 ?cells) \<longleftrightarrow>
        bit (of_nat i :: 8 word) (unat (f ! j))) \<and>
      (seam_sample a f g j \<in> set (map (encoded_square_action a) (encoded_shift_cells 2 ?cells)) \<longleftrightarrow>
        bit (of_nat i :: 8 word) (unat (encoded_pullback back f g ! j)))"
    if j: "j < 4" for j
    using seam_sample_certificate action inlet charts j by (auto simp: list_all_iff Let_def back_def)
  have left: "x = encoded_dot (of_nat i) prior f w d"
    unfolding x_def
  proof (rule seam_read_dot)
    fix j :: nat assume j: "j < 4"
    let ?p = "encoded_marker f j 1"
    have local_eq: "synchronous_ticks 4 world ?p = synchronous_ticks 4 (\<lambda>q. q \<in> set ?cells) ?p"
      by (rule encoded_ambient_center_locality(1)[OF encoded_ambient_marker_bounds(1-4)[OF charts j]])
        (use agrees in \<open>auto simp: seam_inside_def\<close>)
    show "synchronous_ticks 4 world ?p = bit (of_nat i :: 8 word) (unat (f ! j))"
      using local_eq rust_encoded_physical_glider_endpoints(1)[OF inlet, of ?p] samples[OF j] by blast
  qed
  have right: "y = encoded_dot (of_nat i) x (encoded_pullback back f g) w d"
    unfolding y_def x_def
  proof (rule seam_read_dot)
    fix j :: nat assume j: "j < 4"
    have inside: "seam_inside 8 (seam_sample a f g j)" using samples[OF j] by blast
    show "seam_continue a world (seam_sample a f g j) =
      bit (of_nat i :: 8 word) (unat (encoded_pullback back f g ! j))"
      using seam_continue_local[OF action inlet inside agrees] samples[OF j] by blast
  qed
  show ordered_values: "rust_physical_values (of_nat i) prior f g back w d = Some (x,y)"
    using rust_physical_weighted_values[OF action charts weights modulus, where m="of_nat i" and p=prior]
    by (simp only: back_def right left)
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i = (x = 0)"
    by (rule rust_physical_observation_masks(1)[OF inlet ordered_values])
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i = (x = 0 \<and> y = 0)"
    using rust_physical_observation_masks(2)[OF inlet ordered_values] by (simp add: rust_physical_first_hit_complete(2))
  show "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (x,y)) =
      (if x \<noteq> 0 then Some 4 else if y \<noteq> 0 then Some 8 else None)"
    by (simp add: rust_physical_first_hit_def split: if_splits)
qed

text \<open>Both orders are checked against the same physical Life source and
square seam. Reversing observations does not reverse physical Life. The
source and ambient hypotheses are unchanged; this theorem does not widen the
runtime admission guard or establish a general encoded-port symmetry.\<close>

definition seam_weighted_ordered_values ::
  "nat \<Rightarrow> ((int \<times> int) \<Rightarrow> bool) \<Rightarrow> 16 word \<Rightarrow> 8 word list \<Rightarrow> 8 word list \<Rightarrow> 16 word list \<Rightarrow> 16 word \<Rightarrow> (16 word \<times> 16 word)" where
  "seam_weighted_ordered_values a world prior f g w d =
    (let first = seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker f j 1)) prior w d;
         second = seam_read (\<lambda>j. seam_continue a world (seam_sample a f g j)) first w d
     in (first,second))"

theorem rust_physical_weighted_both_orders_and_crop:
  fixes prior :: "16 word"
  assumes source: "rust_source_authenticate words = Some (of_nat i)"
    and inlet: "i < 16" and action: "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
    and ambient: "\<And>q. seam_inside 0 q \<Longrightarrow>
      world q = encoded_parent_read words (nat (fst q)) (nat (snd q))"
    and crop_bounds: "x < 16" "y < 16"
  shows "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior f g w d \<and>
    rust_physical_values (of_nat i) prior f g
      (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> u = 0) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g
      (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0) \<and>
    map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
      (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    and "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior g f w d \<and>
    rust_physical_values (of_nat i) prior g f
      (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior g w d (of_nat j))) i \<longleftrightarrow> u = 0) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior g f
      (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0) \<and>
    map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
      (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    and "rust_physical_crop_coord a (int x) (int y) = encoded_crop_action a (int x, int y)"
    and "synchronous_ticks 4
      (\<lambda>p. p \<in> set (map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat i)))))
      (fst (encoded_crop_action a (int x, int y)) + 8, snd (encoded_crop_action a (int x, int y)) + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x + 8, int y + 8)"
proof -
  show "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior f g w d \<and>
    rust_physical_values (of_nat i) prior f g
      (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> u = 0) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g
      (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0) \<and>
    map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
      (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    using rust_physical_weighted_life(1-4)[OF source inlet action charts weights modulus ambient] by (auto simp: seam_weighted_ordered_values_def Let_def)
  show "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior g f w d \<and>
    rust_physical_values (of_nat i) prior g f
      (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior g w d (of_nat j))) i \<longleftrightarrow> u = 0) \<and>
    (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior g f
      (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0) \<and>
    map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
      (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    using rust_physical_weighted_life(1-4)[OF source inlet action charts(2,1) weights modulus ambient] by (auto simp: seam_weighted_ordered_values_def Let_def)
  show "rust_physical_crop_coord a (int x) (int y) = encoded_crop_action a (int x, int y)"
    using rust_encoded_physical_crop_after_seam(2)[OF source action inlet crop_bounds] by simp
  show "synchronous_ticks 4
      (\<lambda>p. p \<in> set (map (encoded_square_action a) (encoded_shift_cells 1 (rust_source_cells (of_nat i)))))
      (fst (encoded_crop_action a (int x, int y)) + 8, snd (encoded_crop_action a (int x, int y)) + 8) \<longleftrightarrow>
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat i))) (int x + 8, int y + 8)"
    using rust_encoded_physical_crop_after_seam(4)[OF source action inlet crop_bounds] by simp
qed

end
