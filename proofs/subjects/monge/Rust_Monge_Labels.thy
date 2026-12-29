theory Rust_Monge_Labels
  imports Rust_Monge_Tree Rust_Faq_Fallback
begin

text \<open>The caller supplies world coordinates. Compare the ordered
  labels to the transformed literal Life inlets and both marked cells.
  No sorting or unlabelled set comparison is allowed.\<close>

definition cost_world :: "int \<Rightarrow> int \<Rightarrow> nat \<times> nat \<Rightarrow> int \<times> int" where
  "cost_world x y p = (x + int (fst p), y + int (snd p))"

definition cost_labelled where
  "cost_labelled x y ports marks f =
    (ports = map (cost_world x y) (rust_literal_ports f) \<and>
     marks = map (cost_world x y) [rust_literal_transform f (6,7), rust_literal_transform f (8,7)])"

lemma rust_cost_labels:
  assumes "f < 8"
  shows "rust_cost_matches x y ports marks f = cost_labelled x y ports marks f"
proof -
  have pair: "(\<lambda>(a,b). (x + int a, y + int b)) = cost_world x y"
    by (rule ext) (simp add: cost_world_def split: prod.splits)
  let ?world = "\<lambda>p. map_option (cost_world x y) (rust_chart_point f p)"
  have ports_eq: "map ?world [(5,4),(9,4),(5,7),(9,7),(5,10),(9,10)] =
      map Some (map (cost_world x y) (rust_literal_ports f))"
    using assms by (simp add: rust_literal_ports_def rust_literal_transform_matches_chart)
  have marks_eq: "map ?world [(6,7),(8,7)] =
      map Some (map (cost_world x y) [rust_literal_transform f (6,7),rust_literal_transform f (8,7)])"
    using assms by (simp add: rust_literal_transform_matches_chart)
  have same: "map Some a = map Some b \<longleftrightarrow> b = a" for a b :: "(int \<times> int) list"
    by (subst inj_map_eq_map) (auto simp: inj_def)
  show ?thesis
    unfolding rust_cost_matches_def cost_labelled_def Let_def
    by (simp only: pair ports_eq marks_eq same)
qed

theorem rust_cost_frame_admission:
  assumes found: "rust_cost_frame x y ports marks = Some f"
  shows "x + 15 \<le> 9223372036854775807 \<and> y + 15 \<le> 9223372036854775807 \<and>
    f < 8 \<and> cost_labelled x y ports marks f"
proof -
  have "f < 8 \<and> rust_cost_matches x y ports marks f"
    using found by (auto simp: rust_cost_frame_def find_Some_iff split: if_splits)
  then show ?thesis using found
    by (auto simp: rust_cost_frame_def rust_cost_labels split: if_splits)
qed

theorem rust_cost_frame_refusal:
  "rust_cost_frame x y ports marks = None \<longleftrightarrow>
     x + 15 > 9223372036854775807 \<or> y + 15 > 9223372036854775807 \<or>
     (\<forall>f<8. \<not> cost_labelled x y ports marks f)"
  by (auto simp: rust_cost_frame_def find_None_iff rust_cost_labels split: if_splits)

text \<open>Each binary completion costs one of 0, a, b, a+b. A
  comparison of two sums of two such costs (including after selecting
  latent winners) uses signed differences from -2 to 2. Comparing
  both ways also preserves ties. This is an arithmetic lemma, with
  the same labelled factors and order assumed on both calls.\<close>

theorem rust_cost_class_bounds:
  fixes a b :: int
  assumes "0 \<le> a" "a \<le> 255" "0 \<le> b" "b \<le> 255"
  shows "2*a \<le> 65535 \<and> 2*b \<le> 65535 \<and> a+b \<le> 65535 \<and> rust_cost_class a b < 10"
  using assms by (auto simp: rust_cost_class_def split: if_splits; linarith)

lemma cost_class_signs:
  fixes a b c d :: int
  assumes "0 \<le> a" "0 \<le> b" "0 \<le> c" "0 \<le> d"
      "rust_cost_class a b = rust_cost_class c d"
  shows "(a = 0 \<longleftrightarrow> c = 0) \<and> (b = 0 \<longleftrightarrow> d = 0) \<and>
    (a \<le> b \<longleftrightarrow> c \<le> d) \<and> (b \<le> a \<longleftrightarrow> d \<le> c) \<and>
    (2*a \<le> b \<longleftrightarrow> 2*c \<le> d) \<and> (b \<le> 2*a \<longleftrightarrow> d \<le> 2*c) \<and>
    (a \<le> 2*b \<longleftrightarrow> c \<le> 2*d) \<and> (2*b \<le> a \<longleftrightarrow> 2*d \<le> c)"
  using assms unfolding rust_cost_class_def
  by (simp split: if_splits; clarify; linarith)

theorem rust_cost_class_comparison:
  fixes a b c d i j :: int
  assumes pos: "0 \<le> a" "0 \<le> b" "0 \<le> c" "0 \<le> d"
      and same: "rust_cost_class a b = rust_cost_class c d"
      and delta: "-2 \<le> i" "i \<le> 2" "-2 \<le> j" "j \<le> 2"
  shows "i*a+j*b \<le> 0 \<longleftrightarrow> i*c+j*d \<le> 0"
proof -
  have I: "i = -2 \<or> i = -1 \<or> i = 0 \<or> i = 1 \<or> i = 2" using delta by presburger
  have J: "j = -2 \<or> j = -1 \<or> j = 0 \<or> j = 1 \<or> j = 2" using delta by presburger
  have signs: "a = 0 \<longleftrightarrow> c = 0" "b = 0 \<longleftrightarrow> d = 0"
    "a \<le> b \<longleftrightarrow> c \<le> d" "b \<le> a \<longleftrightarrow> d \<le> c"
    "2*a \<le> b \<longleftrightarrow> 2*c \<le> d" "b \<le> 2*a \<longleftrightarrow> d \<le> 2*c"
    "a \<le> 2*b \<longleftrightarrow> c \<le> 2*d" "2*b \<le> a \<longleftrightarrow> 2*d \<le> c"
    using cost_class_signs[OF pos same] by blast+
  have axes: "a = 0 \<and> b = 0 \<longleftrightarrow> c = 0 \<and> d = 0"
    using signs(1,2) by blast
  from I J pos show ?thesis
    by (elim disjE; simp;
        (linarith | (insert axes, linarith) |
          (insert signs(1), linarith) | (insert signs(2), linarith) |
          (insert signs(3), linarith) | (insert signs(4), linarith) |
          (insert signs(5), linarith) | (insert signs(6), linarith) |
          (insert signs(7), linarith) | (insert signs(8), linarith)))
qed

text \<open>For fixed physical mark words and inlet order, a change of
weights within one class preserves the complete latent witness set,
the leftmost minimum in every row, and every adjacent minor after
elimination. The numerical minimum still has to be reweighted.\<close>

lemma cost_class_two_lanes:
  fixes p q :: "64 word" and a b c d :: "8 word"
  assumes same: "rust_cost_class (int (unat a)) (int (unat b)) =
    rust_cost_class (int (unat c)) (int (unat d))"
  defines "f \<equiv> rust_monge_cost p q a b" and "g \<equiv> rust_monge_cost p q c d"
  shows "f i + f j \<le> f k + f l \<longleftrightarrow> g i + g j \<le> g k + g l"
proof -
  let ?v = "\<lambda>w::64 word. \<lambda>n. if bit w n then (1::int) else 0"
  let ?delta = "\<lambda>w. ?v w i + ?v w j - ?v w k - ?v w l"
  have bounds: "-2 \<le> ?delta w" "?delta w \<le> 2" for w
    by (auto split: if_splits)
  have linear: "int (rust_monge_cost p q u v n) =
      ?v p n * int (unat u) + ?v q n * int (unat v)" for u v n
    by (simp add: rust_monge_cost_def)
  have diff: "(rust_monge_cost p q u v i + rust_monge_cost p q u v j \<le>
        rust_monge_cost p q u v k + rust_monge_cost p q u v l) =
      (?delta p * int (unat u) + ?delta q * int (unat v) \<le> 0)" for u v
  proof -
    have lift: "\<And>x y::nat. (x \<le> y) = (int x \<le> int y)" by simp
    show ?thesis
      apply (subst lift)
      apply (simp only: of_nat_add linear algebra_simps)
      by linarith
  qed
  show ?thesis unfolding f_def g_def diff
    by (rule rust_cost_class_comparison[OF _ _ _ _ same bounds(1) bounds(2) bounds(1) bounds(2)]; simp)
qed

text \<open>The retained selector is the first entry equal to the old
minimum. At the origin, on an axis, or on the diagonal that entry need
not encode the actual pair of marked bits. Every matching entry must
therefore give the new minimum, including the ones chosen on ties.\<close>

lemma cost_values_lane:
  fixes p q :: "64 word"
  shows "\<exists>k<4. \<forall>a b. rust_cost_values a b ! k = rust_monge_cost p q a b i"
proof -
  let ?k = "(if bit p i then 1 else 0) + (if bit q i then 2 else 0) :: nat"
  show ?thesis
    by (rule exI[of _ ?k]; cases "bit p i"; cases "bit q i";
        simp add: rust_cost_values_def rust_monge_cost_def)
qed

lemma cost_values_tie:
  fixes a b c d :: "8 word"
  assumes same: "rust_cost_class (int (unat a)) (int (unat b)) =
    rust_cost_class (int (unat c)) (int (unat d))"
    and indices: "j < 4" "k < 4"
    and tie: "rust_cost_values a b ! j = rust_cost_values a b ! k"
  shows "rust_cost_values c d ! j = rust_cost_values c d ! k"
proof -
  have nonneg: "0 \<le> int n" for n by simp
  have zero: "(int n = 0) = (n = 0)" for n by simp
  note facts = cost_class_signs[OF nonneg nonneg nonneg nonneg same]
  note limits = facts[THEN conjunct2, THEN conjunct2]
  have ab: "(unat a \<le> unat b) = (unat c \<le> unat d)"
    using limits[THEN conjunct1] by (simp only: of_nat_le_iff)
  have ba: "(unat b \<le> unat a) = (unat d \<le> unat c)"
    using limits[THEN conjunct2, THEN conjunct1] by (simp only: of_nat_le_iff)
  have eq: "(unat a = unat b) = (unat c = unat d)"
    by (simp only: order.eq_iff[of "unat a" "unat b"] order.eq_iff[of "unat c" "unat d"] ab ba)
  have x: "(unat a = 0) = (unat c = 0)" using facts[THEN conjunct1] by (simp only: zero)
  have y: "(unat b = 0) = (unat d = 0)" using facts[THEN conjunct2, THEN conjunct1] by (simp only: zero)
  have cases4: "n < (4::nat) \<Longrightarrow> n = 0 \<or> n = 1 \<or> n = 2 \<or> n = 3" for n by arith
  from cases4[OF indices(1)] cases4[OF indices(2)] tie x y eq
  show ?thesis by (elim disjE; simp_all add: rust_cost_values_def; auto)
qed

theorem rust_monge_reweighted_minimum:
  fixes a b c d :: "8 word" and p q :: "64 word"
  assumes same: "rust_cost_class (int (unat a)) (int (unat b)) =
    rust_cost_class (int (unat c)) (int (unat d))"
    and selected: "j < 4" "rust_cost_values a b ! j = rust_monge_cost p q a b i"
    and winner: "i < 32" "\<And>n. n < 32 \<Longrightarrow> rust_monge_cost p q a b i \<le> rust_monge_cost p q a b n"
  shows "rust_cost_values c d ! j = rust_monge_cost p q c d i"
    and "\<And>n. n < 32 \<Longrightarrow> rust_cost_values c d ! j \<le> rust_monge_cost p q c d n"
proof -
  obtain k where bound: "k < 4" and lane: "\<And>u v. rust_cost_values u v ! k = rust_monge_cost p q u v i"
    using cost_values_lane[where p=p and q=q and i=i] by auto
  have hit: "rust_cost_values c d ! j = rust_monge_cost p q c d i"
    using cost_values_tie[OF same selected(1) bound] selected(2) by (simp add: lane)
  show "rust_cost_values c d ! j = rust_monge_cost p q c d i" by (rule hit)
  fix n :: nat assume n: "n < 32"
  have pair: "rust_monge_cost p q a b i + rust_monge_cost p q a b i \<le>
      rust_monge_cost p q a b n + rust_monge_cost p q a b i \<longleftrightarrow>
      rust_monge_cost p q c d i + rust_monge_cost p q c d i \<le>
      rust_monge_cost p q c d n + rust_monge_cost p q c d i"
    by (rule cost_class_two_lanes[OF same])
  show "rust_cost_values c d ! j \<le> rust_monge_cost p q c d n"
    using pair winner(2)[OF n] by (simp add: hit)
qed

lemma cost_leftmost_cong:
  assumes eq: "\<And>i j. A r i \<le> A r j \<longleftrightarrow> B r i \<le> B r j"
  shows "fst (rust_monge_scan A r 0 3) = fst (rust_monge_scan B r 0 3)"
proof -
  let ?i = "fst (rust_monge_scan A r 0 3)"
  let ?j = "fst (rust_monge_scan B r 0 3)"
  have a: "?i \<le> 3" and b: "?j \<le> 3"
    using rust_monge_scan_leftmost_interval[of 0 3 A r]
      rust_monge_scan_leftmost_interval[of 0 3 B r] by auto
  have left: "A r ?i \<le> A r ?j" "?j < ?i \<Longrightarrow> A r ?i < A r ?j"
    using rust_monge_scan_leftmost[OF _ b, where low_col=0 and cost=A and row=r] by auto
  have right: "B r ?j \<le> B r ?i" "?i < ?j \<Longrightarrow> B r ?j < B r ?i"
    using rust_monge_scan_leftmost[OF _ a, where low_col=0 and cost=B and row=r] by auto
  show ?thesis using left right eq[of ?i ?j] eq[of ?j ?i] by (metis le_antisym not_le)
qed

theorem rust_cost_class_retained_response:
  fixes p q :: "64 word" and a b c d :: "8 word"
    and rows cols f g :: "nat \<Rightarrow> nat"
    and A B :: "nat \<Rightarrow> nat \<Rightarrow> nat"
  assumes same: "rust_cost_class (int (unat a)) (int (unat b)) =
    rust_cost_class (int (unat c)) (int (unat d))"
  defines "f \<equiv> rust_monge_cost p q a b" and "g \<equiv> rust_monge_cost p q c d"
    and "A \<equiv> rust_monge_cell f rows cols" and "B \<equiv> rust_monge_cell g rows cols"
  shows "rust_monge_witnesses f = rust_monge_witnesses g"
    and "rust_monge_certify A = rust_monge_certify B"
    and "fst (rust_monge_scan A r 0 3) = fst (rust_monge_scan B r 0 3)"
proof -
  have pair: "f i + f j \<le> f k + f l \<longleftrightarrow> g i + g j \<le> g k + g l" for i j k l
    unfolding f_def g_def by (rule cost_class_two_lanes[OF same])
  have ord: "f i \<le> f j \<longleftrightarrow> g i \<le> g j" for i j using pair[of i 0 j 0] by simp
  show "rust_monge_witnesses f = rust_monge_witnesses g"
    by (simp only: rust_monge_witnesses_def Let_def rust_monge_eliminate_def snd_conv fst_conv ord)
  let ?k = "\<lambda>i j. (rows i * 4 + cols j) * 2"
  let ?pick = "\<lambda>i j. if f (?k i j) \<le> f (?k i j + 1) then ?k i j else ?k i j + 1"
  have first: "A i j = f (?pick i j)" for i j
    by (simp add: A_def rust_monge_cell_def Let_def rust_monge_eliminate_def min_def split: if_splits)
  have second: "B i j = g (?pick i j)" for i j
    by (simp add: B_def rust_monge_cell_def Let_def rust_monge_eliminate_def min_def ord split: if_splits)
  show "rust_monge_certify A = rust_monge_certify B"
    by (simp only: rust_monge_certify_def first pair second)
  show "fst (rust_monge_scan A r 0 3) = fst (rust_monge_scan B r 0 3)"
    by (rule cost_leftmost_cong; simp only: first second ord)
qed

end
