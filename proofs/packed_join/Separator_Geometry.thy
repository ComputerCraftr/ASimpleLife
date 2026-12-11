theory Separator_Geometry
  imports Main
begin

text \<open>Pure square geometry. Coordinates increase rightward and downward.
This theory does not import or validate any implementation.\<close>

definition square_border :: "nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> bool" where
  "square_border n p \<longleftrightarrow>
    fst p < n \<and> snd p < n \<and>
    (fst p = 0 \<or> snd p = 0 \<or> fst p = n - 1 \<or> snd p = n - 1)"

definition border_port :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "border_port n i = (let l = n - 1 in
    if i < l then (i, 0)
    else if i < 2*l then (l, i-l)
    else if i < 3*l then (l-(i-2*l), l)
    else (0, l-(i-3*l)))"

definition border_index :: "nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> nat" where
  "border_index n p = (let l = n - 1; x = fst p; y = snd p in
    if y = 0 \<and> x < l then x
    else if x = l \<and> y < l then l+y
    else if y = l \<and> x > 0 then 2*l+(l-x)
    else 3*l+(l-y))"

lemma border_port_bijection:
  fixes n i :: nat
  assumes "2 \<le> n" "i < 4*(n-1)"
  shows "square_border n (border_port n i)"
    and "border_index n (border_port n i) = i"
  using assms
  unfolding square_border_def border_port_def border_index_def Let_def
  by (auto; arith)+

lemma border_index_bijection:
  fixes n x y :: nat
  assumes "2 \<le> n" "square_border n (x,y)"
  shows "border_index n (x,y) < 4*(n-1)"
    and "border_port n (border_index n (x,y)) = (x,y)"
  using assms
  unfolding square_border_def border_port_def border_index_def Let_def
  by (auto; arith)+

datatype symmetry = Id | R90 | R180 | R270 | Mirror | Diag | AntiDiag | OtherMirror

definition square_map :: "symmetry \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) \<Rightarrow> nat \<times> nat" where
  "square_map s n p = (let l = n-1; x = fst p; y = snd p in
    case s of Id \<Rightarrow> (x,y) | R90 \<Rightarrow> (l-y,x)
    | R180 \<Rightarrow> (l-x,l-y) | R270 \<Rightarrow> (y,l-x)
    | Mirror \<Rightarrow> (l-x,y) | Diag \<Rightarrow> (y,x)
    | AntiDiag \<Rightarrow> (l-y,l-x) | OtherMirror \<Rightarrow> (x,l-y))"

definition transport_port :: "symmetry \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> nat" where
  "transport_port s n i = border_index n (square_map s n (border_port n i))"

lemma square_map_border:
  fixes n x y :: nat
  assumes "2 \<le> n" "square_border n (x,y)"
  shows "square_border n (square_map s n (x,y))"
  using assms by (cases s; auto simp: square_map_def square_border_def Let_def; arith)

lemma transport_port_correct:
  fixes n i :: nat
  assumes "2 \<le> n" "i < 4*(n-1)"
  shows "transport_port s n i < 4*(n-1)"
    and "border_port n (transport_port s n i) = square_map s n (border_port n i)"
proof -
  have b: "square_border n (square_map s n (border_port n i))"
    using border_port_bijection(1)[OF assms] square_map_border[OF assms(1)]
    by (cases "border_port n i") auto
  show "transport_port s n i < 4*(n-1)"
    using border_index_bijection(1)[OF assms(1)] b
    by (cases "square_map s n (border_port n i)") (simp add: transport_port_def)
  show "border_port n (transport_port s n i) = square_map s n (border_port n i)"
    using border_index_bijection(2)[OF assms(1)] b
    by (cases "square_map s n (border_port n i)") (simp add: transport_port_def)
qed

lemma diagonal_corner_transport:
  assumes "2 \<le> n"
  shows "square_map Diag n (0,n-1) = (n-1,0)"
    and "square_map AntiDiag n (0,0) = (n-1,n-1)"
    and "square_map R90 n (0,0) = (n-1,0)"
  by (simp_all add: square_map_def Let_def)

definition chebyshev_tie :: "(int \<times> int) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "chebyshev_tie p q \<longleftrightarrow>
    abs (fst p-fst q) \<le> 1 \<and> abs (snd p-snd q) \<le> 1"

lemma tie_symmetric:
  "chebyshev_tie p q \<longleftrightarrow> chebyshev_tie q p"
  unfolding chebyshev_tie_def by (simp add: abs_minus_commute)

lemma diagonal_is_tie:
  "chebyshev_tie (x,y) (x+1,y+1)"
  by (simp add: chebyshev_tie_def)

definition integer_square_map :: "symmetry \<Rightarrow> int \<Rightarrow> (int \<times> int) \<Rightarrow> int \<times> int" where
  "integer_square_map s l p = (let x = fst p; y = snd p in
    case s of Id \<Rightarrow> (x,y) | R90 \<Rightarrow> (l-y,x)
    | R180 \<Rightarrow> (l-x,l-y) | R270 \<Rightarrow> (y,l-x)
    | Mirror \<Rightarrow> (l-x,y) | Diag \<Rightarrow> (y,x)
    | AntiDiag \<Rightarrow> (l-y,l-x) | OtherMirror \<Rightarrow> (x,l-y))"

lemma square_map_preserves_ties:
  "chebyshev_tie (integer_square_map s l p) (integer_square_map s l q) \<longleftrightarrow>
    chebyshev_tie p q"
  by (cases s; cases p; cases q;
      simp add: integer_square_map_def chebyshev_tie_def Let_def abs_minus_commute conj_commute)

definition child_origin :: "nat \<Rightarrow> nat \<Rightarrow> nat \<times> nat" where
  "child_origin x y = (if x < 8 then 0 else 8, if y < 8 then 0 else 8)"

lemma four_child_partition:
  fixes x y :: nat
  assumes "x < 16" "y < 16"
  shows "fst (child_origin x y) \<in> {0,8} \<and> snd (child_origin x y) \<in> {0,8}"
    and "x - fst (child_origin x y) < 8 \<and> y - snd (child_origin x y) < 8"
    and "fst (child_origin x y) + (x - fst (child_origin x y)) = x \<and>
         snd (child_origin x y) + (y - snd (child_origin x y)) = y"
  using assms unfolding child_origin_def by (auto; arith)+

lemma child_ring_inside_parent:
  fixes ox oy x y :: nat
  assumes "ox \<in> {0,8}" "oy \<in> {0,8}" "square_border 8 (x,y)"
  shows "ox+x < 16 \<and> oy+y < 16"
  using assms unfolding square_border_def by (auto; arith)

lemma parent_inside_outer_ring:
  fixes x y :: nat
  assumes "x < 16" "y < 16"
  shows "0 < x+1 \<and> x+1 < 17 \<and> 0 < y+1 \<and> y+1 < 17"
  using assms by arith

text \<open>A dependency path over two synchronous radius-one ticks cannot
leave a two-cell halo. This is independent of the local transition rule.\<close>

lemma two_tick_crop_safe:
  fixes x y u v a b :: int
  assumes "2 \<le> x" "x \<le> 13" "2 \<le> y" "y \<le> 13"
    "chebyshev_tie (x,y) (u,v)" "chebyshev_tie (u,v) (a,b)"
  shows "0 \<le> a \<and> a < 16 \<and> 0 \<le> b \<and> b < 16"
  using assms unfolding chebyshev_tie_def by (auto simp: abs_le_iff; arith)

lemma two_tick_center_four_safe:
  fixes x y u v a b :: int
  assumes "6 \<le> x" "x < 10" "6 \<le> y" "y < 10"
    "chebyshev_tie (x,y) (u,v)" "chebyshev_tie (u,v) (a,b)"
  shows "0 \<le> a \<and> a < 16 \<and> 0 \<le> b \<and> b < 16"
proof (rule two_tick_crop_safe[OF _ _ _ _ assms(5,6)])
  show "2 \<le> x" "x \<le> 13" "2 \<le> y" "y \<le> 13"
    using assms(1-4) by arith+
qed

definition parent_box :: "(int \<times> int) \<Rightarrow> bool" where
  "parent_box p \<longleftrightarrow> 0 \<le> fst p \<and> fst p < 16 \<and> 0 \<le> snd p \<and> snd p < 16"

definition donor_center :: "(int \<times> int) \<Rightarrow> bool" where
  "donor_center p \<longleftrightarrow> 4 \<le> fst p \<and> fst p < 12 \<and> 4 \<le> snd p \<and> snd p < 12"

lemma donor_center_two_tick_dependencies:
  assumes "donor_center p" "chebyshev_tie p q" "chebyshev_tie q r"
  shows "parent_box r"
  using assms unfolding donor_center_def parent_box_def chebyshev_tie_def
  by (auto simp only: abs_le_iff; arith)

lemma arbitrary_exterior_two_ticks:
  fixes step :: "((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool"
  assumes local: "\<And>s t p. (\<And>q. chebyshev_tie p q \<Longrightarrow> s q = t q) \<Longrightarrow> step s p = step t p"
    and agrees: "\<And>p. parent_box p \<Longrightarrow> a p = b p"
    and center: "donor_center p"
  shows "step (step a) p = step (step b) p"
proof (rule local)
  fix q assume pq: "chebyshev_tie p q"
  show "step a q = step b q"
  proof (rule local)
    fix r assume qr: "chebyshev_tie q r"
    show "a r = b r"
      by (rule agrees, rule donor_center_two_tick_dependencies[OF center pq qr])
  qed
qed

lemma child_and_outer_sizes:
  "4*(8-1) = (28::nat) \<and> 4*(16-1) = (60::nat) \<and> 4*(18-1) = (68::nat)"
  by simp

end
