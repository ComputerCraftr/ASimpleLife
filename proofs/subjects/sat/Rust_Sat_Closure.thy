theory Rust_Sat_Closure
  imports Rust_Sat_Moat Rust_Separator_Center H2_Halo
begin

unbundle bit_operations_syntax

text \<open>Finite source domain: all four words are admitted phase keys. The
certificate compares the actual imported scalar action with independent
synchronous Life. The finite quantification is over source words, not a
claim about unrestricted SAT solving or SIMD execution.\<close>

definition sat_phase_keys :: "64 word list" where
  "sat_phase_keys = map fst rust_sat_phases"

definition sat_parent_cases :: "64 word list list" where
  "sat_parent_cases = concat (map (\<lambda>a. concat (map (\<lambda>b.
    concat (map (\<lambda>c. map (\<lambda>d. [a,b,c,d]) sat_phase_keys)
      sat_phase_keys)) sat_phase_keys)) sat_phase_keys)"

lemma sat_parent_cases_iff:
  "children \<in> set sat_parent_cases \<longleftrightarrow>
    length children = 4 \<and> set children \<subseteq> set sat_phase_keys"
proof
  assume "children \<in> set sat_parent_cases"
  then show "length children = 4 \<and> set children \<subseteq> set sat_phase_keys"
    by (auto simp: sat_parent_cases_def)
next
  assume condition: "length children = 4 \<and> set children \<subseteq> set sat_phase_keys"
  have len: "length children = Suc (Suc (Suc (Suc 0)))" using condition by simp
  then obtain a b c d where parts: "children = [a,b,c,d]"
    by (auto simp only: length_Suc_conv length_0_conv)
  show "children \<in> set sat_parent_cases"
    using condition parts by (auto simp: sat_parent_cases_def)
qed

lemma sat_parent_step:
  assumes source: "children \<in> set sat_parent_cases" and xy: "x < 16" "y < 16"
  obtains next_tiles where "rust_sat_advance_scalar children True = Some next_tiles"
    "next_tiles \<in> set sat_parent_cases"
    "rust_sat_advance_scalar next_tiles True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "packed_parent_grid next_tiles (int x,int y) = synchronous_step (packed_parent_grid children) (int x,int y)"
proof -
  have length: "length children = 4" and keys: "set children \<subseteq> set (map fst rust_sat_phases)"
    using source by (auto simp: sat_parent_cases_iff sat_phase_keys_def)
  obtain next_tiles where one_step: "length next_tiles = 4"
    "set next_tiles \<subseteq> set (map fst rust_sat_phases)"
    "rust_sat_advance_scalar children True = Some next_tiles"
    "rust_sat_advance_scalar next_tiles True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "packed_parent_grid next_tiles (int x,int y) = synchronous_step (packed_parent_grid children) (int x,int y)"
    using sat_parent_step_moat[OF length keys xy] by blast
  have admitted: "next_tiles \<in> set sat_parent_cases"
    using one_step(1,2) by (auto simp: sat_parent_cases_iff sat_phase_keys_def)
  show thesis using that[OF one_step(3) admitted one_step(4,5,6)] .
qed


lemma sat_periodic_ticks:
  assumes admitted: "children \<in> set sat_parent_cases"
    and one_step: "rust_sat_advance_scalar children True = Some next_tiles"
    and safe: "int n \<le> x" "x + int n < 16" "int n \<le> y" "y + int n < 16"
  shows "packed_parent_grid (if even n then children else next_tiles) (x,y) =
    synchronous_ticks n (packed_parent_grid children) (x,y)"
  using safe
proof (induction n arbitrary: x y)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have xy: "0 \<le> x" "x < 16" "0 \<le> y" "y < 16" using Suc.prems by auto
  have bounds: "nat x < 16" "nat y < 16" using xy by auto
  obtain forward where F: "rust_sat_advance_scalar children True = Some forward"
    "forward \<in> set sat_parent_cases"
    "rust_sat_advance_scalar forward True = Some children"
    "rust_sat_advance_scalar children False = Some children"
    "packed_parent_grid forward (int (nat x),int (nat y)) =
      synchronous_step (packed_parent_grid children) (int (nat x),int (nat y))"
    by (rule sat_parent_step[OF admitted bounds])
  have forward: "forward = next_tiles" using F(1) one_step by simp
  have source_step: "packed_parent_grid next_tiles (x,y) = synchronous_step (packed_parent_grid children) (x,y)"
    using F(5) forward xy by simp
  have next_admitted: "next_tiles \<in> set sat_parent_cases"
    using F(2) forward by simp
  obtain backward where B: "rust_sat_advance_scalar next_tiles True = Some backward"
    "backward \<in> set sat_parent_cases"
    "rust_sat_advance_scalar backward True = Some next_tiles"
    "rust_sat_advance_scalar next_tiles False = Some next_tiles"
    "packed_parent_grid backward (int (nat x),int (nat y)) =
      synchronous_step (packed_parent_grid next_tiles) (int (nat x),int (nat y))"
    by (rule sat_parent_step[OF next_admitted bounds])
  have backward: "backward = children" using B(1) F(3) forward by simp
  have reverse_step: "packed_parent_grid children (x,y) = synchronous_step (packed_parent_grid next_tiles) (x,y)"
    using B(5) backward xy by simp
  have agreement: "synchronous_step (packed_parent_grid (if even n then children else next_tiles)) (x,y) =
      synchronous_step (synchronous_ticks n (packed_parent_grid children)) (x,y)"
  proof (rule synchronous_locality)
    fix q assume q: "q \<in> neighbourhood (x,y)"
    obtain u v where pair: "q = (u,v)" by (cases q) auto
    have bound1: "int n \<le> u" using Suc.prems q by (auto simp: pair neighbourhood_def; arith)
    have bound2: "u + int n < 16" using Suc.prems q by (auto simp: pair neighbourhood_def; arith)
    have bound3: "int n \<le> v" using Suc.prems q by (auto simp: pair neighbourhood_def; arith)
    have bound4: "v + int n < 16" using Suc.prems q by (auto simp: pair neighbourhood_def; arith)
    show "packed_parent_grid (if even n then children else next_tiles) q =
      synchronous_ticks n (packed_parent_grid children) q"
      using Suc.IH[OF bound1 bound2 bound3 bound4] by (simp add: pair)
  qed
  show ?case using source_step reverse_step agreement
    by (cases "even n") simp_all
qed

lemma rust_sat_crop_matches_layout:
  fixes nw ne sw se :: "64 word" and x y :: nat
  assumes "x < 8" "y < 8"
  defines "children \<equiv> [nw,ne,sw,se]"
  shows "bit (rust_sat_crop nw ne sw se) (y * 8 + x) =
    bit (children ! ((y div 4) * 2 + x div 4))
      (((y + 4) mod 8) * 8 + (x + 4) mod 8)"
proof -
  have X: "x = 0 \<or> x = 1 \<or> x = 2 \<or> x = 3 \<or>
      x = 4 \<or> x = 5 \<or> x = 6 \<or> x = 7" using assms by arith
  have Y: "y = 0 \<or> y = 1 \<or> y = 2 \<or> y = 3 \<or>
      y = 4 \<or> y = 5 \<or> y = 6 \<or> y = 7" using assms by arith
  show ?thesis using X Y unfolding children_def
    by (elim disjE; hypsubst;
      simp only: rust_sat_crop_def bit_or_iff bit_and_iff bit_push_bit_iff imported_word_drop_bit;
      simp add: bit_simps)
qed

lemma rust_sat_crop_reads_grid:
  assumes len: "length children = 4" and xy: "x < 8" "y < 8"
  shows "bit (rust_sat_crop (children ! 0) (children ! 1) (children ! 2) (children ! 3))
      (y * 8 + x) = packed_parent_grid children (int (x + 4), int (y + 4))"
proof -
  have "length children = Suc (Suc (Suc (Suc 0)))" using len by simp
  then obtain nw ne sw se where children: "children = [nw,ne,sw,se]"
    by (auto simp only: length_Suc_conv length_0_conv)
  have row: "(k + 4) div 8 = k div 4" if "k < 8" for k :: nat
  proof -
    have "k = 0 \<or> k = 1 \<or> k = 2 \<or> k = 3 \<or> k = 4 \<or> k = 5 \<or> k = 6 \<or> k = 7"
      using that by arith
    then show ?thesis by (elim disjE; hypsubst; simp)
  qed
  have inside: "parent_box (int (x + 4), int (y + 4))"
    using xy by (auto simp: parent_box_def)
  show ?thesis using rust_sat_crop_matches_layout[OF xy,
      where nw=nw and ne=ne and sw=sw and se=se] inside
    by (simp add: children packed_parent_grid_def Let_def nat_add_distrib row[OF xy(1)] row[OF xy(2)])
qed


theorem rust_sat_scalar_center_refines:
  assumes admitted: "children \<in> set sat_parent_cases"
    and supported: "1 \<le> unat ticks" "unat ticks \<le> 4"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> world p = packed_parent_grid children p"
  shows "\<exists>bits_out. rust_sat_scalar_center children ticks = Some bits_out \<and>
    (\<forall>x<8. \<forall>y<8. bit bits_out (y*8+x) =
      synchronous_ticks (unat ticks) world (int (x+4), int (y+4)))"
proof -
  obtain next_tiles where one_step: "rust_sat_advance_scalar children True = Some next_tiles"
    and after_admitted: "next_tiles \<in> set sat_parent_cases"
    and even: "rust_sat_advance_scalar children False = Some children"
    using sat_parent_step[OF admitted, of 0 0] by auto
  let ?n = "unat ticks"
  let ?final = "if even ?n then children else next_tiles"
  have len: "length children = 4" and len_after: "length next_tiles = 4"
    using admitted after_admitted by (auto simp: sat_parent_cases_iff)
  have parity: "((ticks AND 1) \<noteq> 0) = odd ?n"
    using supported by (cases "ticks = 1"; cases "ticks = 2"; cases "ticks = 3"; cases "ticks = 4";
      simp_all; unat_arith)
  have action: "rust_sat_advance_scalar children ((ticks AND 1) \<noteq> 0) = Some ?final"
    using parity one_step even by (cases "even ?n") simp_all
  let ?bits = "rust_sat_crop (?final ! 0) (?final ! 1) (?final ! 2) (?final ! 3)"
  have result: "rust_sat_scalar_center children ticks = Some ?bits"
    using len supported action by (simp add: rust_sat_scalar_center_def)
  have cell: "bit ?bits (y*8+x) = synchronous_ticks ?n world (int (x+4),int (y+4))"
    if xy: "x < 8" "y < 8" for x y
  proof -
    have final_len: "length ?final = 4" using len len_after by simp
    have n_upper: "int ?n \<le> int (4::nat)"
      using supported(2) by (simp only: of_nat_le_iff)
    have x_upper: "int x < int (8::nat)" and y_upper: "int y < int (8::nat)"
      using xy by (simp_all only: of_nat_less_iff)
    have nonnegative: "0 \<le> int x" "0 \<le> int y" by simp_all
    have n: "int ?n \<le> 4" using n_upper by (simp only: of_nat_numeral)
    have x: "int x < 8" and y: "int y < 8"
      using x_upper y_upper by (simp_all only: of_nat_numeral)
    have safe1: "int ?n \<le> int (x+4)"
      using n x y nonnegative by (simp only: of_nat_add of_nat_numeral; linarith)
    have safe2: "int (x+4) + int ?n < 16"
      using n x y nonnegative by (simp only: of_nat_add of_nat_numeral; linarith)
    have safe3: "int ?n \<le> int (y+4)"
      using n x y nonnegative by (simp only: of_nat_add of_nat_numeral; linarith)
    have safe4: "int (y+4) + int ?n < 16"
      using n x y nonnegative by (simp only: of_nat_add of_nat_numeral; linarith)
    have inside: "parent_box q" if "h2_span ?n (int (x+4),int (y+4)) q" for q
      using that safe1 safe2 safe3 safe4 by (cases q) (auto simp only: h2_span_def parent_box_def prod.case fst_conv snd_conv; linarith)
    have locality: "synchronous_ticks ?n world (int (x+4),int (y+4)) =
      synchronous_ticks ?n (packed_parent_grid children) (int (x+4),int (y+4))"
      by (rule h2_ticks_locality) (use exterior inside in blast)
    show ?thesis using rust_sat_crop_reads_grid[OF final_len xy]
        sat_periodic_ticks[OF admitted one_step safe1 safe2 safe3 safe4] locality by simp
  qed
  show ?thesis using result cell by blast
qed

end
