theory Rust_Bf_Ram
  imports Rust_Bf_Read
begin

text \<open>The checked Rust guard and writer place two state-6 or state-7 chart
cells per input bit. The following coordinate arithmetic relates their chart
positions to the source-linked reader. The template's marker pixel and the
Macrocell renderer are assumed to realize this chart-to-world interpretation;
the theorem does not authenticate the external template or CPU execution.\<close>

lemma rust_bf_ram_coordinates:
  "rust_bf_chart_world_x (rust_bf_writer_chart_x (int column_index) 0) = rust_bf_read_x + int column_index * 16 * 2048"
  "rust_bf_chart_world_x (rust_bf_writer_chart_x (int column_index) 1) = rust_bf_read_x + int column_index * 16 * 2048 + 2048"
  "rust_bf_chart_world_y (rust_bf_writer_chart_y slot) = rust_bf_read_y + slot * 16 * 2048"
  by (simp_all add: rust_bf_chart_world_x_def rust_bf_chart_world_y_def rust_bf_writer_chart_x_def rust_bf_writer_chart_y_def rust_bf_read_x_def rust_bf_read_y_def algebra_simps)

lemma rust_bf_ram_paired_marker_step:
  assumes first: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
    and second: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
  shows "rust_bf_marker_step cell address i (Some accumulator) =
    Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)"
proof -
  have bit_bound: "(input div 2^(15-i)) mod 2 < 2" by simp
  have bit: "(input div 2^(15-i)) mod 2 = 0 \<or> (input div 2^(15-i)) mod 2 = 1"
    using bit_bound by arith
  show ?thesis using first second bit rust_bf_ram_coordinates(1,2)[of i] rust_bf_ram_coordinates(3)[of address]
    by (auto simp: rust_bf_marker_step_def rust_bf_writer_state_def Let_def)
qed

lemma rust_bf_input_bits_certificate:
  "list_all (\<lambda>input. foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536)
     0 [0..<16] = input) (65535 # [0..<256])"
  by eval

lemma rust_bf_input_bits_reassemble:
  assumes "(input::nat) < 256 \<or> input = 65535"
  shows "foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) 0 [0..<16] = input"
  using rust_bf_input_bits_certificate assms by (auto simp: list_all_iff)

lemma rust_bf_ram_marker_fold:
  assumes first: "\<And>i. i \<in> set indices \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
    and second: "\<And>i. i \<in> set indices \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
  shows "foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc) (Some accumulator) indices =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) accumulator indices)"
  using first second
proof (induction indices arbitrary: accumulator)
  case Nil
  then show ?case by simp
next
  case (Cons i rest)
  have step: "rust_bf_marker_step cell address i (Some accumulator) = Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)"
    by (rule rust_bf_ram_paired_marker_step) (use Cons.prems in auto)
  have tail: "foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc)
      (Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)) rest =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536)
      ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536) rest)"
    by (rule Cons.IH) (use Cons.prems in auto)
  show ?case using step tail by simp
qed

theorem rust_bf_register_marker_agreement:
  assumes "(input::nat) < 256 \<or> input = 65535"
    and first: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
    and second: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y address)) = Some (rust_bf_writer_state input i = 6)"
  shows "rust_bf_read_word cell address = Some input"
proof -
  have fold: "foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc) (Some 0) [0..<16] =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) 0 [0..<16])"
    by (rule rust_bf_ram_marker_fold) (use first second in auto)
  show ?thesis using fold rust_bf_input_bits_reassemble[OF assms(1)]
    by (simp add: rust_bf_read_word_def)
qed

theorem rust_bf_ram_input_writer_reader_agreement:
  assumes "(input::nat) < 256"
    and first: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    and second: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
  shows "rust_bf_read_word cell 3 = Some input"
  by (rule rust_bf_register_marker_agreement) (use assms in auto)

text \<open>At an aligned phase the paired active-low markers determine the
public HALT result for any input and output bytes. The cell premises refer
to one stable snapshot. They do not establish that a CPU run reaches it.\<close>
theorem rust_bf_halt_marker_readout:
  fixes registers :: "int \<Rightarrow> nat"
  assumes format: "format = BfMacrocell \<or> format = BfBinary"
    and phase: "generation mod rust_bf_read_period = 0"
    and pc: "registers 0 = 65535" and ready: "registers 5 = 1"
    and input_bound: "registers 3 < 256" and output_bound: "registers 4 < 256"
    and markers: "\<And>a i j. a \<in> {0,3,4,5} \<Longrightarrow> i < 16 \<Longrightarrow> j \<in> {0,1} \<Longrightarrow>
      cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) j))
        (rust_bf_chart_world_y (rust_bf_writer_chart_y a)) =
        Some (rust_bf_writer_state (registers a) i = 6)"
  shows "rust_bf_public_read format True generation cell =
    Some [65535, registers 3, registers 4, 1]"
proof -
  have word: "\<And>a. a \<in> {0,3,4,5} \<Longrightarrow> rust_bf_read_word cell a = Some (registers a)"
  proof -
    fix a :: int
    assume addr: "a \<in> {0,3,4,5}"
    have range: "registers a < 256 \<or> registers a = 65535"
      using addr input_bound output_bound pc ready by auto
    show "rust_bf_read_word cell a = Some (registers a)"
      by (rule rust_bf_register_marker_agreement[OF range]) (use markers[OF addr] in auto)
  qed
  have words: "rust_bf_read_word cell 0 = Some (registers 0)"
    "rust_bf_read_word cell 3 = Some (registers 3)"
    "rust_bf_read_word cell 4 = Some (registers 4)"
    "rust_bf_read_word cell 5 = Some (registers 5)"
    by (rule word, simp)+
  show ?thesis using format phase words pc ready input_bound output_bound
    by (auto simp: rust_bf_public_read_def rust_bf_readout_def)
qed

text \<open>A chart cell is a level-11 tile. The emitter consumes the low
bits first, but a reader walks the resulting tree from its root. The
independent decoder below interprets the four M2 child positions in
northwest, northeast, southwest, southeast order.\<close>

definition bf_m2_offset :: "nat list \<Rightarrow> nat \<times> nat" where
  "bf_m2_offset p = foldl (\<lambda>(x,y) q.
    (2*x + (if q = 1 \<or> q = 3 then 1 else 0),
     2*y + (if q = 2 \<or> q = 3 then 1 else 0))) (0,0) p"

lemma bf_m2_append:
  assumes "q < 4"
  shows "bf_m2_offset (p @ [q]) =
    (2 * fst (bf_m2_offset p) + q mod 2, 2 * snd (bf_m2_offset p) + q div 2)"
proof -
  have "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using assms by arith
  then show ?thesis by (auto simp: bf_m2_offset_def foldl_append split: prod.splits)
qed

lemma bf_m2_quadrant:
  "rust_otca_slot x y < 4"
  "rust_otca_slot x y mod 2 = x mod 2"
  "rust_otca_slot x y div 2 = y mod 2"
proof -
  have parity: "a mod 2 = 0 \<or> a mod 2 = 1" for a :: nat
    by presburger
  show "rust_otca_slot x y < 4"
    "rust_otca_slot x y mod 2 = x mod 2"
    "rust_otca_slot x y div 2 = y mod 2"
    using parity[of x] parity[of y] by (auto simp: rust_otca_slot_def)
qed

lemma bf_m2_route:
  assumes "x < 2 ^ n" "y < 2 ^ n"
  shows "bf_m2_offset (rust_otca_path n x y) = (x,y)"
  using assms
proof (induction n arbitrary: x y)
  case 0
  then show ?case by (simp add: bf_m2_offset_def)
next
  case (Suc n)
  have less: "x div 2 < 2 ^ n" "y div 2 < 2 ^ n"
    using Suc.prems by (simp_all add: power_Suc)
  show ?case
    by (simp only: rust_otca_path.simps bf_m2_append[OF bf_m2_quadrant(1)]
        Suc.IH[OF less] fst_conv snd_conv bf_m2_quadrant(2,3)) presburger
qed

theorem rust_bf_otca_placement:
  assumes "-376 \<le> x" "x < 592" "-529 \<le> y" "y < 1785"
  defines "p \<equiv> rust_otca_path 12 (nat (x + 376)) (nat (y + 536))"
  shows "length p = 12"
    and "bf_m2_offset p = (nat (x + 376), nat (y + 536))"
    and "-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530 = rust_bf_chart_world_x x"
    and "1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104 = rust_bf_chart_world_y y"
proof -
  have len: "length (rust_otca_path n a b) = n" for n a b
    by (induction n arbitrary: a b) auto
  show "length p = 12" by (simp only: p_def len)
  show route: "bf_m2_offset p = (nat (x + 376), nat (y + 536))"
    unfolding p_def by (rule bf_m2_route; use assms(1-4) in simp; arith)
  show "-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530 = rust_bf_chart_world_x x"
    using assms(1) by (simp add: route rust_bf_chart_world_x_def)
  show "1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104 = rust_bf_chart_world_y y"
    using assms(3) by (simp add: route rust_bf_chart_world_y_def)
qed

theorem rust_bf_otca_input_select:
  fixes input :: nat
  assumes "d < 16" and "i < 16"
  defines "tile \<equiv> rust_otca_node (rust_bf_writer_state input i) d"
  shows "5694 \<le> tile" "tile \<le> 5725"
    "(tile < 5710) = (rust_bf_writer_state input i = 6)"
  using assms(1,2) by (auto simp: tile_def rust_otca_node_def rust_bf_writer_state_def split: if_splits)


text \<open>The only template-specific premise concerns one pixel in the
32 possible level-11 marker nodes. The external-template test exercises
each one via the real emitter and M2 importer. The other premise is the
semantics of faithful serialization, interning and lookup at an emitted
leaf, including the centered root offset.\<close>

theorem rust_bf_otca_input_roundtrip:
  fixes input :: nat and diagonal :: "nat \<Rightarrow> int \<Rightarrow> nat"
    and pixel :: "nat \<Rightarrow> bool"
  assumes byte: "input < 256"
    and template: "\<And>t. 5694 \<le> t \<Longrightarrow> t \<le> 5725 \<Longrightarrow> pixel t = (t < 5710)"
    and mask: "\<And>i dx. i < 16 \<Longrightarrow> dx \<in> {0,1} \<Longrightarrow> diagonal i dx < 16"
    and emitted: "\<And>i dx x y p. i < 16 \<Longrightarrow> dx \<in> {0,1} \<Longrightarrow>
      x = rust_bf_writer_chart_x (int i) dx \<Longrightarrow> y = rust_bf_writer_chart_y 3 \<Longrightarrow>
      p = rust_otca_path 12 (nat (x + 376)) (nat (y + 536)) \<Longrightarrow>
      cell (-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530)
        (1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104) =
        Some (pixel (rust_otca_node (rust_bf_writer_state input i) (diagonal i dx)))"
  shows "rust_bf_read_word cell 3 = Some input"
proof -
  have agree: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    if bit: "i < 16" and side: "dx \<in> {0,1}" for i dx
  proof -
    let ?x = "rust_bf_writer_chart_x (int i) dx"
    let ?y = "rust_bf_writer_chart_y 3"
    have valid: "-376 \<le> ?x" "?x < 592" "-529 \<le> ?y" "?y < 1785"
      using bit side by (auto simp: rust_bf_writer_chart_x_def rust_bf_writer_chart_y_def)
    have chosen: "pixel (rust_otca_node (rust_bf_writer_state input i) (diagonal i dx)) =
        (rust_bf_writer_state input i = 6)"
      using rust_bf_otca_input_select[OF mask[OF bit side] bit, where input=input] template by metis
    show ?thesis using emitted[OF bit side refl refl refl]
      by (simp only: rust_bf_otca_placement(3,4)[OF valid] chosen)
  qed
  show ?thesis by (rule rust_bf_ram_input_writer_reader_agreement[OF byte]) (use agree in auto)
qed

text \<open>The source guard checks all marker pairs in slots 3, 4 and 5 before
writing the input to slot 3. These results concern that initial overlay and a
faithful marker read; they do not establish a CPU transition or termination.\<close>

lemma rust_bf_input_pair_preserves_other_row:
  assumes "y \<noteq> rust_bf_writer_chart_y 3"
  shows "rust_bf_write_input_pair cells input i (x,y) = cells (x,y)"
  using assms by (simp add: rust_bf_write_input_pair_def)

lemma rust_bf_input_preserves_other_row:
  assumes other: "y \<noteq> rust_bf_writer_chart_y 3"
  shows "rust_bf_write_input cells input (x,y) = cells (x,y)"
proof -
  have preserve: "foldl (\<lambda>state i. rust_bf_write_input_pair state input i) initial indices (x,y) = initial (x,y)"
    for initial indices
    by (induction indices arbitrary: initial)
       (simp_all add: rust_bf_input_pair_preserves_other_row[OF other])
  show ?thesis unfolding rust_bf_write_input_def by (rule preserve)
qed

theorem rust_bf_input_preserves_output_and_ready:
  assumes guard: "rust_bf_initial_ram_guard cells"
    and slot: "slot \<in> {4,5}" and bit: "i < 16" and side: "dx \<in> {0,1}"
  shows "rust_bf_write_input cells input
    (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6"
proof -
  have other: "rust_bf_writer_chart_y slot \<noteq> rust_bf_writer_chart_y 3"
    using slot by (auto simp: rust_bf_writer_chart_y_def)
  have initial: "cells (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6"
    using guard slot bit side by (auto simp: rust_bf_initial_ram_guard_def)
  show ?thesis using rust_bf_input_preserves_other_row[OF other] initial by simp
qed

lemma rust_bf_read_zero_marker_word:
  assumes first: "\<And>i. i < 16 \<Longrightarrow> cell
      (rust_bf_read_x + int i * 16 * 2048) (rust_bf_read_y + address * 16 * 2048) = Some True"
    and second: "\<And>i. i < 16 \<Longrightarrow> cell
      (rust_bf_read_x + int i * 16 * 2048 + 2048) (rust_bf_read_y + address * 16 * 2048) = Some True"
  shows "rust_bf_read_word cell address = Some 0"
proof -
  have step: "rust_bf_marker_step cell address i (Some 0) = Some 0" if "i < 16" for i
    using first[OF that] second[OF that] by (simp add: rust_bf_marker_step_def Let_def)
  have fold: "foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc) (Some 0) indices = Some 0"
    if "\<And>i. i \<in> set indices \<Longrightarrow> i < 16" for indices
    using that
  proof (induction indices)
    case Nil
    then show ?case by simp
  next
    case (Cons i rest)
    have small: "i < 16" using Cons.prems by simp
    then show ?case using Cons.IH Cons.prems by (simp add: step)
  qed
  show ?thesis unfolding rust_bf_read_word_def by (rule fold) auto
qed

theorem rust_bf_initial_output_ready_read_zero:
  assumes guard: "rust_bf_initial_ram_guard cells"
    and emitted: "\<And>slot i dx. slot \<in> {4,5} \<Longrightarrow> i < 16 \<Longrightarrow> dx \<in> {0,1} \<Longrightarrow>
      cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
        (rust_bf_chart_world_y (rust_bf_writer_chart_y slot)) =
      Some (rust_bf_write_input cells input
        (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6)"
  shows "rust_bf_read_word cell 4 = Some 0" "rust_bf_read_word cell 5 = Some 0"
proof -
  have marker: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y slot)) = Some True"
    if "slot \<in> {4,5}" "i < 16" "dx \<in> {0,1}" for slot i dx
    using emitted[OF that] rust_bf_input_preserves_output_and_ready[OF guard that] by simp
  show "rust_bf_read_word cell 4 = Some 0"
    apply (rule rust_bf_read_zero_marker_word)
     using marker[of 4 _ 0] rust_bf_ram_coordinates(1,3) apply simp
    using marker[of 4 _ 1] rust_bf_ram_coordinates(2,3) by simp
  show "rust_bf_read_word cell 5 = Some 0"
    apply (rule rust_bf_read_zero_marker_word)
     using marker[of 5 _ 0] rust_bf_ram_coordinates(1,3) apply simp
    using marker[of 5 _ 1] rust_bf_ram_coordinates(2,3) by simp
qed

lemma rust_bf_diagonal_bound:
  "rust_otca_diagonal chart x y < 16"
  by (simp add: rust_otca_diagonal_def split: if_splits)

lemma rust_bf_input_pair_fold:
  fixes i :: nat
  assumes side: "dx \<in> {0,1}"
  defines "point \<equiv> (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y 3)"
  shows "foldl (\<lambda>state j. rust_bf_write_input_pair state input j) cells indices point =
    (if i \<in> set indices then Some (rust_bf_writer_state input i) else cells point)"
proof -
  have one: "rust_bf_write_input_pair state input j point =
      (if i = j then Some (rust_bf_writer_state input i) else state point)" for state j
    using side by (auto simp: point_def rust_bf_write_input_pair_def rust_bf_writer_chart_x_def
      split: if_splits; presburger)
  show ?thesis by (induction indices arbitrary: cells) (auto simp: one)
qed

theorem rust_bf_input_overlay:
  assumes "i < 16" "dx \<in> {0,1}"
  shows "rust_bf_write_input cells input
    (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y 3) =
      Some (rust_bf_writer_state input i)"
  unfolding rust_bf_write_input_def
  by (simp add: rust_bf_input_pair_fold[OF assms(2)] assms(1))

text \<open>The generic renderer premise describes any present chart tile in
the selected rectangle. The input states and the diagonal masks now follow
from the writer and the source offsets, including for an arbitrary initial
chart meeting the three-register guard.\<close>

theorem rust_bf_initialized_registers:
  fixes input :: nat and pixel :: "nat \<Rightarrow> bool"
  assumes byte: "input < 256" and guard: "rust_bf_initial_ram_guard cells"
    and template: "\<And>t. 5694 \<le> t \<Longrightarrow> t \<le> 5725 \<Longrightarrow> pixel t = (t < 5710)"
  defines "chart \<equiv> rust_bf_write_input cells input"
  assumes rendered: "\<And>x y state p. -376 \<le> x \<Longrightarrow> x < 592 \<Longrightarrow>
    -529 \<le> y \<Longrightarrow> y < 1785 \<Longrightarrow> chart (x,y) = Some state \<Longrightarrow>
    state \<in> {6,7} \<Longrightarrow> p = rust_otca_path 12 (nat (x + 376)) (nat (y + 536)) \<Longrightarrow>
    cell (-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530)
      (1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104) =
      Some (pixel (rust_otca_node state (rust_otca_diagonal chart x y)))"
  shows "rust_bf_read_word cell 3 = Some input"
    and "rust_bf_read_word cell 4 = Some 0"
    and "rust_bf_read_word cell 5 = Some 0"
proof -
  have marker: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y slot)) =
      Some (chart (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6)"
    if slot: "slot \<in> {3,4,5}" and bit: "i < 16" and side: "dx \<in> {0,1}" for slot i dx
  proof -
    let ?x = "rust_bf_writer_chart_x (int i) dx"
    let ?y = "rust_bf_writer_chart_y slot"
    have valid: "-376 \<le> ?x" "?x < 592" "-529 \<le> ?y" "?y < 1785"
      using bit side slot by (auto simp: rust_bf_writer_chart_x_def rust_bf_writer_chart_y_def)
    obtain state where present: "chart (?x,?y) = Some state" and states: "state \<in> {6,7}"
    proof (cases "slot = 3")
      case True
      show ?thesis by (rule that[of "rust_bf_writer_state input i"])
        (simp_all add: True chart_def rust_bf_input_overlay[OF bit side] rust_bf_writer_state_def)
    next
      case False
      have other: "slot \<in> {4,5}" using slot False by auto
      show ?thesis by (rule that[of 6])
        (simp_all add: chart_def rust_bf_input_preserves_output_and_ready[OF guard other bit side])
    qed
    let ?t = "rust_otca_node state (rust_otca_diagonal chart ?x ?y)"
    have bounds: "5694 \<le> ?t" "?t \<le> 5725" "(?t < 5710) = (state = 6)"
      using states rust_bf_diagonal_bound[of chart ?x ?y] by (auto simp: rust_otca_node_def)
    show ?thesis using rendered[OF valid present states refl]
      by (simp only: rust_bf_otca_placement(3,4)[OF valid] template[OF bounds(1,2)] bounds(3) present option.inject)
  qed
  have input_marker: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    if bit: "i < 16" and side: "dx \<in> {0,1}" for i dx
    using marker[of 3 i dx] bit side by (simp add: chart_def rust_bf_input_overlay[OF bit side])
  show "rust_bf_read_word cell 3 = Some input"
    by (rule rust_bf_ram_input_writer_reader_agreement[OF byte]) (use input_marker in auto)
  have out_marker: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) dx))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y slot)) =
      Some (rust_bf_write_input cells input
        (rust_bf_writer_chart_x (int i) dx, rust_bf_writer_chart_y slot) = Some 6)"
    if "slot \<in> {4,5}" "i < 16" "dx \<in> {0,1}" for slot i dx
    using marker[of slot i dx] that by (auto simp: chart_def)
  show "rust_bf_read_word cell 4 = Some 0"
    by (rule rust_bf_initial_output_ready_read_zero(1)[OF guard out_marker])
  show "rust_bf_read_word cell 5 = Some 0"
    by (rule rust_bf_initial_output_ready_read_zero(2)[OF guard out_marker])
qed

text \<open>For a successful emission, view each interned node through the
paths it answers. The empty child has no answers. Grouping by half coordinates
and quadrant is injective, so the order of map iteration cannot overwrite a
different child. The generated field list comes from the M2 record arguments.
This projection assumes exact key interning, integer formatting and parsing,
and immutable references to earlier nodes.\<close>

lemma bf_otca_scatter_inverse:
  "2 * (x div 2) + rust_otca_slot x y mod 2 = x"
  "2 * (y div 2) + rust_otca_slot x y div 2 = y"
proof -
  show "2 * (x div 2) + rust_otca_slot x y mod 2 = x"
    using bf_m2_quadrant(2)[of x y] by presburger
  show "2 * (y div 2) + rust_otca_slot x y div 2 = y"
    using bf_m2_quadrant(3)[of x y] by presburger
qed

theorem rust_bf_otca_scatter_unique:
  assumes "x div 2 = u div 2" "y div 2 = v div 2"
    "rust_otca_slot x y = rust_otca_slot u v"
  shows "(x,y) = (u,v)"
  using bf_otca_scatter_inverse[where x=x and y=y] bf_otca_scatter_inverse[where x=u and y=v] assms
  by metis

lemma bf_otca_record_field:
  assumes "q < 4"
  shows "rust_otca_fields ! q = q"
proof -
  have "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using assms by arith
  then show ?thesis by (auto simp: rust_otca_fields_def)
qed

lemma bf_otca_parent_child:
  "rust_otca_parent layer (x div 2) (y div 2) (rust_otca_slot x y # rest) =
    layer x y rest"
  by (simp only: rust_otca_parent_def list.case bf_m2_quadrant(1) if_True
      Let_def bf_otca_record_field[OF bf_m2_quadrant(1)] bf_otca_scatter_inverse)

theorem rust_bf_otca_assembled_read:
  assumes "x < 2 ^ n" "y < 2 ^ n"
  shows "rust_otca_assemble n layer 0 0 (rust_otca_path n x y @ rest) =
    layer x y rest"
  using assms
proof (induction n arbitrary: layer x y rest)
  case 0
  then show ?case by simp
next
  case (Suc n)
  have less: "x div 2 < 2 ^ n" "y div 2 < 2 ^ n"
    using Suc.prems by (simp_all add: power_Suc)
  show ?case
    by (simp only: rust_otca_assemble.simps rust_otca_path.simps append_assoc
        append.simps Suc.IH[OF less] bf_otca_parent_child)
qed

text \<open>This readout projects only the calibrated marker position of each
level-11 tile. It is not a decoder for arbitrary pixels.\<close>

definition bf_otca_marker where
  "bf_otca_marker chart pixel X Y =
    (let u = nat ((X + 4194304 - 530) div (2048::int));
         v = nat ((Y + 4194303 - 104) div (2048::int))
     in map_option pixel (rust_otca_assemble rust_otca_levels
       (rust_otca_leaf_layer chart) 0 0 (rust_otca_path rust_otca_levels u v)))"

lemma bf_otca_marker_at:
  assumes bounds: "-376 \<le> x" "x < 592" "-529 \<le> y" "y < 1785"
    and present: "chart (x,y) = Some state" and states: "state \<in> {6,7}"
    and path: "p = rust_otca_path 12 (nat (x + 376)) (nat (y + 536))"
  shows "bf_otca_marker chart pixel (-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530)
      (1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104) =
      Some (pixel (rust_otca_node state (rust_otca_diagonal chart x y)))"
proof -
  let ?u = "nat (x + 376)"
  let ?v = "nat (y + 536)"
  have small: "?u < 2 ^ (12::nat)" "?v < 2 ^ (12::nat)" using bounds by simp_all
  have route: "bf_m2_offset p = (?u,?v)" using path bf_m2_route[OF small] by simp
  have read: "rust_otca_assemble 12 (rust_otca_leaf_layer chart) 0 0
      (rust_otca_path 12 ?u ?v) = rust_otca_leaf_layer chart ?u ?v []"
    using rust_bf_otca_assembled_read[OF small, of "rust_otca_leaf_layer chart" "[]"]
    by (simp only: append_Nil2)
  have X: "nat ((-(2^22) + int ?u * 2048 + 530 + 4194304 - 530) div 2048) = ?u"
    by (simp add: algebra_simps)
  have Y: "nat ((1 - (2^22) + int ?v * 2048 + 104 + 4194303 - 104) div 2048) = ?v"
    by (simp add: algebra_simps)
  show ?thesis
    apply (simp only: bf_otca_marker_def Let_def route fst_conv snd_conv X Y rust_otca_levels_def read)
    using bounds states by (auto simp: rust_otca_leaf_layer_def present)
qed

theorem rust_bf_assembled_registers:
  fixes input :: nat and pixel :: "nat \<Rightarrow> bool"
  assumes byte: "input < 256" and guard: "rust_bf_initial_ram_guard cells"
    and template: "\<And>t. 5694 \<le> t \<Longrightarrow> t \<le> 5725 \<Longrightarrow> pixel t = (t < 5710)"
  defines "reader \<equiv> bf_otca_marker (rust_bf_write_input cells input) pixel"
  shows "rust_bf_read_word reader 3 = Some input"
    and "rust_bf_read_word reader 4 = Some 0"
    and "rust_bf_read_word reader 5 = Some 0"
proof -
  let ?chart = "rust_bf_write_input cells input"
  have emitted: "\<And>x y state p. -376 \<le> x \<Longrightarrow> x < 592 \<Longrightarrow>
    -529 \<le> y \<Longrightarrow> y < 1785 \<Longrightarrow> ?chart (x,y) = Some state \<Longrightarrow>
    state \<in> {6,7} \<Longrightarrow> p = rust_otca_path 12 (nat (x + 376)) (nat (y + 536)) \<Longrightarrow>
    reader (-(2^22) + int (fst (bf_m2_offset p)) * 2048 + 530)
      (1 - (2^22) + int (snd (bf_m2_offset p)) * 2048 + 104) =
      Some (pixel (rust_otca_node state (rust_otca_diagonal ?chart x y)))"
    unfolding reader_def by (rule bf_otca_marker_at; assumption)
  show "rust_bf_read_word reader 3 = Some input"
    by (rule rust_bf_initialized_registers(1)[where cell=reader and pixel=pixel, OF byte guard template emitted])
  show "rust_bf_read_word reader 4 = Some 0"
    by (rule rust_bf_initialized_registers(2)[where cell=reader and pixel=pixel, OF byte guard template emitted])
  show "rust_bf_read_word reader 5 = Some 0"
    by (rule rust_bf_initialized_registers(3)[where cell=reader and pixel=pixel, OF byte guard template emitted])
qed

text \<open>The PC is a separate input premise. This connects the initial
RAM layout to the public projection before any CPU transition.\<close>
theorem rust_bf_assembled_public_read:
  fixes input :: nat and pixel :: "nat \<Rightarrow> bool"
  assumes byte: "input < 256" and guard: "rust_bf_initial_ram_guard cells"
    and template: "\<And>t. 5694 \<le> t \<Longrightarrow> t \<le> 5725 \<Longrightarrow> pixel t = (t < 5710)"
    and supported: "format = BfMacrocell \<or> format = BfBinary"
    and pc: "rust_bf_read_word (bf_otca_marker (rust_bf_write_input cells input) pixel) 0 = Some 0"
  shows "rust_bf_public_read format True 0 (bf_otca_marker (rust_bf_write_input cells input) pixel)
    = Some [0,input,0,0]"
  using rust_bf_assembled_registers[OF byte guard template] supported pc byte
  by (auto simp: rust_bf_public_read_def rust_bf_readout_def)

end
