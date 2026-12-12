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
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    and second: "cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
  shows "rust_bf_marker_step cell 3 i (Some accumulator) =
    Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)"
proof -
  have bit_bound: "(input div 2^(15-i)) mod 2 < 2" by simp
  have bit: "(input div 2^(15-i)) mod 2 = 0 \<or> (input div 2^(15-i)) mod 2 = 1"
    using bit_bound by arith
  show ?thesis using first second bit rust_bf_ram_coordinates(1,2)[of i] rust_bf_ram_coordinates(3)[of 3]
    by (auto simp: rust_bf_marker_step_def rust_bf_writer_state_def Let_def)
qed

lemma rust_bf_input_bits_certificate:
  "list_all (\<lambda>input. foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536)
     0 [0..<16] = input) [0..<256]"
  by eval

lemma rust_bf_input_bits_reassemble:
  assumes "(input::nat) < 256"
  shows "foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) 0 [0..<16] = input"
  using rust_bf_input_bits_certificate assms by (auto simp: list_all_iff)

lemma rust_bf_ram_marker_fold:
  assumes first: "\<And>i. i \<in> set indices \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    and second: "\<And>i. i \<in> set indices \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
  shows "foldl (\<lambda>acc i. rust_bf_marker_step cell 3 i acc) (Some accumulator) indices =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) accumulator indices)"
  using first second
proof (induction indices arbitrary: accumulator)
  case Nil
  then show ?case by simp
next
  case (Cons i rest)
  have step: "rust_bf_marker_step cell 3 i (Some accumulator) = Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)"
    by (rule rust_bf_ram_paired_marker_step) (use Cons.prems in auto)
  have tail: "foldl (\<lambda>acc i. rust_bf_marker_step cell 3 i acc)
      (Some ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536)) rest =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536)
      ((2 * accumulator + (input div 2^(15-i)) mod 2) mod 65536) rest)"
    by (rule Cons.IH) (use Cons.prems in auto)
  show ?case using step tail by simp
qed

theorem rust_bf_ram_input_writer_reader_agreement:
  assumes "(input::nat) < 256"
    and first: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 0))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
    and second: "\<And>i. i < 16 \<Longrightarrow> cell (rust_bf_chart_world_x (rust_bf_writer_chart_x (int i) 1))
      (rust_bf_chart_world_y (rust_bf_writer_chart_y 3)) = Some (rust_bf_writer_state input i = 6)"
  shows "rust_bf_read_word cell 3 = Some input"
proof -
  have fold: "foldl (\<lambda>acc i. rust_bf_marker_step cell 3 i acc) (Some 0) [0..<16] =
    Some (foldl (\<lambda>acc i. (2 * acc + (input div 2^(15-i)) mod 2) mod 65536) 0 [0..<16])"
    by (rule rust_bf_ram_marker_fold) (use first second in auto)
  show ?thesis using fold rust_bf_input_bits_reassemble[OF assms(1)]
    by (simp add: rust_bf_read_word_def)
qed

end
