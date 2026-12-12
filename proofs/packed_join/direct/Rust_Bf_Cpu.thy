theory Rust_Bf_Cpu
  imports Rust_Import
begin

text \<open>These facts authenticate emitted opcode text and its order. They do not
assume or establish an operational semantics for the physical machine.\<close>

lemma rust_bf_output_opcode:
  "rust_bf_output_ops = [''MNZ 128 B1 4'']"
  by (simp add: rust_bf_output_ops_def)

lemma rust_bf_ready_before_halt:
  "rust_bf_final_ops = [''MNZ 128 1 5'', ''MNZ 128 65534 0'']"
  by (simp add: rust_bf_final_ops_def)

text \<open>The following are arithmetic projections of the source-checked instruction
sequences, conditional on the documented interpretation of the QFTASM ALU.
They do not establish that interpretation for any hardware implementation.\<close>

lemma rust_bf_pointer_offset_bounds:
  "0 \<le> rust_bf_pointer_offset x n \<and> rust_bf_pointer_offset x n < 64"
  unfolding rust_bf_pointer_offset_def by simp

lemma rust_bf_physical_address_bounds:
  "32 \<le> 32 + rust_bf_pointer_offset x n \<and> 32 + rust_bf_pointer_offset x n < 96"
  using rust_bf_pointer_offset_bounds[of x n] by arith

text \<open>A finite certificate connects the four source-checked pointer opcodes
to the specified 16-bit arithmetic operations for every physical tape
address and every normalized displacement. It is a statement about those
operations, not an execution theorem for a QFTASM device.\<close>

lemma rust_bf_pointer_alu_certificate:
  "list_all (\<lambda>x. list_all (\<lambda>d.
      (((of_nat (32 + x) :: 16 word) - 32 + of_nat d)
        AND NOT (65472 :: 16 word)) + 32 =
      of_nat (32 + (x + d) mod 64)) [0..<64]) [0..<64]"
  by eval

lemma rust_bf_pointer_alu_refines:
  assumes "x < 64" "d < 64"
  shows "(((of_nat (32 + x) :: 16 word) - 32 + of_nat d)
        AND NOT (65472 :: 16 word)) + 32 =
      of_nat (32 + (x + d) mod 64)"
  using rust_bf_pointer_alu_certificate assms
  by (simp add: list_all_iff)

lemma rust_bf_cell_alu_certificate:
  "list_all (\<lambda>x. list_all (\<lambda>d.
      (((of_nat x :: 16 word) + of_nat d) AND NOT (65280 :: 16 word)) =
      of_nat ((x + d) mod 256)) [0..<256]) [0..<256]"
  by eval

lemma rust_bf_cell_alu_refines:
  assumes "x < 256" "d < 256"
  shows "(((of_nat x :: 16 word) + of_nat d) AND NOT (65280 :: 16 word)) =
      of_nat ((x + d) mod 256)"
  using rust_bf_cell_alu_certificate assms by (simp add: list_all_iff)

lemma rust_bf_cell_value_bounds:
  "0 \<le> rust_bf_cell_value x n \<and> rust_bf_cell_value x n < 256"
  unfolding rust_bf_cell_value_def by simp

end
