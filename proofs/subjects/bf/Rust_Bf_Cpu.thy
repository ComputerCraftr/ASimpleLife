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


text \<open>The loop projection lists only the six control words. A triple is
the address, resolved MNZ condition and immediate PC operand. The instruction
after each branch is fetched before the write takes effect. Require that it
is a no-op and its address is consecutive, even for a taken branch.\<close>

fun bf_delay_pair :: "(nat \<times> nat \<times> nat) list \<Rightarrow> nat option" where
  "bf_delay_pair [(pc,c,d),(slot,0,0)] =
     (if slot = Suc pc then Some (if c = 0 then pc + 2 else Suc d) else None)"
| "bf_delay_pair _ = None"

theorem rust_bf_loop_dispatch:
  fixes loop_pc body_words cell :: nat
  assumes "0 < loop_pc"
  shows "bf_delay_pair (take 2 (rust_bf_loop_rom loop_pc body_words cell)) = Some (if cell = 0 then loop_pc + 2 else loop_pc + 4)"
    and "bf_delay_pair (take 2 (drop 2 (rust_bf_loop_rom loop_pc body_words cell))) = Some (loop_pc + 4 + body_words + 2)"
    and "bf_delay_pair (drop 4 (rust_bf_loop_rom loop_pc body_words cell)) = Some loop_pc"
  using assms by (simp_all add: rust_bf_loop_rom_def)

theorem rust_bf_loop_rom_bounds:
  assumes "0 < loop_pc" "loop_pc + 4 + body_words < 4094"
  shows "\<forall>(pc,c,d) \<in> set (rust_bf_loop_rom loop_pc body_words cell).
            pc < 4096 \<and> d < 4096"
  using assms by (simp add: rust_bf_loop_rom_def; arith)

text \<open>A body judgement records its cost in instruction/delay-slot
  pairs, excluding the enclosing loop's own control pairs. The next
  test reads the cell of the returned state, including any pointer move.
  Only terminating derivations have such a judgement.\<close>

inductive bf_while_run ::
  "('s \<Rightarrow> nat) \<Rightarrow> ('s \<Rightarrow> nat \<Rightarrow> 's \<Rightarrow> bool) \<Rightarrow>
   's \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> 's \<Rightarrow> bool"
  for cell body where
  stopped: "cell s = 0 \<Longrightarrow> bf_while_run cell body s 0 0 s"
| more: "cell s \<noteq> 0 \<Longrightarrow> body s k t \<Longrightarrow> bf_while_run cell body t n m u \<Longrightarrow>
         bf_while_run cell body s (Suc n) (k+m) u"

text \<open>The fetched pairs are the actual three projections of the imported
  loop ROM, interleaved with a separate body. A machine step consumes a
  branch together with its padding. Body correctness is a premise, which
  may itself be discharged by a nested loop. No assumption of a fixed
  execution time for different calls of the same body is needed.\<close>

theorem rust_bf_loop_execution:
  fixes cell :: "'s \<Rightarrow> nat"
    and step :: "nat \<times> 's \<Rightarrow> nat \<times> 's \<Rightarrow> bool"
    and fetch :: "nat \<Rightarrow> 's \<Rightarrow> (nat \<times> nat \<times> nat) list"
  assumes start: "0 < pc" and fits: "pc + 4 + size_body < 4094"
    and header: "\<And>s. fetch pc s = take 2 (rust_bf_loop_rom pc size_body (cell s))"
    and exit_pair: "\<And>s. fetch (pc+2) s = take 2 (drop 2 (rust_bf_loop_rom pc size_body (cell s)))"
    and back_pair: "\<And>s. fetch (pc+4+size_body) s = drop 4 (rust_bf_loop_rom pc size_body (cell s))"
    and branch: "\<And>p s q. p \<in> {pc,pc+2,pc+4+size_body} \<Longrightarrow> bf_delay_pair (fetch p s) = Some q \<Longrightarrow> step (p,s) (q,s)"
    and body_refines: "\<And>s k t. body s k t \<Longrightarrow> (step ^^ k) (pc+4,s) (pc+4+size_body,t)"
    and source_run: "bf_while_run cell body s n m u"
  shows "(step ^^ (m + 2 * Suc n)) (pc,s) (pc+4+size_body+2,u)"
    and "pc+4+size_body+2 < 4096"
proof -
  show "pc+4+size_body+2 < 4096" using fits by arith
  from source_run show "(step ^^ (m + 2 * Suc n)) (pc,s) (pc+4+size_body+2,u)"
  proof induction
    case (stopped s)
    have entry_test: "step (pc,s) (pc+2,s)"
      by (rule branch; simp add: header rust_bf_loop_dispatch(1)[OF start] stopped.hyps)
    have leave: "step (pc+2,s) (pc+4+size_body+2,s)"
      by (rule branch, simp, simp only: exit_pair rust_bf_loop_dispatch(2)[OF start])
    have two: "(step ^^ Suc (Suc 0)) (pc,s) (pc+4+size_body+2,s)"
      by (rule relpowp_Suc_I[where y="(pc+2,s)"], rule relpowp_Suc_I[where y="(pc,s)"], rule relpowp_0_I, rule entry_test, rule leave)
    show ?case using two by simp
  next
    case (more s k t n m u)
    have entry_test: "step (pc,s) (pc+4,s)"
      by (rule branch; simp add: header rust_bf_loop_dispatch(1)[OF start] more.hyps(1))
    have jump: "step (pc+4+size_body,t) (pc,t)"
      by (rule branch, simp, simp only: back_pair rust_bf_loop_dispatch(3)[OF start])
    have iteration: "(step ^^ Suc (Suc k)) (pc,s) (pc,t)"
      by (rule relpowp_Suc_I[where y="(pc+4+size_body,t)"],
          rule relpowp_Suc_I2[where y="(pc+4,s)"], rule entry_test,
          rule body_refines[OF more.hyps(2)], rule jump)
    have cost: "k + m + 2 * Suc (Suc n) = Suc (Suc k) + (m + 2 * Suc n)" by arith
    show ?case unfolding cost relpowp_add[where P=step and m="Suc (Suc k)" and n="m + 2 * Suc n"]
      using iteration more.IH by blast
  qed
qed

end
