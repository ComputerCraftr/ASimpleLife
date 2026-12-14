theory Rust_D4_Task_Frame
  imports Rust_D4_Physical Rust_D4_Math
begin

text \<open>These results describe the source-checked entry and adapter projection.
The producer must actually compute the result in the recorded physical frame;
node liveness, exact cache key identity, and the implementation of the
fallback transform remain separate obligations.\<close>

lemma rust_task_frame_single_identity:
  "rust_task_frame_single True admitted packed fallback = (packed,0)"
  by (simp add: rust_task_frame_single_def)

lemma rust_task_frame_single_legacy:
  "rust_task_frame_single False admitted packed fallback = (if admitted then fallback else (packed,0))"
  by (simp add: rust_task_frame_single_def)

lemma rust_task_frame_phase_identity:
  "rust_task_frame_phase True admitted (packed,0) fallback = (packed,0)"
  by (simp add: rust_task_frame_phase_def)

lemma rust_task_frame_phase_nonidentity_fallback:
  assumes "frame \<noteq> 0" "\<not> enabled"
  shows "rust_task_frame_phase enabled admitted (packed,frame) fallback = (if admitted then fallback else (packed,frame))"
  using assms by (simp add: rust_task_frame_phase_def)

lemma rust_task_frame_phase_framed:
  "rust_task_frame_phase True True input fallback = input"
  by (simp add: rust_task_frame_phase_def)

lemma rust_task_frame_framed_adapter:
  assumes "frame < 8" "requested < 8"
  shows "rust_task_frame_adapter (rust_d4_inverse_code frame) requested =
    rust_d4_composition_table ! frame ! requested"
proof -
  have cases: "frame = 0 \<or> frame = 1 \<or> frame = 2 \<or> frame = 3 \<or>
      frame = 4 \<or> frame = 5 \<or> frame = 6 \<or> frame = 7"
    using assms by arith
  show ?thesis using cases
    by (auto simp: rust_task_frame_adapter_def rust_d4_inverse_code_def)
qed

lemma rust_task_frame_identity_adapter:
  assumes "requested < 8"
  shows "rust_task_frame_adapter 0 requested = requested"
proof -
  have "requested=0 \<or> requested=1 \<or> requested=2 \<or> requested=3 \<or> requested=4 \<or> requested=5 \<or> requested=6 \<or> requested=7"
    using assms by arith
  then show ?thesis by (auto simp: rust_task_frame_adapter_def rust_d4_inverse_code_def rust_d4_composition_table_def)
qed

theorem rust_task_frame_physical_transport:
  assumes "requested < 8"
    "\<And>q. moved_world (integer_square_map (rust_d4_action requested) side q) = task_world q"
  shows "synchronous_ticks ticks moved_world
    (integer_square_map (rust_d4_action (rust_task_frame_adapter 0 requested)) side p) =
    synchronous_ticks ticks task_world p"
  unfolding rust_task_frame_identity_adapter[OF assms(1)]
  by (rule separator_synchronous_ticks_d4[where s="rust_d4_action requested" and l=side
        and world=task_world and moved_world=moved_world and p=p and ticks=ticks])
     (rule assms(2))

end
