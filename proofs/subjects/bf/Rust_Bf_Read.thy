theory Rust_Bf_Read
  imports Rust_Import
begin

text \<open>The cell function is supplied and stable. These statements concern the
source-linked readout projection, not a CPU execution or circuit authenticity.\<close>

lemma rust_bf_read_phase_refusal:
  assumes "generation mod rust_bf_read_period \<noteq> 0"
  shows "rust_bf_readout generation cell = None"
  using assms by (simp add: rust_bf_readout_def)

lemma rust_bf_marker_pair_mismatch:
  assumes "cell (rust_bf_read_x + int i * 16 * 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some a"
    "cell (rust_bf_read_x + int i * 16 * 2048 + 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some b" "a \<noteq> b"
  shows "rust_bf_marker_step cell address i (Some value) = None"
  using assms by (simp add: rust_bf_marker_step_def Let_def)

lemma rust_bf_marker_active_low:
  assumes "cell (rust_bf_read_x + int i * 16 * 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some a"
    "cell (rust_bf_read_x + int i * 16 * 2048 + 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some a"
  shows "rust_bf_marker_step cell address i (Some value) =
    Some ((2 * value + (if a then 0 else 1)) mod 65536)"
  using assms by (simp add: rust_bf_marker_step_def Let_def)

lemma rust_bf_readout_validates_markers:
  assumes "rust_bf_readout generation cell = Some [pc,input,output,ready]"
  shows "input \<le> 255" "output \<le> 255" "ready \<le> 1" "pc = 65535 \<Longrightarrow> ready = 1"
  using assms by (auto simp: rust_bf_readout_def split: option.splits prod.splits if_splits)

text \<open>The public loader projection treats successful file opening, header
recognition and snapshot loading as one premise. The supplied cell function
and generation must come from that same successfully loaded session. It does
not prove the implementations of either snapshot loader or DAG cell reads.\<close>

lemma rust_bf_public_refuses_unsupported_format:
  "rust_bf_public_read BfOther loaded generation cell = None"
  by (simp add: rust_bf_public_read_def)

lemma rust_bf_public_refuses_failed_load:
  "rust_bf_public_read format False generation cell = None"
  by (simp add: rust_bf_public_read_def)

lemma rust_bf_public_rejects_wrong_phase:
  assumes "generation mod rust_bf_read_period \<noteq> 0"
  shows "rust_bf_public_read format loaded generation cell = None"
  using assms rust_bf_read_phase_refusal by (simp add: rust_bf_public_read_def)

theorem rust_bf_public_read_preserves_decoder_guards:
  assumes "rust_bf_public_read format loaded generation cell = Some [pc,input,output,ready]"
  shows "format = BfMacrocell \<or> format = BfBinary" "loaded"
    "generation mod rust_bf_read_period = 0"
    "input \<le> 255" "output \<le> 255" "ready \<le> 1"
    "pc = 65535 \<Longrightarrow> ready = 1"
proof -
  show "format = BfMacrocell \<or> format = BfBinary"
    using assms by (cases format; auto simp: rust_bf_public_read_def)
  show "loaded" using assms by (auto simp: rust_bf_public_read_def split: if_splits)
  show "generation mod rust_bf_read_period = 0"
  proof (rule ccontr)
    assume bad: "generation mod rust_bf_read_period \<noteq> 0"
    have "rust_bf_public_read format loaded generation cell = None"
      by (rule rust_bf_public_rejects_wrong_phase[OF bad])
    with assms show False by simp
  qed
  have read: "rust_bf_readout generation cell = Some [pc,input,output,ready]"
    using assms by (auto simp: rust_bf_public_read_def split: if_splits)
  show "input \<le> 255" "output \<le> 255" "ready \<le> 1" "pc = 65535 \<Longrightarrow> ready = 1"
    using rust_bf_readout_validates_markers[OF read] by auto
qed

lemma rust_bf_marker_failure_absorbs:
  "foldl (\<lambda>acc i. rust_bf_marker_step cell address i acc) None bits = None"
  by (induction bits) (simp_all add: rust_bf_marker_step_def)

theorem rust_bf_public_refuses_incomplete_pair:
  fixes i :: nat and address :: int
  assumes register: "address \<in> {0,3,4,5}" and bit: "i < 16"
    and bad: "\<nexists>a. cell (rust_bf_read_x + int i * 16 * 2048)
      (rust_bf_read_y + address * 16 * 2048) = Some a \<and>
      cell (rust_bf_read_x + int i * 16 * 2048 + 2048)
      (rust_bf_read_y + address * 16 * 2048) = Some a"
  shows "rust_bf_public_read format loaded generation cell = None"
proof -
  have member: "i \<in> set [0..<16]" using bit by simp
  obtain xs ys where split: "[0..<16] = xs @ i # ys"
    using split_list[OF member] by blast
  have fail: "\<And>v. rust_bf_marker_step cell address i v = None"
    using bad by (auto simp: rust_bf_marker_step_def Let_def split: option.splits if_splits)
  have word: "rust_bf_read_word cell address = None"
    by (simp only: rust_bf_read_word_def split foldl_append foldl_Cons fail
          rust_bf_marker_failure_absorbs)
  from register word show ?thesis
    by (auto simp: rust_bf_public_read_def rust_bf_readout_def split: option.splits)
qed

text \<open>The imported output expression reports the same decoded words, the
aligned generation and its period quotient, and the equality test on the PC.
This projection captures those values before decimal formatting. It does not
establish snapshot loading, stable cells or that the machine reached HALT.\<close>

theorem rust_bf_public_receipt_exact:
  assumes read: "rust_bf_public_read format loaded generation cell = Some [pc,input,output,ready]"
  shows "rust_bf_public_receipt format loaded generation cell =
    Some (generation, generation div rust_bf_read_period, pc, input, output, ready, pc = 65535)"
    and "pc = 65535 \<Longrightarrow> ready = 1"
  using read rust_bf_public_read_preserves_decoder_guards(7)[OF read]
  by (simp_all add: rust_bf_public_receipt_def)

lemma rust_bf_public_receipt_refusal:
  assumes "rust_bf_public_read format loaded generation cell = None"
  shows "rust_bf_public_receipt format loaded generation cell = None"
  using assms by (simp add: rust_bf_public_receipt_def)

end
