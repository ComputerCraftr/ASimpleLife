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

text \<open>Two successfully loaded snapshots need not have equal whole boards for
this readout to agree. The following source-coordinate relation requires only
both marker samples at each of the 64 queried register bits. It is a premise
about loaded observations, not a theorem about either snapshot loader.\<close>

definition rust_bf_same_marker ::
  "(int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> (int \<Rightarrow> int \<Rightarrow> bool option) \<Rightarrow> int \<Rightarrow> nat \<Rightarrow> bool" where
  "rust_bf_same_marker left right address i \<longleftrightarrow>
    (let x = rust_bf_read_x + int i * 16 * 2048;
         y = rust_bf_read_y + address * 16 * 2048 in
      left x y = right x y \<and> left (x + 2048) y = right (x + 2048) y)"

lemma rust_bf_read_coordinate_bounds:
  fixes i :: nat and address :: int
  assumes "i < 16" "address \<in> {0,3,4,5}"
  shows "-9223372036854775808 \<le> rust_bf_read_x + int i * 16 * 2048 \<and>
    rust_bf_read_x + int i * 16 * 2048 + 2048 < 9223372036854775808 \<and>
    -9223372036854775808 \<le> rust_bf_read_y + address * 16 * 2048 \<and>
    rust_bf_read_y + address * 16 * 2048 < 9223372036854775808"
  using assms by (auto simp: rust_bf_read_x_def rust_bf_read_y_def; linarith)

lemma rust_bf_same_marker_step:
  assumes "rust_bf_same_marker left right address i"
  shows "rust_bf_marker_step left address i acc = rust_bf_marker_step right address i acc"
  using assms by (auto simp: rust_bf_same_marker_def rust_bf_marker_step_def Let_def split: option.splits)

lemma rust_bf_same_marker_fold:
  assumes "\<And>i. i \<in> set indices \<Longrightarrow> rust_bf_same_marker left right address i"
  shows "foldl (\<lambda>acc i. rust_bf_marker_step left address i acc) initial indices =
    foldl (\<lambda>acc i. rust_bf_marker_step right address i acc) initial indices"
  using assms
proof (induction indices arbitrary: initial)
  case Nil then show ?case by simp
next
  case (Cons i rest)
  have step: "rust_bf_marker_step left address i initial = rust_bf_marker_step right address i initial"
    by (rule rust_bf_same_marker_step) (use Cons.prems in simp)
  show ?case using Cons.IH[of "rust_bf_marker_step left address i initial"] Cons.prems step by simp
qed

lemma rust_bf_same_marker_word:
  assumes "\<And>i. i < 16 \<Longrightarrow> rust_bf_same_marker left right address i"
  shows "rust_bf_read_word left address = rust_bf_read_word right address"
  unfolding rust_bf_read_word_def
  by (rule rust_bf_same_marker_fold) (use assms in auto)

theorem rust_bf_snapshot_receipt_congruence:
  assumes left_format: "left_format = BfMacrocell \<or> left_format = BfBinary"
    and right_format: "right_format = BfMacrocell \<or> right_format = BfBinary"
    and samples: "\<And>address i. address \<in> {0,3,4,5} \<Longrightarrow> i < 16 \<Longrightarrow>
      rust_bf_same_marker left right address i"
  shows "rust_bf_public_receipt left_format True generation left =
    rust_bf_public_receipt right_format True generation right"
proof -
  have words: "rust_bf_read_word left a = rust_bf_read_word right a"
    if "a \<in> {0,3,4,5}" for a
    by (rule rust_bf_same_marker_word) (use samples[OF that] in auto)
  have w0: "rust_bf_read_word left 0 = rust_bf_read_word right 0" by (rule words) simp
  have w3: "rust_bf_read_word left 3 = rust_bf_read_word right 3" by (rule words) simp
  have w4: "rust_bf_read_word left 4 = rust_bf_read_word right 4" by (rule words) simp
  have w5: "rust_bf_read_word left 5 = rust_bf_read_word right 5" by (rule words) simp
  have read: "rust_bf_public_read left_format True generation left =
      rust_bf_public_read right_format True generation right"
    using left_format right_format
    by (cases left_format; cases right_format;
        simp_all add: rust_bf_public_read_def rust_bf_readout_def w0 w3 w4 w5)
  show ?thesis using read by (simp add: rust_bf_public_receipt_def)
qed

end
