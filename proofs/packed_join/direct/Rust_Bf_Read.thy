theory Rust_Bf_Read
  imports Rust_Import
begin

text ‹The cell function is supplied and stable. These statements concern the
source-linked readout projection, not a CPU execution or circuit authenticity.›

lemma rust_bf_read_phase_refusal:
  assumes "generation mod rust_bf_read_period ≠ 0"
  shows "rust_bf_readout generation cell = None"
  using assms by (simp add: rust_bf_readout_def)

lemma rust_bf_marker_pair_mismatch:
  assumes "cell (rust_bf_read_x + int i * 16 * 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some a"
    "cell (rust_bf_read_x + int i * 16 * 2048 + 2048)
       (rust_bf_read_y + address * 16 * 2048) = Some b" "a ≠ b"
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
  shows "input ≤ 255" "output ≤ 255" "ready ≤ 1" "pc = 65535 ⟹ ready = 1"
  using assms by (auto simp: rust_bf_readout_def split: option.splits prod.splits if_splits)

end
