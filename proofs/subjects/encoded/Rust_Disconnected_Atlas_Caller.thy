theory Rust_Disconnected_Atlas_Caller
  imports Rust_Disconnected_Atlas_Arithmetic
begin

text \<open>The caller model assumes the twelve source marks have already been
admitted. It models only the readout's checked shift, weights, epoch and two
cancellation observations; it does not prove source sampling or lifetime.\<close>

lemma rust_atlas_readout_rejects_invalid:
  assumes "shift \<ge> 12 \<or> prior \<ge> 8 \<or> (\<exists>w\<in>set weights. w \<ge> 8) \<or>
    \<not> epoch_ok \<or> cancel_before \<or> cancel_after"
  shows "rust_atlas_readout marks weights shift prior epoch_ok cancel_before cancel_after reads = None"
  using assms by (auto simp: rust_atlas_readout_def list_ex_iff)

lemma rust_atlas_index_order_and_inverse:
  "list_all (\<lambda>shift. list_all (\<lambda>source.
     rust_atlas_destination (rust_atlas_destination source shift) ((12 - shift) mod 12) = source)
     [0..<12]) [0..<12]"
  by eval

theorem rust_atlas_readout_publishes_ordered_marks:
  fixes marks :: "bool list"
  assumes "shift < 12" "prior < 8" "\<forall>w\<in>set weights. w < 8"
  defines "placed \<equiv> fst (rust_atlas_move marks weights shift)"
    and "carried \<equiv> snd (rust_atlas_move marks weights shift)"
  shows "rust_atlas_readout marks weights shift prior True False False reads =
    Some ((placed, carried),
      (disconnected_trace_spec placed carried False [0..<12] prior,
       disconnected_trace_spec placed carried True [0..<12] prior), reads, 0)"
  using assms
  by (auto simp: rust_atlas_readout_def rust_atlas_trace_matches_chronology
      placed_def carried_def list_ex_iff split: prod.splits)

end
