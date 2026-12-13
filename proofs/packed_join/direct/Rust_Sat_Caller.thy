theory Rust_Sat_Caller
  imports Rust_Sat_Packed
begin

text \<open>The imported caller models a successful crop as an abstract
materialization function. Arena identity, allocation failure, source word
extraction, the external wide primitives and scheduler liveness are separate
contracts. Cancellation intentionally returns the engine's dead leaf. The
continuation models control after the SAT branch; earlier branches are outside
this theorem.\<close>

theorem rust_sat_caller_dispatch_equality:
  "rust_sat_caller words scalar before after dead materialize =
    rust_sat_caller words True before after dead materialize"
  by (simp add: rust_sat_caller_def rust_sat_dispatch_agrees)

theorem rust_sat_caller_refusal:
  assumes "\<not> before" "rust_sat_scalar_center words 4 = None"
  shows "rust_sat_caller words scalar before after dead materialize = None"
  using assms by (simp add: rust_sat_caller_def rust_sat_dispatch_agrees)

theorem rust_sat_caller_cancel_before:
  "rust_sat_caller words scalar True after dead materialize = Some dead"
  by (simp add: rust_sat_caller_def)

theorem rust_sat_caller_cancel_after:
  assumes "\<not> before" "rust_sat_scalar_center words 4 = Some crop"
  shows "rust_sat_caller words scalar before True dead materialize = Some dead"
  using assms by (simp add: rust_sat_caller_def rust_sat_dispatch_agrees)

theorem rust_sat_caller_center_refines:
  assumes admitted: "children \<in> set sat_parent_cases"
    and exterior: "\<And>p. parent_box p \<Longrightarrow> world p = packed_parent_grid children p"
  shows "\<exists>crop. rust_sat_caller children scalar False False dead materialize = Some (materialize crop) \<and>
    (\<forall>x<8. \<forall>y<8. bit crop (y*8+x) = synchronous_ticks 4 world (int (x+4), int (y+4)))"
proof -
  obtain crop where crop: "rust_sat_dispatch_center children 4 scalar = Some crop"
    and cells: "\<forall>x<8. \<forall>y<8. bit crop (y*8+x) = synchronous_ticks 4 world (int (x+4), int (y+4))"
    using rust_sat_dispatch_center_refines[OF admitted, where ticks=4 and scalar=scalar and world=world] exterior by auto
  show ?thesis using crop cells by (auto simp: rust_sat_caller_def)
qed

theorem rust_sat_caller_guard_refusal:
  "rust_sat_caller_or_continue exponent level population None continuation = continuation"
  by (simp add: rust_sat_caller_or_continue_def split: if_splits)

text \<open>The pointed caller's checked publication suffix models an optional
attempt with the physical result as both packed-key owner and value. This does
not establish weak-cache liveness, admission success, or solver correctness.\<close>
theorem rust_symmetric_publication_guard:
  "fst (rust_symmetric_publication enabled symmetric failed cancelled after result dead pack) =
    (if \<not> failed \<and> \<not> cancelled \<and> enabled \<and> symmetric
     then Some (pack result, result) else None)"
  by (auto simp: rust_symmetric_publication_def split: if_splits)

theorem rust_symmetric_publication_cancellation:
  "snd (rust_symmetric_publication enabled symmetric failed cancelled after result dead pack) =
    (if failed \<or> cancelled \<or> (enabled \<and> symmetric \<and> after)
     then dead else result)"
  by (auto simp: rust_symmetric_publication_def split: if_splits)

end
