theory Rust_D4_Carrier
  imports Rust_D4_Physical Rust_D4_Math
begin

text \<open>The source checks cover the owner-frame selector, ordinary and
projected carriers, and the guarded phase-two packed-result publication.
Actual occurrence ownership, arena identity, transform implementation,
cache transactions and producer-frame correctness remain assumptions.\<close>

lemma rust_d4_carrier_authoritative_frame:
  "rust_d4_carrier_frame True True frame = rust_d4_inverse_code frame"
  by (simp add: rust_d4_carrier_frame_def)

lemma rust_d4_carrier_fallback_frame:
  "\<not> authoritative \<or> \<not> admitted \<Longrightarrow> rust_d4_carrier_frame authoritative admitted frame = 0"
  by (auto simp: rust_d4_carrier_frame_def)

lemma rust_d4_carrier_publication:
  assumes "transform 0 physical = physical"
  shows "rust_d4_carrier_publish False transform frame physical = Some (transform frame physical, 0)"
  using assms by (auto simp: rust_d4_carrier_publish_def)

lemma rust_d4_carrier_allocation_refusal:
  "rust_d4_carrier_publish True transform frame physical = None"
  by (simp add: rust_d4_carrier_publish_def)

lemma rust_d4_carrier_identity_no_transform:
  "rust_d4_carrier_publish False transform 0 physical = Some (physical, 0)"
  by (simp add: rust_d4_carrier_publish_def)

theorem rust_d4_carrier_life_transport:
  fixes physical owner :: "(int \<times> int) \<Rightarrow> bool"
  assumes "frame < 8"
    and frame: "f = rust_d4_carrier_frame True True frame"
    and relate: "\<And>q. owner (integer_square_map (rust_d4_action f) 15 q) = physical q"
  shows "synchronous_ticks ticks owner (integer_square_map (rust_d4_action f) 15 p) =
    synchronous_ticks ticks physical p"
  by (rule separator_synchronous_ticks_d4[OF relate])

theorem rust_d4_carrier_center_transport:
  fixes physical owner :: "(int \<times> int) \<Rightarrow> bool"
  assumes x: "x < 8" and y: "y < 8" and frame: "frame < 8"
    and relate: "\<And>q. owner (integer_square_map (rust_d4_action (rust_d4_carrier_frame True True frame)) 15 q) = physical q"
  shows "synchronous_ticks ticks owner
       (int (fst (square_map (rust_d4_action (rust_d4_carrier_frame True True frame)) 8 (x,y)) + 4),
        int (snd (square_map (rust_d4_action (rust_d4_carrier_frame True True frame)) 8 (x,y)) + 4)) =
    synchronous_ticks ticks physical (int (x+4),int (y+4))"
  using rust_d4_carrier_life_transport[OF frame refl relate, where ticks=ticks and p="(int (x+4),int (y+4))"]
    separator_center_d4_alignment[OF x y, where s="rust_d4_action (rust_d4_carrier_frame True True frame)"]
  by simp

end
