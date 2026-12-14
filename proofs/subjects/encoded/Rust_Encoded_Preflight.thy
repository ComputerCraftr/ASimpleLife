theory Rust_Encoded_Preflight
  imports Rust_Encoded_Dispatch
begin

text \<open>The legacy identity-branch projection checks necessary conditions from its
source authenticator. The general physical-seam preflight is checked separately;
these facts do not assert rejection of nonidentity seams by the dispatcher.
The fixed-sector lemma below is for the shortcut's modulus-eight projection;
the scalar caller's general modulus still requires its source guard.\<close>

lemma rust_encoded_preflight_fixed_admission_refusal:
  assumes "rust_encoded_preflight_refuses seam prior 8"
  shows "rust_encoded_bounded_admission words seam prior f g = None"
    and "rust_encoded_sector_admission words seam prior f g = None"
  using assms by (auto simp: rust_encoded_preflight_refuses_def
      rust_encoded_bounded_admission_def rust_encoded_sector_admission_def)

lemma rust_encoded_preflight_scalar_admission_refusal:
  assumes "rust_encoded_preflight_refuses seam prior modulus"
  shows "rust_encoded_scalar_admission seam prior modulus mixed power_ok bad_chart bad_observer source = None"
  using assms by (auto simp: rust_encoded_preflight_refuses_def rust_encoded_scalar_admission_def)

lemma rust_encoded_preflight_preserves_dispatch:
  assumes "rust_encoded_preflight_refuses seam prior modulus \<Longrightarrow> selected = None"
  shows "(if rust_encoded_preflight_refuses seam prior modulus then None else
      rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected) =
    rust_encoded_dispatch enabled sector limit level before epoch epoch' after selected"
  using assms by (auto simp: rust_encoded_dispatch_def split: option.splits)

lemma rust_encoded_preflight_scalar_dispatch:
  "(if rust_encoded_preflight_refuses seam prior modulus then None else
      rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_scalar_admission seam prior modulus mixed power_ok bad_chart bad_observer source)) =
    rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_scalar_admission seam prior modulus mixed power_ok bad_chart bad_observer source)"
  by (rule rust_encoded_preflight_preserves_dispatch)
     (use rust_encoded_preflight_scalar_admission_refusal in blast)

lemma rust_encoded_preflight_fixed_sector_dispatch:
  "(if rust_encoded_preflight_refuses seam prior 8 then None else
      rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_sector_admission words seam prior f g)) =
    rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_sector_admission words seam prior f g)"
  by (rule rust_encoded_preflight_preserves_dispatch)
     (use rust_encoded_preflight_fixed_admission_refusal(2) in blast)

lemma rust_encoded_preflight_fixed_direct_dispatch:
  "(if rust_encoded_preflight_refuses seam prior 8 then None else
      rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_bounded_admission words seam prior f g)) =
    rust_encoded_dispatch enabled sector limit level before epoch epoch' after
        (rust_encoded_bounded_admission words seam prior f g)"
  by (rule rust_encoded_preflight_preserves_dispatch)
     (use rust_encoded_preflight_fixed_admission_refusal(1) in blast)

end
