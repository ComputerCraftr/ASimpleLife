theory Rust_Spatial_Jump
  imports Rust_Import H2_Halo
begin

text \<open>The imported guard uses the root level for its 16-level policy and
the discovered node level for its horizon bound. The source checks cover
selection and the same-exponent payload, not the geometric meaning of the
producer's overlap construction or scheduler publication.\<close>

lemma rust_spatial_guard_bound:
  assumes "rust_spatial_eligible feature root_level discovered_level exponent"
  shows feature "root_level \<ge> 16" "exponent \<le> discovered_level - 3"
    "rust_spatial_child_exp exponent = exponent"
  using assms by (auto simp: rust_spatial_eligible_def rust_spatial_child_exp_def)

lemma rust_spatial_guard_horizon:
  assumes "rust_spatial_eligible feature root_level discovered_level exponent"
  shows "(2::nat)^exponent \<le> 2^(discovered_level - 3)"
  by (rule power_increasing[OF rust_spatial_guard_bound(3)[OF assms]]) simp

definition spatial_axis_start :: "int \<Rightarrow> int \<Rightarrow> int" where
  "spatial_axis_start halo x = (if x < 4 * halo then halo else 3 * halo)"

lemma spatial_axis_projection_halo:
  fixes halo x q :: int and ticks :: nat
  assumes "0 \<le> halo" "2 * halo \<le> x" "x < 6 * halo" "int ticks \<le> halo"
    "x - int ticks \<le> q" "q \<le> x + int ticks"
  shows "spatial_axis_start halo x \<le> q" "q < spatial_axis_start halo x + 4 * halo"
  using assms by (auto simp: spatial_axis_start_def split: if_splits) (arith)+

text \<open>A parent has side eight times halo. Either of the two overlapping
half-side children covers the required radius around its output quarter.
The exterior histories may differ arbitrarily outside that child's source
square. This is a mathematical locality theorem, not yet a Rust overlap map.\<close>

theorem rust_spatial_projection_locality:
  fixes halo x y :: int and whole child :: "(int \<times> int) \<Rightarrow> bool"
  assumes "0 \<le> halo" "2 * halo \<le> x" "x < 6 * halo"
    "2 * halo \<le> y" "y < 6 * halo" "int ticks \<le> halo"
    and same: "\<And>q. spatial_axis_start halo x \<le> fst q \<Longrightarrow>
      fst q < spatial_axis_start halo x + 4 * halo \<Longrightarrow>
      spatial_axis_start halo y \<le> snd q \<Longrightarrow>
      snd q < spatial_axis_start halo y + 4 * halo \<Longrightarrow> whole q = child q"
  shows "synchronous_ticks ticks whole (x,y) = synchronous_ticks ticks child (x,y)"
proof (rule h2_ticks_locality)
  fix q assume span: "h2_span ticks (x,y) q"
  have xbounds: "x - int ticks \<le> fst q" "fst q \<le> x + int ticks"
    using span by (simp_all add: h2_span_def)
  have ybounds: "y - int ticks \<le> snd q" "snd q \<le> y + int ticks"
    using span by (simp_all add: h2_span_def)
  have xx: "spatial_axis_start halo x \<le> fst q" "fst q < spatial_axis_start halo x + 4 * halo"
    using spatial_axis_projection_halo[OF assms(1) assms(2) assms(3) assms(6) xbounds] by auto
  have yy: "spatial_axis_start halo y \<le> snd q" "snd q < spatial_axis_start halo y + 4 * halo"
    using spatial_axis_projection_halo[OF assms(1) assms(4) assms(5) assms(6) ybounds] by auto
  show "whole q = child q" by (rule same[OF xx yy])
qed

end
