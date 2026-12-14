theory H2_Base_Certificate
  imports H2_Factored H2_Halo
begin

lemma h2_base_tile_certificate:
  assumes support: "\<And>p. h2_tile p \<Longrightarrow> g p \<Longrightarrow> h2_hole p"
  shows "h2_certificate {p. h2_tile p} g"
proof (unfold h2_certificate_def, intro allI ext)
  fix exterior p
  have input: "h2_replace {p. h2_tile p} g exterior = h2_world exterior g"
    by (rule ext) (use support in \<open>auto simp: h2_replace_def h2_world_def\<close>)
  have cleared: "h2_clear {p. h2_tile p} exterior = h2_world exterior (\<lambda>_. False)"
    by (rule ext) (auto simp: h2_clear_def h2_world_def)
  show "synchronous_ticks 2 (h2_replace {p. h2_tile p} g exterior) p =
      synchronous_ticks 2 (h2_clear {p. h2_tile p} exterior) p"
    using h2_base_global_two_step[where exterior=exterior and a=g and b="\<lambda>_. False" and p=p]
    by (simp only: input cleared)
qed

end
