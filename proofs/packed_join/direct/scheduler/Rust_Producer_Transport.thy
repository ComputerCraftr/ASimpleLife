theory Rust_Producer_Transport
  imports Rust_Separator_Center Producer_Arbitration
begin

text \<open>
The following is an abstract contract, not a model of the Rust scheduler.
The admitted producer set, completed value, action identity and frame must be
established by the implementation.  In particular, this theory does not
assert that scheduler admission, publication, notification, cancellation or
GC exclusion implement these premises, or that any producer eventually runs.
\<close>

definition certified_separator_action ::
  "nat \<Rightarrow> nat \<Rightarrow> symmetry \<Rightarrow> 64 word list \<Rightarrow> 64 word list \<Rightarrow> bool" where
  "certified_separator_action level ticks action producer consumer \<longleftrightarrow>
    level = 4 \<and> (ticks = 1 \<or> ticks = 2) \<and>
    rust_parent_frame action producer consumer"

text \<open>
A function-valued completion table models one immutable published result per
producer.  The singleton premise is explicit: the theorem does not derive
scheduler arbitration from the identity of a cache key.  The 8 by 8 result is
the level-3 centered crop of a level-4 input.  The frame is an exact D4 action,
not equality of fingerprints or an unproved Interface8 class equivalence.
\<close>

theorem authoritative_producer_sound_transport:
  fixes admitted :: "'producer set" and completed :: "'producer \<Rightarrow> 64 word option"
    and produced :: "64 word"
  assumes owner: "owner \<in> admitted"
    and unique_owner: "\<And>p. p \<in> admitted \<Longrightarrow> p = owner"
    and published: "completed owner = Some produced"
    and computation: "rust_separator_center producer (of_nat ticks) = Some produced"
    and certified: "certified_separator_action level ticks action producer consumer"
  shows "(\<exists>!p. p \<in> admitted \<and> completed p = Some produced) \<and>
    (\<exists>!transported. rust_separator_center consumer (of_nat ticks) = Some transported \<and>
      (\<forall>x<8. \<forall>y<8.
        bit transported (snd (square_map action 8 (x,y)) * 8 +
          fst (square_map action 8 (x,y))) = bit produced (y * 8 + x)))"
proof -
  have frame: "rust_parent_frame action producer consumer"
    and ticks: "ticks = 1 \<or> ticks = 2"
    using certified by (auto simp: certified_separator_action_def)
  have unique: "\<exists>!p. p \<in> admitted \<and> completed p = Some produced"
  proof (rule ex1I[of _ owner])
    show "owner \<in> admitted \<and> completed owner = Some produced"
      using owner published by simp
  next
    fix other
    assume "other \<in> admitted \<and> completed other = Some produced"
    then show "other = owner" by (simp add: unique_owner)
  qed
  obtain left right where results:
    "rust_separator_center producer (of_nat ticks) = Some left"
    "rust_separator_center consumer (of_nat ticks) = Some right"
    "\<forall>x<8. \<forall>y<8.
      bit right (snd (square_map action 8 (x,y)) * 8 +
        fst (square_map action 8 (x,y))) = bit left (y * 8 + x)"
    using rust_separator_center_d4_transport[OF frame ticks] by blast
  have equal: "left = produced" using computation results(1) by simp
  have transported: "\<exists>!result. rust_separator_center consumer (of_nat ticks) = Some result \<and>
      (\<forall>x<8. \<forall>y<8.
        bit result (snd (square_map action 8 (x,y)) * 8 +
          fst (square_map action 8 (x,y))) = bit produced (y * 8 + x))"
  proof (rule ex1I[of _ right])
    show "rust_separator_center consumer (of_nat ticks) = Some right \<and>
      (\<forall>x<8. \<forall>y<8.
        bit right (snd (square_map action 8 (x,y)) * 8 +
          fst (square_map action 8 (x,y))) = bit produced (y * 8 + x))"
      using results(2,3) equal by simp
  next
    fix other
    assume "rust_separator_center consumer (of_nat ticks) = Some other \<and>
      (\<forall>x<8. \<forall>y<8.
        bit other (snd (square_map action 8 (x,y)) * 8 +
          fst (square_map action 8 (x,y))) = bit produced (y * 8 + x))"
    then show "other = right" using results(2) by simp
  qed
  show ?thesis using unique transported by blast
qed

end
