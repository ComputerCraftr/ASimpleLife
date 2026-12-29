theory Rust_Monge_Reader_Schedule
  imports Rust_Monge_Periodic Rust_Monge_Literal
begin

text \<open>The source-checked periodic caller and the literal sampler read only
this finite chart. Equality of these reads is sufficient to preserve the
sample; no equality outside the chart is required.\<close>

lemma monge_sample_words_agree_on_chart:
  fixes left right :: "nat \<times> nat \<Rightarrow> bool"
  assumes same: "\<And>x y. x < 16 \<Longrightarrow> y < 16 \<Longrightarrow> left (x,y) = right (x,y)"
  shows "rust_faq_sample_words left = rust_faq_sample_words right"
proof -
  have step: "rust_faq_sample_write left words p = rust_faq_sample_write right words p"
    if "p \<in> set rust_faq_sample_points" for words p
  proof -
    obtain x y where xy: "p = (x,y)" by (cases p) simp
    have bounds: "x < 16" "y < 16"
      using that by (auto simp: xy rust_faq_sample_points_def image_iff)
    show ?thesis by (simp add: xy rust_faq_sample_write_def same[OF bounds])
  qed
  have fold: "foldl (rust_faq_sample_write left) words ps = foldl (rust_faq_sample_write right) words ps"
    if "set ps \<subseteq> set rust_faq_sample_points" for ps words
    using that
  proof (induction ps arbitrary: words)
    case Nil
    then show ?case by simp
  next
    case (Cons p ps)
    have member: "p \<in> set rust_faq_sample_points" and rest: "set ps \<subseteq> set rust_faq_sample_points"
      using Cons.prems by auto
    show ?case using Cons.IH[OF rest] step[OF member]
      by simp
  qed
  show ?thesis unfolding rust_faq_sample_words_def by (rule fold) simp
qed

text \<open>The periodic source is selected by the checked session caller.
Given the existing admission, owner-tree, top-prefix and reflection premises,
its scheduled cost is the literal physical-board cost. This establishes the
reader-to-schedule composition. It does not establish those arena premises,
source lifetime, solver budget completion, or cache publication.\<close>

theorem monge_periodic_schedule_matches_owner_cost:
  fixes board :: "nat \<Rightarrow> nat \<Rightarrow> bool" and a b :: "8 word"
  assumes admitted: "rust_monge_prefix_admitted origin_ok level width nw ne sw se vertical"
    and owner_frame: "f < 8"
    and tree: "\<And>x y. board x y = parent_join_read (2^(level - 1)) child nw ne sw se x y"
    and top: "\<And>x y. x < 16 \<Longrightarrow> y < 8 \<Longrightarrow> board x y = parent_two_word_cell w0 w1 x y"
    and mirror: "\<And>x y. level = 5 \<Longrightarrow> vertical \<Longrightarrow> x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> board x y = board x (31-y)"
    and valid: "rust_valid_chart frame seam marks"
    and lane: "i < (if carry then 4 else 32)"
    and tick: "t = 2 \<or> t = 4"
  defines "fast \<equiv> \<lambda>(x,y). rust_monge_framed_bit w0 w1 level f x y"
    and "physical \<equiv> \<lambda>(x,y). case rust_monge_owner_xy level f x y of (u,v) \<Rightarrow> board u v"
  shows "rust_monge_cost (faq_scheduled_observation t 0 (monge_input carry frame fast))
      (faq_scheduled_observation t 1 (monge_input carry frame fast)) a b i =
    literal_marked_weight t frame
      (rust_monge_literal_board carry frame (rust_faq_sample_words physical) i) a b"
proof -
  have reads: "fast (x,y) = physical (x,y)" if "x < 16" "y < 16" for x y
    using monge_framed_prefix_exact[OF admitted owner_frame that tree top mirror]
    by (simp only: fast_def physical_def prod.case)
  have sample: "rust_faq_sample_words fast = rust_faq_sample_words physical"
    by (rule monge_sample_words_agree_on_chart[where left=fast and right=physical, OF reads])
  have cost: "rust_monge_cost (faq_scheduled_observation t 0 (monge_input carry frame fast))
      (faq_scheduled_observation t 1 (monge_input carry frame fast)) a b i =
    literal_marked_weight t frame
      (rust_monge_literal_board carry frame (rust_faq_sample_words fast) i) a b"
    by (rule rust_monge_scheduled_equals_literal[OF valid lane tick])
  show ?thesis using cost sample by simp
qed

end
