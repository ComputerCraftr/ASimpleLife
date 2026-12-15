theory Rust_Parent_Extinction_Geometry
  imports Rust_Import
begin

text \<open>The two geometries below are extracted from the Rust level match.
These finite checks establish the shared-port incidence and the two joint
receiver groups. They do not by themselves establish that the Rust traversal
constructs the factors, or that a scheduler publication is valid.\<close>

definition parent_neighbor :: "(nat \<times> nat) \<Rightarrow> (nat \<times> nat) \<Rightarrow> bool" where
  "parent_neighbor p q \<longleftrightarrow>
    fst p \<le> fst q + 1 \<and> fst q \<le> fst p + 1 \<and>
    snd p \<le> snd q + 1 \<and> snd q \<le> snd p + 1 \<and> p \<noteq> q"

definition parent_port_mask :: "(nat \<times> nat) list \<Rightarrow> (nat \<times> nat) \<Rightarrow> nat" where
  "parent_port_mask ports q =
    (\<Sum>i<4. if parent_neighbor (ports ! i) q then 2 ^ i else 0)"

definition parent_incidence :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list \<Rightarrow> ((nat \<times> nat) \<times> nat) list" where
  "parent_incidence first upper_bound ports =
    concat (map (\<lambda>y. map (\<lambda>x. ((x,y), parent_port_mask ports (x,y))) [first..<upper_bound]) [first..<upper_bound])"

definition parent_nonzero_incidence :: "nat \<Rightarrow> nat \<Rightarrow> (nat \<times> nat) list \<Rightarrow> ((nat \<times> nat) \<times> nat) list" where
  "parent_nonzero_incidence first upper_bound ports = filter (\<lambda>p. snd p \<noteq> 0) (parent_incidence first upper_bound ports)"

theorem parent_level4_exact_shared_port_incidence:
  "(case rust_extinction_level4 of (first,upper_bound,middle,ports) \<Rightarrow>
     middle = 8 \<and> parent_nonzero_incidence first upper_bound ports =
       [((6,4),1),((7,4),3),((8,4),3),((9,4),2),((4,11),4),((11,11),8)])"
  by eval

theorem parent_level5_exact_shared_port_incidence:
  "(case rust_extinction_level5 of (first,upper_bound,middle,ports) \<Rightarrow>
     middle = 16 \<and> parent_nonzero_incidence first upper_bound ports =
       [((14,8),1),((15,8),3),((16,8),3),((17,8),2),((8,23),4),((23,23),8)])"
  by eval


text \<open>The bit reader assumes the two words are the authenticated canonical
128-bit prefix. This arithmetic check does not establish that arena invariant.\<close>

theorem parent_spread_matches_bitwise_reader:
  "\<forall>x \<in> set [0..<8].
     rust_parent_spread x = ((x AND 1) OR ((x AND 2) * 2) OR ((x AND 4) * 4))"
  by eval

theorem parent_morton_offset_disjoint_and_bounded:
  "\<forall>x \<in> set [0..<8]. \<forall>y \<in> set [0..<8].
     (rust_parent_spread x OR (2 * rust_parent_spread y)) =
       rust_parent_spread x + 2 * rust_parent_spread y \<and>
     rust_parent_spread x + 2 * rust_parent_spread y \<le> 63"
  by eval


text \<open>The lowered lookup describes successful, un-cancelled traversal;
a cancelled or exhausted meter returns None before this result and therefore
requires the exact fallback.\<close>

lemma parent_port_lookup_found:
  assumes "rust_parent_find_port ports position = Some i"
  shows "i < length ports \<and> ports ! i = position"
  using assms proof (induction ports arbitrary: i)
  case Nil
  then show ?case by simp
next
  case (Cons p ps)
  then show ?case by (cases "rust_parent_find_port ps position") (auto split: if_splits)
qed

lemma parent_port_lookup_absent:
  "rust_parent_find_port ports position = None \<longleftrightarrow> position \<notin> set ports"
  by (induction ports) (auto split: if_splits option.splits)

lemma parent_receiver_is_life_rule:
  "rust_parent_receiver_live n alive \<longleftrightarrow>
    n = 3 \<or> (n = 2 \<and> alive)"
  by (simp add: rust_parent_receiver_live_def)


lemma parent_receiver_refuses_fixed_live:
  "rust_parent_receiver_live fixed center \<Longrightarrow>
    rust_parent_receiver_classify 0 fixed center = ParentRefused"
  by (simp add: rust_parent_receiver_classify_def)

lemma parent_receiver_refuses_unsupported_mask:
  "3 < shared \<Longrightarrow> shared \<noteq> 4 \<Longrightarrow> shared \<noteq> 8 \<Longrightarrow>
    rust_parent_receiver_classify shared fixed center = ParentRefused"
  by (simp add: rust_parent_receiver_classify_def)

theorem parent_joint_assignment_count_bounded:
  "\<forall>shared \<in> set [1..<4]. \<forall>bits \<in> set [0..<4].
     (\<Sum>i<2. if bit shared i \<and> bit bits i then 1 else 0) \<le> (2::nat)"
  by eval

end
