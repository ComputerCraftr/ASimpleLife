theory Packed_Join
  imports Packed_Word.Word_Base
begin

unbundle bit_operations_syntax

text \<open>The three Boolean planes of the H1 saturating counter, at one bit.
This is a circuit lemma, not yet an import of the Rust implementation.\<close>

definition add_plane :: "bool \<times> bool \<times> bool \<Rightarrow> bool \<Rightarrow> bool \<times> bool \<times> bool" where
  "add_plane s n = (case s of (a,b,c) \<Rightarrow>
    (let carry = a \<and> n; a' = (a \<noteq> n);
         carry2 = b \<and> carry; b' = (b \<noteq> carry);
         c' = c \<or> carry2
     in (a' \<and> \<not> c', b' \<and> \<not> c', c')))"

definition circuit :: "bool \<Rightarrow> bool list \<Rightarrow> bool" where
  "circuit alive ns = (case foldl add_plane (False, False, False) ns of
    (a,b,c) \<Rightarrow> \<not> c \<and> b \<and> (a \<or> alive))"

definition life_rule :: "bool \<Rightarrow> bool list \<Rightarrow> bool" where
  "life_rule alive ns \<longleftrightarrow>
    length (filter id ns) = 3 \<or> (alive \<and> length (filter id ns) = 2)"

lemma h1_boolean_circuit:
  "circuit alive [n0,n1,n2,n3,n4,n5,n6,n7] =
   life_rule alive [n0,n1,n2,n3,n4,n5,n6,n7]"
  by (cases alive; cases n0; cases n1; cases n2; cases n3; cases n4;
      cases n5; cases n6; cases n7;
      simp add: circuit_def life_rule_def add_plane_def Let_def)

definition add_word :: "64 word \<times> 64 word \<times> 64 word \<Rightarrow> 64 word \<Rightarrow> 64 word \<times> 64 word \<times> 64 word" where
  "add_word s n = (case s of (a,b,c) \<Rightarrow>
    (let carry = a AND n; a' = a XOR n;
         carry2 = b AND carry; b' = b XOR carry;
         c' = c OR carry2
     in (a' AND (NOT c'), b' AND (NOT c'), c')))"

lemma add_word_bit:
  fixes a b c n :: "64 word"
  assumes "i < 64"
  shows "(case add_word (a,b,c) n of (x,y,z) \<Rightarrow> (bit x i, bit y i, bit z i)) =
    add_plane (bit a i, bit b i, bit c i) (bit n i)"
  using assms
  by (auto simp: add_word_def add_plane_def Let_def bit_and_iff bit_or_iff bit_xor_iff bit_not_iff)

definition plane_at :: "nat \<Rightarrow> 64 word \<times> 64 word \<times> 64 word \<Rightarrow> bool \<times> bool \<times> bool" where
  "plane_at i s = (case s of (a,b,c) \<Rightarrow> (bit a i, bit b i, bit c i))"

lemma plane_at_add:
  assumes "i < 64"
  shows "plane_at i (add_word s n) = add_plane (plane_at i s) (bit n i)"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  with assms show ?thesis by (simp add: plane_at_def add_word_bit)
qed

lemma fold_word_bits:
  assumes "i < 64"
  shows "plane_at i (foldl add_word s ns) =
    foldl add_plane (plane_at i s) (map (\<lambda>n. bit n i) ns)"
  using assms
  by (induction ns arbitrary: s) (simp_all add: plane_at_add)

lemma word_result_bit:
  fixes alive :: "64 word"
  assumes "i < 64"
  shows "bit (case s of (a,b,c) \<Rightarrow> (NOT c AND b) AND (a OR alive)) i =
    (case plane_at i s of (a,b,c) \<Rightarrow> \<not> c \<and> b \<and> (a \<or> bit alive i))"
proof -
  obtain a b c where "s = (a,b,c)" by (cases s) auto
  with assms show ?thesis
    by (auto simp: plane_at_def bit_and_iff bit_or_iff bit_not_iff)
qed

lemma word_eight_neighbours:
  fixes alive n0 n1 n2 n3 n4 n5 n6 n7 :: "64 word"
  assumes "i < 64"
  shows "bit (case foldl add_word (0,0,0) [n0,n1,n2,n3,n4,n5,n6,n7] of
      (a,b,c) \<Rightarrow> (NOT c AND b) AND (a OR alive)) i =
    life_rule (bit alive i) (map (\<lambda>n. bit n i) [n0,n1,n2,n3,n4,n5,n6,n7])"
proof -
  note W = word_result_bit[OF assms, where alive=alive and
    s="foldl add_word (0,0,0) [n0,n1,n2,n3,n4,n5,n6,n7]"]
  note F = fold_word_bits[OF assms, where s="(0,0,0)" and
    ns="[n0,n1,n2,n3,n4,n5,n6,n7]"]
  have Z: "plane_at i (0,0,0) = (False,False,False)" by (simp add: plane_at_def)
  note C = h1_boolean_circuit[of "bit alive i" "bit n0 i" "bit n1 i" "bit n2 i"
    "bit n3 i" "bit n4 i" "bit n5 i" "bit n6 i" "bit n7 i"]
  show ?thesis using W F C
    by (simp only: Z list.map circuit_def)
qed

text \<open>One synchronous step observes the original grid at the centre and
all eight neighbours, including diagonal neighbours.  Agreement is local:
the exterior is otherwise completely arbitrary.\<close>

definition neighbourhood :: "(int \<times> int) \<Rightarrow> (int \<times> int) set" where
  "neighbourhood p = (case p of (x,y) \<Rightarrow>
    {(x-1,y-1), (x,y-1), (x+1,y-1), (x-1,y), (x,y),
     (x+1,y), (x-1,y+1), (x,y+1), (x+1,y+1)})"

definition synchronous_step :: "((int \<times> int) \<Rightarrow> bool) \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "synchronous_step g p = (case p of (x,y) \<Rightarrow>
    life_rule (g (x,y)) [g (x-1,y-1), g (x,y-1), g (x+1,y-1),
      g (x-1,y), g (x+1,y), g (x-1,y+1), g (x,y+1), g (x+1,y+1)])"

lemma synchronous_locality:
  assumes "\<And>q. q \<in> neighbourhood p \<Longrightarrow> g q = h q"
  shows "synchronous_step g p = synchronous_step h p"
  using assms
  unfolding synchronous_step_def neighbourhood_def
  by (cases p) (auto simp: algebra_simps)

lemma crop_preserved:
  assumes "\<And>p q. p \<in> crop \<Longrightarrow> q \<in> neighbourhood p \<Longrightarrow> g q = h q"
  shows "\<forall>p \<in> crop. synchronous_step g p = synchronous_step h p"
proof (intro ballI synchronous_locality)
  fix p q
  assume "p \<in> crop" "q \<in> neighbourhood p"
  then show "g q = h q" by (rule assms)
qed

end
