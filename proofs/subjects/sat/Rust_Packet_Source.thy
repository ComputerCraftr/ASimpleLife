theory Rust_Packet_Source
  imports Rust_Import Packed_Join.Packed_Join
begin

text \<open>The port lists below are emitted from the checked Rust constants. The
importer also checks the paired-source guard, row-major coordinates, all
nine inputs built by the Rust source constructor, and the unary/joint readout
loops. These lemmas establish the physical one-tick factor, port incidence,
and input projections. Connecting the checked verifier to publication and
frame/epoch ownership remains a separate obligation.\<close>

definition packet_source_cell :: "64 word \<Rightarrow> nat list \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> bool" where
  "packet_source_cell word ports assignment index =
    (if index \<in> set ports then bit assignment (length (takeWhile (\<lambda>i. i \<noteq> index) ports)) else bit word index)"

definition packet_world :: "64 word \<Rightarrow> nat list \<Rightarrow> 8 word \<Rightarrow> (int \<times> int) \<Rightarrow> bool" where
  "packet_world word ports assignment p =
    (case p of (x,y) \<Rightarrow> packet_source_cell word ports assignment (8 * nat y + nat x))"

definition packet_input_indices :: "nat \<Rightarrow> nat list" where
  "packet_input_indices receiver =
    (let x = receiver mod 4 + 2; y = receiver div 4 + 2 in
      [8*(y-1)+(x-1), 8*(y-1)+x, 8*(y-1)+(x+1),
       8*y+(x-1), 8*y+x, 8*y+(x+1),
       8*(y+1)+(x-1), 8*(y+1)+x, 8*(y+1)+(x+1)])"

definition packet_source_factor :: "64 word \<Rightarrow> nat list \<Rightarrow> 8 word \<Rightarrow> nat \<Rightarrow> bool" where
  "packet_source_factor word ports assignment receiver =
    (let x = receiver mod 4 + 2; y = receiver div 4 + 2;
         get = packet_source_cell word ports assignment in
      life_rule (get (8*y+x))
        [get (8*(y-1)+(x-1)), get (8*(y-1)+x), get (8*(y-1)+(x+1)),
         get (8*y+(x-1)), get (8*y+(x+1)),
         get (8*(y+1)+(x-1)), get (8*(y+1)+x), get (8*(y+1)+(x+1))])"

lemma packet_actual_source_cell:
  assumes "\<And>p. p \<in> set ports \<Longrightarrow> bit word p = bit assignment (length (takeWhile (\<lambda>i. i \<noteq> p) ports))"
  shows "packet_source_cell word ports assignment i = bit word i"
  using assms by (auto simp: packet_source_cell_def)

lemma packet_factor_is_synchronous_life:
  assumes "receiver < 16"
  shows "packet_source_factor word ports assignment receiver =
    synchronous_step (packet_world word ports assignment)
      (int (receiver mod 4 + 2), int (receiver div 4 + 2))"
proof -
  have cases: "receiver = 0 \<or> receiver = 1 \<or> receiver = 2 \<or> receiver = 3 \<or> receiver = 4 \<or> receiver = 5 \<or> receiver = 6 \<or> receiver = 7 \<or> receiver = 8 \<or> receiver = 9 \<or> receiver = 10 \<or> receiver = 11 \<or> receiver = 12 \<or> receiver = 13 \<or> receiver = 14 \<or> receiver = 15" using assms by arith
  from cases show ?thesis
    by (elim disjE; simp add: packet_source_factor_def packet_world_def synchronous_step_def Let_def)
qed

lemma packet_independent_port_incidence:
  "map (\<lambda>r. filter (\<lambda>p. p \<in> set (packet_input_indices r)) rust_packet_independent_ports) [0..<16] =
    [[9], [], [], [14], [], [], [], [], [], [], [], [], [49], [], [], [54]]"
  by eval

lemma packet_correlated_port_incidence:
  "map (\<lambda>r. filter (\<lambda>p. p \<in> set (packet_input_indices r)) rust_packet_correlated_ports) [0..<16] =
    [[9,10], [10], [], [], [], [], [], [], [], [], [], [], [49], [], [], [54]]"
  by eval

text \<open>The following bounded projections retain exactly the shared inputs
that can reach each receiver. They express the readout domains used by the
checked Rust unary and joint-output loops. They do not assert scheduler or
frame correctness.\<close>

definition packet_independent_projection :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packet_independent_projection r a =
    (if r = 0 then a mod 2
     else if r = 3 then (a div 2 mod 2) * 2
     else if r = 12 then (a div 4 mod 2) * 4
     else if r = 15 then (a div 8 mod 2) * 8 else 0)"

definition packet_correlated_projection :: "nat \<Rightarrow> nat \<Rightarrow> nat" where
  "packet_correlated_projection r a =
    (if r = 0 \<or> r = 1 then a mod 4
     else if r = 12 then (a div 4 mod 2) * 4
     else if r = 15 then (a div 8 mod 2) * 8 else 0)"

definition packet_projection_preserves :: "nat list \<Rightarrow> (nat \<Rightarrow> nat \<Rightarrow> nat) \<Rightarrow> bool" where
  "packet_projection_preserves ports proj =
    (\<forall>r \<in> set [0..<16]. \<forall>a \<in> set [0..<16].
      map (packet_source_cell 0 ports (of_nat a)) (packet_input_indices r) =
      map (packet_source_cell 0 ports (of_nat (proj r a))) (packet_input_indices r))"

lemma packet_projection_general:
  assumes checked: "packet_projection_preserves ports proj"
      and r: "r < 16" and a: "a < 16"
  shows "packet_source_factor word ports (of_nat a) r =
    packet_source_factor word ports (of_nat (proj r a)) r"
proof -
  have rr: "r \<in> set [0..<16]" using r by simp
  have aa: "a \<in> set [0..<16]" using a by simp
  have on_zero: "map (packet_source_cell 0 ports (of_nat a)) (packet_input_indices r) =
       map (packet_source_cell 0 ports (of_nat (proj r a))) (packet_input_indices r)"
    using checked[unfolded packet_projection_preserves_def] rr aa by blast
  have same: "\<And>i. i \<in> set (packet_input_indices r) \<Longrightarrow>
     packet_source_cell word ports (of_nat a) i =
     packet_source_cell word ports (of_nat (proj r a)) i"
    using on_zero by (auto simp: map_eq_conv packet_source_cell_def split: if_splits)
  show ?thesis
    by (simp add: packet_source_factor_def Let_def same packet_input_indices_def)
qed

lemma packet_independent_factor_projection:
  assumes "r < 16" "a < 16"
  shows "packet_source_factor word rust_packet_independent_ports (of_nat a) r =
    packet_source_factor word rust_packet_independent_ports
      (of_nat (packet_independent_projection r a)) r"
  by (rule packet_projection_general[OF _ assms]; eval)

lemma packet_correlated_factor_projection:
  assumes "r < 16" "a < 16"
  shows "packet_source_factor word rust_packet_correlated_ports (of_nat a) r =
    packet_source_factor word rust_packet_correlated_ports
      (of_nat (packet_correlated_projection r a)) r"
  by (rule packet_projection_general[OF _ assms]; eval)

definition packet_independent_domain :: "nat \<Rightarrow> nat list" where
  "packet_independent_domain r =
    (if r = 0 then [0,1] else if r = 3 then [0,2]
     else if r = 12 then [0,4] else if r = 15 then [0,8] else [0])"

definition packet_correlated_domain :: "nat \<Rightarrow> nat list" where
  "packet_correlated_domain r =
    (if r = 0 \<or> r = 1 then [0,1,2,3]
     else if r = 12 then [0,4] else if r = 15 then [0,8] else [0])"

definition packet_factor_agreement :: "nat list \<Rightarrow> (nat \<Rightarrow> nat list) \<Rightarrow> 64 word \<Rightarrow> 64 word \<Rightarrow> bool" where
  "packet_factor_agreement ports domain left right \<longleftrightarrow>
    (\<forall>r<16. \<forall>a\<in>set (domain r).
      packet_source_factor left ports (of_nat a) r =
      packet_source_factor right ports (of_nat a) r)"

lemma packet_independent_projection_in_domain:
  assumes "r < 16" "a < 16"
  shows "packet_independent_projection r a \<in> set (packet_independent_domain r)"
proof -
  have finite: "\<forall>i \<in> set [0..<16]. \<forall>j \<in> set [0..<16].
      packet_independent_projection i j \<in> set (packet_independent_domain i)" by eval
  have rr: "r \<in> set [0..<16]" and aa: "a \<in> set [0..<16]" using assms by simp_all
  show ?thesis by (rule bspec[OF bspec[OF finite rr] aa])
qed

lemma packet_correlated_projection_in_domain:
  assumes "r < 16" "a < 16"
  shows "packet_correlated_projection r a \<in> set (packet_correlated_domain r)"
proof -
  have finite: "\<forall>i \<in> set [0..<16]. \<forall>j \<in> set [0..<16].
      packet_correlated_projection i j \<in> set (packet_correlated_domain i)" by eval
  have rr: "r \<in> set [0..<16]" and aa: "a \<in> set [0..<16]" using assms by simp_all
  show ?thesis by (rule bspec[OF bspec[OF finite rr] aa])
qed

lemma packet_independent_agreement_covers_crop:
  assumes "r < 16" "a < 16"
    "packet_factor_agreement rust_packet_independent_ports packet_independent_domain left right"
  shows "packet_source_factor left rust_packet_independent_ports (of_nat a) r =
    packet_source_factor right rust_packet_independent_ports (of_nat a) r"
proof -
  have obs: "packet_source_factor left rust_packet_independent_ports (of_nat (packet_independent_projection r a)) r =
      packet_source_factor right rust_packet_independent_ports (of_nat (packet_independent_projection r a)) r"
    using assms(3)[unfolded packet_factor_agreement_def, rule_format, OF assms(1)
      packet_independent_projection_in_domain[OF assms(1,2)]] .
  show ?thesis using obs by (simp only: packet_independent_factor_projection[OF assms(1,2)])
qed

lemma packet_correlated_agreement_covers_crop:
  assumes "r < 16" "a < 16"
    "packet_factor_agreement rust_packet_correlated_ports packet_correlated_domain left right"
  shows "packet_source_factor left rust_packet_correlated_ports (of_nat a) r =
    packet_source_factor right rust_packet_correlated_ports (of_nat a) r"
proof -
  have obs: "packet_source_factor left rust_packet_correlated_ports (of_nat (packet_correlated_projection r a)) r =
      packet_source_factor right rust_packet_correlated_ports (of_nat (packet_correlated_projection r a)) r"
    using assms(3)[unfolded packet_factor_agreement_def, rule_format, OF assms(1)
      packet_correlated_projection_in_domain[OF assms(1,2)]] .
  show ?thesis using obs by (simp only: packet_correlated_factor_projection[OF assms(1,2)])
qed

lemma packet_independent_agreement_implies_life:
  assumes "r < 16" "a < 16"
    "packet_factor_agreement rust_packet_independent_ports packet_independent_domain left right"
  shows "synchronous_step (packet_world left rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_independent_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_independent_agreement_covers_crop[OF assms]
    by (simp only: packet_factor_is_synchronous_life[OF assms(1)])

lemma packet_correlated_agreement_implies_life:
  assumes "r < 16" "a < 16"
    "packet_factor_agreement rust_packet_correlated_ports packet_correlated_domain left right"
  shows "synchronous_step (packet_world left rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2)) =
    synchronous_step (packet_world right rust_packet_correlated_ports (of_nat a))
      (int (r mod 4 + 2), int (r div 4 + 2))"
  using packet_correlated_agreement_covers_crop[OF assms]
    by (simp only: packet_factor_is_synchronous_life[OF assms(1)])

end
