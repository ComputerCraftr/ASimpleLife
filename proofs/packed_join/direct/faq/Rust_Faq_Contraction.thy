theory Rust_Faq_Contraction
  imports Rust_Faq_Forward Rust_Faq_Circuit "Packed_Join.Separator_Circuit"
begin

text \<open>The initial packed lanes are parameters. Each demanded address has
one writer, and the next tick reads only the preceding tick's values.\<close>

definition faq_xy :: "nat \<Rightarrow> int \<times> int" where
  "faq_xy k = (int (k mod 16), int (k div 16))"

definition faq_indices :: "nat \<Rightarrow> nat list" where
  "faq_indices k = [k-17,k-16,k-15,k-1,k+1,k+15,k+16,k+17]"

definition faq_near :: "int \<times> int \<Rightarrow> (int \<times> int) list" where
  "faq_near p = (case p of (x,y) \<Rightarrow>
    [(x-1,y-1),(x,y-1),(x+1,y-1),(x-1,y),(x+1,y),(x-1,y+1),(x,y+1),(x+1,y+1)])"

lemma faq_all_addresses:
  "list_all (\<lambda>t. distinct (map fst (rust_faq_factors ! Suc t)) \<and>
    list_all (\<lambda>k.
      map_of (rust_faq_factors ! Suc t) k = Some (k, map Some (faq_indices k)) \<and>
      list_all (\<lambda>j. j \<in> set (rust_faq_required ! t)) (k # faq_indices k) \<and>
      map faq_xy (faq_indices k) = faq_near (faq_xy k))
    (rust_faq_required ! Suc t)) [0..<4]"
  by eval

fun faq_packed :: "nat \<Rightarrow> (nat \<Rightarrow> 64 word) \<Rightarrow> nat \<Rightarrow> 64 word" where
  "faq_packed 0 src k = src k"
| "faq_packed (Suc t) src k =
    (case map_of (rust_faq_factors ! Suc t) k of None \<Rightarrow> 0
      | Some (c,ns) \<Rightarrow> rust_faq_next_cell (faq_packed t src c)
          (map (\<lambda>j. faq_packed t src (the j)) ns))"

lemma faq_geometric_step:
  "life_rule (g p) (map g (faq_near p)) = synchronous_step g p"
  by (cases p; simp add: synchronous_step_def faq_near_def)

theorem rust_faq_contracted_lane:
  assumes lane: "i < 64"
    and initial: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow> bit (src j) i = world (faq_xy j)"
    and tick: "t < 5" and needed: "k \<in> set (rust_faq_required ! t)"
  shows "bit (faq_packed t src k) i = synchronous_ticks t world (faq_xy k)"
  using tick needed
proof (induction t arbitrary: k)
  case 0
  then show ?case using initial by simp
next
  case (Suc t)
  have bound: "t < 4" using Suc.prems by simp
  have facts: "map_of (rust_faq_factors ! Suc t) k = Some (k, map Some (faq_indices k)) \<and>
      (\<forall>j\<in>set (k # faq_indices k). j \<in> set (rust_faq_required ! t)) \<and>
      map faq_xy (faq_indices k) = faq_near (faq_xy k)"
    using faq_all_addresses bound Suc.prems(2) unfolding list_all_iff by auto
  let ?g = "synchronous_ticks t world"
  let ?read = "\<lambda>j. bit (faq_packed t src j) i"
  have prev: "?read j = ?g (faq_xy j)" if "j \<in> set (k # faq_indices k)" for j
    using Suc.IH[of j] facts bound that by auto
  have centre: "?read k = ?g (faq_xy k)" by (rule prev) simp
  have ns: "map ?read (faq_indices k) = map ?g (faq_near (faq_xy k))"
  proof -
    have "map ?read (faq_indices k) = map (?g \<circ> faq_xy) (faq_indices k)"
      proof (rule map_cong[OF refl])
        fix j assume j: "j \<in> set (faq_indices k)"
        have mem: "j \<in> set (k # faq_indices k)" using j by simp
        show "?read j = (?g \<circ> faq_xy) j" unfolding comp_apply by (rule prev[OF mem])
      qed
    then show ?thesis using facts by (metis map_map)
  qed
  have update: "faq_packed (Suc t) src k = rust_faq_next_cell (faq_packed t src k)
        (map (faq_packed t src) (faq_indices k))"
    using facts by (simp add: comp_def)
  have circuit: "bit (faq_packed (Suc t) src k) i =
      life_rule (?read k) (map ?read (faq_indices k))"
    unfolding update faq_indices_def by (simp only: list.map rust_faq_next_cell_life[OF lane])
  show ?case by (simp only: circuit centre ns faq_geometric_step synchronous_ticks.simps)
qed

end
