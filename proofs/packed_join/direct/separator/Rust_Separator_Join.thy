theory Rust_Separator_Join
  imports Rust_Separator_Step Rust_Separator_Join_Layout
begin

theorem rust_joined_step_refines:
  assumes len: "length children = 4"
  shows "\<exists>next. rust_joined_step children = Some next \<and> length next = 4 \<and>
    (\<forall>p. parent_box p \<longrightarrow>
        packed_parent_grid next p = synchronous_step (packed_parent_grid children) p)"
proof -
  let ?ports = "\<lambda>q. map (rust_joined_port children q) [0..<36]"
  let ?result = "\<lambda>q w. rust_separator_step_8 (children ! q) 1 (?ports q) = Some w \<and>
    (\<forall>x<8. \<forall>y<8. bit w (y * 8 + x) =
      synchronous_step (finite_halo_grid (children ! q) (?ports q)) (int x,int y))"
  have binary: "unat p \<le> 1" if "p \<in> set (?ports q)" for p q
  proof -
    have member: "p \<in> rust_joined_port children q ` set [0..<36]"
      using that by (simp only: set_map)
    then obtain index where port: "p = rust_joined_port children q index" "index \<in> set [0..<36]"
      by (elim imageE) blast
    have bound: "index < 36" using port(2) by simp
    show ?thesis using rust_joined_port_binary[OF bound] port(1) by simp
  qed
  have each: "\<exists>w. ?result q w" for q
  proof (rule rust_separator_step_refines)
    show "length (?ports q) = 36" by simp
    fix p assume "p \<in> set (?ports q)"
    then show "unat p \<le> 1" by (rule binary)
  qed
  let ?out = "\<lambda>q. (SOME w. ?result q w)"
  let ?next = "map ?out [0..<4]"
  have returned: "?result q (?out q)" for q by (rule someI_ex[OF each])
  have computation: "rust_joined_step children = Some ?next"
  proof (rule rust_join_dispatches_all_original_children[OF len])
    fix q :: nat
    assume "q < 4"
    show "rust_separator_step_8 (children ! q) 1 (?ports q) = Some (?out q)"
      using returned[of q] by blast
  qed
  have semantics: "packed_parent_grid ?next p = synchronous_step (packed_parent_grid children) p"
    if p: "parent_box p" for p
  proof -
    let ?x = "nat (fst p)"
    let ?y = "nat (snd p)"
    let ?q = "(?y div 8) * 2 + ?x div 8"
    let ?u = "?x mod 8"
    let ?v = "?y mod 8"
    have parent: "?x < 16" "?y < 16"
      using p by (auto simp: parent_box_def)
    have coords: "p = (int ?x,int ?y)" using p by (cases p) (simp add: parent_box_def)
    have xq: "?x div 8 < 2" and yq: "?y div 8 < 2" using parent by arith+
    have q: "?q < 4" using xq yq by arith
    have uv: "?u < 8" "?v < 8" by simp_all
    have columns: "?q mod 2 = ?x div 8" using xq by simp
    have rows: "?q div 2 = ?y div 8" using xq by simp
    have translated: "((?q mod 2) * 8 + ?u) = ?x" "((?q div 2) * 8 + ?v) = ?y"
      by (simp_all only: columns rows div_mult_mod_eq)
    have successor: "?next ! ?q = ?out ?q" using q by simp
    have link: "bit (?out ?q) (?v * 8 + ?u) =
        synchronous_step (finite_halo_grid (children ! ?q) (?ports ?q)) (int ?u,int ?v)"
      using returned[of "?q"] uv by blast
    have local_tick: "synchronous_step (finite_halo_grid (children ! ?q) (?ports ?q)) (int ?u,int ?v) =
      synchronous_step (packed_parent_grid children) (int ?x,int ?y)"
      using join_quadrant_tick_matches_parent[OF q uv, where children=children]
      by (simp only: translated)
    have "packed_parent_grid ?next (int ?x,int ?y) = bit (?out ?q) (?v*8 + ?u)"
      by (simp only: packed_parent_grid_at[OF parent] successor)
    also have "\<dots> = synchronous_step (packed_parent_grid children) (int ?x,int ?y)"
      using link local_tick by simp
    finally show ?thesis using coords by simp
  qed
  show ?thesis using computation semantics by auto
qed

end
