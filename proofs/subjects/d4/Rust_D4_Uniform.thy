theory Rust_D4_Uniform
  imports Rust_D4_Physical
begin

text \<open>The source-linked shortcut applies only to a non-reclamation
insertion with budget and four equal complete occurrence labels. Its child
representative and recorded stabilizer must describe a live, canonical child;
the exact interner and its allocation transaction are separate obligations.
The parent action below uses the imported quadrant order and an abstract exact
child action. Refining the generic engine-store adapter to that occurrence
action, live ownership, and complete scheduler or reclamation behavior remain
separate obligations.\<close>

lemma rust_uniform_parent_guard_exact:
  "rust_uniform_parent_guard reclaim budget [a,b,c,d] \<longleftrightarrow>
    \<not> reclaim \<and> budget > 0 \<and> a = b \<and> a = c \<and> a = d"
  by (auto simp: rust_uniform_parent_guard_def)

lemma rust_uniform_parent_action_repeats_child:
  assumes "action < 8"
  shows "rust_uniform_parent_action transform action [child,child,child,child] =
    [transform action child, transform action child, transform action child, transform action child]"
proof -
  have cases: "action = 0 \<or> action = 1 \<or> action = 2 \<or> action = 3 \<or>
      action = 4 \<or> action = 5 \<or> action = 6 \<or> action = 7"
    using assms by arith
  show ?thesis using cases by (auto simp: rust_uniform_parent_action_def
    rust_uniform_quad_perms_def rust_d4_inverse_code_def)
qed

lemma rust_uniform_parent_stabilizer_is_child_stabilizer:
  assumes "action < 8"
  shows "rust_uniform_parent_action transform action [child,child,child,child] = [child,child,child,child]
    \<longleftrightarrow> transform action child = child"
  using rust_uniform_parent_action_repeats_child[OF assms, where transform=transform and child=child] by simp

lemma rust_uniform_parent_stabilizer_sets:
  "{action \<in> {0..<8}. rust_uniform_parent_action transform action [child,child,child,child] =
       [child,child,child,child]} =
    {action \<in> {0..<8}. transform action child = child}"
proof (rule set_eqI)
  fix a :: nat
  show "a \<in> {action \<in> {0..<8}. rust_uniform_parent_action transform action [child,child,child,child] =
         [child,child,child,child]} \<longleftrightarrow> a \<in> {action \<in> {0..<8}. transform action child = child}"
    by (cases "a < 8") (simp_all add: rust_uniform_parent_stabilizer_is_child_stabilizer)
qed

theorem rust_uniform_parent_occurrence_transport:
  fixes orbit :: "32 word" and frame action mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and action: "action < 8" and mask: "mask < 256"
    and subgroup: "d4_mask_is_subgroup mask"
  obtains raw result where
    "rust_occurrence_new orbit frame = Some raw"
    "rust_occurrence_new orbit
      (rust_d4_normalized_table ! mask ! (rust_d4_composition_table ! action ! frame)) = Some result"
    "rust_uniform_parent_action
      (\<lambda>a c. case c of None \<Rightarrow> None | Some x \<Rightarrow> rust_occurrence_transform x a mask)
      action [Some raw,Some raw,Some raw,Some raw] = [Some result,Some result,Some result,Some result]"
proof -
  let ?composed = "rust_d4_composition_table ! action ! frame"
  let ?normalized = "rust_d4_normalized_table ! mask ! ?composed"
  have composed: "?composed < 8" by (rule d4_composition_entry_bounded[OF action frame])
  have normalized: "?normalized < 8" by (rule rust_d4_valid_rep_bounded[OF mask composed subgroup])
  obtain raw where source: "rust_occurrence_new orbit frame = Some raw"
    and moved: "rust_occurrence_transform raw action mask = rust_occurrence_new orbit ?normalized"
    using rust_occurrence_transform_valid[OF orbit frame action mask subgroup] by blast
  obtain result where result: "rust_occurrence_new orbit ?normalized = Some result"
    using rust_occurrence_constructor_accessor_roundtrip[OF orbit normalized] by blast
  have transported: "rust_uniform_parent_action
      (\<lambda>a c. case c of None \<Rightarrow> None | Some x \<Rightarrow> rust_occurrence_transform x a mask)
      action [Some raw,Some raw,Some raw,Some raw] = [Some result,Some result,Some result,Some result]"
    using rust_uniform_parent_action_repeats_child[OF action,
      where transform="\<lambda>a c. case c of None \<Rightarrow> None | Some x \<Rightarrow> rust_occurrence_transform x a mask"
        and child="Some raw"] moved result by simp
  show thesis by (rule that[OF source result transported])
qed

lemma rust_uniform_inverse_frame_bound:
  assumes "frame < 8"
  shows "rust_d4_inverse_code frame < 8"
proof -
  have cases: "frame = 0 \<or> frame = 1 \<or> frame = 2 \<or> frame = 3 \<or>
      frame = 4 \<or> frame = 5 \<or> frame = 6 \<or> frame = 7"
    using assms by arith
  show ?thesis using cases by (auto simp: rust_d4_inverse_code_def)
qed

theorem rust_uniform_parent_relative_frame:
  fixes orbit :: "32 word" and frame mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and mask: "mask < 256" and subgroup: "d4_mask_is_subgroup mask"
  shows "rust_uniform_return_frame orbit frame mask = Some (rust_uniform_parent_frame mask frame)"
proof -
  let ?f = "rust_d4_inverse_code frame"
  let ?n = "rust_d4_normalized_table ! mask ! ?f"
  have f: "?f < 8" by (rule rust_uniform_inverse_frame_bound[OF frame])
  have n: "?n < 8" by (rule rust_d4_valid_rep_bounded[OF mask f subgroup])
  obtain raw where initial: "rust_occurrence_new orbit ?f = Some raw"
    and normalized: "rust_occurrence_normalized raw mask = rust_occurrence_new orbit ?n"
    using rust_occurrence_normalized_valid[OF orbit f mask subgroup] by blast
  obtain result where selected: "rust_occurrence_new orbit ?n = Some result"
    and result_frame: "rust_occurrence_frame result = Some ?n"
    using rust_occurrence_constructor_accessor_roundtrip[OF orbit n] by blast
  show ?thesis using initial normalized selected result_frame
    by (simp add: rust_uniform_return_frame_def rust_uniform_parent_frame_def)
qed

theorem rust_uniform_pullback_lookup_preserves_occurrence:
  fixes orbit :: "32 word" and frame mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and mask: "mask < 256" and subgroup: "d4_mask_is_subgroup mask"
  shows "rust_uniform_pullback_lookup mask frame = rust_uniform_return_frame orbit frame mask"
proof -
  have f: "rust_d4_inverse_code frame < 8"
    by (rule rust_uniform_inverse_frame_bound[OF frame])
  have n: "rust_d4_normalized_table ! mask ! rust_d4_inverse_code frame < 8"
    by (rule rust_d4_valid_rep_bounded[OF mask f subgroup])
  show ?thesis using rust_uniform_parent_relative_frame[OF orbit frame mask subgroup] n
    by (simp add: rust_uniform_pullback_lookup_def rust_uniform_parent_frame_def Let_def)
qed

text \<open>The current EngineStore checks that the owner exists, preserves an
identity action without normalizing, and otherwise applies the occurrence
action. The prior adapter inverted the occurrence frame, applied the inverse
engine action and converted the result back. The finite comparison is limited
to lawful representative subgroups. It does not establish that a live owner's
stored stabilizer or occurrence frame is correct for its cells.\<close>
lemma d4_direct_prior_frames_exhaustive:
  "list_all (\<lambda>mask. list_all (\<lambda>frame. list_all (\<lambda>action.
    rust_engine_store_direct_frame frame action mask = rust_engine_store_prior_frame frame action mask)
      [0..<8]) [0..<8]) (filter d4_mask_is_subgroup [0..<256])"
  by eval

theorem rust_engine_store_direct_frame_matches_prior:
  fixes frame action mask :: nat
  assumes "mask < 256" "frame < 8" "action < 8" "d4_mask_is_subgroup mask"
  shows "rust_engine_store_direct_frame frame action mask = rust_engine_store_prior_frame frame action mask"
proof -
  have m: "mask \<in> set (filter d4_mask_is_subgroup [0..<256])" using assms by simp
  have f: "frame \<in> set [0..<8]" using assms by simp
  have a: "action \<in> set [0..<8]" using assms by simp
  show ?thesis by (rule d4_direct_prior_frames_exhaustive[unfolded list_all_iff,
    THEN bspec, OF m, THEN bspec, OF f, THEN bspec, OF a])
qed

theorem rust_engine_store_direct_matches_prior:
  fixes orbit :: "32 word" and frame action mask :: nat
  assumes orbit: "orbit \<noteq> 4294967295" and frame: "frame < 8"
    and action: "action < 8" and mask: "mask < 256" and subgroup: "d4_mask_is_subgroup mask"
  obtains raw where "rust_occurrence_new orbit frame = Some raw"
    "rust_engine_store_direct True raw action mask =
      (case rust_engine_store_prior_frame frame action mask of
        None \<Rightarrow> None | Some f \<Rightarrow> rust_occurrence_new orbit f)"
proof -
  obtain raw where source: "rust_occurrence_new orbit frame = Some raw"
    and moved: "rust_occurrence_transform raw action mask =
      rust_occurrence_new orbit (rust_d4_normalized_table ! mask ! (rust_d4_composition_table ! action ! frame))"
    using rust_occurrence_transform_valid[OF orbit frame action mask subgroup] by blast
  have same: "rust_engine_store_direct_frame frame action mask = rust_engine_store_prior_frame frame action mask"
    by (rule rust_engine_store_direct_frame_matches_prior[OF mask frame action subgroup])
  have result: "rust_engine_store_direct True raw action mask =
      (case rust_engine_store_prior_frame frame action mask of
        None \<Rightarrow> None | Some f \<Rightarrow> rust_occurrence_new orbit f)"
    unfolding same[symmetric]
    by (cases "action = 0")
      (simp_all add: source moved rust_engine_store_direct_def rust_engine_store_direct_frame_def)
  show thesis by (rule that[OF source result])
qed

theorem rust_engine_store_missing_owner_refuses:
  fixes mask :: nat
  shows "rust_engine_store_direct False occurrence action mask = None"
  by (simp add: rust_engine_store_direct_def)


text \<open>Each pair contains a rotation and its reflected partner. The screen
uses the first complete corner word. The premise on prefix order connects
the word to the full ordered occurrence, including when low bits are unknown.
The result is equality of all minimizing frames, so both the first frame and
every stabilizer contribution survive.\<close>

lemma rust_corner_pair_ties:
  fixes a b m :: nat
  assumes "m \<le> a" "m \<le> b"
  shows "(min a b \<le> m \<and> a \<le> b) = (a = m)"
        "(min a b \<le> m \<and> b \<le> a) = (b = m)"
  using assms by auto

lemma rust_corner_pair_sources:
  assumes "r < 4"
  shows "rust_uniform_quad_perms ! rust_d4_inverse_code r ! 0 =
         rust_uniform_quad_perms ! rust_d4_inverse_code (7 - r) ! 0"
proof -
  have "r = 0 \<or> r = 1 \<or> r = 2 \<or> r = 3" using assms by arith
  then show ?thesis by (auto simp: rust_uniform_quad_perms_def rust_d4_inverse_code_def)
qed

lemma rust_corner_full_minima:
  fixes key :: "nat \<Rightarrow> 'a::linorder" and prefix :: "nat \<Rightarrow> nat"
  assumes order: "\<And>i j. i < 8 \<Longrightarrow> j < 8 \<Longrightarrow> key i \<le> key j \<Longrightarrow> prefix i \<le> prefix j"
  shows "{i. i < 8 \<and> (\<forall>j<8. key i \<le> key j)} =
         {i. i \<in> rust_corner_screen prefix \<and> (\<forall>j\<in>rust_corner_screen prefix. key i \<le> key j)}"
proof -
  show ?thesis
  proof (rule set_eqI, rule iffI)
    fix i assume "i \<in> {i. i < 8 \<and> (\<forall>j<8. key i \<le> key j)}"
    then show "i \<in> {i. i \<in> rust_corner_screen prefix \<and> (\<forall>j\<in>rust_corner_screen prefix. key i \<le> key j)}"
      unfolding rust_corner_screen_def using order by blast
  next
    fix i assume i: "i \<in> {i. i \<in> rust_corner_screen prefix \<and> (\<forall>j\<in>rust_corner_screen prefix. key i \<le> key j)}"
    have im: "i \<in> rust_corner_screen prefix" using i by blast
    have il: "i < 8" using im unfolding rust_corner_screen_def by blast
    have all: "\<forall>j<8. key i \<le> key j"
    proof (intro allI impI)
      fix j :: nat assume jl: "j < 8"
      show "key i \<le> key j"
      proof (rule ccontr)
        assume "\<not> key i \<le> key j"
        then have ji: "key j \<le> key i" by (meson linear)
        have pi: "prefix j \<le> prefix i" by (rule order[OF jl il ji])
        have jm: "j \<in> rust_corner_screen prefix"
          using im jl pi unfolding rust_corner_screen_def by (auto intro: order_trans)
        show False using jm i \<open>\<not> key i \<le> key j\<close> by blast
      qed
    qed
    then show "i \<in> {i. i < 8 \<and> (\<forall>j<8. key i \<le> key j)}" using il by simp
  qed
qed

text \<open>For an exact MSB-first numeric key, dropping its low-order suffix
preserves the required order. The production comparator-to-key and stored
prefix-to-quotient refinements remain separate obligations.\<close>

theorem rust_corner_numeric_prefix_minima:
  fixes key :: "nat \<Rightarrow> nat" and suffix_range :: nat
  shows "{i. i < 8 \<and> (\<forall>j<8. key i \<le> key j)} =
         {i. i \<in> rust_corner_screen (\<lambda>i. key i div suffix_range) \<and>
            (\<forall>j\<in>rust_corner_screen (\<lambda>i. key i div suffix_range). key i \<le> key j)}"
  by (rule rust_corner_full_minima) (simp add: div_le_mono)

text \<open>These step facts bind the screened cursor's strict comparison and
stabilizer loop. They assume successful, exact comparison and a correct frame
mapping; they do not establish the recursive prefix invariant.\<close>

theorem rust_corner_choose_retains_equal:
  assumes "key candidate = key best"
  shows "rust_corner_choose key active best candidate = best"
  using assms by (simp add: rust_corner_choose_def)

theorem rust_corner_choose_least_step:
  "key (rust_corner_choose key active best candidate) \<le> key best"
  "active candidate \<Longrightarrow> key (rust_corner_choose key active best candidate) \<le> key candidate"
  by (auto simp: rust_corner_choose_def)

theorem rust_corner_stabilizer_scan:
  "foldl (rust_corner_stabilizer_step active equal fixed) initial xs =
   initial \<union> fixed ` {i \<in> set xs. active i \<and> equal i}"
  by (induction xs arbitrary: initial) (auto simp: rust_corner_stabilizer_step_def)

text \<open>A normalized occurrence may use a different frame from the raw
composed frame. If the stored stabilizer really fixes the owner, the inverse
pullback produces the same physical cells. This fact is one step of the
leading-path invariant; it does not establish metadata or node liveness.\<close>

lemma rust_corner_inverse_tables_finite:
  "list_all (\<lambda>a. list_all (\<lambda>b.
    rust_d4_inverse_code (rust_d4_composition_table ! a ! b) =
      rust_d4_composition_table ! rust_d4_inverse_code b ! rust_d4_inverse_code a \<and>
    (rust_d4_composition_table ! a ! b = 0 \<longrightarrow> rust_d4_inverse_code a = b))
    [0..<8]) [0..<8]"
  by eval

lemma rust_corner_inverse_tables:
  assumes "a < 8" "b < 8"
  shows "rust_d4_inverse_code (rust_d4_composition_table ! a ! b) =
      rust_d4_composition_table ! rust_d4_inverse_code b ! rust_d4_inverse_code a"
    and "rust_d4_composition_table ! a ! b = 0 \<Longrightarrow> rust_d4_inverse_code a = b"
proof -
  have aa: "a \<in> set [0..<8]" using assms(1) by simp
  have bb: "b \<in> set [0..<8]" using assms(2) by simp
  have row: "list_all (\<lambda>b.
    rust_d4_inverse_code (rust_d4_composition_table ! a ! b) =
      rust_d4_composition_table ! rust_d4_inverse_code b ! rust_d4_inverse_code a \<and>
    (rust_d4_composition_table ! a ! b = 0 \<longrightarrow> rust_d4_inverse_code a = b)) [0..<8]"
    using rust_corner_inverse_tables_finite[unfolded list_all_iff, THEN bspec, OF aa]
    by (simp only: list_all_iff)
  have entry: "rust_d4_inverse_code (rust_d4_composition_table ! a ! b) =
      rust_d4_composition_table ! rust_d4_inverse_code b ! rust_d4_inverse_code a \<and>
    (rust_d4_composition_table ! a ! b = 0 \<longrightarrow> rust_d4_inverse_code a = b)"
    using row[unfolded list_all_iff, THEN bspec, OF bb] .
  then show "rust_d4_inverse_code (rust_d4_composition_table ! a ! b) =
      rust_d4_composition_table ! rust_d4_inverse_code b ! rust_d4_inverse_code a" by simp
  from entry show "rust_d4_composition_table ! a ! b = 0 \<Longrightarrow> rust_d4_inverse_code a = b" by simp
qed

theorem rust_corner_normalized_frame_preserves_cells:
  fixes owner :: "(int \<times> int) \<Rightarrow> bool" and l x y :: int
  assumes bounds: "m < 256" "f < 8" "d4_mask_is_subgroup m"
    and fixed: "\<And>h p. h \<in> set (d4_mask_members m) \<Longrightarrow>
      owner (integer_square_map (rust_d4_action h) l p) = owner p"
  shows "owner (integer_square_map
    (rust_d4_action (rust_d4_inverse_code (rust_d4_normalized_table ! m ! f))) l (x,y)) =
    owner (integer_square_map (rust_d4_action (rust_d4_inverse_code f)) l (x,y))"
proof -
  obtain h where h: "h \<in> set (d4_mask_members m)"
    "rust_d4_normalized_table ! m ! f = rust_d4_composition_table ! f ! h"
    using rust_d4_valid_mask_least_representative(1)[OF bounds] by blast
  have hb: "h < 8" using h(1) unfolding d4_mask_members_def
    by (simp only: set_filter; auto)
  have inverses: "d4_mask_has_inverses m" by (rule d4_valid_masks_have_inverses[OF bounds(1,3)])
  have he: "list_ex (\<lambda>b. rust_d4_composition_table ! h ! b = 0 \<and>
      rust_d4_composition_table ! b ! h = 0) (d4_mask_members m)"
    using inverses[unfolded d4_mask_has_inverses_def list_all_iff, THEN bspec, OF h(1)] .
  obtain g where g: "g \<in> set (d4_mask_members m)" "rust_d4_composition_table ! h ! g = 0"
    using he by (auto simp: list_ex_iff)
  have gb: "g < 8" using g(1) unfolding d4_mask_members_def
    by (simp only: set_filter; auto)
  have inverse_h: "rust_d4_inverse_code h = g" using rust_corner_inverse_tables(2)[OF hb gb] g(2) by simp
  have fcases: "f = 0 \<or> f = 1 \<or> f = 2 \<or> f = 3 \<or>
      f = 4 \<or> f = 5 \<or> f = 6 \<or> f = 7" using bounds(2) by arith
  have inverse_f: "rust_d4_inverse_code f < 8"
    using fcases by (auto simp: rust_d4_inverse_code_def)
  have transport: "rust_d4_inverse_code (rust_d4_normalized_table ! m ! f) =
      rust_d4_composition_table ! g ! rust_d4_inverse_code f"
    using rust_corner_inverse_tables(1)[OF bounds(2) hb] h(2) inverse_h by simp
  show ?thesis
    using rust_d4_composition_matches_geometry[OF gb inverse_f, of l x y] fixed[OF g(1)] transport
    by simp
qed

text \<open>The active filter uses epoch-local orbit labels as an order key,
not as a persistent identity across rebuilding. The following finite fact
checks the two preimages of each source quadrant; correctness of the owner
and normalized child frame is an explicit engine invariant.\<close>

lemma rust_parent_first_slots:
  "map rust_parent_first_slot [0..<8] = [0,2,3,1,1,3,2,0]"
  by (eval)

theorem rust_parent_screen_keeps_equal_quadrants:
  assumes "length ids = 4" "q < 4"
    "ids ! q = min (min (ids ! 0) (ids ! 1)) (min (ids ! 2) (ids ! 3))"
  shows "card {i. i \<in> rust_parent_orbit_screen ids \<and> rust_parent_first_slot i = q} = 2"
proof -
  have qc: "q = 0 \<or> q = 1 \<or> q = 2 \<or> q = 3" using assms(2) by arith
  have slots: "{i. i < 8 \<and> rust_parent_first_slot i = q} =
      (if q = 0 then {0,7} else if q = 1 then {3,4} else if q = 2 then {1,6} else {2,5})"
  proof (rule set_eqI)
    fix j :: nat
    have jc: "j < 8 \<Longrightarrow> j = 0 \<or> j = 1 \<or> j = 2 \<or> j = 3 \<or> j = 4 \<or> j = 5 \<or> j = 6 \<or> j = 7" by arith
    show "j \<in> {i. i < 8 \<and> rust_parent_first_slot i = q} \<longleftrightarrow>
      j \<in> (if q = 0 then {0,7} else if q = 1 then {3,4} else if q = 2 then {1,6} else {2,5})"
      using qc jc by (auto simp: rust_parent_first_slot_def rust_uniform_quad_perms_def rust_d4_inverse_code_def)
  qed
  have same: "{i. i \<in> rust_parent_orbit_screen ids \<and> rust_parent_first_slot i = q} =
    {i. i < 8 \<and> rust_parent_first_slot i = q}"
    using assms(3) by (auto simp: rust_parent_orbit_screen_def)
  show ?thesis using slots same qc by simp
qed

text \<open>The following lexicographic model captures comparison of four
complete occurrence labels. The comparison assumes that each raw label
denotes a live occurrence in the current owner epoch.\<close>

definition rust_parent_tuple_le :: "nat list \<Rightarrow> nat list \<Rightarrow> bool" where
  "rust_parent_tuple_le a b \<longleftrightarrow>
    a ! 0 < b ! 0 \<or> (a ! 0 = b ! 0 \<and>
      (a ! 1 < b ! 1 \<or> (a ! 1 = b ! 1 \<and>
        (a ! 2 < b ! 2 \<or> (a ! 2 = b ! 2 \<and> a ! 3 \<le> b ! 3)))))"

theorem rust_parent_tuple_minimum_survives_orbit_screen:
  fixes candidate :: "nat \<Rightarrow> nat list" and ids :: "nat list" and i :: nat
  assumes index: "i < 8"
    and first: "\<And>j. j < 8 \<Longrightarrow>
      candidate j ! 0 div 8 = ids ! rust_parent_first_slot j"
    and minimum: "\<And>j. j < 8 \<Longrightarrow> rust_parent_tuple_le (candidate i) (candidate j)"
  shows "i \<in> rust_parent_orbit_screen ids"
proof -
  have all: "ids ! rust_parent_first_slot i \<le> ids ! rust_parent_first_slot j" if "j < 8" for j
  proof -
    have head: "candidate i ! 0 \<le> candidate j ! 0"
      using minimum[OF that] by (auto simp: rust_parent_tuple_le_def)
    have "candidate i ! 0 div 8 \<le> candidate j ! 0 div 8"
      by (rule div_le_mono[OF head])
    then show ?thesis using first[OF index] first[OF that] by simp
  qed
  have a: "ids ! rust_parent_first_slot i \<le> ids ! 0"
    using all[of 0] by (simp add: rust_parent_first_slot_def rust_uniform_quad_perms_def rust_d4_inverse_code_def)
  have b: "ids ! rust_parent_first_slot i \<le> ids ! 1"
    using all[of 3] by (simp add: rust_parent_first_slot_def rust_uniform_quad_perms_def rust_d4_inverse_code_def)
  have c: "ids ! rust_parent_first_slot i \<le> ids ! 2"
    using all[of 1] by (simp add: rust_parent_first_slot_def rust_uniform_quad_perms_def rust_d4_inverse_code_def)
  have d: "ids ! rust_parent_first_slot i \<le> ids ! 3"
    using all[of 2] by (simp add: rust_parent_first_slot_def rust_uniform_quad_perms_def rust_d4_inverse_code_def)
  have cases: "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3 \<or> i = 4 \<or> i = 5 \<or> i = 6 \<or> i = 7"
    using index by arith
  show ?thesis using index a b c d cases
    by (auto simp: rust_parent_orbit_screen_def rust_parent_first_slot_def
      rust_uniform_quad_perms_def rust_d4_inverse_code_def min_def)
qed

text \<open>The importer checks the production label-order comparison loop and
emits its four-field strict comparison and winner update. These facts describe
comparisons of stable labels and their fold in action order. Live-owner
epochs and the correspondence of a stored label to the physical child
are separate obligations.\<close>

lemma rust_parent_label_scan_complete:
  "rust_parent_label_scan 5 a b 0 = Some (rust_parent_tuple_less a b)"
  by (auto simp: numeral_eq_Suc rust_parent_label_scan.simps rust_parent_tuple_less_def)

text \<open>A slice charges one unit per label. A mismatch commits the
decision immediately. Exhaustion inside an equal prefix saves the next child
index. Reaching the fourth equal label commits a tie without another charge,
even when the budget has just reached zero. The list of budgets is local to
this comparison, after generation and before subsequent candidates.\<close>

fun rust_parent_resume :: "nat list \<Rightarrow> nat list \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> bool option" where
  "rust_parent_resume [] a b i = (if i \<ge> 4 then Some False else None)" |
  "rust_parent_resume (n # ns) a b i =
     (case rust_parent_label_scan n a b i of
        None \<Rightarrow> rust_parent_resume ns a b (i + n)
      | Some result \<Rightarrow> Some result)"

lemma rust_parent_label_scan_split:
  "rust_parent_label_scan (n + m) a b i =
    (case rust_parent_label_scan n a b i of
       None \<Rightarrow> rust_parent_label_scan m a b (i + n)
     | Some result \<Rightarrow> Some result)"
  by (induction n arbitrary: i) (auto simp: add.assoc split: option.splits)

lemma rust_parent_resume_concat:
  "rust_parent_resume ns a b i =
    (case rust_parent_label_scan (sum_list ns) a b i of
       None \<Rightarrow> if i + sum_list ns \<ge> 4 then Some False else None
     | Some result \<Rightarrow> Some result)"
proof (induction ns arbitrary: i)
  case Nil
  then show ?case by simp
next
  case (Cons n ns)
  show ?case
    by (cases "rust_parent_label_scan n a b i")
       (simp_all add: rust_parent_label_scan_split[of n "sum_list ns"] Cons.IH add.assoc)
qed

theorem rust_parent_resume_decision:
  assumes "4 \<le> sum_list ns"
  shows "rust_parent_resume ns a b 0 = Some (rust_parent_tuple_less a b)"
proof -
  have whole: "rust_parent_label_scan (sum_list ns + 1) a b 0 =
      Some (rust_parent_tuple_less a b)"
  proof -
    have eq: "sum_list ns + 1 = 5 + (sum_list ns - 4)" using assms by arith
    show ?thesis
      by (subst eq, subst rust_parent_label_scan_split)
         (simp only: rust_parent_label_scan_complete option.case)
  qed
  show ?thesis
    using whole[unfolded rust_parent_label_scan_split[of "sum_list ns" 1]]
    by (simp add: rust_parent_resume_concat assms split: option.splits)
qed

theorem rust_parent_resumed_selection:
  assumes budget: "\<And>i. i \<in> set xs \<Longrightarrow> active i \<Longrightarrow> 4 \<le> sum_list (slices i)"
  shows "foldl (\<lambda>best i. if active i \<and>
           rust_parent_resume (slices i) (key i) (key best) 0 = Some True then i else best)
           best xs = foldl (rust_parent_tuple_choose key active) best xs"
  using budget
proof (induction xs arbitrary: best)
  case Nil
  then show ?case by simp
next
  case (Cons i xs)
  have choice: "(if active i \<and>
      rust_parent_resume (slices i) (key i) (key best) 0 = Some True then i else best)
      = rust_parent_tuple_choose key active best i"
  proof (cases "active i")
    case True
    have fuel: "4 \<le> sum_list (slices i)" by (rule Cons.prems) (use True in auto)
    show ?thesis by (simp add: rust_parent_resume_decision[OF fuel] rust_parent_tuple_choose_def)
  next
    case False
    then show ?thesis by (simp add: rust_parent_tuple_choose_def)
  qed
  show ?case by (simp only: foldl_Cons choice, rule Cons.IH) (use Cons.prems in auto)
qed

lemma rust_parent_tuple_le_refl:
  "rust_parent_tuple_le a a"
  by (simp add: rust_parent_tuple_le_def)

lemma rust_parent_tuple_less_le:
  "rust_parent_tuple_less a b \<Longrightarrow> rust_parent_tuple_le a b"
  by (auto simp: rust_parent_tuple_less_def rust_parent_tuple_le_def)

lemma rust_parent_tuple_le_trans:
  "rust_parent_tuple_le a b \<Longrightarrow> rust_parent_tuple_le b c \<Longrightarrow>
   rust_parent_tuple_le a c"
  by (auto simp: rust_parent_tuple_le_def; fastforce)

lemma rust_parent_tuple_le_total:
  "rust_parent_tuple_le a b \<or> rust_parent_tuple_le b a"
  by (auto simp: rust_parent_tuple_le_def; fastforce)

lemma rust_parent_tuple_not_less_le:
  "\<not> rust_parent_tuple_less a b \<Longrightarrow> rust_parent_tuple_le b a"
  by (auto simp: rust_parent_tuple_less_def rust_parent_tuple_le_def; fastforce)

lemma rust_parent_tuple_choose_retains_tie:
  assumes "\<And>i. i < 4 \<Longrightarrow> key candidate ! i = key best ! i"
  shows "rust_parent_tuple_choose key active best candidate = best"
  using assms by (simp add: rust_parent_tuple_choose_def rust_parent_tuple_less_def)

lemma rust_parent_tuple_choose_le_best:
  "rust_parent_tuple_le (key (rust_parent_tuple_choose key active best candidate)) (key best)"
  by (auto simp: rust_parent_tuple_choose_def rust_parent_tuple_le_refl
      intro: rust_parent_tuple_less_le)

lemma rust_parent_tuple_choose_le_candidate:
  assumes "active candidate"
  shows "rust_parent_tuple_le (key (rust_parent_tuple_choose key active best candidate)) (key candidate)"
  using assms rust_parent_tuple_not_less_le
  by (auto simp: rust_parent_tuple_choose_def rust_parent_tuple_le_refl)

lemma rust_parent_tuple_fold_le_initial:
  "rust_parent_tuple_le (key (foldl (rust_parent_tuple_choose key active) best xs)) (key best)"
proof (induction xs arbitrary: best)
  case Nil
  then show ?case by (simp add: rust_parent_tuple_le_refl)
next
  case (Cons x xs)
  have a: "rust_parent_tuple_le (key (foldl (rust_parent_tuple_choose key active)
      (rust_parent_tuple_choose key active best x) xs))
      (key (rust_parent_tuple_choose key active best x))" by (rule Cons.IH)
  have b: "rust_parent_tuple_le (key (rust_parent_tuple_choose key active best x)) (key best)"
    by (rule rust_parent_tuple_choose_le_best)
  have result: "rust_parent_tuple_le (key (foldl (rust_parent_tuple_choose key active)
      (rust_parent_tuple_choose key active best x) xs)) (key best)"
    by (rule rust_parent_tuple_le_trans[OF a b])
  show ?case using result by simp
qed

lemma rust_parent_tuple_fold_le_active:
  assumes "candidate \<in> set xs" "active candidate"
  shows "rust_parent_tuple_le (key (foldl (rust_parent_tuple_choose key active) best xs)) (key candidate)"
  using assms
proof (induction xs arbitrary: best)
  case Nil
  then show ?case by simp
next
  case (Cons x xs)
  show ?case
  proof (cases "candidate = x")
    case True
    have a: "rust_parent_tuple_le (key (foldl (rust_parent_tuple_choose key active)
        (rust_parent_tuple_choose key active best x) xs))
        (key (rust_parent_tuple_choose key active best x))"
      by (rule rust_parent_tuple_fold_le_initial)
    have b: "rust_parent_tuple_le (key (rust_parent_tuple_choose key active best x)) (key candidate)"
      using Cons.prems True by (simp add: rust_parent_tuple_choose_le_candidate)
    show ?thesis using rust_parent_tuple_le_trans[OF a b] by simp
  next
    case False
    then show ?thesis using Cons.IH Cons.prems by auto
  qed
qed

lemma rust_parent_tuple_le_excludes_less:
  "rust_parent_tuple_le a b \<Longrightarrow> \<not> rust_parent_tuple_less b a"
  by (auto simp: rust_parent_tuple_le_def rust_parent_tuple_less_def; fastforce)

lemma rust_parent_tuple_fold_retains_first_minimum:
  assumes "\<And>candidate. candidate \<in> set xs \<Longrightarrow> active candidate \<Longrightarrow>
      rust_parent_tuple_le (key best) (key candidate)"
  shows "foldl (rust_parent_tuple_choose key active) best xs = best"
  using assms
proof (induction xs)
  case Nil
  then show ?case by simp
next
  case (Cons x xs)
  have keep: "rust_parent_tuple_choose key active best x = best"
  proof (cases "active x")
    case True
    have "rust_parent_tuple_le (key best) (key x)" by (rule Cons.prems) (use True in auto)
    then show ?thesis using rust_parent_tuple_le_excludes_less
      by (simp add: rust_parent_tuple_choose_def)
  next
    case False
    then show ?thesis by (simp add: rust_parent_tuple_choose_def)
  qed
  have rest: "foldl (rust_parent_tuple_choose key active) best xs = best"
    by (rule Cons.IH) (use Cons.prems in auto)
  show ?case using keep rest by simp
qed

lemma rust_parent_tuple_completed_slices:
  "foldl (rust_parent_tuple_choose key active)
      (foldl (rust_parent_tuple_choose key active) best xs) ys =
    foldl (rust_parent_tuple_choose key active) best (xs @ ys)"
  by simp

end
