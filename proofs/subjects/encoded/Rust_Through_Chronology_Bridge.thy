theory Rust_Through_Chronology_Bridge
  imports Rust_Through_Session_Total Rust_Encoded_Weighted Rust_Encoded_Leaf_Refinement
    Rust_D4_Group_Probe Rust_D4_Quadrant_Routing
begin

text \<open>This bridge connects the checked sampler to the already checked
four-port physical chronology. The world-to-reader relation, live root,
caller guards and response-payload correspondence remain explicit premises;
this does not prove arbitrary node reads or extend the admitted source sector.\<close>

lemma rust_through_sampled_reader_parent:
  assumes sampled: "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words"
    and bounds: "x < 32" "y < 32"
  shows "encoded_parent_read words x y = reader x y"
proof -
  have words: "words = foldl (through_sample_write reader) (replicate 16 0) through_sample_points"
    using sampled rust_through_sample_words_total[of reader] by simp
  note exact = rust_through_sample_words_exact[OF bounds, where reader=reader]
  show ?thesis using exact words by (simp add: encoded_parent_read_def)
qed

lemma rust_through_sampled_world_agrees:
  assumes sampled: "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words"
    and reader: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> world (int x, int y) = reader x y"
    and inside: "seam_inside 0 q"
  shows "world q = encoded_parent_read words (nat (fst q)) (nat (snd q))"
proof -
  have bounds: "nat (fst q) < 32" "nat (snd q) < 32"
    "(int (nat (fst q)), int (nat (snd q))) = q"
    using inside by (auto simp: seam_inside_def)
  show ?thesis using reader[OF bounds(1,2)] rust_through_sampled_reader_parent[OF sampled bounds(1,2)] bounds(3) by simp
qed

theorem rust_through_sampled_physical_chronology:
  fixes prior :: "16 word"
  assumes sampled: "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words"
    and reader: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> world (int x, int y) = reader x y"
    and source: "rust_source_authenticate words = Some (of_nat i)"
    and inlet: "i < 16" and action: "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
    and guards: "root_ok" "pre_ok" "seam_ok" "work_ok" "sample_ok" "hit_ok" "crop_ok" "mask_ok" "stable_ok" "post_ok"
  defines "back \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "values \<equiv> seam_weighted_ordered_values a world prior f g w d"
  shows "rust_physical_admit (encoded_square_seams ! a) = Some (a, back)"
    and "rust_physical_values (of_nat i) prior f g back w d = Some values"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> fst values = 0"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
    and "payload = (values, rust_physical_first_hit values) \<Longrightarrow>
      rust_through_session_publish root_ok pre_ok seam_ok work_ok sample_ok hit_ok crop_ok mask_ok stable_ok post_ok
      payload = Some (values, rust_physical_first_hit values)"
    and "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit values) =
      (if fst values \<noteq> 0 then Some 4 else if snd values \<noteq> 0 then Some 8 else None)"
proof -
  have ambient: "world q = encoded_parent_read words (nat (fst q)) (nat (snd q))"
    if "seam_inside 0 q" for q
    by (rule rust_through_sampled_world_agrees[OF sampled reader that])
  have weighted:
    "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior f g w d \<and>
      rust_physical_values (of_nat i) prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
      (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> u = 0) \<and>
      (bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0) \<and>
      map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
        (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    apply (rule rust_physical_weighted_both_orders_and_crop(1)[where x=0 and y=0])
    using source inlet action charts weights modulus ambient by auto
  obtain u v where pair0: "(u,v) = seam_weighted_ordered_values a world prior f g w d"
    and observed0: "rust_physical_values (of_nat i) prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v)"
    and mask_first: "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> u = 0"
    and mask_second0: "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0"
    and hit: "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
      (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    using weighted by blast
  have pair: "(u,v) = values" using pair0 by (simp only: values_def)
  have observed: "rust_physical_values (of_nat i) prior f g back w d = Some (u,v)"
    using observed0 by (simp only: back_def)
  have mask_second: "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i \<longleftrightarrow> u = 0 \<and> v = 0"
    using mask_second0 by (simp only: back_def)
  show "rust_physical_admit (encoded_square_seams ! a) = Some (a, back)"
    using rust_physical_seam_checked_action[OF action] by (simp add: back_def)
  show "rust_physical_values (of_nat i) prior f g back w d = Some values" using observed by (simp only: pair[symmetric])
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> fst values = 0"
    using mask_first by (simp only: pair[symmetric] fst_conv)
  show "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i \<longleftrightarrow> fst values = 0 \<and> snd values = 0"
    using mask_second by (simp only: pair[symmetric] fst_conv snd_conv)
  show "payload = (values, rust_physical_first_hit values) \<Longrightarrow>
      rust_through_session_publish root_ok pre_ok seam_ok work_ok sample_ok hit_ok crop_ok mask_ok stable_ok post_ok
      payload = Some (values, rust_physical_first_hit values)"
    using guards by (simp add: rust_through_session_publish_def)
  show "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit values) =
      (if fst values \<noteq> 0 then Some 4 else if snd values \<noteq> 0 then Some 8 else None)"
    using hit by (simp only: pair[symmetric] fst_conv snd_conv)
qed

text \<open>The first observation is made on the tick-four board before the
physical seam. The second is made after transport and four more Life ticks,
with the first residue as its prior. Exchanging the chart order is a second
forward-time query; it is not reverse physical evolution. The reader-to-world
relation remains a premise of this bounded source-linked statement.\<close>

theorem rust_through_boundary_both_orders:
  fixes prior :: "16 word"
  assumes sampled: "rust_through_sample_words (\<lambda>x y. Some (reader x y)) = Some words"
    and reader: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow> world (int x, int y) = reader x y"
    and source: "rust_source_authenticate words = Some (of_nat i)"
    and inlet: "i < 16" and action: "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
  defines "back \<equiv> encoded_inverse_seam (encoded_square_seams ! a)"
    and "first_f \<equiv> seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker f j 1)) prior w d"
    and "second_fg \<equiv> seam_read (\<lambda>j. seam_continue a world (seam_sample a f g j)) (seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker f j 1)) prior w d) w d"
    and "first_g \<equiv> seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker g j 1)) prior w d"
    and "second_gf \<equiv> seam_read (\<lambda>j. seam_continue a world (seam_sample a g f j)) (seam_read (\<lambda>j. synchronous_ticks 4 world (encoded_marker g j 1)) prior w d) w d"
  shows "rust_physical_values (of_nat i) prior f g back w d = Some (first_f, second_fg)"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> first_f = 0"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i \<longleftrightarrow> first_f = 0 \<and> second_fg = 0"
    and "rust_physical_values (of_nat i) prior g f back w d = Some (first_g, second_gf)"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior g w d (of_nat j))) i \<longleftrightarrow> first_g = 0"
    and "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior g f back w d (of_nat j))) i \<longleftrightarrow> first_g = 0 \<and> second_gf = 0"
    and "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (first_f, second_fg)) =
      (if first_f \<noteq> 0 then Some 4 else if second_fg \<noteq> 0 then Some 8 else None)"
    and "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (first_g, second_gf)) =
      (if first_g \<noteq> 0 then Some 4 else if second_gf \<noteq> 0 then Some 8 else None)"
proof -
  have ambient: "world q = encoded_parent_read words (nat (fst q)) (nat (snd q))"
    if "seam_inside 0 q" for q
    by (rule rust_through_sampled_world_agrees[OF sampled reader that])
  show "rust_physical_values (of_nat i) prior f g back w d = Some (first_f, second_fg)"
    "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior f w d (of_nat j))) i \<longleftrightarrow> first_f = 0"
    "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior f g back w d (of_nat j))) i \<longleftrightarrow> first_f = 0 \<and> second_fg = 0"
    using rust_physical_weighted_life(1-3)[OF source inlet action charts weights modulus ambient]
    by (simp_all add: back_def first_f_def second_fg_def)
  show "rust_physical_values (of_nat i) prior g f back w d = Some (first_g, second_gf)"
    "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_first_nohit prior g w d (of_nat j))) i \<longleftrightarrow> first_g = 0"
    "bit (rust_physical_nohit_mask (\<lambda>j. rust_physical_second_nohit prior g f back w d (of_nat j))) i \<longleftrightarrow> first_g = 0 \<and> second_gf = 0"
    using rust_physical_weighted_life(1-3)[OF source inlet action charts(2,1) weights modulus ambient]
    by (simp_all add: back_def first_g_def second_gf_def)
  show "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (first_f, second_fg)) =
      (if first_f \<noteq> 0 then Some 4 else if second_fg \<noteq> 0 then Some 8 else None)"
    "map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (first_g, second_gf)) =
      (if first_g \<noteq> 0 then Some 4 else if second_gf \<noteq> 0 then Some 8 else None)"
    by (simp_all add: rust_physical_first_hit_def split: if_splits)
qed

text \<open>The following link applies to the packed level-five parent caller.
The local prefix-to-tree relation and the world-to-tree relation are explicit
premises; neither follows from the abstract chart permutation alone.\<close>

lemma rust_through_tree_world_agrees:
  fixes prefix :: "nat \<Rightarrow> 64 word"
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
    bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and world: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow>
      world (int x, int y) = faq_tree_cell pop child 5 root (int x) (int y)"
    and inside: "seam_inside 0 q"
  shows "world q = encoded_parent_read
    (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) (nat (fst q)) (nat (snd q))"
proof -
  have bounds: "nat (fst q) < 32" "nat (snd q) < 32"
    "(int (nat (fst q)), int (nat (snd q))) = q"
    using inside by (auto simp: seam_inside_def)
  show ?thesis using world[OF bounds(1,2)] rust_encoded_tree_read[OF local_prefix bounds(1,2)] bounds(3) by simp
qed

theorem rust_through_tree_physical_both_orders:
  fixes prefix :: "nat \<Rightarrow> 64 word" and prior :: "16 word"
  assumes local_prefix: "\<And>q k u v. q < 4 \<Longrightarrow> k < 4 \<Longrightarrow> u < 8 \<Longrightarrow> v < 8 \<Longrightarrow>
    bit (prefix (child (child root q) k)) (encoded_morton u v) =
    faq_tree_cell pop child 3 (child (child root q) k) (int u) (int v)"
    and world: "\<And>x y. x < 32 \<Longrightarrow> y < 32 \<Longrightarrow>
      world (int x, int y) = faq_tree_cell pop child 5 root (int x) (int y)"
    and source: "rust_source_authenticate (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) = Some (of_nat i)"
    and inlet: "i < 16" and action: "a < 8"
    and charts: "f \<in> set encoded_legal_charts" "g \<in> set encoded_legal_charts"
    and weights: "length w = 4" and modulus: "unat d > 0"
  shows "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior f g w d \<and>
      rust_physical_values (of_nat i) prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
      map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
        (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    and "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior g f w d \<and>
      rust_physical_values (of_nat i) prior g f (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
      map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
        (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
proof -
  have ambient: "world q = encoded_parent_read
      (rust_encoded_assembled_words (encoded_tree_prefixes child root prefix)) (nat (fst q)) (nat (snd q))"
    if "seam_inside 0 q" for q
    by (rule rust_through_tree_world_agrees[OF local_prefix world that])
  have zero_bound: "(0::nat) < 16" by simp
  show "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior f g w d \<and>
      rust_physical_values (of_nat i) prior f g (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
      map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
        (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    using rust_physical_weighted_both_orders_and_crop(1)[OF source inlet action charts weights modulus ambient zero_bound zero_bound] by blast
  show "\<exists>u v. (u,v) = seam_weighted_ordered_values a world prior g f w d \<and>
      rust_physical_values (of_nat i) prior g f (encoded_inverse_seam (encoded_square_seams ! a)) w d = Some (u,v) \<and>
      map_option (\<lambda>j. 4 * Suc j) (rust_physical_first_hit (u,v)) =
        (if u \<noteq> 0 then Some 4 else if v \<noteq> 0 then Some 8 else None)"
    using rust_physical_weighted_both_orders_and_crop(2)[OF source inlet action charts weights modulus ambient zero_bound zero_bound] by blast
qed

text \<open>The producer returns a dead leaf on an epoch mismatch without setting
the allocation-failure flag. Consequently cache safety requires an external
epoch-stability guarantee; the mismatch branch alone is not a refusal.\<close>

lemma rust_encoded_parent_producer_refusal:
  assumes "\<not> enabled \<or> \<not> sector \<or> limit < 20000 \<or> level \<noteq> 5"
  shows "rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop failed dead result = (None, False)"
  using assms by (auto simp: rust_encoded_parent_produce_def)

lemma rust_encoded_parent_producer_failure_sticky:
  assumes admitted: "enabled" "sector" "20000 \<le> limit" "level = 5"
    and stable: "new_epoch = old_epoch"
    and failure: "before \<or> (crop \<noteq> None \<and> (after \<or> failed))"
  shows "rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop failed dead result = (Some dead, True)"
  using admitted stable failure by (auto simp: rust_encoded_parent_produce_def split: option.splits)

lemma rust_encoded_parent_epoch_change_requires_exclusion:
  assumes "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before" "new_epoch \<noteq> old_epoch" "crop \<noteq> None"
  shows "rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop failed dead result = (Some dead, False)"
  using assms by (auto simp: rust_encoded_parent_produce_def split: option.splits)

lemma rust_encoded_parent_producer_success:
  assumes "enabled" "sector" "20000 \<le> limit" "level = 5" "\<not> before"
    "new_epoch = old_epoch" "\<not> after" "crop \<noteq> None" "\<not> failed"
  shows "rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop failed dead result = (Some result, False)"
  using assms by (auto simp: rust_encoded_parent_produce_def split: option.splits)

text \<open>The source-linked scheduler sets its active flag around the
nonempty recursive call, and dense compaction starts with an asserted
safepoint. The epoch conclusion additionally requires the
caller-provided transition rule: an epoch change must require a GC safepoint.
This does not establish that rule for every arena writer or prove cache frames.\<close>

lemma rust_encoded_scheduler_excludes_safepoint:
  "\<not> rust_reserved_safe (rust_encoded_scheduler_window False) transaction"
  by (simp add: rust_encoded_scheduler_window_def rust_reserved_safe_def)

theorem rust_encoded_scheduler_epoch_stable:
  assumes changes_only_at_safepoint:
    "old_epoch \<noteq> new_epoch \<Longrightarrow> rust_reserved_safe (rust_encoded_scheduler_window False) transaction"
  shows "new_epoch = old_epoch"
  using changes_only_at_safepoint rust_encoded_scheduler_excludes_safepoint by blast

theorem rust_encoded_wave_cancellation_blocks_publication:
  fixes dead result :: 'a and produced :: "'a option \<times> bool" and crop :: "'b option"
  assumes enabled: "enabled" "sector" "20000 \<le> limit" "level = 5"
    and epoch: "new_epoch = old_epoch"
    and failed: "before \<or> (crop \<noteq> None \<and> (after \<or> alloc_failed))"
  defines "produced \<equiv> rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop alloc_failed dead result"
  shows "rust_encoded_wave_publish (fst produced) (snd produced) cancelled = None"
    and "\<not> rust_sat_fast_publication_gate (snd produced) probe_failed canonical_failed"
proof -
  have "produced = (Some dead, True)"
    unfolding produced_def by (rule rust_encoded_parent_producer_failure_sticky[OF enabled epoch failed])
  then show "rust_encoded_wave_publish (fst produced) (snd produced) cancelled = None"
    by (simp add: rust_encoded_wave_publish_def)
  from \<open>produced = (Some dead, True)\<close>
  show "\<not> rust_sat_fast_publication_gate (snd produced) probe_failed canonical_failed"
    by (simp add: rust_sat_fast_publication_gate_def)
qed

theorem rust_encoded_wave_no_epoch_mismatch_publication:
  fixes dead result :: 'a and produced :: "'a option \<times> bool" and crop :: "'b option"
    and enabled sector before after alloc_failed :: bool and limit level :: nat
  assumes transition: "old_epoch \<noteq> new_epoch \<Longrightarrow>
    rust_reserved_safe (rust_encoded_scheduler_window False) transaction"
  defines "produced \<equiv> rust_encoded_parent_produce enabled sector limit level before old_epoch new_epoch after crop alloc_failed dead result"
  shows "rust_encoded_wave_publish (fst produced) (snd produced) cancelled = None \<or>
    rust_encoded_wave_publish (fst produced) (snd produced) cancelled = Some result"
proof -
  have "new_epoch = old_epoch" by (rule rust_encoded_scheduler_epoch_stable[OF transition])
  then show ?thesis
    by (auto simp: produced_def rust_encoded_parent_produce_def rust_encoded_wave_publish_def split: option.splits)
qed

text \<open>The source-derived D4 adapter and packed glider crop meet here.
The selected payload and the physical materializer's frame relation are
explicit assumptions; this is not a cache-liveness or ownership proof.
An epoch equality alone does not authenticate an arbitrary cache payload.\<close>

theorem rust_encoded_cached_crop_frame:
  fixes materialized :: "(int \<times> int) \<Rightarrow> bool"
  assumes source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "x < 16" "y < 16" "cached < 8" "requested < 8"
    and frame: "materialized (integer_square_map (rust_d4_action (rust_group_adapter cached requested))
        15 (int x, int y)) = encoded_crop_bit (rust_glider_crop (of_nat inlet) 2) x y"
  shows "rust_glider_solve words 8 = Some (rust_glider_crop (of_nat inlet) 2, of_nat inlet)"
    and "materialized (integer_square_map (rust_d4_action (rust_group_adapter cached requested))
        15 (int x, int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x + 8, int y + 8)"
    and "integer_square_map (rust_d4_action (rust_group_adapter cached requested)) 15 (int x, int y) =
      integer_square_map (rust_d4_action (rust_d4_inverse_code cached)) 15
        (integer_square_map (rust_d4_action requested) 15 (int x, int y))"
proof -
  note crop = rust_glider_packed_crop_exact[OF source bounds(1-3), where n=8]
  show "rust_glider_solve words 8 = Some (rust_glider_crop (of_nat inlet) 2, of_nat inlet)"
    using crop(1) by simp
  show "materialized (integer_square_map (rust_d4_action (rust_group_adapter cached requested))
        15 (int x, int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x + 8, int y + 8)"
    using crop(3) frame by simp
  show "integer_square_map (rust_d4_action (rust_group_adapter cached requested)) 15 (int x, int y) =
      integer_square_map (rust_d4_action (rust_d4_inverse_code cached)) 15
        (integer_square_map (rust_d4_action requested) 15 (int x, int y))"
    by (rule rust_group_adapter_geometry[OF bounds(4,5)])
qed

text \<open>This binds the authoritative scalar hit's selected packed payload
and stored frame to the source-derived adapter. The cache's exact key, live
owner, and the materializer's physical frame relation remain assumptions.\<close>

lemma rust_encoded_owned_hit_selects_entry:
  assumes "allowed" "\<not> failed" "retained = Some (payload, cached) \<or>
    (retained = None \<and> active = Some (payload, cached))"
  shows "rust_encoded_owned_hit allowed retained active representative failed inv_fn materialize =
    Some (Some (materialize payload cached (inv_fn representative)))"
  using assms by (auto simp: rust_encoded_owned_hit_def)

lemma rust_encoded_owned_hit_refuses:
  "rust_encoded_owned_hit False retained active representative failed inv_fn materialize = None"
  "rust_encoded_owned_hit True None None representative failed inv_fn materialize = None"
  by (simp_all add: rust_encoded_owned_hit_def)

lemma rust_encoded_owned_hit_failed_materialization:
  assumes "allowed" "retained \<noteq> None \<or> active \<noteq> None"
  shows "rust_encoded_owned_hit allowed retained active representative True inv_fn materialize = Some None"
  using assms by (auto simp: rust_encoded_owned_hit_def split: option.splits prod.splits)

theorem rust_encoded_owned_hit_glider_crop:
  fixes materialize :: "'p \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> ((int \<times> int) \<Rightarrow> bool)"
  assumes selected: "retained = Some (payload,cached) \<or>
    (retained = None \<and> active = Some (payload,cached))"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "x < 16" "y < 16" "cached < 8" "requested < 8"
    and requested: "requested = rust_d4_inverse_code representative"
    and physical: "materialize payload cached requested
      (integer_square_map (rust_d4_action (rust_group_adapter cached requested)) 15 (int x,int y)) =
      encoded_crop_bit (rust_glider_crop (of_nat inlet) 2) x y"
  shows "rust_encoded_owned_hit True retained active representative False rust_d4_inverse_code materialize =
      Some (Some (materialize payload cached requested))"
    and "materialize payload cached requested
      (integer_square_map (rust_d4_action (rust_group_adapter cached requested)) 15 (int x,int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x+8,int y+8)"
proof -
  show "rust_encoded_owned_hit True retained active representative False rust_d4_inverse_code materialize =
      Some (Some (materialize payload cached requested))"
    using selected requested by (auto simp: rust_encoded_owned_hit_def)
  show "materialize payload cached requested
      (integer_square_map (rust_d4_action (rust_group_adapter cached requested)) 15 (int x,int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x+8,int y+8)"
    using rust_encoded_cached_crop_frame(2)[where materialized="materialize payload cached requested", OF source bounds physical] .
qed

text \<open>When the stored and requested frames agree, the checked adapter
selects the identity path. This removes the general transformed-materializer
premise, but still assumes the selected packed payload is decoded faithfully
at the queried cell and that the selected entry is the correct live result.\<close>

lemma rust_encoded_matching_frames_identity:
  assumes "cached < 8"
  shows "rust_group_adapter cached cached = 0"
proof -
  have table: "list_all (\<lambda>i. rust_group_adapter i i = 0) [0..<8]"
    by eval
  show ?thesis using table assms by (auto simp: list_all_iff)
qed

theorem rust_encoded_owned_hit_matching_frame_crop:
  fixes materialize :: "'p \<Rightarrow> nat \<Rightarrow> nat \<Rightarrow> ((int \<times> int) \<Rightarrow> bool)"
  assumes selected: "retained = Some (payload,cached) \<or>
    (retained = None \<and> active = Some (payload,cached))"
    and source: "rust_source_authenticate words = Some (of_nat inlet)"
    and bounds: "inlet < 16" "x < 16" "y < 16" "cached < 8"
    and requested: "cached = rust_d4_inverse_code representative"
    and payload: "materialize payload cached cached (int x,int y) =
      encoded_crop_bit (rust_glider_crop (of_nat inlet) 2) x y"
  shows "rust_encoded_owned_hit True retained active representative False rust_d4_inverse_code materialize =
      Some (Some (materialize payload cached cached))"
    and "rust_group_adapter cached cached = 0"
    and "materialize payload cached cached
      (integer_square_map (rust_d4_action (rust_group_adapter cached cached)) 15 (int x,int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x+8,int y+8)"
proof -
  have identity: "rust_group_adapter cached cached = 0"
    by (rule rust_encoded_matching_frames_identity[OF bounds(4)])
  have physical: "materialize payload cached cached
      (integer_square_map (rust_d4_action (rust_group_adapter cached cached)) 15 (int x,int y)) =
      encoded_crop_bit (rust_glider_crop (of_nat inlet) 2) x y"
    using payload identity by (simp add: rust_d4_action_def integer_square_map_def Let_def)
  show "rust_encoded_owned_hit True retained active representative False rust_d4_inverse_code materialize =
      Some (Some (materialize payload cached cached))"
    using selected requested by (auto simp: rust_encoded_owned_hit_def)
  show "rust_group_adapter cached cached = 0" by (rule identity)
  show "materialize payload cached cached
      (integer_square_map (rust_d4_action (rust_group_adapter cached cached)) 15 (int x,int y)) =
      synchronous_ticks 8 (\<lambda>p. p \<in> set (rust_source_cells (of_nat inlet))) (int x+8,int y+8)"
    using rust_encoded_cached_crop_frame(2)[where materialized="materialize payload cached cached", OF source bounds(1-3) bounds(4) bounds(4) physical] .
qed

text \<open>The source importer binds the completed packed-transform frame's
child permutation and allocation-failure barrier. Shared D4 routing establishes
the selected physical quadrant for bounded 16, 32 and 64 square charts. The
preceding traversal, child transform fidelity, interning and lifetimes remain
separate obligations.\<close>

theorem rust_encoded_transform_frame_route:
  fixes half action q x y :: nat and whole local :: "int \<times> int"
  assumes half: "half \<in> {8,16,32}" and action: "action < 8"
    and q: "q < 4" and x: "x < half" and y: "y < half"
  defines "whole \<equiv> rust_d4_coordinate action (int (2 * half - 1))
      (int (x + (if q mod 2 = 1 then half else 0)))
      (int (y + (if q div 2 = 1 then half else 0)))"
    and "local \<equiv> rust_d4_coordinate action (int (half - 1)) (int x) (int y)"
  shows "rust_encoded_transform_children (rust_uniform_quad_perms ! action) children ! q =
      children ! ((if fst whole < int half then 0 else 1) + (if snd whole < int half then 0 else 2))"
    and "fst whole mod int half = fst local" "snd whole mod int half = snd local"
proof -
  have route: "(if fst whole < int half then 0 else 1) + (if snd whole < int half then 0 else 2) =
       rust_uniform_quad_perms ! action ! q"
    "fst whole mod int half = fst local" "snd whole mod int half = snd local"
    using d4_quadrant_split_at[OF half action q x y] by (simp_all add: whole_def local_def)
  show "rust_encoded_transform_children (rust_uniform_quad_perms ! action) children ! q =
      children ! ((if fst whole < int half then 0 else 1) + (if snd whole < int half then 0 else 2))"
    using q route(1) by (simp add: rust_encoded_transform_children_def)
  show "fst whole mod int half = fst local" "snd whole mod int half = snd local" using route by simp_all
qed

lemma rust_encoded_transform_failure_not_memoized:
  "rust_encoded_transform_commit True result = None"
  "rust_encoded_transform_commit False result = Some result"
  by (simp_all add: rust_encoded_transform_commit_def)

text \<open>The parent cell relation follows from the checked child order and
one physical-cell relation per transformed child. This does not prove those
child relations or identify an interned node with the mathematical tree.\<close>

theorem rust_encoded_transform_parent_cells:
  fixes half action q x y :: nat and whole local :: "int \<times> int"
    and decoded :: "nat \<Rightarrow> int \<times> int \<Rightarrow> bool"
  assumes half: "half \<in> {8,16,32}" and action: "action < 8"
    and q: "q < 4" and x: "x < half" and y: "y < half"
    and children: "\<And>k u v. k < 4 \<Longrightarrow> u < half \<Longrightarrow> v < half \<Longrightarrow>
      decoded (child_ids ! k) (int u,int v) =
        decoded (children ! k)
          (rust_d4_coordinate action (int (half - 1)) (int u) (int v))"
    and permuted: "transformed = rust_encoded_transform_children (rust_uniform_quad_perms ! action) child_ids"
  defines "whole \<equiv> rust_d4_coordinate action (int (2 * half - 1))
      (int (x + (if q mod 2 = 1 then half else 0)))
      (int (y + (if q div 2 = 1 then half else 0)))"
  shows "decoded (transformed ! q) (int x,int y) =
    decoded (children ! ((if fst whole < int half then 0 else 1) +
                         (if snd whole < int half then 0 else 2)))
      (fst whole mod int half,snd whole mod int half)"
proof -
  note route = d4_quadrant_split_at[OF half action q x y]
  have permutation_table: "list_all (\<lambda>a. list_all (\<lambda>j. rust_uniform_quad_perms ! a ! j < 4) [0..<4]) [0..<8]"
    by eval
  have permutation_bound: "rust_uniform_quad_perms ! action ! q < 4"
    using permutation_table action q by (auto simp: list_all_iff)
  have selected: "transformed ! q = child_ids ! (rust_uniform_quad_perms ! action ! q)"
    using permuted q by (simp add: rust_encoded_transform_children_def)
  have local: "(fst whole mod int half,snd whole mod int half) =
       rust_d4_coordinate action (int (half - 1)) (int x) (int y)"
    using route by (cases "rust_d4_coordinate action (int (half - 1)) (int x) (int y)") (auto simp: whole_def)
  show ?thesis using children[OF permutation_bound x y] route local selected by (simp add: whole_def)
qed

text \<open>These are one-child obligations from the source-checked stack loop.
They do not establish cache validity or the recursive stack invariant.\<close>

lemma rust_encoded_transform_child_fidelity:
  assumes leaf: "leaf \<Longrightarrow> leaf_id = expected"
    and cache: "\<And>id. cached = Some id \<Longrightarrow> id = expected"
    and previous: "\<And>id. previous = Some id \<Longrightarrow> id = expected"
    and selected: "rust_encoded_transform_child leaf leaf_id cached previous = Some result"
  shows "result = expected"
  using assms by (cases leaf; cases cached; auto simp: rust_encoded_transform_child_def split: option.splits)

lemma rust_encoded_transform_duplicate_fidelity:
  assumes "j < i" "i < length children" "j < length ids"
    "children ! j = children ! i" "ids ! j = expected (children ! j)"
  shows "ids ! j = expected (children ! i)"
  using assms by simp

lemma rust_encoded_transform_completed_child:
  assumes "0 < next_child" "next_child \<le> length children"
  shows "rust_encoded_transform_complete children next_child result ! (next_child - 1) = result"
    and "j < length children \<Longrightarrow> j \<noteq> next_child - 1 \<Longrightarrow>
      rust_encoded_transform_complete children next_child result ! j = children ! j"
  using assms by (auto simp: rust_encoded_transform_complete_def nth_list_update)


text \<open>One completed recursive child extends an already correct parent prefix.
This is a local stack-frame invariant; the recursive child result, existing prefix,
and live node identity are premises, not established by this lemma.\<close>

lemma rust_encoded_transform_completed_prefix:
  assumes bounds: "0 < next_child" "next_child \<le> length children"
    and prefix: "\<And>j. j < next_child - 1 \<Longrightarrow> children ! j = expected j"
    and result: "result = expected (next_child - 1)"
  shows "\<forall>j<next_child. rust_encoded_transform_complete children next_child result ! j = expected j"
proof (intro allI impI)
  fix j assume j: "j < next_child"
  show "rust_encoded_transform_complete children next_child result ! j = expected j"
  proof (cases "j = next_child - 1")
    case True
    then show ?thesis using bounds result rust_encoded_transform_completed_child(1) by simp
  next
    case False
    then have earlier: "j < next_child - 1" using bounds j by arith
    have in_bounds: "j < length children" using j bounds by arith
    have unchanged: "rust_encoded_transform_complete children next_child result ! j = children ! j"
      using rust_encoded_transform_completed_child(2)[OF bounds in_bounds False] .
    show ?thesis using unchanged prefix[OF earlier] by simp
  qed
qed

end
