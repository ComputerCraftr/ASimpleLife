theory Rust_Through_Chronology_Bridge
  imports Rust_Through_Session_Total Rust_Encoded_Weighted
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
end
