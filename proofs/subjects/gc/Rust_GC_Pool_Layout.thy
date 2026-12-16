theory Rust_GC_Pool_Layout
  imports Rust_GC_Pool_Address
begin

text \<open>The offsets are extracted from the pooled arms of the actual segment
constructor. Contiguity below does not establish that writes initialize each
region, that storage is exclusively owned, or that the offsets cannot overflow
Rust's usize; those are separate obligations.\<close>

lemma rust_gc_pool_layout_contiguous:
  "rust_gc_pool_offset_population_los base + 4096 = rust_gc_pool_offset_population_his base \<and>
   rust_gc_pool_offset_population_his base + 4096 = rust_gc_pool_offset_nes base \<and>
   rust_gc_pool_offset_nes base + 2048 = rust_gc_pool_offset_sws base \<and>
   rust_gc_pool_offset_sws base + 2048 = rust_gc_pool_offset_ses base \<and>
   rust_gc_pool_offset_ses base + 2048 = rust_gc_pool_offset_nws base \<and>
   rust_gc_pool_offset_nws base + 2048 = rust_gc_pool_offset_remap base \<and>
   rust_gc_pool_offset_remap base + 2048 = rust_gc_pool_offset_levels base \<and>
   rust_gc_pool_offset_levels base + 512 = rust_gc_pool_offset_mark_words base \<and>
   rust_gc_pool_offset_mark_words base + 64 = rust_gc_pool_offset_flags base \<and>
   rust_gc_pool_offset_flags base + 512 = rust_gc_pool_offset_orbit_words base \<and>
   rust_gc_pool_offset_orbit_words base + 2048 = rust_gc_pool_offset_generations base \<and>
   rust_gc_pool_offset_generations base + 2048 = base + 23616"
  by (simp add: rust_gc_pool_offset_population_los_def rust_gc_pool_offset_population_his_def
    rust_gc_pool_offset_nes_def rust_gc_pool_offset_sws_def rust_gc_pool_offset_ses_def
    rust_gc_pool_offset_nws_def rust_gc_pool_offset_remap_def rust_gc_pool_offset_levels_def
    rust_gc_pool_offset_mark_words_def rust_gc_pool_offset_flags_def rust_gc_pool_offset_orbit_words_def
    rust_gc_pool_offset_generations_def algebra_simps)


text \<open>These arithmetic separations assume an initialized segment with a
  checked usize-sized allocation. They do not establish ownership or lifetime.\<close>
lemma rust_gc_split_columns_no_alias:
  assumes rb: "r < 4096" and sb: "s < 4096"
    and usize_bound: "base + 23616 \<le> max_usize"
  shows "rust_gc_pool_offset_nes base + r div 2 \<noteq> rust_gc_pool_offset_remap base + s div 2 \<and>
    rust_gc_pool_offset_sws base + r div 2 \<noteq> rust_gc_pool_offset_remap base + s div 2 \<and>
    rust_gc_pool_offset_ses base + r div 2 \<noteq> rust_gc_pool_offset_remap base + s div 2 \<and>
    rust_gc_pool_offset_nws base + r div 2 \<noteq> rust_gc_pool_offset_remap base + s div 2 \<and>
    rust_gc_pool_offset_remap base + r div 2 \<noteq> rust_gc_pool_offset_generations base + s div 2 \<and>
    rust_gc_pool_offset_orbit_words base + r div 2 \<noteq> rust_gc_pool_offset_generations base + s div 2 \<and>
    rust_gc_pool_offset_levels base + r div 8 \<noteq> rust_gc_pool_offset_flags base + s div 8"
proof -
  have r2: "r div 2 < 2048" using rb by (simp add: div_less_iff_less_mult)
  have s2: "s div 2 < 2048" using sb by (simp add: div_less_iff_less_mult)
  have r8: "r div 8 < 512" using rb by (simp add: div_less_iff_less_mult)
  have s8: "s div 8 < 512" using sb by (simp add: div_less_iff_less_mult)
  show ?thesis using r2 s2 r8 s8 usize_bound
    by (simp add: rust_gc_pool_offset_nes_def rust_gc_pool_offset_sws_def
      rust_gc_pool_offset_ses_def rust_gc_pool_offset_nws_def rust_gc_pool_offset_remap_def
      rust_gc_pool_offset_generations_def rust_gc_pool_offset_orbit_words_def
      rust_gc_pool_offset_levels_def rust_gc_pool_offset_flags_def; linarith)
qed

lemma rust_gc_identity_columns_no_alias:
  assumes "r < 4096" "s < 4096" "base + 23616 \<le> max_usize"
  shows "rust_gc_pool_offset_flags base + r div 8 \<noteq>
         rust_gc_pool_offset_orbit_words base + s div 2"
proof -
  have r8: "r div 8 < 512" using assms(1) by (simp add: div_less_iff_less_mult)
  show ?thesis using r8 assms
    by (simp add: rust_gc_pool_offset_flags_def rust_gc_pool_offset_orbit_words_def; linarith)
qed


text \<open>These are the disjoint ranges named by the checked initialization
  routes. The theorem does not assert that the initializer has completed.\<close>
lemma rust_gc_initialization_regions_disjoint:
  "length rust_gc_initialized_intervals = 12 \<and> distinct rust_gc_initialized_intervals \<and>
   list_all (\<lambda>a. fst a + snd a \<le> 23616 \<and>
      list_all (\<lambda>b. a = b \<or> fst a + snd a \<le> fst b \<or> fst b + snd b \<le> fst a)
        rust_gc_initialized_intervals) rust_gc_initialized_intervals"
  by eval

end
