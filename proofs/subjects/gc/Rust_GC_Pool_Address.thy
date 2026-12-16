theory Rust_GC_Pool_Address
  imports Rust_Import
begin

text \<open>The model represents each LoanTile as three u64 words. The source
import checks the production reader and writer and lowers their quotient and
remainder expressions. Successful use requires a valid Rust slice, exclusive
mutable ownership, initialized words, and a faithful representation of each
tile. The freshness check alone does not prove the epoch is changed on every
pool lifecycle mutation.\<close>

lemma rust_gc_pool_address_injective:
  assumes "rust_gc_pool_tile_index a = rust_gc_pool_tile_index b"
    "rust_gc_pool_tile_lane a = rust_gc_pool_tile_lane b"
  shows "a = b"
proof -
  have q: "a div 3 = b div 3" and r: "a mod 3 = b mod 3"
    using assms by (simp_all add: rust_gc_pool_tile_index_def rust_gc_pool_tile_lane_def)
  have "a = a div 3 * 3 + a mod 3" by (simp add: div_mult_mod_eq)
  also have "... = b div 3 * 3 + b mod 3" by (simp only: q r)
  also have "... = b" by (simp add: div_mult_mod_eq)
  finally show ?thesis .
qed

lemma rust_gc_pool_lane_bound:
  "rust_gc_pool_tile_lane word < 3"
  by (simp add: rust_gc_pool_tile_lane_def)

lemma rust_gc_pool_read_after_write:
  assumes "rust_gc_pool_tile_index word < length pool"
    "length (pool ! rust_gc_pool_tile_index word) = 3"
  shows "rust_gc_pool_read (rust_gc_pool_write pool word value) word = value"
  using assms rust_gc_pool_lane_bound[of word]
  by (simp add: rust_gc_pool_read_def rust_gc_pool_write_def)

lemma rust_gc_pool_write_other_word:
  assumes "a \<noteq> b" "rust_gc_pool_tile_index a < length pool"
    "rust_gc_pool_tile_index b < length pool"
    "length (pool ! rust_gc_pool_tile_index a) = 3"
    "length (pool ! rust_gc_pool_tile_index b) = 3"
  shows "rust_gc_pool_read (rust_gc_pool_write pool a value) b = rust_gc_pool_read pool b"
proof (cases "rust_gc_pool_tile_index a = rust_gc_pool_tile_index b")
  case True
  have "rust_gc_pool_tile_lane a \<noteq> rust_gc_pool_tile_lane b"
    using assms(1) True rust_gc_pool_address_injective by blast
  then show ?thesis
    using assms True rust_gc_pool_lane_bound[of b]
    by (simp add: rust_gc_pool_read_def rust_gc_pool_write_def)
next
  case False
  then show ?thesis
    using assms by (simp add: rust_gc_pool_read_def rust_gc_pool_write_def)
qed


text \<open>Sequential word stores preserve an initialized source word when
  every destination is a different valid word. This does not establish the
  Rust owner's lifetime or that its source words are live.\<close>
definition rust_gc_pool_write_batch :: "64 word list list \<Rightarrow> (nat \<times> 64 word) list \<Rightarrow> 64 word list list" where
  "rust_gc_pool_write_batch pool writes = foldl (\<lambda>p (word, payload). rust_gc_pool_write p word payload) pool writes"

lemma rust_gc_pool_write_preserves_shape:
  assumes shape: "\<forall>i<length pool. length (pool ! i) = 3"
  shows "length (rust_gc_pool_write pool word payload) = length pool \<and>
    (\<forall>i<length (rust_gc_pool_write pool word payload). length (rust_gc_pool_write pool word payload ! i) = 3)"
proof (intro conjI allI impI)
  show "length (rust_gc_pool_write pool word payload) = length pool"
    by (simp add: rust_gc_pool_write_def)
  fix i assume bound: "i < length (rust_gc_pool_write pool word payload)"
  have ib: "i < length pool" using bound by (simp add: rust_gc_pool_write_def)
  show "length (rust_gc_pool_write pool word payload ! i) = 3"
  proof (cases "i = rust_gc_pool_tile_index word")
    case True
    then show ?thesis using ib shape by (simp add: rust_gc_pool_write_def)
  next
    case False
    then show ?thesis using ib shape by (simp add: rust_gc_pool_write_def)
  qed
qed

lemma rust_gc_pool_batch_preserves_source:
  assumes source: "rust_gc_pool_tile_index source < length pool"
    and shape: "\<forall>i<length pool. length (pool ! i) = 3"
    and destinations: "\<forall>w\<in>fst ` set writes. w \<noteq> source \<and> rust_gc_pool_tile_index w < length pool"
  shows "rust_gc_pool_read (rust_gc_pool_write_batch pool writes) source = rust_gc_pool_read pool source"
  using source shape destinations
proof (induction writes arbitrary: pool)
  case Nil
  then show ?case by (simp add: rust_gc_pool_write_batch_def)
next
  case (Cons item rest)
  obtain word payload where item: "item = (word, payload)" by (cases item)
  let ?next = "rust_gc_pool_write pool word payload"
  have valid_word: "word \<noteq> source" "rust_gc_pool_tile_index word < length pool"
    using Cons.prems(3) item by auto
  have valid_source: "rust_gc_pool_tile_index source < length pool" using Cons.prems(1) .
  have lengths: "length (pool ! rust_gc_pool_tile_index word) = 3"
    "length (pool ! rust_gc_pool_tile_index source) = 3"
    using Cons.prems(2) valid_word valid_source by auto
  have read: "rust_gc_pool_read ?next source = rust_gc_pool_read pool source"
    using rust_gc_pool_write_other_word[OF valid_word(1) valid_word(2) valid_source lengths] .
  have shape_next: "length ?next = length pool" "\<forall>i<length ?next. length (?next ! i) = 3"
    using rust_gc_pool_write_preserves_shape[OF Cons.prems(2), of word payload] by auto
  have rest_valid: "\<forall>w\<in>fst ` set rest. w \<noteq> source \<and> rust_gc_pool_tile_index w < length ?next"
    using Cons.prems(3) item shape_next by auto
  have source_next: "rust_gc_pool_tile_index source < length ?next" using valid_source shape_next by simp
  have rest_read: "rust_gc_pool_read (rust_gc_pool_write_batch ?next rest) source = rust_gc_pool_read ?next source"
    by (rule Cons.IH[OF source_next shape_next(2) rest_valid])
  show ?case using rest_read read item by (simp add: rust_gc_pool_write_batch_def)
qed

lemma rust_gc_pool_stale_epoch_refuses:
  assumes "epoch \<noteq> saved_epoch"
  shows "\<not> rust_gc_pool_fresh saved_used saved_epoch saved_len saved_capacity saved_address
    used epoch len capacity address"
  using assms by (simp add: rust_gc_pool_fresh_def)

lemma rust_gc_pool_claim_bounds:
  assumes "rust_gc_pool_claim max_usize missing used tile_count = Some start"
  shows "start = used \<and> missing = 1 \<and> used + 23616 \<le> max_usize \<and>
    used + 23616 \<le> tile_count * 3"
  using assms by (auto simp: rust_gc_pool_claim_def split: if_splits)

lemma rust_gc_pool_claim_disjoint_prior:
  assumes claim: "rust_gc_pool_claim max_usize missing used tile_count = Some start"
    and prior: "word < used"
  shows "word \<notin> {start..<start + 23616}"
  using rust_gc_pool_claim_bounds[OF claim] prior by auto

end
