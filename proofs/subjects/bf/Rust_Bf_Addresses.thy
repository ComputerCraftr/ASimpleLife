theory Rust_Bf_Addresses
  imports Rust_Bf_Rom "HOL-Library.Multiset"
begin

text \<open>The two sorts may reorder whole groups. The following results use
  the permutation contract of the library sorts, without assuming an address
  result, uniqueness of writes, or enough space in the hash field.\<close>

lemma bf_group_occurrences:
  "mset (concat (map snd (rust_bf_group p gs))) =
    add_mset (fst p) (mset (concat (map snd gs)))"
  by (induction gs) (auto simp: ac_simps split: if_splits)

lemma bf_group_occurrences_fold:
  "mset (concat (map snd (foldl (\<lambda>gs p. rust_bf_group p gs) gs ps))) =
    mset (map fst ps) + mset (concat (map snd gs))"
  by (induction ps arbitrary: gs) (simp_all add: bf_group_occurrences ac_simps)

lemma rust_bf_rom_writes_once:
  assumes perm: "mset gs = mset (rust_bf_groups rows)"
  shows "mset (concat (map snd gs)) = mset [0..<length rows]"
proof -
  have "mset (concat (map snd gs)) = mset (concat (map snd (rust_bf_groups rows)))"
    by (simp only: mset_concat sum_mset_sum_list[symmetric] mset_map perm)
  then show ?thesis by (simp add: rust_bf_groups_def bf_group_occurrences_fold map_fst_zip)
qed

lemma bf_group_length_step:
  "length (rust_bf_group p gs) \<le> Suc (length gs)"
  by (induction gs) (auto split: if_splits)

lemma bf_group_length_fold:
  "length (foldl (\<lambda>gs p. rust_bf_group p gs) gs ps) \<le> length gs + length ps"
proof (induction ps arbitrary: gs)
  case Nil then show ?case by simp
next
  case (Cons p ps)
  show ?case using Cons.IH[of "rust_bf_group p gs"] bf_group_length_step[of p gs]
    by (simp; arith)
qed

lemma rust_bf_rom_hash_fits:
  assumes perm: "mset gs = mset (rust_bf_groups rows)" and size: "length rows \<le> 72"
  shows "length gs \<le> 1024"
proof -
  have "length (rust_bf_groups rows) \<le> length rows"
    using bf_group_length_fold[of "[]" "zip [0..<length rows] (map rust_bf_blank rows)"]
    by (simp add: rust_bf_groups_def)
  with mset_eq_length[OF perm] size show ?thesis by arith
qed

lemma bf_fill_length [simp]:
  "length (foldl (\<lambda>v i. v[i := b]) a indices) = length a"
  by (induction indices arbitrary: a) simp_all

lemma bf_fill_at:
  assumes "pc < length a"
  shows "foldl (\<lambda>v i. v[i := b]) a indices ! pc =
    (if pc \<in> set indices then b else a ! pc)"
  using assms by (induction indices arbitrary: a) (auto simp: nth_list_update)

lemma bf_scatter_at:
  assumes "pc < length a"
  shows "rust_bf_scatter gs h a ! pc =
    (case rust_bf_address gs pc of None \<Rightarrow> a ! pc
      | Some k \<Rightarrow> Some (rust_bf_lsb 10 (h+k)))"
  using assms
  by (induction gs arbitrary: h a) (auto simp: bf_fill_at split: option.splits if_splits)

theorem rust_bf_addresses_refine:
  assumes "pc < n"
  shows "rust_bf_addresses n gs ! pc = rust_bf_addr_bits gs pc"
  using assms by (simp add: rust_bf_addresses_def bf_scatter_at rust_bf_addr_bits_def
    split: option.splits)

lemma bf_scatter_length:
  "length (rust_bf_scatter gs h a) = length a"
  by (induction gs arbitrary: h a) simp_all

theorem rust_bf_entire_address_vector:
  "rust_bf_addresses n gs = map (rust_bf_addr_bits gs) [0..<n]"
proof (rule nth_equalityI)
  show "length (rust_bf_addresses n gs) = length (map (rust_bf_addr_bits gs) [0..<n])"
    by (simp add: rust_bf_addresses_def bf_scatter_length)
  fix i assume "i < length (rust_bf_addresses n gs)"
  then have valid: "i < n" by (simp add: rust_bf_addresses_def bf_scatter_length)
  show "rust_bf_addresses n gs ! i = map (rust_bf_addr_bits gs) [0..<n] ! i"
    using valid by (simp add: rust_bf_addresses_refine)
qed

theorem rust_bf_scattered_fetch:
  assumes perm: "mset gs = mset (rust_bf_groups rows)"
    and size: "length rows \<le> 72" and valid: "pc < length rows"
  shows "\<exists>bits. rust_bf_addresses (length rows) gs ! pc = Some bits \<and>
    bf_read_lsb bits < length gs \<and>
    bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits)) = rows ! pc"
  unfolding rust_bf_addresses_refine[OF valid]
  by (rule rust_bf_rom_two_table_lookup[OF mset_eq_setD[OF perm] rust_bf_rom_hash_fits[OF perm size] valid])


text \<open>One fetch reads the scattered address vector before committing a
pending PC write. The six control addresses use the MNZ projection, including
their no-op delay slots. The body has a separate instruction relation.\<close>

definition bf_scattered_word where
  "bf_scattered_word n gs p =
    (if p < n then
       (case rust_bf_addresses n gs ! p of None \<Rightarrow> None
        | Some bits \<Rightarrow> if bf_read_lsb bits < length gs
          then Some (bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits)))
          else None)
     else None)"

lemma bf_scattered_word_at:
  "p < n \<Longrightarrow> bf_scattered_word n gs p = bf_table_word gs p"
  by (simp add: bf_scattered_word_def rust_bf_addresses_refine bf_table_word_def)

definition bf_loop_controls :: "nat \<Rightarrow> nat \<Rightarrow> nat set" where
  "bf_loop_controls pc size_body =
    {pc, Suc pc, pc+2, Suc (pc+2), pc+4+size_body, Suc (pc+4+size_body)}"

fun bf_instruction_tick where
  "bf_instruction_tick controls n gs decode ordinary ((p,s),pending) next =
    (if p \<in> controls then
       (case bf_scattered_word n gs p of None \<Rightarrow> False
        | Some row \<Rightarrow> (let (c,d) = decode s row;
                             effective = (case pending of None \<Rightarrow> p | Some v \<Rightarrow> v)
                         in next = ((Suc effective,s),if c = (0::nat) then None else Some d)))
     else ordinary ((p,s),pending) next)"

definition bf_instruction_pair ::
  "('a \<times> nat option \<Rightarrow> 'a \<times> nat option \<Rightarrow> bool) \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> bool" where
  "bf_instruction_pair tick a b \<longleftrightarrow> (tick ^^ 2) (a,None) (b,None)"

lemma bf_pair_ticks:
  assumes run: "(bf_instruction_pair tick ^^ k) a b"
  shows "(tick ^^ (2*k)) (a,None) (b,None)"
  using run
proof (induction k arbitrary: b)
  case 0 then show ?case by simp
next
  case (Suc k)
  from Suc.prems obtain mid where pre: "(bf_instruction_pair tick ^^ k) a mid"
    and last: "bf_instruction_pair tick mid b"
    by (auto elim: relpowp_Suc_E)
  have cost: "2 * Suc k = 2*k + 2" by simp
  show ?case unfolding cost relpowp_add[where P=tick and m="2*k" and n=2]
    using Suc.IH[OF pre] last unfolding bf_instruction_pair_def by blast
qed

lemma bf_slot_operands:
  assumes "bf_delay_pair [(p,c,d),(Suc p,x,y)] = Some q"
  shows "x = 0 \<and> y = 0 \<and> q = (if c = 0 then p+2 else Suc d)"
  using assms by (cases x; cases y; simp_all split: if_splits)

lemma bf_scattered_branch_ticks:
  assumes active: "p \<in> controls" "Suc p \<in> controls" and valid: "Suc p < n"
    and pair: "bf_delay_pair (bf_table_pair gs decode p s) = Some q"
  shows "bf_instruction_pair (bf_instruction_tick controls n gs decode ordinary) (p,s) (q,s)"
proof -
  obtain a b where one: "bf_table_word gs p = Some a"
    and two: "bf_table_word gs (Suc p) = Some b"
    using pair by (cases "bf_table_word gs p"; cases "bf_table_word gs (Suc p)";
      auto simp: bf_table_pair_def)
  obtain c d where cmd: "decode s a = (c,d)" by (cases "decode s a") simp
  obtain x y where slot: "decode s b = (x,y)" by (cases "decode s b") simp
  have ops: "x = 0 \<and> y = 0 \<and> q = (if c = 0 then p+2 else Suc d)"
    by (rule bf_slot_operands[where p=p and c=c and d=d])
       (use pair in \<open>simp add: bf_table_pair_def one two cmd slot\<close>)
  let ?tick = "bf_instruction_tick controls n gs decode ordinary"
  let ?mid = "((Suc p,s), if c = 0 then None else Some d)"
  have bound: "p < n" using valid by arith
  have first: "?tick ((p,s),None) ?mid"
    by (simp add: active bf_scattered_word_at[OF bound] one cmd)
  have second: "?tick ?mid ((q,s),None)"
    using ops by (cases "c = 0"; simp add: active bf_scattered_word_at[OF valid] two slot numeral_eq_Suc)
  have "(?tick ^^ Suc (Suc 0)) ((p,s),None) ((q,s),None)"
    by (rule relpowp_Suc_I[where y="?mid"], rule relpowp_Suc_I[where y="((p,s),None)"],
        rule relpowp_0_I, rule first, rule second)
  then show ?thesis by (simp add: bf_instruction_pair_def numeral_eq_Suc)
qed

theorem rust_bf_scattered_loop_ticks:
  fixes cell :: "'s \<Rightarrow> nat"
    and decode :: "'s \<Rightarrow> bool list \<Rightarrow> nat \<times> nat"
    and pc size_body :: nat and rows :: "bool list list"
    and gs :: "(bool option list \<times> nat list) list"
    and ordinary :: "(nat \<times> 's) \<times> nat option \<Rightarrow> (nat \<times> 's) \<times> nat option \<Rightarrow> bool"
  defines "tick \<equiv> bf_instruction_tick (bf_loop_controls pc size_body) (length rows) gs decode ordinary"
  assumes start: "0 < pc" and size: "length rows \<le> 72"
    and perm: "mset gs = mset (rust_bf_groups rows)"
    and layout: "\<And>s. bf_decoded_code rows decode s =
      code_pre s @ take 4 (rust_bf_loop_rom pc size_body (cell s)) @
      code_inner s @ drop 4 (rust_bf_loop_rom pc size_body (cell s)) @ code_post s"
    and prefix_len: "\<And>s. length (code_pre s) = pc"
    and body_len: "\<And>s. length (code_inner s) = size_body"
    and body_refines: "\<And>s k t. body s k t \<Longrightarrow>
      (bf_instruction_pair tick ^^ k) (pc+4,s) (pc+4+size_body,t)"
    and source_run: "bf_while_run cell body s n m u"
  shows "(tick ^^ (2*(m + 2 * Suc n))) ((pc,s),None) ((pc+4+size_body+2,u),None)"
proof -
  have len: "length rows = pc + (4 + (size_body + (2 + length (code_post s))))"
    using arg_cong[OF layout[of s], of length]
    by (simp add: bf_decoded_code_def prefix_len body_len rust_bf_loop_rom_def)
  have fits: "pc + 4 + size_body < 4094" using len size by arith
  have branch: "\<And>p s q. p \<in> {pc,pc+2,pc+4+size_body} \<Longrightarrow>
    bf_delay_pair (bf_table_pair gs decode p s) = Some q \<Longrightarrow>
    bf_instruction_pair tick (p,s) (q,s)"
    unfolding tick_def
    by (rule bf_scattered_branch_ticks; use len in \<open>auto simp: bf_loop_controls_def\<close>)
  show ?thesis
    by (rule bf_pair_ticks, rule rust_bf_loop_table_execution[OF start fits
        mset_eq_setD[OF perm] rust_bf_rom_hash_fits[OF perm size] layout prefix_len
        body_len branch body_refines source_run])
qed

end
