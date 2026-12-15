theory Rust_Bf_Rom
  imports Rust_Bf_Cpu
begin

text \<open>The imported row is the source-checked field-reversal expression.
This decoder is specified independently by fixed physical field offsets. These
facts address the 41-bit instruction word before its hash-table placement;
the lookup theorem below starts from these rows.\<close>

definition bf_rom_decode :: "bool list \<Rightarrow> (bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list \<times> bool list)" where
  "bf_rom_decode row =
    (rev (take 3 row), rev (take 8 (drop 3 row)),
     rev (take 2 (drop 11 row)), rev (take 16 (drop 13 row)),
     rev (take 2 (drop 29 row)), rev (take 8 (drop 31 row)),
     rev (take 2 (drop 39 row)))"

lemma rust_bf_rom_row_width:
  assumes "length op = 3" "length v1 = 8" "length m1 = 2"
    "length v2 = 16" "length m2 = 2" "length v3 = 8" "length m3 = 2"
  shows "length (rust_bf_rom_row op v1 m1 v2 m2 v3 m3) = 41"
  using assms by (simp add: rust_bf_rom_row_def)

lemma rust_bf_rom_decoder_inverse:
  assumes "length op = 3" "length v1 = 8" "length m1 = 2"
    "length v2 = 16" "length m2 = 2" "length v3 = 8" "length m3 = 2"
  shows "bf_rom_decode (rust_bf_rom_row op v1 m1 v2 m2 v3 m3) = (op,v1,m1,v2,m2,v3,m3)"
  using assms by (simp add: bf_rom_decode_def rust_bf_rom_row_def take_append drop_append)

text \<open>None denotes an omitted leading zero. This logical decoding
convention does not establish the Life evolution of a ROM pattern.\<close>

definition bf_read_columns :: "bool option list \<Rightarrow> bool list" where
  "bf_read_columns w = map (\<lambda>b. b = Some True) w"

lemma bf_blank_inverse [simp]: "bf_read_columns (rust_bf_blank w) = w"
  unfolding bf_read_columns_def by (induction w) (auto simp: comp_def split: if_splits)

definition bf_entries :: "('a \<times> nat list) list \<Rightarrow> (nat \<times> 'a) set" where
  "bf_entries gs = {(pc,w). \<exists>g \<in> set gs. pc \<in> set (snd g) \<and> w = fst g}"

lemma bf_entries_cons:
  "bf_entries (g # gs) = {(pc,w). pc \<in> set (snd g) \<and> w = fst g} \<union> bf_entries gs"
  unfolding bf_entries_def by auto

lemma bf_group_step:
  "bf_entries (rust_bf_group p gs) = insert p (bf_entries gs)"
proof (induction gs)
  case Nil then show ?case by (cases p) (auto simp: bf_entries_def)
next
  case (Cons g gs) then show ?case
    by (cases p) (auto simp: bf_entries_cons split: if_splits)
qed

lemma bf_group_fold:
  "bf_entries (foldl (\<lambda>gs p. rust_bf_group p gs) gs ps) =
     set ps \<union> bf_entries gs"
  by (induction ps arbitrary: gs) (auto simp: bf_group_step)

lemma rust_bf_grouping_exact:
  "(pc,w) \<in> bf_entries (rust_bf_groups rows) \<longleftrightarrow>
    pc < length rows \<and> w = rust_bf_blank (rows ! pc)"
  unfolding rust_bf_groups_def bf_group_fold
  by (auto simp: bf_entries_def set_zip intro!: exI[of _ pc])

lemma bf_no_address:
  "rust_bf_address gs pc = None \<longleftrightarrow> (\<forall>g \<in> set gs. pc \<notin> set (snd g))"
  by (induction gs) (auto split: option.splits if_splits)

lemma bf_selected_group:
  "rust_bf_address gs pc = Some h \<Longrightarrow> h < length gs \<and> pc \<in> set (snd (gs ! h))"
  by (induction gs arbitrary: h) (auto split: option.splits if_splits)

fun bf_read_lsb :: "nat list \<Rightarrow> nat" where
  "bf_read_lsb [] = 0"
| "bf_read_lsb (b # bs) = b + 2 * bf_read_lsb bs"

lemma bf_read_hash:
  "n < 2 ^ k \<Longrightarrow> bf_read_lsb (rust_bf_lsb k n) = n"
proof (induction k arbitrary: n)
  case 0 then show ?case by simp
next
  case (Suc k)
  have small: "n div 2 < 2 ^ k" using Suc.prems
    by (simp add: div_less_iff_less_mult power_Suc)
  show ?case using Suc.IH[OF small] by simp
qed

text \<open>Both sorts only reorder complete groups. Any order preserving the
group set works, including ties in the frequency sort. The bound is the
successful encoder's instruction-table guard.\<close>

theorem rust_bf_rom_two_table_lookup:
  assumes order: "set gs = set (rust_bf_groups rows)"
    and cap: "length gs \<le> 1024" and valid: "pc < length rows"
  shows "\<exists>bits. rust_bf_addr_bits gs pc = Some bits \<and>
    bf_read_lsb bits < length gs \<and>
    bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits)) = rows ! pc"
proof -
  have entries: "bf_entries gs = bf_entries (rust_bf_groups rows)"
    unfolding bf_entries_def by (simp only: order)
  have present: "(pc,rust_bf_blank (rows ! pc)) \<in> bf_entries gs"
    using valid by (simp add: entries rust_bf_grouping_exact)
  have "rust_bf_address gs pc \<noteq> None"
    using present unfolding bf_no_address bf_entries_def by auto
  then obtain h where h: "rust_bf_address gs pc = Some h" by auto
  have selected: "h < length gs \<and> pc \<in> set (snd (gs ! h))"
    by (rule bf_selected_group[OF h])
  have pair: "(pc,fst (gs ! h)) \<in> bf_entries gs"
    unfolding bf_entries_def using selected by (auto intro!: bexI[of _ "gs ! h"])
  have word: "fst (gs ! h) = rust_bf_blank (rows ! pc)"
    using pair by (simp add: entries rust_bf_grouping_exact)
  have small: "h < 2 ^ 10" using selected cap by (simp; arith)
  have decode: "bf_read_lsb (rust_bf_lsb 10 h) = h" by (rule bf_read_hash[OF small])
  have read: "bf_read_columns (rust_bf_word_at gs h) = rows ! pc"
    using bf_blank_inverse[of "rows ! pc"]
    by (auto simp: rust_bf_word_at_def Let_def word bf_read_columns_def comp_def split: if_splits)
  show ?thesis
    by (rule exI[of _ "rust_bf_lsb 10 h"]) (simp only: rust_bf_addr_bits_def h decode read option.map selected conjunct1[OF selected] simp_thms)
qed

corollary rust_bf_rom_fetch_fields:
  assumes "set gs = set (rust_bf_groups rows)" "length gs \<le> 1024" "pc < length rows"
    and row: "rows ! pc = rust_bf_rom_row op v1 m1 v2 m2 v3 m3"
    and widths: "length op = 3" "length v1 = 8" "length m1 = 2"
    "length v2 = 16" "length m2 = 2" "length v3 = 8" "length m3 = 2"
  shows "\<exists>bits. rust_bf_addr_bits gs pc = Some bits \<and> bf_read_lsb bits < length gs \<and>
    bf_rom_decode (bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits))) =
      (op,v1,m1,v2,m2,v3,m3)"
  using rust_bf_rom_two_table_lookup[OF assms(1-3)]
    rust_bf_rom_decoder_inverse[OF widths] row by metis


text \<open>Read a control pair from the reordered ROM. A missing address or
an out-of-range word index fails the fetch. The decoder resolves operands
against the current state, so the loop header can read a different byte on
every visit. The layout premise below concerns the original instruction
rows before grouping; it does not assume any lookup result.\<close>

definition bf_table_word where
  "bf_table_word gs p = (case rust_bf_addr_bits gs p of
     None \<Rightarrow> None
   | Some bits \<Rightarrow> if bf_read_lsb bits < length gs
       then Some (bf_read_columns (rust_bf_word_at gs (bf_read_lsb bits)))
       else None)"

lemma rust_bf_table_word_at:
  assumes "set gs = set (rust_bf_groups rows)" "length gs \<le> 1024" "p < length rows"
  shows "bf_table_word gs p = Some (rows ! p)"
  using rust_bf_rom_two_table_lookup[OF assms]
  by (auto simp: bf_table_word_def)

definition bf_table_pair where
  "bf_table_pair gs decode p s =
    (case (bf_table_word gs p, bf_table_word gs (Suc p)) of
      (Some a, Some b) \<Rightarrow> [(p, decode s a), (Suc p, decode s b)]
    | _ \<Rightarrow> [])"

definition bf_decoded_code where
  "bf_decoded_code rows decode s =
     map (\<lambda>p. (p, decode s (rows ! p))) [0..<length rows]"

lemma rust_bf_table_pair_at:
  assumes order: "set gs = set (rust_bf_groups rows)" and cap: "length gs \<le> 1024"
    and valid: "Suc p < length rows"
  shows "bf_table_pair gs decode p s = take 2 (drop p (bf_decoded_code rows decode s))"
proof -
  have first: "p < length rows" using valid by arith
  have span: "take 2 (drop p [0..<length rows]) = [p, Suc p]"
    using valid by (simp add: numeral_eq_Suc)
  show ?thesis
    unfolding bf_table_pair_def bf_decoded_code_def
    by (simp only: rust_bf_table_word_at[OF order cap first]
        rust_bf_table_word_at[OF order cap valid] drop_map take_map span, simp)
qed

theorem rust_bf_loop_table_execution:
  fixes cell :: "'s \<Rightarrow> nat"
    and step :: "nat \<times> 's \<Rightarrow> nat \<times> 's \<Rightarrow> bool"
    and decode :: "'s \<Rightarrow> bool list \<Rightarrow> nat \<times> nat"
  assumes start: "0 < pc" and fits: "pc + 4 + size_body < 4094"
    and order: "set gs = set (rust_bf_groups rows)" and cap: "length gs \<le> 1024"
    and layout: "\<And>s. bf_decoded_code rows decode s =
      code_pre s @ take 4 (rust_bf_loop_rom pc size_body (cell s)) @
      code_inner s @ drop 4 (rust_bf_loop_rom pc size_body (cell s)) @ code_post s"
    and prefix_len: "\<And>s. length (code_pre s) = pc"
    and body_len: "\<And>s. length (code_inner s) = size_body"
    and branch: "\<And>p s q. p \<in> {pc,pc+2,pc+4+size_body} \<Longrightarrow>
      bf_delay_pair (bf_table_pair gs decode p s) = Some q \<Longrightarrow> step (p,s) (q,s)"
    and body_refines: "\<And>s k t. body s k t \<Longrightarrow> (step ^^ k) (pc+4,s) (pc+4+size_body,t)"
    and source_run: "bf_while_run cell body s n m u"
  shows "(step ^^ (m + 2 * Suc n)) (pc,s) (pc+4+size_body+2,u)"
proof -
  have len: "length rows = pc + (4 + (size_body + (2 + length (code_post s))))"
    using arg_cong[OF layout[of s], of length]
    by (simp add: bf_decoded_code_def prefix_len body_len rust_bf_loop_rom_def)
  have h: "Suc pc < length rows" and e: "Suc (pc+2) < length rows"
    and b: "Suc (pc+4+size_body) < length rows" using len by arith+
  have skip_header: "drop (4 + n) (w # x # y # z # xs) = drop n xs" for n w x y z xs
    by (simp add: numeral_eq_Suc)
  show ?thesis
    apply (rule rust_bf_loop_execution(1)[OF start fits _ _ _ branch body_refines source_run])
    apply (simp_all only: rust_bf_table_pair_at[OF order cap h] rust_bf_table_pair_at[OF order cap e]
         rust_bf_table_pair_at[OF order cap b] layout)
    by (simp_all add: prefix_len body_len rust_bf_loop_rom_def skip_header)
qed


end
