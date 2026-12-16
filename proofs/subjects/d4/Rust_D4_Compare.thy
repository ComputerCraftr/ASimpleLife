theory Rust_D4_Compare
  imports Rust_D4_Physical
begin

text \<open>The source importer checks the actual owner-frame child walk, the
old oriented-key construction, and the join-sort comparator. These results
concern their observable first-difference selection and the key projection.
They assume the owner metadata and frame action are stable during a comparison;
they do not prove arena liveness, reclamation, or the frame action itself.\<close>

lemma rust_d4_find_zip_maps:
  "List.find (\<lambda>(x,y). x \<noteq> y) (zip (map left xs) (map right xs)) =
    map_option (\<lambda>i. (left i,right i)) (List.find (\<lambda>i. left i \<noteq> right i) xs)"
  by (induction xs) auto

theorem rust_d4_lazy_first_difference_exact:
  "rust_compare_lazy_pair left right = rust_compare_eager_pair left right"
  by (simp add: rust_compare_lazy_pair_def rust_compare_eager_pair_def rust_d4_find_zip_maps)

lemma rust_d4_oriented_children_index:
  assumes "i < 4"
  shows "rust_compare_oriented_children frame perm children ! i = frame (children ! (perm ! i))"
proof -
  have "i = 0 \<or> i = 1 \<or> i = 2 \<or> i = 3" using assms by arith
  then show ?thesis by (auto simp: rust_compare_oriented_children_def)
qed

theorem rust_d4_lazy_framed_children_exact:
  "rust_compare_lazy_pair (\<lambda>i. left_frame (left_children ! (left_perm ! i)))
      (\<lambda>i. right_frame (right_children ! (right_perm ! i))) =
    List.find (\<lambda>(x,y). x \<noteq> y)
      (zip (rust_compare_oriented_children left_frame left_perm left_children)
           (rust_compare_oriented_children right_frame right_perm right_children))"
  by (simp add: rust_compare_lazy_pair_def rust_compare_oriented_children_def rust_d4_find_zip_maps)

lemma rust_d4_key_fingerprint_irrelevant:
  "rust_compare_key_fields level children fingerprint = rust_compare_key_fields level children other"
  by (simp add: rust_compare_key_fields_def)

fun rust_d4_comparison_trace ::
  "nat \<Rightarrow> ('a \<Rightarrow> 'a \<Rightarrow> bool) \<Rightarrow> ('a \<Rightarrow> 'a \<Rightarrow> ('a \<times> 'a) option) \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> ('a \<times> 'a) list" where
  "rust_d4_comparison_trace 0 stop next left right = []"
| "rust_d4_comparison_trace (Suc fuel) stop next left right =
    (if stop left right then [] else
      case next left right of None \<Rightarrow> []
      | Some (a,b) \<Rightarrow> (a,b) # rust_d4_comparison_trace fuel stop next a b)"

theorem rust_d4_recursive_lazy_trace_exact:
  "rust_d4_comparison_trace fuel stop
      (\<lambda>left right. rust_compare_lazy_pair (children left) (children right)) left right =
    rust_d4_comparison_trace fuel stop
      (\<lambda>left right. rust_compare_eager_pair (children left) (children right)) left right"
  by (induction fuel arbitrary: left right)
     (auto simp: rust_d4_lazy_first_difference_exact split: option.splits prod.splits)

fun rust_d4_comparison_result ::
  "nat \<Rightarrow> ('a \<Rightarrow> 'a \<Rightarrow> int option) \<Rightarrow> ('a \<Rightarrow> 'a \<Rightarrow> ('a \<times> 'a) option) \<Rightarrow> 'a \<Rightarrow> 'a \<Rightarrow> int option" where
  "rust_d4_comparison_result 0 terminal next left right = None"
| "rust_d4_comparison_result (Suc fuel) terminal next left right =
    (case terminal left right of Some result \<Rightarrow> Some result
     | None \<Rightarrow> (case next left right of None \<Rightarrow> Some 0
       | Some (a,b) \<Rightarrow> rust_d4_comparison_result fuel terminal next a b))"

theorem rust_d4_recursive_lazy_result_exact:
  "rust_d4_comparison_result fuel terminal
      (\<lambda>left right. rust_compare_lazy_pair (children left) (children right)) left right =
    rust_d4_comparison_result fuel terminal
      (\<lambda>left right. rust_compare_eager_pair (children left) (children right)) left right"
  by (induction fuel arbitrary: left right)
     (auto simp: rust_d4_lazy_first_difference_exact split: option.splits prod.splits)

text \<open>The Rust importer checks the level and leaf guards, then follows
exactly the selected child pair on each iteration. The finite trace theorem
uses the same stop guards and stable child function for both walks, and does
not establish those guards, owner liveness, or termination. Fingerprints remain required by
actual interning and probing; this result applies only to ordering.\<close>

end
