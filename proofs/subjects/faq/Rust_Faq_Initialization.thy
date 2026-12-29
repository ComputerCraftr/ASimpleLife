theory Rust_Faq_Initialization
  imports Rust_Faq_Contraction Rust_Chart_Frame
begin

unbundle bit_operations_syntax

text \<open>The extracted initial layout covers required coordinates and the
actual source port lookup. The per-cell model assumes a pure reader function and the imported
chart-point semantics. The array proof uses the same reader throughout.
The caller's guard and mutable-reader refinement remain separate obligations.\<close>

definition faq_expected_port :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "faq_expected_port x y =
    (if (x,y) = (5,4) then Some 0 else if (x,y) = (9,4) then Some 1
     else if (x,y) = (5,7) then Some 2 else if (x,y) = (9,7) then Some 3
     else if (x,y) = (5,10) then Some 4 else if (x,y) = (9,10) then Some 5
     else None)"

theorem rust_faq_initial_port_layout_refines:
  "rust_faq_init_sources = map (\<lambda>i. (i, i mod 16, i div 16,
      faq_expected_port (i mod 16) (i div 16))) (rust_faq_required ! 0)"
  by eval

lemma faq_find_mapped_key:
  assumes "i \<in> set xs"
  shows "List.find (\<lambda>entry. fst entry = i) (map (\<lambda>j. (j, f j)) xs) = Some (i, f i)"
  using assms by (induction xs) auto

lemma faq_initial_lookup:
  assumes "i \<in> set (rust_faq_required ! 0)"
  shows "List.find (\<lambda>entry. fst entry = i) rust_faq_init_sources =
    Some (i, i mod 16, i div 16, faq_expected_port (i mod 16) (i div 16))"
  using faq_find_mapped_key[OF assms, where f="\<lambda>j. (j mod 16, j div 16, faq_expected_port (j mod 16) (j div 16))"]
  by (simp only: rust_faq_initial_port_layout_refines)

lemma rust_faq_initial_port_value:
  assumes "i < 256" "length masks = 6" "i \<in> set (rust_faq_required ! 0)"
    "faq_expected_port (i mod 16) (i div 16) = Some port"
  shows "rust_faq_init_value frame i masks latent reader = Some (masks ! port)"
  using assms faq_initial_lookup[OF assms(3)] by (simp add: rust_faq_init_value_def)

lemma rust_faq_initial_latent_value:
  assumes "i < 256" "length masks = 6" "i \<in> set (rust_faq_required ! 0)"
    "faq_expected_port (i mod 16) (i div 16) = None"
  shows "rust_faq_init_value frame i masks (Some ((i mod 16,i div 16), value)) reader = Some value"
  using assms faq_initial_lookup[OF assms(3)] by (simp add: rust_faq_init_value_def)

lemma rust_faq_initial_reader_value:
  assumes "i < 256" "length masks = 6" "i \<in> set (rust_faq_required ! 0)"
    "faq_expected_port (i mod 16) (i div 16) = None"
    "rust_chart_point frame (i mod 16, i div 16) = Some physical"
  shows "rust_faq_init_value frame i masks None reader = Some (if reader physical then NOT 0 else 0)"
  using assms faq_initial_lookup[OF assms(3)] by (simp add: rust_faq_init_value_def)

lemma faq_init_bounds:
  "list_all (\<lambda>j. j < 256 \<and> j div 16 \<le> 15 \<and> j mod 16 \<le> 15)
    (rust_faq_required ! 0)"
  by eval

text \<open>The source initializes a zero-filled array and visits required
addresses in ascending order.  These lemmas bind the whole resulting array,
not only the individual port lookup.  They describe a successful run with a
stable reader; they do not prove mutable-reader stability.\<close>

definition faq_initial_array :: "nat \<Rightarrow> 64 word list \<Rightarrow> ((nat \<times> nat) \<times> 64 word) option \<Rightarrow> ((nat \<times> nat) \<Rightarrow> bool) \<Rightarrow> 64 word list" where
  "faq_initial_array frame masks latent reader =
    foldl (\<lambda>row j. row[j := the (rust_faq_init_value frame j masks latent reader)])
      (replicate 256 0) (rust_faq_required ! 0)"

lemma faq_fold_fixed_length [simp]:
  "length (foldl (\<lambda>row j. row[j := payload j]) row entries) = length row"
  by (induction entries arbitrary: row) simp_all

lemma faq_fold_fixed_writes:
  assumes "k < length row"
  shows "foldl (\<lambda>row j. row[j := payload j]) row entries ! k =
    (if k \<in> set entries then payload k else row ! k)"
  using assms by (induction entries arbitrary: row) (auto simp: nth_list_update)

lemma rust_faq_initial_array_length [simp]:
  "length (faq_initial_array frame masks latent reader) = 256"
  by (simp add: faq_initial_array_def)

theorem rust_faq_initial_array_writes:
  assumes "k < 256"
  shows "faq_initial_array frame masks latent reader ! k =
    (if k \<in> set (rust_faq_required ! 0)
     then the (rust_faq_init_value frame k masks latent reader) else 0)"
  using faq_fold_fixed_writes[where row="replicate 256 0" and k=k
    and payload="\<lambda>j. the (rust_faq_init_value frame j masks latent reader)"
    and entries="rust_faq_required ! 0"] assms
  by (simp add: faq_initial_array_def)

theorem rust_faq_initial_array_as_map:
  "faq_initial_array frame masks latent reader =
    map (\<lambda>j. if j \<in> set (rust_faq_required ! 0)
      then the (rust_faq_init_value frame j masks latent reader) else 0) [0..<256]"
proof (rule nth_equalityI)
  show "length (faq_initial_array frame masks latent reader) =
      length (map (\<lambda>j. if j \<in> set (rust_faq_required ! 0)
        then the (rust_faq_init_value frame j masks latent reader) else 0) [0..<256])"
    by simp
  fix i assume "i < length (faq_initial_array frame masks latent reader)"
  then have "i < 256" by simp
  then show "faq_initial_array frame masks latent reader ! i =
      map (\<lambda>j. if j \<in> set (rust_faq_required ! 0)
        then the (rust_faq_init_value frame j masks latent reader) else 0) [0..<256] ! i"
    using rust_faq_initial_array_writes by simp
qed

lemma rust_faq_required_init_succeeds:
  assumes valid: "rust_valid_chart frame seam marks" and size: "length masks = 6"
    and member: "j \<in> set (rust_faq_required ! 0)"
  shows "\<exists>v. rust_faq_init_value frame j masks latent reader = Some v"
proof -
  have bounds: "j < 256" "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds member by (auto simp: list_all_iff)
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF valid])
  obtain physical where pos: "rust_chart_point frame (j mod 16,j div 16) = Some physical"
    using bounds frame by (auto simp: rust_chart_point_def)
  show ?thesis using faq_initial_lookup[OF member] bounds size pos
    by (auto simp: rust_faq_init_value_def split: option.splits prod.splits if_splits)
qed

theorem rust_faq_initial_array_required_value:
  assumes valid: "rust_valid_chart frame seam marks" and size: "length masks = 6"
    and member: "j \<in> set (rust_faq_required ! 0)"
  shows "rust_faq_init_value frame j masks latent reader =
    Some (faq_initial_array frame masks latent reader ! j)"
proof -
  have bound: "j < 256" using faq_init_bounds member by (auto simp: list_all_iff)
  obtain payload where payload: "rust_faq_init_value frame j masks latent reader = Some payload"
    using rust_faq_required_init_succeeds[OF valid size member] by blast
  have written: "faq_initial_array frame masks latent reader ! j =
      the (rust_faq_init_value frame j masks latent reader)"
    using rust_faq_initial_array_writes[OF bound] member by simp
  show ?thesis using written payload by simp
qed

text \<open>For the unmodified FAQ chart, masks supply the six variable ports.
Every other input is a read in the chart's physical frame. The world outside
the required cells is unrestricted. The Rust reader must be stable.\<close>

theorem rust_faq_from_physical_reader:
  fixes masks :: "64 word list" and reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes ok: "rust_valid_chart frame seam marks" and size: "length masks = 6"
    and lane: "i < 64" and tick: "t < 5" and required: "k \<in> set (rust_faq_required ! t)"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit (masks ! p) i
      | None \<Rightarrow> reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  shows "bit (faq_packed t (\<lambda>j. the (rust_faq_init_value frame j masks None reader)) k) i =
    synchronous_ticks t world (faq_xy k)"
proof (rule rust_faq_contracted_lane[OF lane _ tick required])
  fix j assume mem: "j \<in> set (rust_faq_required ! 0)"
  have bounds: "j < 256" "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds mem by (auto simp: list_all_iff)
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF ok])
  obtain physical where pos: "rust_chart_point frame (j mod 16,j div 16) = Some physical"
    using bounds frame by (auto simp: rust_chart_point_def)
  show "bit (the (rust_faq_init_value frame j masks None reader)) i = world (faq_xy j)"
  proof (cases "faq_expected_port (j mod 16) (j div 16)")
    case None
    show ?thesis using rust_faq_initial_reader_value[OF bounds(1) size mem None pos, where reader=reader]
      world[OF mem] None pos lane by (auto simp: bit_not_iff)
  next
    case (Some p)
    show ?thesis using rust_faq_initial_port_value[OF bounds(1) size mem Some, where frame=frame and latent=None and reader=reader]
      world[OF mem] Some by simp
  qed
qed

text \<open>A latent mask replaces exactly one non-port physical read. Each
bit of that mask selects a separate alternative in the same packed Life cone.
The immutable reader and the world outside the cone remain assumptions.\<close>
theorem rust_faq_latent_from_physical_reader:
  fixes masks :: "64 word list" and latent_mask :: "64 word"
    and reader :: "nat \<times> nat \<Rightarrow> bool"
  assumes ok: "rust_valid_chart frame seam marks" and size: "length masks = 6"
    and lane: "i < 64" and tick: "t < 5" and required: "k \<in> set (rust_faq_required ! t)"
    and world: "\<And>j. j \<in> set (rust_faq_required ! 0) \<Longrightarrow>
      world (faq_xy j) = (case faq_expected_port (j mod 16) (j div 16) of
        Some p \<Rightarrow> bit (masks ! p) i
      | None \<Rightarrow> if latent_pos = (j mod 16,j div 16) then bit latent_mask i
          else reader (the (rust_chart_point frame (j mod 16,j div 16))))"
  shows "bit (faq_packed t (\<lambda>j. the (rust_faq_init_value frame j masks
      (Some (latent_pos,latent_mask)) reader)) k) i =
    synchronous_ticks t world (faq_xy k)"
proof (rule rust_faq_contracted_lane[OF lane _ tick required])
  fix j assume mem: "j \<in> set (rust_faq_required ! 0)"
  have bounds: "j < 256" "j div 16 \<le> 15" "j mod 16 \<le> 15"
    using faq_init_bounds mem by (auto simp: list_all_iff)
  have frame: "frame < 8" by (rule rust_valid_chart_frame_bound[OF ok])
  obtain physical where pos: "rust_chart_point frame (j mod 16,j div 16) = Some physical"
    using bounds frame by (auto simp: rust_chart_point_def)
  have lookup: "List.find (\<lambda>entry. fst entry = j) rust_faq_init_sources =
      Some (j,j mod 16,j div 16,faq_expected_port (j mod 16) (j div 16))"
    by (rule faq_initial_lookup[OF mem])
  show "bit (the (rust_faq_init_value frame j masks (Some (latent_pos,latent_mask)) reader)) i = world (faq_xy j)"
    using world[OF mem] bounds size lane pos lookup
    by (auto simp: rust_faq_init_value_def bit_not_iff split: option.splits if_splits)
qed

end
