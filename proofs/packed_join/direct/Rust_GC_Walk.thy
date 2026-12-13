theory Rust_GC_Walk
  imports Rust_GC_Reserved
begin

text \<open>The graph is fixed while the mark cursor has authority. A leaf
contributes no children and an internal node contributes the four stored
quadrants. Valid references are in the arena and never the sentinel.
The pending list is the concatenation of each frame's remaining children,
top first, and the unissued roots. A pop or a terminal check is a stutter.
A stack overflow goes to the separate dense walk and cannot publish a
completed root walk. A pause does not change the projected state.\<close>

theorem rust_walk_resume_requires_current_identity:
  assumes "rust_walk_reuse (rust_reserved_safe active tx) root_total
    (Some (epoch,sz,e,shape,n,revision,Some (root,g)))
    (epoch',sz',e',shape',n',revision',Some (root',g'))"
  shows "\<not> active \<and> \<not> tx \<and> root_total \<le> 1"
    "epoch = epoch' \<and> sz = sz' \<and> e = e' \<and> shape = shape' \<and> n = n'"
    "revision = revision' \<and> root = root' \<and> g = g'"
  using assms by (simp_all add: rust_walk_reuse_def rust_reserved_safe_def)

theorem rust_walk_excluded_during_reserved_poll:
  assumes "rust_reserved_poll False False None root gen epoch = (active,r,g,e)"
  shows "\<not> rust_walk_reuse (rust_reserved_safe active tx) root_total saved current"
  using rust_reserved_pending_excludes_collection(1)[OF assms, where tx=tx]
  by (simp add: rust_walk_reuse_def)

type_synonym gc_graph = "nat \<Rightarrow> nat list"

definition gc_closed :: "gc_graph \<Rightarrow> nat set \<Rightarrow> bool" where
  "gc_closed ch S \<longleftrightarrow> (\<forall>n\<in>S. set (ch n) \<subseteq> S)"

definition gc_reachable :: "gc_graph \<Rightarrow> nat set \<Rightarrow> nat set" where
  "gc_reachable ch roots = \<Inter>{S. roots \<subseteq> S \<and> gc_closed ch S}"

definition gc_frontier :: "gc_graph \<Rightarrow> nat set \<Rightarrow> nat set \<Rightarrow> nat list \<Rightarrow> bool" where
  "gc_frontier ch roots M todo \<longleftrightarrow>
    roots \<subseteq> M \<union> set todo \<and>
    (\<forall>i\<in>M. set (ch i) \<subseteq> M \<union> set todo) \<and>
    (\<forall>S. roots \<subseteq> S \<longrightarrow> gc_closed ch S \<longrightarrow> M \<union> set todo \<subseteq> S)"

lemma gc_frontier_visit:
  assumes f: "gc_frontier ch roots M (n # todo)"
    and v: "rust_walk_visit ch M n todo = (N,rest)"
  shows "gc_frontier ch roots N rest"
proof (cases "n \<in> M")
  case True
  then have "N = M" "rest = todo" using v by (simp_all add: rust_walk_visit_def)
  then show ?thesis using True f unfolding gc_frontier_def by auto
next
  case False
  then have step: "N = insert n M" "rest = ch n @ todo"
    using v by (simp_all add: rust_walk_visit_def)
  have keep: "M \<union> set (n # todo) \<subseteq> N \<union> set rest" by (auto simp: step)
  have roots: "roots \<subseteq> N \<union> set rest" using f keep unfolding gc_frontier_def by blast
  have children: "\<forall>i\<in>N. set (ch i) \<subseteq> N \<union> set rest"
    using f keep unfolding gc_frontier_def step by auto
  have minimal: "N \<union> set rest \<subseteq> S" if "roots \<subseteq> S" "gc_closed ch S" for S
  proof -
    have prior: "M \<union> set (n # todo) \<subseteq> S" using f that unfolding gc_frontier_def by blast
    have "set (ch n) \<subseteq> S" using prior that(2) unfolding gc_closed_def by auto
    then show ?thesis using prior by (auto simp: step)
  qed
  show ?thesis using roots children minimal unfolding gc_frontier_def by blast
qed

inductive gc_steps :: "gc_graph \<Rightarrow> nat set \<Rightarrow> nat list \<Rightarrow> nat set \<Rightarrow> nat list \<Rightarrow> nat \<Rightarrow> bool" where
  initial: "gc_steps ch M todo M todo 0"
| pop: "gc_steps ch M todo N rest k \<Longrightarrow> gc_steps ch M todo N rest (Suc k)"
| visit: "gc_steps ch M todo N (n # rest) k \<Longrightarrow> rust_walk_visit ch N n rest = (P,tail)
    \<Longrightarrow> gc_steps ch M todo P tail (Suc k)"

lemma gc_steps_frontier:
  assumes run: "gc_steps ch M todo N rest k"
    and start: "gc_frontier ch roots M todo"
  shows "gc_frontier ch roots N rest"
  using run start by (induction rule: gc_steps.induct) (auto intro: gc_frontier_visit)

theorem rust_walk_exact_on_completion:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes retained dead live) M [] k"
  shows "M = gc_reachable ch (set empty_nodes \<union> set retained \<union> {dead, live})"
proof -
  let ?R = "set empty_nodes \<union> set retained \<union> {dead, live}"
  have start: "gc_frontier ch ?R {} (rust_walk_roots empty_nodes retained dead live)"
    by (auto simp: gc_frontier_def rust_walk_roots_def)
  have finish: "gc_frontier ch ?R M []" by (rule gc_steps_frontier[OF run start])
  have "?R \<subseteq> M" "gc_closed ch M" using finish by (auto simp: gc_frontier_def gc_closed_def)
  then show ?thesis using finish unfolding gc_frontier_def gc_reachable_def by auto
qed

text \<open>A poll first consumes one unit per cleared word. Each subsequent
iteration, including a pop or terminal check, debits the imported cost before
accessing a root or frame. The bound is on charged work, not elapsed time.\<close>

fun gc_debit :: "nat \<Rightarrow> nat \<Rightarrow> nat option" where
  "gc_debit 0 b = Some b"
| "gc_debit (Suc n) b = (if b \<ge> rust_walk_charge then
     gc_debit n (b - rust_walk_charge) else None)"

lemma gc_debit_balance:
  "gc_debit k b = Some rest \<Longrightarrow> rest + k * rust_walk_charge = b"
proof (induction k arbitrary: b)
  case 0
  then show ?case by simp
next
  case (Suc k)
  have enough: "rust_walk_charge \<le> b"
    using Suc.prems by (auto split: if_splits)
  have prior: "gc_debit k (b - rust_walk_charge) = Some rest"
    using Suc.prems enough by simp
  show ?case using Suc.IH[OF prior] enough by (simp add: add.assoc[symmetric])
qed

theorem rust_walk_slice_charges:
  assumes "cleared \<le> rust_gc_slice_units"
    and "gc_debit steps (rust_gc_slice_units - cleared) = Some rest"
  shows "cleared + steps * 6 + rest = 4096" "steps \<le> 682"
  using assms(1) gc_debit_balance[OF assms(2)]
  unfolding rust_walk_charge_def rust_gc_slice_units_def by arith+

text \<open>Generations are the low 31 bits of a u32. The top bit is the
free flag. Exhausted rows are retired instead of wrapping. This concerns
nonmoving reuse within one arena epoch.\<close>

theorem rust_walk_live_not_claimable:
  assumes run: "gc_steps ch {} (rust_walk_roots empty_nodes retained dead live) M [] k"
    and reachable: "i \<in> gc_reachable ch (set empty_nodes \<union> set retained \<union> {dead,live})"
    and valid: "g < 2147483648"
  shows "rust_publish_slot (i \<in> M) g = g"
    "rust_claim_slot (rust_publish_slot (i \<in> M) g) = None"
  using valid reachable rust_walk_exact_on_completion[OF run]
  by (simp_all add: rust_publish_slot_def rust_claim_slot_def)

theorem rust_gc_claim_fresh_generation:
  assumes valid: "g < 2147483648"
    and claim: "rust_claim_slot (rust_publish_slot marked g) = Some new_gen"
  shows "\<not> marked" "new_gen = g + 1" "new_gen < 2147483648" "new_gen \<noteq> g"
  using valid claim by (cases marked; auto simp: rust_publish_slot_def rust_claim_slot_def
    mod_less split: if_splits; arith)+


theorem rust_gc_publication_epoch_no_work:
  "budget < 4 \<Longrightarrow> rust_publish_epoch cursor len budget epoch enabled = (epoch, enabled)"
  "len = 0 \<Longrightarrow> rust_publish_epoch cursor len budget epoch enabled = (epoch, enabled)"
  by (auto simp: rust_publish_epoch_def)

end
