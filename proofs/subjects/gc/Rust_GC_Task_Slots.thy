theory Rust_GC_Task_Slots
  imports Rust_GC_Reserved
begin

text \<open>The Rust release helper refuses an occupied slot. The caller checks
the remaining count in release builds. Its caller copies the phase-two record and removes its key before
release. The following ghost model assumes ready entries are unique, the
remaining counter equals outstanding dependency edges, and successful edge
notifications detach exactly one edge. Generation numbers are ghost state:
the Rust task identifier itself is not generation tagged. The free-link marker
must be distinct from all live records. Allocation failure,
cancellation, scheduler progress and those ownership invariants are not
proved by this model.\<close>

text \<open>Assume an initialized free-list header at zero, a detached live
edge i distinct from the header and sentinel, and successful insertion.
The link argument is the old waiting-list head for the new key. Only the
two writes in each successful branch are projected. Table ownership,
bounds, sentinel validity and allocation failure are separate obligations.\<close>

lemma rust_edge_detach_keeps_successor:
  assumes "i \<noteq> 0"
  shows "fst (rust_edge_finish e i) = snd (e i)"
    and "snd (snd (rust_edge_finish e i) 0) = i"
    and "snd (snd (rust_edge_finish e i) i) = snd (e 0)"
  using assms by (simp_all add: rust_edge_finish_def)

lemma rust_edge_reuse_restores_free_chain:
  assumes "i \<noteq> 0"
  shows "rust_edge_pop (snd (rust_edge_finish e i)) task link =
         (i, e(i := (task, link)))"
  using assms by (auto simp: rust_edge_finish_def rust_edge_pop_def Let_def fun_eq_iff)

inductive rust_task_transition :: "rust_task_ghost \<Rightarrow> rust_task_ghost \<Rightarrow> bool" where
  attach: "task_phase s = TaskWaiting \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_edges := task_edges s @ [task_generation s]\<rparr>)"
| notify: "task_phase s = TaskWaiting \<Longrightarrow> task_edges s = g # rest \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_edges := rest\<rparr>)"
| phase_one: "task_phase s = TaskWaiting \<Longrightarrow> task_edges s = [] \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_phase := TaskPhaseOne\<rparr>)"
| phase_two: "task_phase s = TaskPhaseOne \<Longrightarrow> task_edges s = [] \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_phase := TaskPhaseTwo\<rparr>)"
| attach_two: "task_phase s = TaskPhaseTwo \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_edges := task_edges s @ [task_generation s]\<rparr>)"
| notify_two: "task_phase s = TaskPhaseTwo \<Longrightarrow> task_edges s = g # rest \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_edges := rest\<rparr>)"
| release: "task_phase s = TaskPhaseTwo \<Longrightarrow> task_edges s = [] \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_phase := TaskFree\<rparr>)"
| reuse: "task_phase s = TaskFree \<Longrightarrow> task_edges s = [] \<Longrightarrow>
    rust_task_transition s (s\<lparr>task_phase := TaskWaiting, task_generation := Suc (task_generation s)\<rparr>)"

lemma rust_task_transition_preserves_valid:
  assumes "rust_task_ghost_valid s" "rust_task_transition s t"
  shows "rust_task_ghost_valid t"
  using assms by (auto elim!: rust_task_transition.cases simp: rust_task_ghost_valid_def)

lemma rust_task_free_has_no_waiters:
  assumes "rust_task_ghost_valid s" "task_phase s = TaskFree"
  shows "task_edges s = []"
  using assms by (simp add: rust_task_ghost_valid_def)

lemma rust_task_release_no_premature_waiters:
  assumes "rust_task_transition s t" "task_phase t = TaskFree" "task_phase s \<noteq> TaskFree"
  shows "task_phase s = TaskPhaseTwo" "task_edges s = []"
  using assms by (auto elim!: rust_task_transition.cases)

lemma rust_task_reuse_has_no_stale_edge:
  assumes "rust_task_ghost_valid s" "task_phase s = TaskFree" "rust_task_transition s t"
  shows "task_edges t = []" "task_generation t = Suc (task_generation s)"
  using assms by (auto elim!: rust_task_transition.cases simp: rust_task_ghost_valid_def)

lemma rust_task_reachable_preserves_valid:
  assumes "rust_task_ghost_valid s" "rtranclp rust_task_transition s t"
  shows "rust_task_ghost_valid t"
  using assms(2) by (induction rule: rtranclp_induct) (auto intro: assms(1) rust_task_transition_preserves_valid)

end
