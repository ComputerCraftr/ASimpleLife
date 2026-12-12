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
  using assms by (cases rule: rust_task_transition.cases) (auto simp: rust_task_ghost_valid_def)

lemma rust_task_free_has_no_waiters:
  assumes "rust_task_ghost_valid s" "task_phase s = TaskFree"
  shows "task_edges s = []"
  using assms by (simp add: rust_task_ghost_valid_def)

lemma rust_task_release_no_premature_waiters:
  assumes "rust_task_transition s t" "task_phase t = TaskFree" "task_phase s \<noteq> TaskFree"
  shows "task_phase s = TaskPhaseTwo" "task_edges s = []"
  using assms by (cases rule: rust_task_transition.cases) auto

lemma rust_task_reuse_has_no_stale_edge:
  assumes "rust_task_ghost_valid s" "task_phase s = TaskFree" "rust_task_transition s t"
  shows "task_edges t = []" "task_generation t = Suc (task_generation s)"
  using assms by (cases rule: rust_task_transition.cases) (auto simp: rust_task_ghost_valid_def)

lemma rust_task_reachable_preserves_valid:
  assumes "rust_task_ghost_valid s" "rtranclp rust_task_transition s t"
  shows "rust_task_ghost_valid t"
  using assms by (induction rule: rtranclp_induct) (auto intro: rust_task_transition_preserves_valid)

end
