theory Producer_Arbitration
  imports "Packed_Join.Packed_Join"
begin

text \<open>An abstract, sequential action table. A slot records its owner, attached
consumers, and an optional immutable completed value. This is a mathematical
model, not a refinement of the Rust scheduler.\<close>

type_synonym ('worker, 'value) producer_slot = "'worker \<times> ('worker set \<times> 'value option)"
type_synonym ('key, 'worker, 'value) producer_table = "'key \<Rightarrow> ('worker, 'value) producer_slot option"

definition request_producer ::
  "('key, 'worker, 'value) producer_table \<Rightarrow> 'key \<Rightarrow> 'worker \<Rightarrow> ('key, 'worker, 'value) producer_table" where
  "request_producer table key worker = table(key :=
    (case table key of None \<Rightarrow> Some (worker, ({worker}, None))
     | Some (owner, (consumers, result)) \<Rightarrow> Some (owner, (insert worker consumers, result))))"

definition publish_producer ::
  "('key, 'worker, 'value) producer_table \<Rightarrow> 'key \<Rightarrow> 'worker \<Rightarrow> 'value \<Rightarrow> ('key, 'worker, 'value) producer_table" where
  "publish_producer table key worker value = table(key :=
    (case table key of None \<Rightarrow> None
     | Some (owner, (consumers, result)) \<Rightarrow>
         (if worker = owner \<and> result = None then Some (owner, (consumers, Some value))
          else Some (owner, (consumers, result)))))"

inductive producer_transition ::
  "('key, 'worker, 'value) producer_table \<Rightarrow> ('key, 'worker, 'value) producer_table \<Rightarrow> bool" where
  request: "producer_transition table (request_producer table key worker)"
| publish: "producer_transition table (publish_producer table key worker value)"

lemma request_missing_installs_owner:
  assumes "table key = None"
  shows "request_producer table key worker key = Some (worker, ({worker}, None))"
  using assms by (simp add: request_producer_def)

lemma request_existing_attaches_consumer:
  assumes "table key = Some (owner, (consumers, result))"
  shows "request_producer table key worker key = Some (owner, (insert worker consumers, result))"
  using assms by (simp add: request_producer_def)

lemma publish_nonowner_unchanged:
  assumes "table key = Some (owner, (consumers, result))" "worker \<noteq> owner"
  shows "publish_producer table key worker value = table"
  using assms by (simp add: publish_producer_def fun_eq_iff)

lemma producer_transition_preserves_owner:
  assumes "producer_transition table successor"
    and "table key = Some (owner, (consumers, result))"
  shows "\<exists>consumers' result'. successor key = Some (owner, (consumers', result'))"
  using assms by (cases rule: producer_transition.cases)
    (auto simp: request_producer_def publish_producer_def split: option.splits prod.splits if_splits)

lemma producer_transition_preserves_published_value:
  assumes "producer_transition table successor"
    and "table key = Some (owner, (consumers, Some value))"
  shows "\<exists>consumers'. successor key = Some (owner, (consumers', Some value))"
  using assms by (cases rule: producer_transition.cases)
    (auto simp: request_producer_def publish_producer_def split: option.splits prod.splits if_splits)

inductive producer_steps ::
  "('key, 'worker, 'value) producer_table \<Rightarrow> ('key, 'worker, 'value) producer_table \<Rightarrow> bool" where
  initial: "producer_steps table table"
| advance: "producer_steps table middle \<Longrightarrow> producer_transition middle successor \<Longrightarrow>
    producer_steps table successor"

theorem producer_owner_invariant:
  assumes "producer_steps table successor"
    and "table key = Some (owner, (consumers, result))"
  shows "\<exists>consumers' result'. successor key = Some (owner, (consumers', result'))"
  using assms by (induction rule: producer_steps.induct)
    (auto dest: producer_transition_preserves_owner)

theorem published_result_invariant:
  assumes "producer_steps table successor"
    and "table key = Some (owner, (consumers, Some value))"
  shows "\<exists>consumers'. successor key = Some (owner, (consumers', Some value))"
  using assms by (induction rule: producer_steps.induct)
    (auto dest: producer_transition_preserves_published_value)

lemma authoritative_owner_unique:
  assumes "table key = Some (owner, (consumers, result))"
  shows "\<exists>!p. \<exists>cs r. table key = Some (p, (cs, r))"
proof (rule ex1I[of _ owner])
  show "\<exists>cs r. table key = Some (owner, (cs, r))"
    using assms by blast
next
  fix other
  assume "\<exists>cs r. table key = Some (other, (cs, r))"
  then obtain cs r where "table key = Some (other, (cs, r))" by blast
  with assms show "other = owner" by simp
qed

text \<open>
The next theorem is generic: the admitted relation is only meaningful when its
owner supplies the stated exact result-equivariance contract. It does not
prove that an Interface8 identity computed by Rust meets that contract.
\<close>

definition admitted_result_transport ::
  "('key \<Rightarrow> 'action \<Rightarrow> 'input \<Rightarrow> 'input \<Rightarrow> bool) \<Rightarrow>
   ('key \<Rightarrow> 'input \<Rightarrow> 'value option) \<Rightarrow>
   ('action \<Rightarrow> 'value \<Rightarrow> 'value) \<Rightarrow> bool" where
  "admitted_result_transport admitted evaluate transport \<longleftrightarrow>
    (\<forall>key action producer consumer. admitted key action producer consumer \<longrightarrow>
      evaluate key consumer = map_option (transport action) (evaluate key producer))"

theorem certified_action_result_transport:
  assumes contract: "admitted_result_transport admitted evaluate transport"
    and identity: "admitted key action producer consumer"
    and result: "evaluate key producer = Some value"
  shows "evaluate key consumer = Some (transport action value)"
  using contract identity result by (auto simp: admitted_result_transport_def)

end
