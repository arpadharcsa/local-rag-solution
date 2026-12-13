# Main workflow

`govassist.api.workflow` is a LangGraph `StateGraph` over `WorkflowState` with **8 nodes**. The RAG
subgraph's nodes are not among them: it is compiled separately (see "RAG subgraph").

![](embed:ApiWorkflow)

## Shape

```
decompose -> request_compliance_check ==Send per sub-task==> research_subtask (parallel)
research_subtask -> check_completeness                          (joins the branches)
check_completeness --(compliance check requested)--> run_compliance_check
check_completeness --(not requested)--> synthesize_answer
run_compliance_check -> collect_rule_evidence -> synthesize_answer
synthesize_answer -> verify_answer
verify_answer --(unsupported, one rewrite left)--> synthesize_answer
verify_answer --(supported, or rewritten once already)--> END
```

The README embeds the same graph as Mermaid, the output of `govassist.api.workflow.export_mermaid()`. A
packaging test checks that the two stay identical.

![](embed:WorkflowRun)

## Nodes

| Node | What it does | Calls |
|---|---|---|
| `decompose` | Splits the question into 1-4 sub-tasks. The LLM answers a JSON list constrained by a schema; an unusable answer falls back to the question as the only sub-task. | LLM `decompose` |
| `request_compliance_check` | Offers the compliance tool to the LLM (`bind_tools`). The model calls it or not, and picks `data_type`, `hosting_region`, `model_type`, `scenario`. A question that does not mention data, a region and a model skips the LLM call. Invalid arguments skip the check. | LLM `request_compliance_check` |
| `research_subtask` | One parallel branch per sub-task (LangGraph `Send`, map-reduce): runs the RAG subgraph and writes only its own entry of `results`. | RAG subgraph |
| `check_completeness` | Joins the branches; sub-tasks without relevant sources go to `unanswered`. | – |
| `run_compliance_check` | Runs the tool call the model requested: PASS/FAIL plus every evaluated rule. | `check_compliance` |
| `collect_rule_evidence` | For each document an evaluated rule comes from, searches only that document (`source` filter) with the rules' explanations. | `search_knowledge_base` |
| `synthesize_answer` | Writes the answer from the sub-task chunks, the verdict and the rule evidence; adds a line per unanswered sub-task and the failed rules. With nothing found it returns a fixed abstention and makes no LLM call. | LLM `answer` |
| `verify_answer` | Deterministic grounding check: the answer must name a source (file or document title), and every file it cites must be one the searches returned. | – |

## Autonomous decisions

The graph decides at run time, without a fixed path:

- **How much work:** `decompose` chooses the number of sub-tasks, and `research_sends` turns them into
  that many parallel branches.
- **Whether a tool runs:** the model decides whether to call `check_compliance` and with which arguments.
  `route_to_compliance_or_answer` routes on the outcome.
- **Whether to search again:** inside the RAG subgraph, `route_after_grading` rewrites the query only
  while nothing is relevant, something is near the question, and rewrites are left.
- **Whether the answer is good enough:** `route_after_verify` sends an unsupported draft back once, with
  the reason as feedback.

Two checks in code limit the model, because a small model calls a tool it is offered for almost any
question, with invented arguments (`govassist.api.workflow.parsing`):

- A compliance parameter counts only when the question mentions it.
- `scenario=incident` counts only with incident wording.

## Bounded loops

There are at most 2 query rewrites per sub-task (`GOVASSIST_MAX_REWRITES`) and at most 2 answer drafts
(`MAX_ANSWER_DRAFTS`). Every run terminates without relying on LangGraph's recursion limit, which is set
to 25 as a safety net (the worst case is 10 steps).

## State

`WorkflowState` (`govassist.api.state`) is the contract the UI, the evaluation and the load test read.

| Key | Written by | Content |
|---|---|---|
| `question` | caller | the user question |
| `subtasks` | `decompose` | 1-4 strings |
| `results` | `research_subtask` | sub-task index → `{subtask, documents, rewrites_used, no_relevant_sources, rag_steps}`; **merge reducer**, so parallel branches add their own entries |
| `unanswered` | `check_completeness` | sub-tasks without relevant sources |
| `compliance_params` | `request_compliance_check` | the validated tool-call arguments, `{}` when skipped |
| `compliance_result` | `run_compliance_check` | `{status, results[]}` or `None` |
| `rule_evidence` | `collect_rule_evidence` | chunks from the documents behind the evaluated rules |
| `answer`, `answer_attempts`, `answer_feedback` | `synthesize_answer`, `verify_answer` | the draft, the number of drafts, why the last draft was rejected |
| `sources` | `synthesize_answer` | de-duplicated `{source, section, doc_type, label}` |
| `steps` | every node | `{name, detail, status, duration}`; **append reducer** (`operator.add`) |

The `workflow_node` decorator (`govassist.api.workflow.steps`) wraps every node:

- It times the node and stamps the node's name and duration on its steps.
- It re-raises a failure as `NodeFailedError` naming the node. The API turns that into the `error` line of
  the stream, and the UI shows "Stopped at: <node>".

## Running it

- `workflow.run(question)` returns the final state plus `timings` and `call_counts`: seconds and calls per
  node, per `retrieval` and per `llm.<prompt kind>`.
- `workflow.stream(question)` is asynchronous and yields one `{node: update}` event per node
  (`stream_mode="updates"`). The server forwards each event as one NDJSON line.
