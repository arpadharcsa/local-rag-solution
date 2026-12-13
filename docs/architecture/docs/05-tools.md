# Tools

The workflow has two LangChain tools in `govassist.api.tools`, one subpackage each, with the tool itself in
its `tool.py`. Only one of them is retrieval.

| Tool | Module | Used by | What it does |
|---|---|---|---|
| `search_knowledge_base` | `tools/knowledge_retrieval/tool.py` (`search_tool`) | `retrieve` (RAG subgraph), `collect_rule_evidence` | Semantic search over the index: `query`, optional `k` (default 4), optional `source` (search one document only). Returns chunks with cosine distances, nearest first. Every call is timed as `retrieval`. |
| `check_compliance` | `tools/compliance/tool.py` (`compliance_tool`) | `request_compliance_check` (offered to the LLM), `run_compliance_check` (runs the call) | Checks a planned solution or an incident against the governance rules and returns PASS/FAIL with every evaluated rule and the policy file it comes from. **Not retrieval.** |

## The compliance check

The check is plain code, `check_compliance(workload, rules)` in `tools/compliance/check.py`. It is a pure
function: no LLM, no I/O, and the rules are passed in.

- **Input**: a typed `Workload` (pydantic) with these fields:
  - `data_type`: `public`, `internal` or `customer_pii`;
  - `hosting_region`: `eu-west`, `eu-central`, `us-east` or `ap-south`;
  - `model_type`: `self_hosted` or `third_party_api`;
  - `scenario`: `planned_solution` (the default) or `incident`.
- **Output**: `{status: pass|fail, results: [{rule_id, passed, explanation, source}]}`. Rules whose `when`
  does not match are left out. The status is `fail` when any evaluated rule fails.
- **Rules**: 11 allow-list rules in `data/rules/compliance-rules.yaml` (setting `GOVASSIST_RULES_FILE`).
  They live beside the knowledge base they cite. A rule names the workloads it applies to (`when`) and the
  values they may have (`require`). Anything a rule does not allow fails, so a new value in the vocabulary
  fails closed. The file is data only, with no `eval`. `load_rules()` validates it with pydantic when the
  API starts and refuses a malformed file (unknown field, empty `require`, duplicate id).

Example: customer data, `us-east`, a third-party API fails `DR-01`, `ADR-012`, `AI-03`, `AI-04`, `ADR-007`,
`SEC-02` and `VEN-01`, each cited to its policy, ADR or runbook.

## How the LLM uses it

`request_compliance_check` binds the tool to the model (`ChatOllama.bind_tools`). The model reads:

- the tool's description;
- the field descriptions of `Workload`, which are prompt text;
- the system prompt `prompts/request_compliance_check.md`.

It then answers with a call or without one. Ollama does not constrain a tool call to its schema, so the
workflow validates the arguments (`Workload.model_validate`) and applies the two checks in code
(parameters must be stated, incident needs incident wording). The verdict never comes from the LLM: the
same arguments always give the same verdict. See the decision "Deterministic compliance engine behind a
tool call".

## Tool output drives retrieval

`collect_rule_evidence` chains the two tools. For every document an evaluated rule comes from, it searches
that document only, with the rules' explanations as the query. The answer can then quote and cite the
policy text behind the verdict, even when the question's wording never retrieved it. Without this step,
compliance questions find 0.79 of the policies their verdict rests on. Plain RAG finds 0.33.
