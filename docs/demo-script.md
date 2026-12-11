# 10-minute demo script

The storyline: a tech lead asks one messy, multi-topic governance question. The agent
splits it up, researches each part in the knowledge base, runs a deterministic compliance
check, and answers with sources. The demo ends on the red **FAIL** badge.

## Before the audience arrives (5 minutes before)

1. Start the app (see the README, section **Run**):
   ```bash
   docker compose up -d --build
   ```
   The stack runs its own Ollama and pulls `llama3.2:3b` before the API starts (about
   2 GB on the first start), then the sidebar shows **LLM: local `llama3.2:3b`**. If
   Ollama stops, it shows **LLM: unavailable** with the reason, and questions fail until
   it is back.
2. Open <http://localhost:8501> and ask one question once, so the model is loaded in
   memory (a cold 3B model takes 10-60 s on CPU for the first answer).
3. Fallback if the model is slow or missing on the day: walk through the committed
   screenshot [docs/demo.png](demo.png), which shows the completed demo answer.
4. Reload the page so it opens on the welcome state.

## The demo

| Time | Show | Say |
|---|---|---|
| 0:00-1:30 | The welcome page: hero, three example cards, the sidebar with the LLM status card. | "Our ADRs, runbooks and policies are scattered across 19 documents. Engineers ask questions that cut across all of them. This assistant answers with sources, and checks compliance." |
| 1:30-2:00 | Click the **Demo** example in the sidebar: "We plan to host a customer-data chatbot in a non-EU region using a third-party model: which ADRs, security policies and incident runbooks apply?" | "This is a real question from a planning meeting: three topics in one sentence." |
| 2:00-4:00 | The **Agent steps** panel fills in live: Decompose (3 sub-tasks), Extract compliance parameters, Research per sub-task (in parallel: the rows arrive as each finishes), Completeness check, Compliance check, Collect rule evidence, Synthesize. | "The agent first decomposes the question. The sub-tasks are researched in parallel, each through the RAG subgraph: retrieve, grade, rewrite if nothing is relevant. The completeness check decides whether to search again. After the compliance tool's verdict, the agent fetches the policy text behind each rule, so the answer quotes it." Point at a duration column: timings come from the same timers the load test uses. |
| 4:00-5:30 | The answer, one paragraph per sub-task, and a "Could not answer" callout if any part had no sources. | "Every statement is grounded in a retrieved chunk. When it cannot answer a part, it says so instead of guessing." |
| 5:30-6:30 | The **Sources** chip row: ADR, Runbook and Policy chips, each "file - section". | "These are the exact sections it used. You can open the file and check." |
| 6:30-8:00 | The **Compliance** card: parameter chips (customer_pii, us-east, third_party_api), the rule table (Rule, Result, Explanation, Source), and the red **FAIL** badge. | "The compliance check is not the LLM's opinion. It is a deterministic rule engine over our policies: customer PII must stay in EU regions (DR-01), and no customer data goes to third-party model APIs (AI-03). Same input, same verdict, every time, with the policy file cited." |
| 8:00-9:00 | Optional: click "Which region may we host customer data in?". One sub-task, no retry, no compliance card. | "Simple questions stay simple: no decomposition, no compliance check." |
| 9:00-10:00 | Close on the FAIL badge and the sources. Mention the evidence in the README: the evaluation score and the load-test bottleneck. | "Before this plan goes further, it fails seven rules, starting with DR-01 and AI-03, and here is where each rule is written down." |

## If something goes wrong

- **The answer takes too long:** the local model is cold or the machine is slow. Switch
  to the screenshot (step 3 above) and continue.
- **An error card appears:** the page stays usable. Ask the next question; the error card
  names the fix (start Ollama and pull the model).
- **No index:** the `ingest` service builds it before the API starts
  (`docker compose logs ingest`); `docker compose run --rm ingest` runs it again. Outside
  Docker run `uv run python -m govassist.ingest` once.
- **"Backend unreachable" in the sidebar:** the API is not up yet or failed; check
  `docker compose ps` and `docker compose logs api`, then reload the page.
