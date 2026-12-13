# LLM

## One abstraction

Every node reaches the model through `get_llm()` (`govassist.api.llm`), which returns a `BaseLLM`:

| Method | Used for | How |
|---|---|---|
| `invoke(kind, text) -> str` | `rewrite`, `answer` | free text |
| `invoke_structured(kind, text, Model) -> Model` | `decompose`, `grade_batch` | `ChatOllama.with_structured_output(..., method="json_schema")`: Ollama constrains the output to the pydantic schema, so no JSON is fished out of free text |
| `invoke_tool(kind, text, tool) -> args \| None` | `request_compliance_check` | `ChatOllama.bind_tools([tool])`: the arguments of the model's call, or `None` when it does not call |

Each prompt kind has:

- its system prompt in `govassist/api/prompts/<kind>.md`;
- an output cap, from 64 tokens for `grade_batch` to 1000 for `answer`. Without a cap a small model once
  generated about 29k tokens for one call.

Every call is timed as `llm.<kind>`. These timings are what the load test reads to find the bottleneck.

The client **fails loudly**:

- `connect()` pings Ollama (`/api/tags`, 2 s) and checks that the model is pulled. If either fails, it
  raises `LLMUnavailableError` with the reason and the `ollama pull` command.
- `GET /llm` reports that error and the UI shows "LLM: unavailable".
- Only a working client is cached, so a later `ollama serve` or a finished pull is picked up without a
  restart.
- There are no canned answers in production code. Tests inject a deterministic test double behind the
  same `BaseLLM` interface (see "Testing").

`reasoning=False` switches off Qwen 3.5's written-out thinking, which would use up each call's output
limit before the answer starts.

## Model choice: `qwen3.5:9b` on Ollama

The brief excludes paid APIs, so the model is a local open-source one with tool calling. Seven models were
compared on the same questions, prompts and machine (Apple M4, 24 GB; `reports/eval/models.md`). Two of
the columns come from 56 tool-call questions: 32 describe a setup that needs a check, 24 are general
questions that need none.

| Model | Download | Setups checked right (of 32) | General questions left unchecked (of 24) | Context recall | Context precision | Seconds per question |
|---|---|---|---|---|---|---|
| `qwen3.5:9b` (default) | 6.6 GB | 32 | 22 | 1.00 | 0.78 | 24.6 |
| `qwen3.5:4b` | 3.3 GB | 28 | 23 | 1.00 | 0.76 | 17.6 |
| `gemma4:e4b` | 6.6 GB | 25 | 24 | 1.00 | 0.73 | 15.8 |
| `granite4.1:3b` | 2.1 GB | 32 | 6 | 1.00 | 0.67 | 9.0 |
| `llama3.2:3b` | 2.0 GB | 32 | 3 | 0.97 | 0.67 | 9.0 |
| `ministral-3:3b` | 3.0 GB | 8 | 24 | 0.84 | 0.62 | 13.4 |
| `lfm2.5:8b` | 5.2 GB | 0 | 24 | 0.82 | 0.60 | 16.1 |

Trade-offs:

- **Quality:** `qwen3.5:9b` is the only model that gets both kinds of tool-call question nearly always
  right, and it finds every expected document.
- **Latency:** it is the slowest. The median is about 23 s per question for one user, and a compliance
  question can take up to 81 s.
- **Resources:** it needs about 8 GB of free RAM.
- **Alternatives:** `qwen3.5:4b` is about 30% faster, with every evaluation verdict right, but it skipped
  4 of the 32 setups. Set `GOVASSIST_LLM_MODEL=qwen3.5:4b` when speed matters more, for example in compose
  on a Mac, where the container has no GPU.

A prompt is tuned to one model. With the tool-call prompt written for `llama3.2:3b`, `qwen3.5:9b` called
the tool for none of the 4 compliance questions. Rerun the evaluation after changing the model or a
prompt.
