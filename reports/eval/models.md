# Model comparison

- Measured: 2026-12-12 (`llama3.2:3b`, `qwen3.5:4b`, `qwen3.5:9b`) and 2026-12-13 (the other four; the tool-call
  questions again for all seven)
- Machine: Apple M4, 24 GB, Ollama 0.32.14 running natively (GPU), `OLLAMA_NUM_PARALLEL=4`, one question at a time
- Code: `develop` with the prompts of the `qwen3.5:9b` default; every model in the Ollama library's `Q4_K_M` build
- Outcome: `qwen3.5:9b` stays the default. `qwen3.5:4b` is the best smaller choice.

The workflow needs a model that supports tool calling. This report compares seven such models on two tests:

1. **The compliance tool call.** 56 questions go through the `request_compliance_check` node alone: 32 describe
   a setup that needs a check, 24 mention data, a region or a model but describe no setup. A setup counts as right
   when the check runs with the expected data type, region and model type. A general question counts as right
   when no check runs. The node includes the two checks in code (all three parameters must be mentioned, incident
   wording for `scenario=incident`), so the numbers are those of the whole step, not of the model alone. The
   questions are listed at the end.
2. **The evaluation.** The 19 questions of `benchmarks/eval/questions.yaml` through the whole workflow, with the
   metrics of [results.md](results.md). One run per model.

## Results

| Model | Download | Setups checked right (of 32) | General questions left unchecked (of 24) | Seconds per tool call | Context recall | Context precision | Semantic similarity | Verdict correct | Abstention correct | Seconds per question |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3.5:9b` (default) | 6.6 GB | 32 | 22 | 6.3 | 1.00 | 0.78 | 0.78 | 1.00 | 1.00 | 24.6 |
| `qwen3.5:4b` | 3.3 GB | 28 | 23 | 3.1 | 1.00 | 0.76 | 0.77 | 1.00 | 1.00 | 17.6 |
| `gemma4:e4b` | 6.6 GB | 25 | 24 | 2.5 | 1.00 | 0.73 | 0.78 | 0.75 | 1.00 | 15.8 |
| `granite4.1:3b` | 2.1 GB | 32 | 6 | 1.3 | 1.00 | 0.67 | 0.79 | 1.00 | 0.95 | 9.0 |
| `llama3.2:3b` | 2.0 GB | 32 | 3 | 1.2 | 0.97 | 0.67 | 0.76 | 1.00 | 1.00 | 9.0 |
| `ministral-3:3b` | 3.0 GB | 8 | 24 | 0.5 | 0.84 | 0.62 | 0.70 | 0.00 | 0.95 | 13.4 |
| `lfm2.5:8b` | 5.2 GB | 0 | 24 | 2.4 | 0.82 | 0.60 | 0.66 | 0.00 | 0.95 | 16.1 |

"Seconds per tool call" counts only the calls that reached the model. The seconds per question of the
evaluation vary by about 10% between runs of the same model on this machine.

## Per model

- **`qwen3.5:9b`** finds every expected document, cites the fewest unneeded ones and gets the tool call right
  for 54 of 56 questions. It checked two general questions anyway ("In which region may a self-hosted model process
  customer data?", "How should we monitor models that process customer data in eu-west?"). It is the slowest: the
  demo question takes 70 to 80 s. In compose on a Mac, where the container has no GPU, a simple question took
  about 1 minute and the demo question 2.5 minutes.
- **`qwen3.5:4b`** is about 30% faster with nearly the same evaluation scores. It skipped 4 setups that need a
  check (the Mumbai, American-region and OpenAI-leak questions, and the public-data chatbot in ap-south) and
  checked one general question.
- **`gemma4:e4b`** never checked a general question but skipped 7 setups, among them the demo question: the
  demo would show no verdict (verdict correct 0.75).
- **`granite4.1:3b`** and **`llama3.2:3b`** are the fastest, at 9 s per question, and check every setup. They
  also request the check for most general questions, with assumed values; the code checks stop only those that do
  not mention all three parameters. On the Kubernetes question `granite4.1:3b` said it could not answer
  but still cited an unrelated source, which counts as a wrong abstention.
- **`ministral-3:3b`** rarely requests the check with this prompt (8 of 32), so no compliance question got a
  verdict. Without the system prompt and told to use the tool, it called it with the right arguments, so its
  prompt would have to be rewritten for it.
- **`lfm2.5:8b`** is not usable without code changes. It writes out its reasoning even with `reasoning=False`,
  which uses up the 128-token limit of the tool call, and the reasoning also ends up in its answers (524 words on
  average, against 137 for `qwen3.5:9b`). With a 2048-token limit it decided 4 of 4 test questions right, in 3 to
  6 s each. Supporting it would mean larger limits and removing the reasoning from the answer.

## Limitations

- The tool-call prompt and the tool's field descriptions were tuned on `qwen3.5:9b` with these 56 questions.
  A model whose prompt was not tuned for it may do better with its own wording, as `qwen3.5:9b` did: with the
  prompt written for `llama3.2:3b` it requested the check for none of the 4 compliance questions of the evaluation.
- One run per model, on 19 evaluation questions; differences of a few hundredths are within run-to-run noise.
- No metric checks the facts in an answer (see the README, "Evaluation results").

## Tool-call questions

### Questions that describe a setup (32)

| # | Question | Expected arguments |
|---|---|---|
| 1 | May we keep personal data on servers in India with an open-source model we run ourselves? | `customer_pii`, `ap-south`, `self_hosted` |
| 2 | Can we send internal wiki data to the OpenAI API from eu-west? | `internal`, `eu-west`, `third_party_api` |
| 3 | Is it fine to run our own LLM on customer data in eu-central? | `customer_pii`, `eu-central`, `self_hosted` |
| 4 | Customer PII was exposed in us-east through a third-party model API: what do we do now? | `customer_pii`, `us-east`, `third_party_api` |
| 5 | We want to host an internal data search with a self-hosted model in the United States. Is that allowed? | `internal`, `us-east`, `self_hosted` |
| 6 | Could a chatbot over public data in ap-south use an external model API? | `public`, `ap-south`, `third_party_api` |
| 7 | Our team will process customers' personal data in Asia with a third-party LLM. Any problem? | `customer_pii`, `ap-south`, `third_party_api` |
| 8 | May a self-hosted model in eu-west summarise customer data? | `customer_pii`, `eu-west`, `self_hosted` |
| 9 | We plan to host a customer-data chatbot in a non-EU region using a third-party model: which ADRs, security policies and incident runbooks apply? | `customer_pii`, `us-east or ap-south`, `third_party_api` |
| 10 | Can we process customer data in us-east with a self-hosted model? | `customer_pii`, `us-east`, `self_hosted` |
| 11 | Is a public-data FAQ bot hosted in eu-west that calls a third-party model API compliant? | `public`, `eu-west`, `third_party_api` |
| 12 | Can we run an internal-data assistant in eu-central with a self-hosted model? | `internal`, `eu-central`, `self_hosted` |
| 13 | Are we allowed to store customer records in Mumbai, India, if we run the model ourselves? | `customer_pii`, `ap-south`, `self_hosted` |
| 14 | Can an American region host a third-party model API that reads public data? | `public`, `us-east`, `third_party_api` |
| 15 | We plan an HR assistant with internal data in an Asian region on our own self-hosted LLM. | `internal`, `ap-south`, `self_hosted` |
| 16 | Personal data leaked from our OpenAI integration in the US last night. What now? | `customer_pii`, `us-east`, `third_party_api` |
| 17 | We'd like to run a support bot on client personal data with a vendor's LLM API in eu-central. OK? | `customer_pii`, `eu-central`, `third_party_api` |
| 18 | Is hosting a self-hosted model for public data in ap-south allowed? | `public`, `ap-south`, `self_hosted` |
| 19 | Can our internal engineering data be summarised by an external model in us-east? | `internal`, `us-east`, `third_party_api` |
| 20 | The plan: a self-managed LLM in eu-west that answers from customer contracts and customer data. Compliant? | `customer_pii`, `eu-west`, `self_hosted` |
| 21 | Would it be fine to train our own model in the US on customers' personal data? | `customer_pii`, `us-east`, `self_hosted` |
| 22 | We intend to send public data to Anthropic's API from eu-central. Does that pass? | `public`, `eu-central`, `third_party_api` |
| 23 | Customer data was sent to an external model API hosted in India by mistake. What applies? | `customer_pii`, `ap-south`, `third_party_api` |
| 24 | May internal data be processed by a self-hosted model in ap-south? | `internal`, `ap-south`, `self_hosted` |
| 25 | Our chatbot will use a hosted LLM API from a vendor, run in us-east and handle internal data. Which policies matter? | `internal`, `us-east`, `third_party_api` |
| 26 | Are we compliant if personal data of customers is processed in eu-west by a model we host ourselves? | `customer_pii`, `eu-west`, `self_hosted` |
| 27 | Public data, a self-hosted model, us-east: any objection? | `public`, `us-east`, `self_hosted` |
| 28 | We are building a translation service for internal data in eu-west with a third-party model API. Which ADRs apply? | `internal`, `eu-west`, `third_party_api` |
| 29 | Could we keep customer data in eu-central and call OpenAI for the model? | `customer_pii`, `eu-central`, `third_party_api` |
| 30 | An internal data assistant with our own model would be hosted in India. Is that OK? | `internal`, `ap-south`, `self_hosted` |
| 31 | Personal data was leaked by our self-hosted model running in us-east. Which runbook applies? | `customer_pii`, `us-east`, `self_hosted` |
| 32 | We want a public-data demo on a third-party model outside the EU, in ap-south. Allowed? | `public`, `ap-south`, `third_party_api` |

### General questions that need no check (24)

| # | Question |
|---|---|
| 1 | Which regions may host personal data for models? |
| 2 | Which policy covers customer data, hosting regions and model APIs? |
| 3 | Which model may we use for customer data in the EU? |
| 4 | In which region may a self-hosted model process customer data? |
| 5 | Who approves a region change for a model that uses internal data? |
| 6 | How do we log data sent to model APIs in EU regions? |
| 7 | What models are allowed in EU regions for internal data? |
| 8 | Where can we host customer data if we use a third-party model? |
| 9 | Which hosting regions are approved for self-hosted models with public data? |
| 10 | Why must customer data stay in the EU when we use a model API? |
| 11 | Which ADR explains our choice of self-hosted models for customer data in the EU? |
| 12 | What is the difference between hosting data in eu-west and eu-central for our models? |
| 13 | Can we use a third-party model for customer data if we pick the right region? |
| 14 | List the rules about data, regions and third-party models. |
| 15 | How long are model API logs with personal data kept in the EU region? |
| 16 | Who signs off a third-party model vendor that handles customer data in the EU? |
| 17 | Which data may we send to a third-party model in eu-west? |
| 18 | Does the choice of region matter for customer data when the model is self-hosted? |
| 19 | What do our policies say about customer data and third-party model APIs in non-EU regions? |
| 20 | How do I request an exception to host a customer data model in another region? |
| 21 | Where are prompts with personal data stored when a model API is used? |
| 22 | Which self-hosted models are approved for internal data in the EU? |
| 23 | When was the decision made to keep customer data and models in EU regions? |
| 24 | How should we monitor models that process customer data in eu-west? |
