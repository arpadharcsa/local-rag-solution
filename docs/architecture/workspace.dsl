/*
 * GovAssist: the C4 model of the Agentic RAG Engineering & AI Governance Assistant (PoC).
 *
 * View it locally (http://localhost:8080):
 *   docker compose --profile docs up -d structurizr     # stop: docker compose stop structurizr
 *
 * Model, documentation (docs/) and decisions (decisions/) describe the code at packages/; element names
 * match module and node names, so a search in the repository finds the code behind each box.
 * tests/packaging/test_docs.py checks that every workflow and RAG node is modelled here.
 */
workspace "GovAssist" "Agentic RAG Engineering & AI Governance Assistant (PoC): LangGraph workflow, RAG subgraph, compliance tool, Streamlit UI, local LLM." {

    !identifiers hierarchical

    configuration {
        scope softwaresystem
    }

    model {
        engineer = person "Engineer" "Developer, tech lead or architect who plans a solution and asks whether it is allowed and which documents say so."
        maintainer = person "Maintainer" "Runs the stack, updates the knowledge base and runs the evaluation and the load test."

        govassist = softwareSystem "GovAssist" "Answers engineering and AI-governance questions from ADRs, runbooks and policies, with sources and a deterministic compliance verdict." {
            !docs docs
            !adrs decisions

            ui = container "Streamlit UI" "Chat page: shows the agent's steps live, the answer, the compliance verdict and the sources. Holds no backend code." "Python 3.13, Streamlit, httpx (package govassist-ui)" "Web Browser" {
                app = component "Chat page" "One page: sidebar (LLM status, example questions) and chat column; one script run per question, history in st.session_state." "govassist.ui.app"
                timeline = component "Step timeline" "Turns each node update into a row of the 'Agent steps' panel, with the RAG subgraph's own steps nested under each sub-task." "govassist.ui.timeline"
                client = component "API client" "Reads GET /llm and the NDJSON lines of POST /ask/stream; raises ApiError / ApiStreamError (with the failed node)." "govassist.ui.client, httpx"
            }

            api = container "API" "Owns the agent: the main LangGraph workflow, the RAG subgraph, the two tools and the LLM client." "Python 3.13, FastAPI, LangGraph, LangChain (package govassist-api + govassist-core)" {
                server = component "HTTP server" "GET /health, GET /llm, POST /ask (final state + timings), POST /ask/stream (one NDJSON line per node, then end or error). Loads the rules and warms up the index at start-up." "FastAPI, govassist.api.server"
                workflowGraph = component "Main workflow" "StateGraph over WorkflowState with 8 nodes: Send fan-out per sub-task, two conditional routers, one bounded answer rewrite. run() and stream() (stream_mode=updates)." "LangGraph StateGraph, govassist.api.workflow.graph"

                decompose = component "decompose" "Asks the LLM for 1-4 sub-tasks (structured JSON list); an unusable answer falls back to the question as the only sub-task." "Workflow node" "Workflow node"
                requestComplianceCheck = component "request_compliance_check" "Offers check_compliance to the LLM (bind_tools); the model calls it or not and picks the arguments. Skipped without an LLM call when the question does not mention data, a region and a model." "Workflow node" "Workflow node"
                researchSubtask = component "research_subtask" "One parallel branch per sub-task (LangGraph Send): runs the RAG subgraph and writes its own entry of results (merge reducer)." "Workflow node" "Workflow node"
                checkCompleteness = component "check_completeness" "Joins the branches, lists the sub-tasks without relevant sources in unanswered; routes to the compliance check or straight to the answer." "Workflow node" "Workflow node"
                runComplianceCheck = component "run_compliance_check" "Runs the tool call the model requested and records the PASS/FAIL verdict." "Workflow node" "Workflow node"
                collectRuleEvidence = component "collect_rule_evidence" "Tool output drives retrieval: searches each document an evaluated rule comes from (metadata filter) with the rules' explanations." "Workflow node" "Workflow node"
                synthesizeAnswer = component "synthesize_answer" "Writes the answer from the sub-task results, the verdict and its evidence; names every unanswered sub-task; a fixed abstention without an LLM call when nothing was found." "Workflow node" "Workflow node"
                verifyAnswer = component "verify_answer" "Deterministic citation check: the answer names a source and cites only files a search returned; one rewrite, then a visible 'could not confirm' note." "Workflow node" "Workflow node"

                parsing = component "Tool-call guard" "Validates the decompose answer and the tool-call arguments; a compliance parameter counts only when the question states it, incident only with incident wording." "govassist.api.workflow.parsing"
                answerComposition = component "Answer composition" "Answer prompt, required lines (gaps, failed rules), de-duplicated sources, the evidence the verifier checks against." "govassist.api.workflow.answer"

                ragGraph = component "RAG subgraph" "Separately compiled graph: input {question}; output documents, rewrites_used, steps, no_relevant_sources. At most GOVASSIST_MAX_REWRITES (2) rewrites." "LangGraph StateGraph, govassist.api.rag.graph" "Subgraph"
                retrieve = component "retrieve" "Searches the index with the current query (the question until a rewrite), top-k 4." "RAG node" "RAG node"
                gradeDocuments = component "grade_documents" "Keeps the relevant chunks; records whether nothing at all was near the question (then no rewrite)." "RAG node" "RAG node"
                rewriteQuery = component "rewrite_query" "Asks the LLM for a better search query while nothing is relevant and rewrites are left." "RAG node" "RAG node"
                grading = component "Relevance grading" "Distance gate first (cosine distance > 0.75 is irrelevant without an LLM call), then one LLM call grades the rest; always against the question, never the rewritten query." "govassist.api.rag.grading"

                searchTool = component "search_knowledge_base" "LangChain tool: semantic search over the index, optionally inside one document (source filter). Timed as 'retrieval'." "LangChain StructuredTool, govassist.api.tools.knowledge_retrieval" "Tool"
                complianceTool = component "check_compliance" "LangChain tool over a pure function: check_compliance(workload, rules) -> {status, results[rule_id, passed, explanation, source]}. Not retrieval." "LangChain StructuredTool, govassist.api.tools.compliance (tool, check)" "Tool"
                rules = component "Governance rules" "11 allow-list rules (when / require) read from GOVASSIST_RULES_FILE, validated with pydantic at start-up; fail closed. Each rule cites its policy file." "data/rules/compliance-rules.yaml, govassist.api.tools.compliance.rules" "File"

                llm = component "LLM client" "BaseLLM seam: invoke (text), invoke_structured (Ollama JSON schema), invoke_tool (bind_tools). Probes Ollama and fails loudly with LLMUnavailableError; times every call as llm.<kind>." "langchain-ollama ChatOllama, govassist.api.llm"
                prompts = component "System prompts" "One Markdown system prompt and output cap per prompt kind: decompose, request_compliance_check, grade_batch, rewrite, answer." "govassist/api/prompts/*.md" "File"

                store = component "Vector store access" "open_vector_index (the one place that names the adapter), search, index_exists, warm_up; VectorIndex port with the ChromaIndex adapter." "govassist.core.store, vector_index, chroma_index"
                embeddings = component "Embedding model" "all-MiniLM-L6-v2, unit-length vectors, loaded once per process (thread-safe)." "sentence-transformers via langchain-huggingface, govassist.core.embeddings"
            }

            ingest = container "Ingestion job" "One-shot job: brings the vector index up to date with the knowledge base; incremental re-runs." "Python 3.13, LangChain text splitters + indexing API (package govassist-ingest + govassist-core)" "Job" {
                cli = component "CLI" "python -m govassist.ingest [--full]: runs one ingestion and prints counts and seconds per stage." "govassist.ingest.cli"
                pipeline = component "Pipeline" "ingest() is the composition root; run() is the process over the ports: open, discover, read, chunk, embed+write, each timed." "govassist.ingest.pipeline"
                source = component "LocalFolderSource" "DocumentSource port: lists and reads the files under data/kb." "govassist.ingest.sources"
                loaders = component "Loaders" "One loader per suffix turns bytes into Markdown-like text: .md, .markdown, .txt, .pdf (pypdf, one section per page)." "govassist.ingest.loaders"
                documents = component "Document preparation" "Front matter, Markdown cleaning, chunk metadata {source, doc_type, title, path}." "govassist.ingest.documents, markdown"
                chunker = component "MarkdownSectionChunker" "Chunker port: sections at the headings, then chunks of at most 800 characters (80 overlap), each prefixed with title - section." "LangChain MarkdownHeaderTextSplitter + RecursiveCharacterTextSplitter, govassist.ingest.chunking"
                indexer = component "Indexing API" "Hashes every chunk: embeds only new ones, deletes the chunks of changed and removed files (cleanup=full)." "langchain_core.indexing.index + SQLRecordManager"
                store = component "Vector store access" "open_vector_index, recreate on a new index version (pipeline, embedding model, chunker), langchain_store, count." "govassist.core.store, vector_index, chroma_index"
                embeddings = component "Embedding model" "all-MiniLM-L6-v2, baked into the image." "sentence-transformers via langchain-huggingface, govassist.core.embeddings"
            }

            vectorIndex = container "Vector index" "Chroma collection kb_chunks (cosine space, index version in its metadata) plus records.sqlite, the record manager's chunk hashes." "Chroma PersistentClient folder (.chroma / volume chroma_data)" "Database"
            knowledgeBase = container "Knowledge base" "19 self-written Markdown documents: 7 ADRs, 7 policies, 5 runbooks." "data/kb/{adr,policies,runbooks}/*.md" "File"
            ollama = container "Ollama" "Local LLM server; default model qwen3.5:9b (tool calling). No API key, no external network." "Ollama 0.32, HTTP :11434" "Third party"

            evaluation = container "Evaluation" "19 questions through the workflow in-process; Ragas ID-based context recall/precision, semantic similarity, verdict and abstention checks; --ablation switches one agentic step off at a time." "Python, Ragas, MLflow (benchmarks/eval)" "Benchmark"
            loadTest = container "Load test" "100 evaluation questions (seed 42), 2 concurrent users against POST /ask; per-call rows from the returned timings show the bottleneck." "Locust (benchmarks/loadtest)" "Benchmark"
            mlflowStore = container "MLflow store" "Evaluation runs, per-question scores and the trace of every workflow step and LLM call." ".mlflow/mlflow.db (SQLite)" "Database"
            mlflowUi = container "MLflow UI" "Optional read-only viewer of the evaluation runs (compose profile analytics)." "MLflow 3.18 server, :5001" "Optional"
        }

        # --- People
        engineer -> govassist.ui.app "Asks questions, reads the steps, answer, verdict and sources" "Browser, :8501"
        maintainer -> govassist.ingest.cli "Runs after editing the knowledge base" "docker compose run --rm ingest"
        maintainer -> govassist.evaluation "Runs" "uv run python -m benchmarks.eval.run_eval"
        maintainer -> govassist.loadTest "Runs" "uv run locust"
        maintainer -> govassist.mlflowUi "Browses and compares evaluation runs" "Browser, :5001"

        # --- UI
        govassist.ui.app -> govassist.ui.client "Streams one question, reads the LLM status" "Python call"
        govassist.ui.app -> govassist.ui.timeline "Renders each node update as timeline rows" "Python call"
        govassist.ui.client -> govassist.api.server "GET /llm, POST /ask/stream" "HTTP, NDJSON"

        # --- API: server and workflow
        govassist.api.server -> govassist.api.workflowGraph "stream(question), run(question)" "Python call"
        govassist.api.server -> govassist.api.llm "get_llm() for GET /llm" "Python call"
        govassist.api.server -> govassist.api.rules "load_rules() at start-up" "Python call"
        govassist.api.server -> govassist.api.store "warm_up(), index_exists() for /health" "Python call"
        govassist.api.workflowGraph -> govassist.api.decompose "Runs first" "Python call"
        govassist.api.workflowGraph -> govassist.api.requestComplianceCheck "Runs after decompose" "Python call"
        govassist.api.workflowGraph -> govassist.api.researchSubtask "Send: one parallel branch per sub-task" "Python call"
        govassist.api.workflowGraph -> govassist.api.checkCompleteness "Joins the branches" "Python call"
        govassist.api.workflowGraph -> govassist.api.runComplianceCheck "Conditional: only when the model called the tool" "Python call"
        govassist.api.workflowGraph -> govassist.api.collectRuleEvidence "After the compliance check" "Python call"
        govassist.api.workflowGraph -> govassist.api.synthesizeAnswer "Runs; again once when verify_answer rejects the draft" "Python call"
        govassist.api.workflowGraph -> govassist.api.verifyAnswer "Conditional: end, or one rewrite" "Python call"
        govassist.api.decompose -> govassist.api.llm "decompose (structured JSON list)" "Python call"
        govassist.api.decompose -> govassist.api.parsing "Cleans the sub-task list" "Python call"
        govassist.api.requestComplianceCheck -> govassist.api.parsing "Stated parameters, validated arguments" "Python call"
        govassist.api.requestComplianceCheck -> govassist.api.llm "request_compliance_check (tool call)" "Python call"
        govassist.api.requestComplianceCheck -> govassist.api.complianceTool "Offers its name, description and schema to the model" "Python call"
        govassist.api.researchSubtask -> govassist.api.ragGraph "invoke({question: sub-task})" "Python call"
        govassist.api.runComplianceCheck -> govassist.api.complianceTool "invoke(model's arguments)" "Python call"
        govassist.api.collectRuleEvidence -> govassist.api.searchTool "One search per rule source document (source filter)" "Python call"
        govassist.api.synthesizeAnswer -> govassist.api.answerComposition "Prompt, required lines, sources" "Python call"
        govassist.api.synthesizeAnswer -> govassist.api.llm "answer" "Python call"
        govassist.api.verifyAnswer -> govassist.api.answerComposition "The evidence the answer may cite" "Python call"
        # --- API: RAG subgraph and tools
        govassist.api.ragGraph -> govassist.api.retrieve "START" "Python call"
        govassist.api.ragGraph -> govassist.api.gradeDocuments "After every retrieve" "Python call"
        govassist.api.ragGraph -> govassist.api.rewriteQuery "Conditional: nothing relevant, something near, rewrites left" "Python call"
        govassist.api.retrieve -> govassist.api.searchTool "query, k=4" "Python call"
        govassist.api.gradeDocuments -> govassist.api.grading "Distance gate, then the LLM" "Python call"
        govassist.api.grading -> govassist.api.llm "grade_batch (structured yes/no list)" "Python call"
        govassist.api.grading -> govassist.api.embeddings "Distances to the question after a rewrite" "Python call"
        govassist.api.rewriteQuery -> govassist.api.llm "rewrite" "Python call"
        govassist.api.searchTool -> govassist.api.store "search(query, k, where)" "Python call"
        govassist.api.complianceTool -> govassist.api.rules "check_compliance(workload, load_rules(rules_file))" "Python call"
        govassist.api.store -> govassist.api.embeddings "Embeds the query" "Python call"
        govassist.api.store -> govassist.vectorIndex "Similarity search (cosine distance)" "Chroma client"
        govassist.api.llm -> govassist.api.prompts "System prompt and output cap per kind" "Python call"
        govassist.api.llm -> govassist.ollama "Chat completions; /api/tags probe" "HTTP :11434"

        # --- Ingestion
        govassist.ingest.cli -> govassist.ingest.pipeline "ingest(kb_dir, chroma_dir, full)" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.source "discover: paths()" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.loaders "read: bytes -> Markdown-like text" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.documents "chunk: metadata and cleaned body" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.chunker "chunk: split(body, metadata)" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.indexer "embed+write: the lazy chunk stream" "Python call"
        govassist.ingest.pipeline -> govassist.ingest.store "open: rebuild on a new index version" "Python call"
        govassist.ingest.source -> govassist.knowledgeBase "Lists and reads files" "File system"
        govassist.ingest.indexer -> govassist.ingest.store "Writes batches of 64 chunks to langchain_store()" "Python call"
        govassist.ingest.indexer -> govassist.vectorIndex "Chunk hashes in records.sqlite" "SQLite"
        govassist.ingest.store -> govassist.ingest.embeddings "Embeds the chunks" "Python call"
        govassist.ingest.store -> govassist.vectorIndex "Creates the collection, adds and deletes chunks" "Chroma client"

        # --- Benchmarks
        govassist.evaluation -> govassist.api.workflowGraph "Imports and runs workflow.run() in-process" "Python"
        govassist.evaluation -> govassist.mlflowStore "Logs runs, scores and traces" "MLflow"
        govassist.loadTest -> govassist.api.server "POST /ask" "HTTP"
        govassist.mlflowUi -> govassist.mlflowStore "Reads (read-only mount)" "SQLite"

        # --- Deployment
        compose = deploymentEnvironment "Docker Compose" {
            host = deploymentNode "Docker host" "docker compose up -d --build. App containers: non-root, read-only root filesystem, no capabilities." "Docker Engine / Docker Desktop" {
                uiNode = deploymentNode "ui" "Port 8501 published; starts once the API is healthy." "Container: Dockerfile target ui" {
                    containerInstance govassist.ui
                }
                apiNode = deploymentNode "api" "Port 8000 on the compose network only; starts after ingest and ollama-pull succeeded. The compliance rules are baked into the image." "Container: Dockerfile target api" {
                    containerInstance govassist.api
                }
                ingestNode = deploymentNode "ingest" "One-shot job on every up; the knowledge base is baked into the image." "Container: Dockerfile target ingest" {
                    containerInstance govassist.ingest
                    containerInstance govassist.knowledgeBase
                }
                ollamaNode = deploymentNode "ollama" "OLLAMA_NUM_PARALLEL=4; models in volume ollama_data. No GPU on a Mac." "Container: ollama/ollama 0.32.14" {
                    containerInstance govassist.ollama
                }
                ollamaPull = infrastructureNode "ollama-pull" "One-shot job: pulls GOVASSIST_LLM_MODEL into ollama, then exits." "Container: ollama/ollama 0.32.14"
                chromaVolume = deploymentNode "chroma_data" "Shared by ingest (writes) and api (reads)." "Docker volume" {
                    containerInstance govassist.vectorIndex
                }
                mlflowNode = deploymentNode "mlflow" "Profile analytics, 127.0.0.1:5001, read-only bind mount of .mlflow/." "Container: ghcr.io/mlflow/mlflow v3.18.1" {
                    containerInstance govassist.mlflowUi
                }
            }
            workstation = deploymentNode "Developer machine" "Runs the benchmarks with uv against the stack or a local API." "macOS / Linux, uv" {
                mlflowFolder = deploymentNode ".mlflow/" "Bind-mounted into the mlflow container." "Folder" {
                    containerInstance govassist.mlflowStore
                }
                benchmarksNode = deploymentNode "benchmarks/" "uv run python -m benchmarks.eval.run_eval, uv run locust" "Python 3.13 (uv)" {
                    containerInstance govassist.evaluation
                    containerInstance govassist.loadTest
                }
            }
            host.ollamaPull -> host.ollamaNode "Pulls the model" "Ollama API"
        }

        local = deploymentEnvironment "Local (uv)" {
            machine = deploymentNode "Developer machine" "uv sync; Python 3.13 from .python-version, packages from uv.lock." "macOS / Linux" {
                deploymentNode "uv run govassist-ui" "http://localhost:8501" "Streamlit" {
                    containerInstance govassist.ui
                }
                deploymentNode "uv run uvicorn govassist.api.server:app" "http://localhost:8000 (/docs)" "Uvicorn" {
                    containerInstance govassist.api
                }
                deploymentNode "uv run python -m govassist.ingest" "Incremental; --full rebuilds." "Python" {
                    containerInstance govassist.ingest
                }
                deploymentNode "Repository" "data/kb, ./.chroma (index + records.sqlite), .mlflow/" "Folders" {
                    containerInstance govassist.knowledgeBase
                    containerInstance govassist.vectorIndex
                    containerInstance govassist.mlflowStore
                }
                deploymentNode "ollama serve" "OLLAMA_NUM_PARALLEL=4; ollama pull qwen3.5:9b" "Ollama (native, GPU)" {
                    containerInstance govassist.ollama
                }
                deploymentNode "benchmarks/" "uv run python -m benchmarks.eval.run_eval; uv run locust (needs the API on :8000)" "Python 3.13 (uv)" {
                    containerInstance govassist.evaluation
                    containerInstance govassist.loadTest
                }
            }
        }
    }

    views {
        systemContext govassist "SystemContext" "Who uses GovAssist." {
            include *
            autoLayout lr
        }

        container govassist "Containers" "The three deployables (ingest, api, ui), their stores, the local LLM and the benchmarks." {
            include *
            autoLayout lr
        }

        component govassist.api "ApiWorkflow" "The main workflow: 8 nodes and what each one uses." {
            include govassist.api.server govassist.api.workflowGraph
            include govassist.api.decompose govassist.api.requestComplianceCheck govassist.api.researchSubtask govassist.api.checkCompleteness
            include govassist.api.runComplianceCheck govassist.api.collectRuleEvidence govassist.api.synthesizeAnswer govassist.api.verifyAnswer
            include govassist.api.parsing govassist.api.answerComposition govassist.api.ragGraph govassist.api.searchTool govassist.api.complianceTool govassist.api.llm
            autoLayout tb
        }

        component govassist.api "ApiRagAndTools" "The RAG subgraph, the two tools, the LLM client and the vector store access." {
            include govassist.api.researchSubtask govassist.api.runComplianceCheck govassist.api.collectRuleEvidence
            include govassist.api.ragGraph govassist.api.retrieve govassist.api.gradeDocuments govassist.api.rewriteQuery govassist.api.grading
            include govassist.api.searchTool govassist.api.complianceTool govassist.api.rules
            include govassist.api.llm govassist.api.prompts govassist.api.store govassist.api.embeddings
            include govassist.vectorIndex govassist.ollama
            autoLayout tb
        }

        component govassist.ingest "Ingestion" "The ingestion stages, each behind a small seam." {
            include *
            autoLayout lr
        }

        component govassist.ui "Frontend" "The Streamlit page and its HTTP client." {
            include *
            autoLayout lr
        }

        dynamic govassist "AskQuestion" "One question from the browser to the streamed answer (container level)." {
            engineer -> govassist.ui "Submits a question"
            govassist.ui -> govassist.api "POST /ask/stream"
            govassist.api -> govassist.ollama "decompose; request_compliance_check (tool call, only when data, region and model are mentioned)"
            govassist.api -> govassist.vectorIndex "One search per sub-task, branches in parallel"
            govassist.api -> govassist.ollama "grade_batch per sub-task; rewrite only when nothing relevant"
            govassist.api -> govassist.vectorIndex "collect_rule_evidence: one search per rule source document"
            govassist.api -> govassist.ollama "answer (rewritten once if verify_answer rejects it)"
            govassist.ui -> govassist.api "Reads one NDJSON line per node update, then end"
            autoLayout lr
        }

        dynamic govassist.api "WorkflowRun" "The node order of one run of the main workflow." {
            govassist.api.server -> govassist.api.workflowGraph "stream(question)"
            govassist.api.workflowGraph -> govassist.api.decompose "split into 1-4 sub-tasks"
            govassist.api.decompose -> govassist.api.llm "decompose"
            govassist.api.workflowGraph -> govassist.api.requestComplianceCheck "compliance check needed?"
            govassist.api.requestComplianceCheck -> govassist.api.llm "tool call with check_compliance bound"
            govassist.api.workflowGraph -> govassist.api.researchSubtask "Send: one branch per sub-task, in parallel"
            govassist.api.researchSubtask -> govassist.api.ragGraph "RAG subgraph per sub-task"
            govassist.api.workflowGraph -> govassist.api.checkCompleteness "join; unanswered sub-tasks; route"
            govassist.api.workflowGraph -> govassist.api.runComplianceCheck "only when the model called the tool"
            govassist.api.runComplianceCheck -> govassist.api.complianceTool "deterministic verdict"
            govassist.api.workflowGraph -> govassist.api.collectRuleEvidence "policy text behind the verdict"
            govassist.api.collectRuleEvidence -> govassist.api.searchTool "search one document per rule source"
            govassist.api.workflowGraph -> govassist.api.synthesizeAnswer "write the answer"
            govassist.api.synthesizeAnswer -> govassist.api.llm "answer"
            govassist.api.workflowGraph -> govassist.api.verifyAnswer "citation check: end, or back to synthesize_answer once"
            autoLayout tb
        }

        dynamic govassist.api "RagSubgraphRun" "One run of the RAG subgraph for one sub-task." {
            govassist.api.researchSubtask -> govassist.api.ragGraph "invoke({question})"
            govassist.api.ragGraph -> govassist.api.retrieve "search with the question"
            govassist.api.retrieve -> govassist.api.searchTool "top-k 4"
            govassist.api.searchTool -> govassist.api.store "search"
            govassist.api.store -> govassist.vectorIndex "cosine similarity search"
            govassist.api.ragGraph -> govassist.api.gradeDocuments "grade against the question"
            govassist.api.gradeDocuments -> govassist.api.grading "distance gate 0.75"
            govassist.api.grading -> govassist.api.llm "grade_batch: one call for the chunks within the gate"
            govassist.api.ragGraph -> govassist.api.rewriteQuery "only when nothing is relevant, something is near and rewrites are left: rewrite, then retrieve again"
            govassist.api.rewriteQuery -> govassist.api.llm "rewrite"
            autoLayout tb
        }

        dynamic govassist.ingest "IngestionRun" "One ingestion run (python -m govassist.ingest)." {
            maintainer -> govassist.ingest.cli "Runs"
            govassist.ingest.cli -> govassist.ingest.pipeline "ingest()"
            govassist.ingest.pipeline -> govassist.ingest.store "open: rebuild when the index version changed"
            govassist.ingest.pipeline -> govassist.ingest.source "discover"
            govassist.ingest.source -> govassist.knowledgeBase "list and read files"
            govassist.ingest.pipeline -> govassist.ingest.loaders "read: per suffix"
            govassist.ingest.pipeline -> govassist.ingest.documents "prepare: front matter, cleaning, metadata"
            govassist.ingest.pipeline -> govassist.ingest.chunker "chunk"
            govassist.ingest.pipeline -> govassist.ingest.indexer "embed+write: only new chunks; delete stale"
            govassist.ingest.indexer -> govassist.ingest.store "write batches"
            govassist.ingest.store -> govassist.vectorIndex "add / delete chunks"
            autoLayout lr
        }

        deployment govassist "Docker Compose" "DeploymentCompose" "docker-compose.yml: the default services and the optional mlflow viewer (profile analytics). The structurizr viewer of this workspace (profile docs) is left out." {
            include *
            autoLayout lr
        }

        deployment govassist "Local (uv)" "DeploymentLocal" "The same containers run as processes with uv; Ollama runs natively." {
            include *
            autoLayout lr
        }

        styles {
            element "Element" {
                background #438dd5
                color #ffffff
                shape RoundedBox
            }
            element "Person" {
                background #08427b
                shape Person
            }
            element "Software System" {
                background #1168bd
            }
            element "Container" {
                background #438dd5
            }
            element "Component" {
                background #85bbf0
                color #000000
            }
            element "Workflow node" {
                background #6a4fd8
                color #ffffff
                shape Hexagon
            }
            element "Subgraph" {
                background #2e8b57
                color #ffffff
            }
            element "RAG node" {
                background #3cb371
                color #ffffff
                shape Hexagon
            }
            element "Tool" {
                background #e07b39
                color #ffffff
                shape Component
            }
            element "Database" {
                shape Cylinder
            }
            element "File" {
                shape Folder
            }
            element "Web Browser" {
                shape WebBrowser
            }
            element "Job" {
                shape Ellipse
            }
            element "Third party" {
                background #999999
                color #ffffff
            }
            element "Benchmark" {
                background #b8860b
                color #ffffff
            }
            element "Optional" {
                background #bbbbbb
                color #000000
                border dashed
            }
            element "Infrastructure Node" {
                background #ffffff
                color #000000
                border dashed
            }
            relationship "Relationship" {
                routing Direct
            }
        }
    }
}
