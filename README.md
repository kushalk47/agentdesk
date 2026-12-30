# agentdesk

A multi-agent customer-support assistant built on **LangGraph**. A supervisor routes each message to a
specialist (order status, policy/FAQ with hybrid retrieval, or human escalation). Input and output guardrails
sit around the graph and **fail closed**. The whole thing runs offline with a deterministic fake LLM, or against
Gemini or any OpenAI-compatible endpoint.

The company ("Northwind Outfitters"), its policies and its orders are made up for the demo.

## Architecture

```mermaid
flowchart TD
    U[POST /chat - SSE] --> IG[Input guard<br/>injection, off-topic, length, PII redaction]
    IG -- blocked --> R[Refusal message]
    IG -- ok --> RT[Router / supervisor<br/>LLM picks one route]
    RT -- order --> OA[Order agent<br/>get_order_status, get_shipment_tracking]
    RT -- policy --> PA[Policy agent<br/>search_policies]
    RT -- escalation / unparseable --> EA[Escalation agent<br/>create_handoff_ticket]
    PA --> HR[Hybrid retriever]
    HR --> BM[BM25]
    HR --> VS[Vector store<br/>in-memory numpy or pgvector]
    BM --> RRF[RRF fusion k=60]
    VS --> RRF
    OA --> OG[Output guard<br/>must cite tool results, else I don't know]
    PA --> OG
    EA --> OG
    OG --> A[Answer + sources]
```

Every tool result gets a handle (`T1`, `T2`, ...). Agents must cite those handles in their answer; the output guard
rejects answers with no citation or with a citation that does not exist and replaces them with an "I don't know"
fallback. Clarifying questions (for example a missing order number) are the one exception since they make no claims.

## Run it

Python 3.12. The repo uses a local virtualenv in `.venv`.

```bash
make install        # uv venv + editable install with dev tools
make demo-offline   # eight sample conversations through the full graph, FakeLLM, no network
make run            # uvicorn on :8000, in-memory vector store
curl -N -X POST localhost:8000/chat -H 'content-type: application/json' \
     -d '{"message": "How many days do I have to return an item?"}'
```

`/chat` streams server-sent events: `step` (one per graph node), `route`, `token` (the answer, word by word),
then `done` with `answer`, `grounded`, `refused` and `sources`. `GET /health` returns `{"status": "ok"}`.

Use a real model by copying `.env.example` to `.env` and setting `LLM_PROVIDER=gemini` (with `GEMINI_API_KEY`) or
`LLM_PROVIDER=openai` (with `OPENAI_API_KEY`, and `OPENAI_BASE_URL` for vLLM, Ollama and similar). The real
providers are exercised in tests only through mocked transports and clients; I have not run them against live APIs.

Optional Postgres: `docker compose up` starts pgvector and the API with `VECTOR_STORE=pgvector`. Not needed locally.

## Test

```bash
make test         # pytest, no Docker needed
make lint         # ruff check + ruff format --check
make typecheck    # mypy --strict
make eval         # golden-set evaluation with the FakeLLM
make ci           # lint + typecheck + test
```

Last local run: `69 passed, 1 skipped`. The skipped test is the pgvector round trip, marked `docker` and run
only in the `pgvector` CI job against a Postgres service container. That store has not been run locally.

## Evaluation

`evals/golden.yaml` holds 29 cases: grounded policy answers, order lookups, escalations, unanswerable questions,
off-topic requests, prompt injections and a PII-redaction case. `make eval` (`python -m agentdesk.evals.runner`)
reports, from my run on this machine with the FakeLLM:

| Metric | Result | n |
| --- | --- | --- |
| Routing accuracy | 100.0% | 29 |
| Groundedness pass rate | 95.2% | 21 |
| Refusal correctness | 100.0% | 29 |

Definitions: routing counts the guard-blocked cases as route `blocked`; groundedness requires a cited,
non-refused answer containing the expected facts (and none of the forbidden strings); refusal correctness checks
that the assistant declined exactly when the case says it should.

What this does and does not show: the FakeLLM is a rule-based router plus an extractive answerer, so these numbers
test the pipeline (guards, routing wiring, tool loop, retrieval, citation enforcement), not language-model quality.
The one failing case is `pii-email`: with the extra words from the redacted message, the lexical answerer ties
between two sentences that both mention returned items and days, and picks the refund-timing one. That is a limit
of the stub, left visible rather than tuned away. To evaluate a real model, point `AgentDesk.from_settings` at a
real provider and reuse `run_eval`.

## Design decisions and trade-offs

- **Graph shape.** A single supervisor node picks one specialist per turn; there is no agent-to-agent chatter. It
  is easy to reason about and test. The cost is that a message needing two specialists gets only one.
- **Fail closed everywhere.** Any exception in the input guard blocks the request. An unparseable router reply or a
  router failure routes to escalation. A failed or over-long tool loop yields the fallback answer. The price is
  occasional unnecessary refusals.
- **Bounded tool loop.** At most `MAX_TOOL_ROUNDS` (default 3) rounds of tool calls. After that the model is called
  once more without tools, and if it still asks for a tool the run is discarded.
- **Typed tools.** Each tool has a pydantic argument model. The JSON schema is generated from it for the provider,
  arguments are validated before the function runs, and validation or tool errors come back as results the model
  can read instead of crashing the graph.
- **Guards are heuristic.** Regex-based injection and off-topic checks are cheap and deterministic but easy to
  evade; they are a first layer, not a security boundary. The output guard checks that citations exist, not that the
  cited text actually supports the claim.
- **Hybrid retrieval.** BM25 (`rank_bm25`) catches exact terms; the vector side catches paraphrase; Reciprocal Rank
  Fusion (k=60) merges the two rank lists without needing comparable scores.
- **Embeddings.** The default embedder is a signed feature-hashing embedder (unigrams and bigrams). It keeps the
  demo and tests deterministic and download-free, but it is lexical, not semantic. The `Embedder` interface is the
  seam for a real model.
- **Vector store behind an interface.** `InMemoryVectorStore` (exact cosine with numpy) is the default;
  `PgVectorStore` implements the same protocol using `<=>` cosine distance and sends vectors as text literals, so
  the `pgvector` Python package is not needed.
- **Ingestion.** LlamaIndex `SimpleDirectoryReader` loads the markdown, documents are split per section, then
  `SentenceSplitter` chunks each section. Every chunk keeps its "Document - Section" heading line so it is
  retrievable on its own.
- **Single-turn.** No conversation memory; each `/chat` call is independent.

## Layout

```
src/agentdesk/
  graph/       LangGraph assembly, state, bounded tool loop
  guards/      input guard, output guard, PII redaction
  llm/         provider interface, Gemini, OpenAI-compatible, FakeLLM
  retrieval/   ingestion, embeddings, vector stores, BM25 + RRF hybrid retriever
  tools/       typed order, policy and handoff tools
  api/         FastAPI app
  evals/       golden-set runner
docs/sample_policies/   made-up policy markdown
evals/golden.yaml       golden set
```

## License

MIT
