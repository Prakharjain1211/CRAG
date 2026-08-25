# Corrective RAG (CRAG) Agent — Project Flow

> **Agentic Corrective RAG** built with LangGraph + Chroma + OpenAI + Tavily + FastAPI.
>
> This document walks through the entire system: architecture, state flow, every node,
> graph routing decisions, execution traces, and the request lifecycle end-to-end.

---

## Table of Contents

1. [High-Level Architecture](#1-high-level-architecture)
2. [Technology Stack](#2-technology-stack)
3. [Folder Structure & Responsibilities](#3-folder-structure--responsibilities)
4. [The Heart of It All — State](#4-the-heart-of-it-all--state)
5. [Phase 0 — Document Ingestion (Offline)](#5-phase-0--document-ingestion-offline)
6. [The Graph — Nodes, Edges & Routing](#6-the-graph--nodes-edges--routing)
7. [Node-by-Node Walkthrough](#7-node-by-node-walkthrough)
8. [Full Execution Traces (State Diffs)](#8-full-execution-traces-state-diffs)
9. [API Request Lifecycle](#9-api-request-lifecycle)
10. [Design Decisions & Why](#10-design-decisions--why)
11. [How to Run Everything](#11-how-to-run-everything)
12. [Roadmap — Production Evolution](#12-roadmap--production-evolution)

---

## 1. High-Level Architecture

A normal RAG pipeline blindly trusts its retriever:

```text
Question → Retriever → LLM → Answer        <- what if retrieval is bad?
```

This project adds a **corrective loop**: an LLM grades retrieved documents *before*
generation. If they're irrelevant, the system falls back to web search.

```text
                         ┌──────────────────┐
                         │  User Question   │
                         └────────┬─────────┘
                                  ↓
                     ┌────────────────────────┐
                     │   retrieve (Chroma)    │
                     └────────────┬───────────┘
                                  ↓
                     ┌────────────────────────┐
                     │ grade_documents (LLM)  │
                     └────────────┬───────────┘
                                  ↓
                          Are docs relevant?
                            /           \
                        YES /             \ NO
                           ↓               ↓
              ┌─────────────────┐   ┌──────────────────┐
              │     generate    │   │    web_search    │
              │  (from local    │   │     (Tavily)     │
              │    documents)   │   └────────┬─────────┘
              └────────┬────────┘            ↓
                       │         ┌──────────────────────┐
                       │         │ grade_web_documents  │
                       │         │       (LLM)          │
                       │         └────────┬─────────────┘
                       │                  ↓
                       │         ┌──────────────────┐
                       │         │     generate     │
                       │         │ (from web docs)  │
                       │         └────────┬─────────┘
                       └──────────┬───────┘
                                  ↓
                          ┌───────────────┐
                          │ Final Answer  │
                          └───────────────┘
```

### Why this is "Agentic"

The system has **dynamic control flow driven by LLM evaluation**:

```text
Retrieved info → LLM evaluates quality → Decision
                                          ├── relevant      → answer from local docs
                                          └── not relevant  → corrective action (web search)
```

It doesn't just execute a fixed script — it decides at runtime whether to trust its
own knowledge base or reach for an external tool.

---

## 2. Technology Stack

| Component         | Technology                          | Where Used                               |
| ----------------- | ----------------------------------- | ---------------------------------------- |
| Language          | Python                              | everywhere                                |
| LLM               | OpenAI `gpt-4.1-mini`               | grading + generation (`app/llm/`)         |
| Embeddings        | `text-embedding-3-small`            | ingestion + retrieval (`app/retrieval/`)  |
| Orchestration     | LangGraph `StateGraph`              | `app/graph/graph.py`                      |
| Vector DB         | Chroma (persistent)                 | `data/chroma/` via `app/retrieval/`       |
| Web Search        | Tavily API                          | `app/tools/web_search.py`                 |
| Structured Output | Pydantic + `with_structured_output` | relevance grader                          |
| API               | FastAPI + Uvicorn                   | `app/api/`, `app/main.py`                 |
| Config            | `.env` + python-dotenv              | `app/config.py`                           |
| Observability     | LangSmith tracing                   | enabled via env vars                      |
| Testing           | pytest (mocked, no API cost)        | `tests/`                                  |

---

## 3. Folder Structure & Responsibilities

```text
crag-agent/
│
├── app/
│   ├── main.py                  # FastAPI app + interactive CLI entrypoint
│   ├── config.py                # Settings from .env (models, paths, chunking)
│   │
│   ├── api/                     # HTTP layer — knows NOTHING about CRAG internals
│   │   ├── schemas.py           #   QuestionRequest / QuestionResponse (Pydantic)
│   │   └── routes.py            #   POST /api/ask → graph.invoke()
│   │
│   ├── graph/                   # ORCHESTRATION — "how does the app move?"
│   │   ├── state.py             #   CRAGState — shared memory between nodes
│   │   ├── router.py            #   route_after_grading() — decision function
│   │   └── graph.py             #   Wires nodes + edges, compiles the graph
│   │
│   ├── nodes/                   # UNITS OF WORK — each node updates state
│   │   ├── retrieve.py          #   Query Chroma → documents
│   │   ├── grade.py             #   LLM grades local docs, filters bad ones
│   │   ├── web_search.py        #   Tavily search → web Documents
│   │   ├── transform.py         #   LLM grades web results, filters bad ones
│   │   └── generate.py          #   Context-grounded answer generation
│   │
│   ├── retrieval/               # VECTOR DB LOGIC — swappable, graph-independent
│   │   ├── embeddings.py        #   OpenAI embeddings factory
│   │   ├── vectorstore.py       #   load PDFs → split chunks → Chroma
│   │   └── retriever.py         #   get_retriever(k=4, similarity search)
│   │
│   ├── llm/                     # LLM CONFIGURATION
│   │   ├── models.py            #   ChatOpenAI + structured-output grader
│   │   └── prompts.py           #   Grading / web-grading / generation prompts
│   │
│   ├── tools/
│   │   └── web_search.py        # Tavily client wrapper (the agent's tool)
│   │
│   └── utils/
│       └── logger.py            # Structured logging for every node
│
├── data/
│   ├── documents/               # Source PDFs for ingestion
│   └── chroma/                  # Persistent vector store (auto-created)
│
├── scripts/
│   ├── ingest.py                # One-shot: PDFs → chunks → Chroma
│   └── test_retrieval.py        # Sanity-check retrieval without LLM calls
│
├── tests/
│   ├── test_graph.py            # Router logic (pure functions)
│   ├── test_grading.py          # Grade node with mocked LLM
│   └── test_retrieval.py        # Web search node with mocked Tavily
│
├── .env / .env.example          # Keys (never commit .env!)
├── langgraph.json
├── requirements.txt
└── README.md
```

**Key separation principle:** `retrieval/` never imports LangGraph, and `api/` never
imports nodes. You could swap Chroma → Azure AI Search by rewriting only `app/retrieval/`.

---

## 4. The Heart of It All — State

LangGraph apps = **State + Nodes + Edges + Conditional Routing**.

`app/graph/state.py` defines the shared memory that flows through every node:

```python
class CRAGState(TypedDict):
    question: str                      # user's input
    documents: list[Document]          # docs from Chroma (filtered after grading)
    web_documents: list[Document]      # docs from Tavily (filtered after grading)
    documents_relevant: bool           # did ANY local doc survive grading?
    web_search_required: bool          # reserved flag for future agent logic
    answer: str                        # final generated answer
```

Every node receives the full state and returns a **partial dict of only the keys it
changes**. LangGraph merges those partial updates back into the shared state.
That's the entire mental model:

```text
Node = f(state) -> { changed_keys }
```

### State evolution example

For `"What is Kubernetes?"` with an empty knowledge base:

| Stage            | documents          | documents_relevant | Next hop     |
| ---------------- | ------------------ | ------------------ | ------------ |
| Initial          | `[]`               | `False`            | retrieve     |
| After retrieve   | `[D1, D2, D3, D4]` | `False`            | grade        |
| After grade      | `[]` (all bad)     | `False`            | web_search   |
| After web_search | (web: `[W1..W5]`)  | `False`            | grade_web    |
| After grade_web  | (web: `[W2]`)      | `False`            | generate     |
| After generate   | answer filled in   | `False`            | END          |

---

## 5. Phase 0 — Document Ingestion (Offline)

Before the graph can run, documents must be in the vector store.

Run: `.venv\Scripts\python.exe scripts\ingest.py`

```text
data/documents/*.pdf
        ↓  load_documents()                app/retrieval/vectorstore.py
Documents (one per page, metadata: source, page)
        ↓  split_documents()
RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
        ↓  create_vectorstore()
OpenAI text-embedding-3-small → vectors
        ↓
Chroma (persist_directory=data/chroma, collection=crag_documents)
```

**Why chunking?** Embedding a 100-page PDF as one giant vector destroys semantic
resolution. Small overlapping chunks keep retrieval precise; **overlap (150 chars)**
prevents sentences being cut exactly at chunk boundaries.

**Why persistence?** Ingest once. Every later run loads the existing Chroma index —
no repeated embedding cost.

Sanity-check retrieval without spending LLM tokens:
`.venv\Scripts\python.exe scripts\test_retrieval.py`

---

## 6. The Graph — Nodes, Edges & Routing

`app/graph/graph.py` wires everything:

```python
workflow = StateGraph(CRAGState)

workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", search_web)
workflow.add_node("grade_web_documents", grade_web_documents)
workflow.add_node("generate", generate_answer)

workflow.add_edge(START, "retrieve")                    # fixed edge
workflow.add_edge("retrieve", "grade_documents")        # fixed edge

workflow.add_conditional_edges(                         # THE decision point
    "grade_documents",
    route_after_grading,          # reads state, returns next node name
    {
        "generate": "generate",
        "web_search": "web_search",
    },
)

workflow.add_edge("web_search", "grade_web_documents")
workflow.add_edge("grade_web_documents", "generate")
workflow.add_edge("generate", END)

graph = workflow.compile()
```

And `app/graph/router.py` is the decision function:

```python
def route_after_grading(state) -> Literal["generate", "web_search"]:
    if state["documents_relevant"]:
        return "generate"
    return "web_search"
```

### Edge types used

| Edge Type            | Purpose                                 | In This Graph                             |
| -------------------- | --------------------------------------- | ----------------------------------------- |
| Normal edge          | Unconditional transition                | START→retrieve, generate→END, ...         |
| **Conditional edge** | Router inspects state, picks next node  | grade_documents → generate OR web_search  |

Conditional edges are what make this a *state machine* rather than a script.

---

## 7. Node-by-Node Walkthrough

### Node 1 — `retrieve` (`app/nodes/retrieve.py`)

```text
in : question
do : retriever.invoke(question)  ->  top-k similarity search on Chroma (k=4)
out: { documents, documents_relevant: False }
```

Resets `documents_relevant` to `False` so stale state can't leak between runs.

### Node 2 — `grade_documents` (`app/nodes/grade.py`) — the CRAG core

```text
in : question, documents
do : For EACH document, ask the grader LLM (structured output):
       GRADING_PROMPT(question, document) -> {"relevant": "yes" | "no"}
     Keep only "yes" documents.
out: { documents: <filtered>, documents_relevant: len(filtered) > 0 }
```

Two things happen here — both matter:

1. **Filtering:** irrelevant docs are removed, so generation never sees noise.
2. **Decision flag:** if *zero* docs survive, the router triggers correction.

```text
Retrieved: A yes  B no  C yes  D no   → remaining A, C → generate
Retrieved: A no   B no  C no   D no   → remaining (none) → web_search
```

**Structured output** (`DocumentGrade` pydantic model + `with_structured_output`)
forces the LLM to return strict JSON `{"relevant": "yes"}` instead of prose —
safe to branch application logic on.

### Node 3 — `search_web` (`app/nodes/web_search.py`)

```text
in : question
do : Tavily search (max_results=5), convert each result into a
     Document(page_content=content, metadata={source: url, title})
out: { web_documents }
```

### Node 4 — `grade_web_documents` (`app/nodes/transform.py`)

Same pattern as Node 2 but over web results — we don't blindly trust Tavily either.
Irrelevant web results are dropped before generation ever sees them.

### Node 5 — `generate` (`app/nodes/generate.py`)

```text
in : question, documents, web_documents
do : context = join(local docs + surviving web docs)
     llm.invoke(GENERATION_PROMPT(question, context))
out: { answer }
```

Prompt rules enforce grounding:

- use only the provided context
- no invented facts
- say "not enough information" when context is insufficient

Because both branches converge here, the same node handles local-only context,
web-only context, or a blend of both.

---

## 8. Full Execution Traces (State Diffs)

### Trace A — Happy path (docs are good)

Question: `"What is Kubernetes?"` (knowledge base has Kubernetes PDFs)

```text
START
  |
  v  retrieve -----------> documents: [D1,D2,D3,D4], documents_relevant: False
  |
  v  grade_documents ----> grades: yes,yes,no,yes
  |                        documents: [D1,D2,D4], documents_relevant: True
  |
  |-- router: relevant=True --> "generate"
  v
generate ---------------> answer: "Kubernetes is a container orchestrator..."
  |
  v  END
```

Total LLM calls: **4 grades + 1 generation**. No web search.

### Trace B — Corrective path (docs are bad)

Question: `"What did OpenAI announce yesterday?"` (KB only has Kubernetes/Docker docs)

```text
START
  |
  v  retrieve -----------> documents: [D1,D2,D3,D4] (all off-topic)
  |
  v  grade_documents ----> grades: no,no,no,no
  |                        documents: [], documents_relevant: False
  |
  |-- router: relevant=False --> "web_search"
  v
web_search -------------> web_documents: [W1,W2,W3,W4,W5]
  |
  v  grade_web_documents > grades: no,yes,yes,no,no
  |                        web_documents: [W2,W3]
  v
generate ---------------> answer grounded in W2+W3
  |
  v  END
```

Total LLM calls: **4 + 5 grades + 1 generation = 10**. The corrective path costs
more — that's the price of not hallucinating.

---

## 9. API Request Lifecycle

Start the server:

```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

Request:

```http
POST /api/ask
Content-Type: application/json

{ "question": "What is Kubernetes?" }
```

What happens internally:

```text
FastAPI route handler          app/api/routes.py
        |
        |  builds initial CRAGState:
        |  { question, [], [], False, False, "" }
        v
graph.invoke(state)            app/graph/graph.py
        |
        |  ... full CRAG execution (section 8) ...
        v
result["answer"]
        |
        v
QuestionResponse { answer }    validated by Pydantic schema
```

Response:

```json
{ "answer": "Kubernetes is an open-source container orchestration platform..." }
```

The API layer knows nothing about retrieval, grading or routing — it just calls
`graph.invoke()` and returns the answer. That boundary is deliberate.

CLI alternative (no HTTP):

```bash
.venv\Scripts\python.exe -m app.main
```

---

## 10. Design Decisions & Why

| Decision                          | Rationale                                                                 |
| --------------------------------- | ------------------------------------------------------------------------- |
| **LangGraph instead of functions** | CRAG has conditional decisions and fallback paths. LangGraph gives explicit state management, graph transitions, easy debugging/extension. |
| **LLM grading with structured output** | Free-text "I think this is relevant..." can't drive branching. Pydantic-enforced `{"relevant": "yes"/"no"}` is deterministic and safe. |
| **Filter, don't just flag**       | Even in the happy path, bad chunks are removed before generation — reduces noise and hallucination risk. |
| **Web search as correction, not default** | Local retrieval is cheap; web search costs money + adds noise. Only triggered when grading fails. |
| **Grading web results too**       | Tavily results are also noisy. Same quality gate applied symmetrically.   |
| **Chroma behind `retrieval/`**    | Vector DB is swappable (Azure AI Search, Pinecone, pgvector) without touching the graph. |
| **State reset in retrieve node**  | `documents_relevant: False` on entry prevents stale flags across invocations. |
| **Mocked tests**                  | Router logic is pure; grade/search nodes tested with fakes — zero API cost, fast CI. |

### Interview one-liner

> "I implemented a Corrective RAG pipeline using LangGraph. The system retrieves
> documents from a vector DB, then uses an LLM-based relevance grader to check whether
> retrieved context actually helps answer the query. Relevant docs go straight to
> generation; if grading fails, the workflow takes a corrective path — web search via
> Tavily, grade those results, then generate. LangGraph manages this as a state graph
> where nodes operate on shared state and conditional edges decide between generating
> directly or performing corrective retrieval."

---

## 11. How to Run Everything

```bash
# 1. Activate environment
.venv\Scripts\activate

# 2. Put real API keys in .env (OpenAI + Tavily)
#    and real PDFs into data/documents/

# 3. Ingest documents into Chroma (one time per document set)
python scripts\ingest.py

# 4. Optional: verify retrieval quality without LLM cost
python scripts\test_retrieval.py

# 5. Run tests (mocked, free)
python -m pytest tests -q

# 6a. CLI mode
python -m app.main

# 6b. API mode
python -m uvicorn app.main:app --reload
#    then POST http://localhost:8000/api/ask
```

---

## 12. Roadmap — Production Evolution

The current build is Phase 1–3 of a longer evolution path:

```text
[x] PHASE 1-3   Basic RAG + LangGraph + CRAG          <- current state
[ ] PHASE 4     Agentic RAG (LLM picks tools itself)
[ ] PHASE 5     Query rewriting before retrieval
[ ] PHASE 6     Reranking of graded documents
[ ] PHASE 7     Answer evaluation + retry loops (self-correction)
[ ] PHASE 8     RAG evaluation suite (faithfulness, relevance, completeness)
[ ] PHASE 9     LangSmith tracing dashboards
[ ] PHASE 10    FastAPI hardening (auth, rate limits, streaming)
[ ] PHASE 11    Docker packaging
[ ] PHASE 12    Azure AI Search backend swap
[ ] PHASE 13    Interview-level system design write-up
```

Target end-state architecture:

```text
User → Query Analyzer → Intent/Router
         ├→ Local Retrieval ─┐
         └→ Web Search ──────┤
                             ↓
                    Document Grading
                             ↓
                     Context Ranking
                             ↓
                     Answer Generation
                             ↓
                      Answer Evaluation
                       /           \
                    PASS           FAIL → Regenerate / Rewrite / Retry
                     ↓
                  Return Answer
```
