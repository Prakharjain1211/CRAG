Absolutely. Since your goal is **GenAI interview preparation + actually understanding how CRAG is built**, I would build this as a real production-style project rather than putting everything into one `main.py`.

We’ll build:

> **Corrective RAG (CRAG) + Agentic RAG using LangGraph + Vector DB + LLM + Web Search fallback**

The important part is that you understand **why each node exists, what state flows between nodes, and how LangGraph controls the workflow**.

LangGraph is specifically designed for stateful, orchestrated agent workflows, with nodes, conditional routing, persistence, and execution control. ([LangChain][1])

---

# 1. What exactly are we building?

A normal RAG looks like:

```text
User Question
      ↓
Retriever
      ↓
Documents
      ↓
LLM
      ↓
Answer
```

The problem is:

**What if the retrieved documents are bad?**

CRAG solves this by evaluating the retrieved documents before generating the final answer.

Our architecture will be:

```text
                         ┌──────────────────┐
                         │   User Question  │
                         └────────┬─────────┘
                                  ↓
                         ┌──────────────────┐
                         │   Retrieve Docs  │
                         └────────┬─────────┘
                                  ↓
                         ┌──────────────────┐
                         │ Grade Documents  │
                         └────────┬─────────┘
                                  ↓
                         ┌──────────────────┐
                         │ Are docs useful? │
                         └───────┬───┬──────┘
                                 │   │
                       YES ──────┘   └──── NO
                       ↓                  ↓
              ┌────────────────┐   ┌─────────────────┐
              │ Generate Answer│   │ Web Search      │
              └───────┬────────┘   └────────┬────────┘
                      │                     ↓
                      │             ┌─────────────────┐
                      │             │ Grade Web Docs  │
                      │             └────────┬────────┘
                      │                      ↓
                      └──────────────┬───────┘
                                     ↓
                           ┌──────────────────┐
                           │ Generate Answer  │
                           └────────┬─────────┘
                                    ↓
                           ┌──────────────────┐
                           │   Final Answer   │
                           └──────────────────┘
```

But we'll make it more **agentic**.

The agent will be able to decide:

```text
Do I trust my vector database?
        ↓
       YES → answer from documents
        ↓
       NO
        ↓
Should I search the web?
        ↓
       YES
        ↓
Search → evaluate → answer
```

---

# 2. CRAG vs Agentic RAG

Before writing code, understand this distinction.

### Traditional RAG

The application determines the workflow.

```text
retrieve()
generate()
```

The LLM doesn't control much.

---

### Corrective RAG

The system evaluates retrieval quality.

```text
retrieve()
   ↓
grade()
   ↓
if relevant:
    generate()
else:
    correct()
```

---

### Agentic RAG

The LLM/agent can make decisions.

```text
                     ┌──────────────┐
                     │    Agent     │
                     └──────┬───────┘
                            ↓
                    What should I do?
                    /      |       \
                   /       |        \
              retrieve   search    answer
```

---

### Our project

We'll combine both:

```text
                  Agentic Corrective RAG
                           │
             ┌─────────────┴─────────────┐
             │                           │
        Local Retrieval              Web Search
             │                           │
             └─────────────┬─────────────┘
                           ↓
                    Document Grading
                           ↓
                    Answer Generation
```

This is a **very good interview project** because you can discuss:

* RAG
* embeddings
* vector databases
* retrieval
* relevance grading
* structured output
* LangGraph
* state machines
* conditional edges
* agents
* tool calling
* fallback strategies
* hallucination reduction
* evaluation
* observability
* production architecture

---

# 3. Technology Stack

We'll use:

| Component           | Technology         |
| ------------------- | ------------------ |
| Language            | Python             |
| LLM                 | OpenAI             |
| Embeddings          | OpenAI embeddings  |
| Framework           | LangChain          |
| Agent orchestration | LangGraph          |
| Vector DB           | Chroma             |
| Web search          | Tavily             |
| API                 | FastAPI            |
| Configuration       | `.env`             |
| Testing             | pytest             |
| Observability       | LangSmith          |
| Package management  | pip/venv initially |

You can later replace Chroma with:

* Azure AI Search
* Pinecone
* Qdrant
* Weaviate
* FAISS
* PostgreSQL + pgvector

For your interview preparation, I'd actually recommend eventually implementing the same project with **Azure AI Search**, because you have been preparing Azure AI Search already.

---

# 4. Proper Folder Structure

I recommend this:

```text
crag-agent/
│
├── app/
│   ├── __init__.py
│   │
│   ├── main.py
│   │
│   ├── config.py
│   │
│   ├── graph/
│   │   ├── __init__.py
│   │   ├── graph.py
│   │   ├── state.py
│   │   └── router.py
│   │
│   ├── nodes/
│   │   ├── __init__.py
│   │   ├── retrieve.py
│   │   ├── grade.py
│   │   ├── web_search.py
│   │   ├── generate.py
│   │   └── transform.py
│   │
│   ├── retrieval/
│   │   ├── __init__.py
│   │   ├── vectorstore.py
│   │   ├── retriever.py
│   │   └── embeddings.py
│   │
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── models.py
│   │   └── prompts.py
│   │
│   ├── tools/
│   │   ├── __init__.py
│   │   └── web_search.py
│   │
│   ├── api/
│   │   ├── __init__.py
│   │   ├── routes.py
│   │   └── schemas.py
│   │
│   └── utils/
│       ├── __init__.py
│       └── logger.py
│
├── data/
│   ├── documents/
│   │   ├── document1.pdf
│   │   ├── document2.pdf
│   │   └── document3.pdf
│   │
│   └── chroma/
│
├── scripts/
│   ├── ingest.py
│   └── test_retrieval.py
│
├── tests/
│   ├── __init__.py
│   ├── test_retrieval.py
│   ├── test_grading.py
│   └── test_graph.py
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── langgraph.json
```

This is close to the structure recommended in LangGraph's deployment documentation: graph/state/node logic separated into modules and a compiled graph exposed through a configuration file. ([LangChain][2])

---

# 5. Why this folder structure?

This is something you should be able to explain in an interview.

### `graph/`

Contains orchestration.

```text
graph.py
state.py
router.py
```

It answers:

> "How does the application move from one step to another?"

---

### `nodes/`

Contains actual workflow operations.

For example:

```text
retrieve.py
grade.py
generate.py
web_search.py
```

Each file represents a unit of work.

---

### `retrieval/`

Contains vector database logic.

```text
embeddings.py
vectorstore.py
retriever.py
```

This keeps retrieval independent from LangGraph.

That's important.

You should be able to replace:

```text
Chroma → Azure AI Search
```

without rewriting your graph.

---

### `llm/`

Contains:

* LLM initialization
* prompts
* structured output schemas

---

### `tools/`

Contains external tools available to the agent.

For example:

```text
web_search
```

---

### `api/`

Our FastAPI layer.

The API shouldn't know how CRAG works internally.

It should simply do:

```text
POST /ask
      ↓
graph.invoke()
      ↓
response
```

---

# 6. Environment Setup

Create the project:

```bash
mkdir crag-agent
cd crag-agent

python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/Mac:

```bash
source .venv/bin/activate
```

Install packages:

```bash
pip install \
    langchain \
    langgraph \
    langchain-openai \
    langchain-community \
    langchain-chroma \
    chromadb \
    tavily-python \
    python-dotenv \
    fastapi \
    uvicorn \
    pypdf \
    tiktoken
```

For a real project, pin the versions in `requirements.txt` after installation.

LangGraph's current Python documentation recommends installing the package directly and exposes `StateGraph` as the core graph abstraction. ([LangChain][1])

---

# 7. `.env`

Create:

```text
OPENAI_API_KEY=your_key

TAVILY_API_KEY=your_key

LANGCHAIN_API_KEY=your_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=crag-agent
```

And `.env.example`:

```text
OPENAI_API_KEY=
TAVILY_API_KEY=

LANGCHAIN_API_KEY=
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=crag-agent
```

Never commit `.env`.

`.gitignore`:

```text
.env
.venv/
__pycache__/
*.pyc
data/chroma/
.pytest_cache/
```

---

# 8. First Important Concept — State

This is the heart of LangGraph.

A LangGraph application is basically:

```text
State
 +
Nodes
 +
Edges
 +
Conditional routing
```

Our state might look like:

```python
from typing import TypedDict

from langchain_core.documents import Document


class CRAGState(TypedDict):

    question: str

    documents: list[Document]

    web_documents: list[Document]

    documents_relevant: bool

    web_search_required: bool

    answer: str
```

Think of this as the application's **shared memory**.

---

# 9. State Flow

Suppose the user asks:

```text
"What is Kubernetes?"
```

Initial state:

```python
{
    "question": "What is Kubernetes?",
    "documents": [],
    "web_documents": [],
    "documents_relevant": False,
    "web_search_required": False,
    "answer": ""
}
```

After retrieval:

```python
{
    "question": "What is Kubernetes?",

    "documents": [
        Document(...),
        Document(...),
        Document(...)
    ],

    "documents_relevant": False,
    "web_search_required": False,
    "answer": ""
}
```

After grading:

```python
{
    ...
    "documents_relevant": True
}
```

Then router says:

```text
documents_relevant == True
            ↓
        generate
```

That's the core LangGraph mental model.

---

# 10. Document Ingestion

Before retrieval, we need documents.

For example:

```text
data/documents/
    kubernetes.pdf
    docker.pdf
    fastapi.pdf
```

The ingestion pipeline:

```text
PDF
 ↓
Load
 ↓
Split
 ↓
Chunks
 ↓
Embedding
 ↓
Vector DB
```

---

# 11. Document Loading

Create:

```text
app/retrieval/vectorstore.py
```

```python
from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader


def load_documents(directory: str):

    documents = []

    for pdf_file in Path(directory).glob("*.pdf"):

        loader = PyPDFLoader(str(pdf_file))

        docs = loader.load()

        documents.extend(docs)

    return documents
```

Now:

```python
docs = load_documents("data/documents")
```

You get:

```text
Document(
    page_content="Kubernetes is an open-source...",
    metadata={
        "source": "kubernetes.pdf",
        "page": 0
    }
)
```

---

# 12. Chunking

We shouldn't embed entire PDFs.

Suppose:

```text
100-page PDF
```

We don't want:

```text
1 gigantic embedding
```

Instead:

```text
PDF
 ↓
Page
 ↓
Chunks
```

Create:

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    return splitter.split_documents(documents)
```

Why overlap?

Suppose:

```text
Chunk 1:
"Kubernetes uses pods to..."

Chunk 2:
"...pods to run containers..."
```

Without overlap, important contextual information can be cut at boundaries.

---

# 13. Embeddings

An embedding converts text into a vector.

Conceptually:

```text
"Kubernetes manages containers"
              ↓
        embedding model
              ↓
[0.12, -0.43, 0.91, ...]
```

Create:

```text
app/retrieval/embeddings.py
```

```python
from langchain_openai import OpenAIEmbeddings


def get_embeddings():

    return OpenAIEmbeddings(
        model="text-embedding-3-small"
    )
```

---

# 14. Vector Store

We'll use Chroma initially.

```text
app/retrieval/vectorstore.py
```

```python
from langchain_chroma import Chroma

from app.retrieval.embeddings import get_embeddings


def create_vectorstore(documents):

    embeddings = get_embeddings()

    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory="data/chroma",
        collection_name="crag_documents"
    )

    return vectorstore
```

The conceptual process:

```text
Document
   ↓
Embedding
   ↓
Vector
   ↓
Chroma
```

---

# 15. Retrieval

Create:

```text
app/retrieval/retriever.py
```

```python
from langchain_chroma import Chroma

from app.retrieval.embeddings import get_embeddings


def get_retriever():

    embeddings = get_embeddings()

    vectorstore = Chroma(
        collection_name="crag_documents",
        embedding_function=embeddings,
        persist_directory="data/chroma"
    )

    return vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": 4
        }
    )
```

Now:

```python
retriever.invoke(
    "What is Kubernetes?"
)
```

returns:

```text
Document 1
Document 2
Document 3
Document 4
```

---

# 16. Ingestion Script

Create:

```text
scripts/ingest.py
```

```python
from app.retrieval.vectorstore import (
    load_documents,
    split_documents,
    create_vectorstore
)


def main():

    documents = load_documents(
        "data/documents"
    )

    print(f"Loaded {len(documents)} documents")

    chunks = split_documents(
        documents
    )

    print(f"Created {len(chunks)} chunks")

    create_vectorstore(
        chunks
    )

    print("Vector store created successfully")


if __name__ == "__main__":
    main()
```

Run:

```bash
python scripts/ingest.py
```

Now we have:

```text
PDFs
 ↓
Chunks
 ↓
Embeddings
 ↓
Chroma
```

---

# 17. Now comes the CRAG part

This is where the project becomes interesting.

Normal RAG blindly trusts retrieval.

CRAG asks:

> "Are these documents actually relevant to the question?"

We therefore need a **grader**.

---

# 18. Relevance Grader

Create:

```text
app/llm/models.py
```

```python
from typing import Literal

from pydantic import BaseModel

from langchain_openai import ChatOpenAI


class DocumentGrade(BaseModel):

    relevant: Literal["yes", "no"]


llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

grader_llm = llm.with_structured_output(
    DocumentGrade
)
```

This is important.

Instead of asking:

```text
Is this document relevant?
```

and receiving:

```text
Yes, I think this document is relevant...
```

we force the model to return:

```json
{
    "relevant": "yes"
}
```

That's much safer for application logic.

---

# 19. Grading Node

Create:

```text
app/nodes/grade.py
```

```python
from app.llm.models import grader_llm


GRADING_PROMPT = """
You are a document relevance grader.

Determine whether the following document contains
information that can help answer the question.

Question:
{question}

Document:
{document}

Return "yes" if the document is relevant.
Return "no" otherwise.
"""


def grade_documents(state):

    question = state["question"]

    documents = state["documents"]

    relevant_documents = []

    for document in documents:

        prompt = GRADING_PROMPT.format(
            question=question,
            document=document.page_content
        )

        result = grader_llm.invoke(prompt)

        if result.relevant == "yes":

            relevant_documents.append(document)

    return {
        "documents": relevant_documents,
        "documents_relevant": len(relevant_documents) > 0
    }
```

Notice something important.

We don't just calculate:

```python
documents_relevant = True
```

We also **filter the bad documents out**.

So:

```text
Retrieved:
A ✓
B ✗
C ✓
D ✗

        ↓

Remaining:
A
C
```

---

# 20. Retrieval Node

Create:

```text
app/nodes/retrieve.py
```

```python
from app.retrieval.retriever import get_retriever


retriever = get_retriever()


def retrieve_documents(state):

    question = state["question"]

    documents = retriever.invoke(
        question
    )

    return {
        "documents": documents
    }
```

Now we have:

```text
retrieve
   ↓
grade
```

---

# 21. The Correction Step

Suppose retrieval fails.

Example:

User asks:

```text
"What was announced by OpenAI yesterday?"
```

Our local knowledge base might contain:

```text
FastAPI documentation
Kubernetes documentation
Docker documentation
```

Clearly:

```text
retrieval = bad
```

Instead of generating a hallucinated answer:

```text
CRAG → corrective action
```

We use web search.

---

# 22. Web Search Tool

We'll use Tavily.

Create:

```text
app/tools/web_search.py
```

```python
from tavily import TavilyClient

from app.config import settings


client = TavilyClient(
    api_key=settings.TAVILY_API_KEY
)


def web_search(query: str):

    results = client.search(
        query=query,
        max_results=5
    )

    return results
```

---

# 23. Web Search Node

Create:

```text
app/nodes/web_search.py
```

```python
from langchain_core.documents import Document

from app.tools.web_search import web_search


def search_web(state):

    question = state["question"]

    results = web_search(question)

    documents = []

    for result in results:

        documents.append(
            Document(
                page_content=result["content"],
                metadata={
                    "source": result["url"],
                    "title": result.get("title", "")
                }
            )
        )

    return {
        "web_documents": documents
    }
```

Now our correction path is:

```text
Poor local retrieval
        ↓
Web Search
        ↓
Web documents
```

---

# 24. Web Document Grading

We shouldn't blindly trust web search either.

The flow should be:

```text
Web Search
    ↓
Web Results
    ↓
Grade
    ↓
Useful results
    ↓
Generate
```

We can reuse the same grader.

Create:

```text
app/nodes/transform.py
```

```python
from app.llm.models import grader_llm


def grade_web_documents(state):

    question = state["question"]

    documents = state["web_documents"]

    relevant_documents = []

    for document in documents:

        prompt = f"""
        Determine whether this web result is relevant.

        Question:
        {question}

        Web result:
        {document.page_content}

        Return "yes" if relevant.
        Return "no" otherwise.
        """

        result = grader_llm.invoke(prompt)

        if result.relevant == "yes":

            relevant_documents.append(document)

    return {
        "web_documents": relevant_documents
    }
```

---

# 25. Answer Generation

Now create:

```text
app/nodes/generate.py
```

```python
from langchain_openai import ChatOpenAI


llm = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)


def generate_answer(state):

    question = state["question"]

    documents = state["documents"]

    web_documents = state["web_documents"]

    all_documents = (
        documents +
        web_documents
    )

    context = "\n\n".join(
        doc.page_content
        for doc in all_documents
    )

    prompt = f"""
    Answer the user's question using the provided context.

    Question:
    {question}

    Context:
    {context}

    Rules:
    - Use only the provided context.
    - Do not invent facts.
    - If the context does not contain enough information,
      say that you don't have enough information.
    """

    response = llm.invoke(prompt)

    return {
        "answer": response.content
    }
```

---

# 26. Now the Most Important Part — LangGraph

Create:

```text
app/graph/graph.py
```

We'll connect everything.

```python
from langgraph.graph import (
    StateGraph,
    START,
    END
)

from app.graph.state import CRAGState

from app.nodes.retrieve import (
    retrieve_documents
)

from app.nodes.grade import (
    grade_documents
)

from app.nodes.web_search import (
    search_web
)

from app.nodes.transform import (
    grade_web_documents
)

from app.nodes.generate import (
    generate_answer
)
```

Now create the graph:

```python
workflow = StateGraph(CRAGState)

workflow.add_node(
    "retrieve",
    retrieve_documents
)

workflow.add_node(
    "grade_documents",
    grade_documents
)

workflow.add_node(
    "web_search",
    search_web
)

workflow.add_node(
    "grade_web_documents",
    grade_web_documents
)

workflow.add_node(
    "generate",
    generate_answer
)
```

---

# 27. Add Edges

First:

```text
START → retrieve
```

```python
workflow.add_edge(
    START,
    "retrieve"
)
```

Then:

```text
retrieve → grade
```

```python
workflow.add_edge(
    "retrieve",
    "grade_documents"
)
```

Now we need a **conditional edge**.

---

# 28. Router

Create:

```text
app/graph/router.py
```

```python
from typing import Literal


def route_after_grading(
    state
) -> Literal[
    "generate",
    "web_search"
]:

    if state["documents_relevant"]:

        return "generate"

    return "web_search"
```

This is our decision-making logic.

---

# 29. Conditional Edge

Back in `graph.py`:

```python
workflow.add_conditional_edges(
    "grade_documents",
    route_after_grading,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)
```

Meaning:

```text
                grade_documents
                       │
              ┌────────┴────────┐
              │                 │
        relevant=True     relevant=False
              │                 │
              ↓                 ↓
          generate          web_search
```

This is one of the **most important LangGraph concepts for interviews**.

LangGraph supports conditional routing using graph edges, which is exactly what lets us implement this decision-based workflow. ([LangChain][2])

---

# 30. Finish the Graph

After web search:

```text
web_search
     ↓
grade_web_documents
     ↓
generate
```

Add:

```python
workflow.add_edge(
    "web_search",
    "grade_web_documents"
)

workflow.add_edge(
    "grade_web_documents",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)
```

Compile:

```python
graph = workflow.compile()
```

---

# 31. Complete Graph

Conceptually:

```python
workflow = StateGraph(CRAGState)

workflow.add_node("retrieve", retrieve_documents)
workflow.add_node("grade_documents", grade_documents)
workflow.add_node("web_search", search_web)
workflow.add_node("grade_web_documents", grade_web_documents)
workflow.add_node("generate", generate_answer)

workflow.add_edge(
    START,
    "retrieve"
)

workflow.add_edge(
    "retrieve",
    "grade_documents"
)

workflow.add_conditional_edges(
    "grade_documents",
    route_after_grading,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)

workflow.add_edge(
    "web_search",
    "grade_web_documents"
)

workflow.add_edge(
    "grade_web_documents",
    "generate"
)

workflow.add_edge(
    "generate",
    END
)

graph = workflow.compile()
```

---

# 32. The Complete Architecture

Now you have:

```text
                       USER
                        │
                        ↓
                  ┌───────────┐
                  │ Question  │
                  └─────┬─────┘
                        ↓
                ┌───────────────┐
                │   Retrieve    │
                │   Chroma DB   │
                └───────┬───────┘
                        ↓
                ┌───────────────┐
                │ Grade Docs    │
                │     LLM       │
                └───────┬───────┘
                        ↓
                 Are docs useful?
                    /       \
                  YES       NO
                   │         │
                   ↓         ↓
              ┌────────┐  ┌──────────┐
              │Generate│  │Web Search│
              └────┬───┘  └─────┬────┘
                   │             ↓
                   │       ┌────────────┐
                   │       │Grade Web   │
                   │       │Documents   │
                   │       └─────┬──────┘
                   │             │
                   └──────┬──────┘
                          ↓
                   ┌────────────┐
                   │   Answer   │
                   └────────────┘
```

That's a legitimate **Corrective RAG architecture**.

---

# 33. Why is this "Agentic"?

Important interview question.

Technically, you shouldn't claim:

> "Any LangGraph workflow is automatically an agent."

That's inaccurate.

The agentic aspect comes from **decision-making and tool selection**.

Our system has:

```text
Retrieved information
        ↓
LLM evaluates quality
        ↓
Decision
        ↓
local context OR external search
```

So the system has dynamic control flow.

A more advanced version could give the LLM actual tools:

```text
tools = [
    vector_search,
    web_search,
    calculator,
    database_search
]
```

and allow an agent node to decide which tool to use.

We'll build that next after the basic CRAG works.

---

# 34. Running the Graph

Create:

```text
app/main.py
```

```python
from app.graph.graph import graph


def main():

    question = input(
        "Ask a question: "
    )

    result = graph.invoke(
        {
            "question": question,
            "documents": [],
            "web_documents": [],
            "documents_relevant": False,
            "web_search_required": False,
            "answer": ""
        }
    )

    print("\nAnswer:")
    print(result["answer"])


if __name__ == "__main__":
    main()
```

Run:

```bash
python -m app.main
```

Ask:

```text
What is Kubernetes?
```

Possible flow:

```text
Question
   ↓
Chroma
   ↓
Relevant documents
   ↓
Generate
```

But ask:

```text
What happened in the latest OpenAI announcement?
```

and potentially:

```text
Question
   ↓
Chroma
   ↓
Documents irrelevant
   ↓
Web search
   ↓
Grade web results
   ↓
Generate
```

That is the **corrective behavior**.

---

# 35. Add FastAPI

Now expose it as an API.

`app/api/schemas.py`

```python
from pydantic import BaseModel


class QuestionRequest(BaseModel):

    question: str


class QuestionResponse(BaseModel):

    answer: str
```

---

`app/api/routes.py`

```python
from fastapi import APIRouter

from app.api.schemas import (
    QuestionRequest,
    QuestionResponse
)

from app.graph.graph import graph


router = APIRouter()


@router.post(
    "/ask",
    response_model=QuestionResponse
)
def ask_question(
    request: QuestionRequest
):

    result = graph.invoke(
        {
            "question": request.question,
            "documents": [],
            "web_documents": [],
            "documents_relevant": False,
            "web_search_required": False,
            "answer": ""
        }
    )

    return QuestionResponse(
        answer=result["answer"]
    )
```

---

# 36. FastAPI Application

`app/main.py`

```python
from fastapi import FastAPI

from app.api.routes import router


app = FastAPI(
    title="Corrective RAG API",
    version="1.0.0"
)

app.include_router(
    router,
    prefix="/api"
)
```

Run:

```bash
uvicorn app.main:app --reload
```

Now:

```text
POST /api/ask
```

Request:

```json
{
    "question": "What is Kubernetes?"
}
```

Response:

```json
{
    "answer": "Kubernetes is..."
}
```

---

# 37. But Our CRAG Is Still Not Production Grade

This is important.

The implementation above is the **learning version**.

A production CRAG needs additional layers.

I'd evolve it to:

```text
                    User
                      ↓
                Query Analysis
                      ↓
               ┌──────┴──────┐
               ↓             ↓
          Local Search    Web Search
               ↓             ↓
          Retrieval      Retrieval
               ↓             ↓
          Relevance Grading
               ↓
          Context Filtering
               ↓
          Answer Generation
               ↓
          Answer Evaluation
               ↓
       ┌───────┴────────┐
       │                │
      PASS             FAIL
       │                │
       ↓                ↓
     Answer          Regenerate
```

This gives you **self-correcting RAG**.

---

# 38. Add Answer Grading

After:

```text
generate
```

add:

```text
evaluate_answer
```

The evaluator checks:

### Faithfulness

Is the answer supported by retrieved context?

```text
Context:
"Kubernetes uses Pods."

Answer:
"Kubernetes uses Pods."

→ PASS
```

But:

```text
Context:
"Kubernetes uses Pods."

Answer:
"Kubernetes was created by Microsoft."

→ FAIL
```

---

### Answer relevance

Does the answer actually answer the question?

---

### Completeness

Did we answer all important parts?

---

# 39. Final Production Architecture

The version I'd recommend you ultimately build is:

```text
                           USER
                             │
                             ↓
                    ┌─────────────────┐
                    │ Query Analyzer  │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │ Intent / Router │
                    └───────┬─────────┘
                            ↓
                ┌────────────────────────┐
                │    Retrieval Layer     │
                └───────────┬────────────┘
                            ↓
                   ┌─────────────────┐
                   │ Document Grader │
                   └───────┬─────────┘
                           ↓
                   Relevant Documents?
                      /            \
                    YES            NO
                     │              │
                     ↓              ↓
                Local Context    Web Search
                     │              │
                     │              ↓
                     │       Web Document Grader
                     │              │
                     └───────┬──────┘
                             ↓
                    ┌─────────────────┐
                    │ Context Ranking │
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │ Answer Generator│
                    └────────┬────────┘
                             ↓
                    ┌─────────────────┐
                    │ Answer Evaluator│
                    └────────┬────────┘
                             ↓
                         Pass?
                       /       \
                     YES       NO
                      │         │
                      ↓         ↓
                   RETURN    Retry /
                             Search /
                             Rewrite
```

---

# 40. Interview Explanation

If an interviewer asks:

> **"Explain the CRAG project you built."**

A strong 2-year-experience answer would be:

> "I implemented a Corrective RAG pipeline using LangGraph. The system first retrieves documents from a vector database and then uses an LLM-based relevance grader to determine whether the retrieved context is actually useful for the query. If the documents are relevant, they are passed to the generation stage. If retrieval quality is poor, the workflow takes a corrective path and performs web search, grades those results, and uses the relevant web documents for generation. LangGraph manages the workflow as a state graph, where each node operates on a shared state and conditional edges determine whether the system should generate directly or perform corrective retrieval."

Then immediately expect:

> **"Why did you use LangGraph?"**

Answer:

> "Because CRAG isn't just a linear RAG pipeline. It contains conditional decisions, retries and potentially multiple retrieval strategies. LangGraph gives me explicit state management and conditional graph transitions, making that workflow easier to control, debug and extend."

---

# 41. Questions You Should Be Able to Answer

After building this, you should be ready for:

### RAG

* What is RAG?
* Why do we need RAG?
* What are embeddings?
* How does vector similarity work?
* What is cosine similarity?
* What is chunking?
* How do you select chunk size?
* What is chunk overlap?
* What is top-k?
* Similarity search vs MMR?
* What causes poor retrieval?

### CRAG

* What is Corrective RAG?
* Why is normal RAG insufficient?
* How do you determine whether retrieved documents are relevant?
* What happens when retrieval fails?
* Why use web search?
* How do you prevent irrelevant web results?
* What happens if both vector and web retrieval fail?

### LangGraph

* What is a node?
* What is an edge?
* What is conditional routing?
* What is state?
* Why LangGraph instead of a normal Python function?
* How does checkpointing work?
* How would you implement retries?
* How would you implement human-in-the-loop?

LangGraph's checkpointing model persists graph state through checkpoints associated with `thread_id`, which becomes important once we move this from a simple demo to a stateful production agent. ([LangChain][3])

### Agentic RAG

* What makes RAG agentic?
* Agent vs workflow?
* Tool calling?
* How does the agent decide which tool to call?
* How do you prevent infinite loops?
* How do you control agent cost?
* How do you evaluate an agent?

### Production

* How would you deploy this?
* How would you handle 1,000 concurrent users?
* How would you cache retrieval?
* How would you monitor latency?
* How would you trace LLM calls?
* How would you evaluate retrieval?
* How would you detect hallucination?
* How would you implement authentication?
* How would you replace Chroma with Azure AI Search?

---

# 42. One Important Improvement to Our Folder Structure

As the project becomes more advanced, I would use this final structure:

```text
crag-agent/
│
├── app/
│   ├── api/
│   │   ├── routes.py
│   │   └── schemas.py
│   │
│   ├── graph/
│   │   ├── state.py
│   │   ├── graph.py
│   │   └── router.py
│   │
│   ├── nodes/
│   │   ├── query_analyzer.py
│   │   ├── retrieve.py
│   │   ├── grade_documents.py
│   │   ├── web_search.py
│   │   ├── grade_web.py
│   │   ├── rerank.py
│   │   ├── generate.py
│   │   └── evaluate.py
│   │
│   ├── retrieval/
│   │   ├── embeddings.py
│   │   ├── vectorstore.py
│   │   ├── retriever.py
│   │   └── reranker.py
│   │
│   ├── tools/
│   │   ├── web_search.py
│   │   └── vector_search.py
│   │
│   ├── llm/
│   │   ├── models.py
│   │   ├── prompts.py
│   │   └── schemas.py
│   │
│   ├── config.py
│   └── main.py
│
├── data/
│   ├── documents/
│   └── chroma/
│
├── scripts/
│   ├── ingest.py
│   └── evaluate.py
│
├── tests/
│   ├── test_retrieval.py
│   ├── test_grading.py
│   ├── test_generation.py
│   └── test_graph.py
│
├── .env
├── .env.example
├── .gitignore
├── requirements.txt
├── langgraph.json
└── README.md
```

This separation is much better than:

```text
main.py
    ↓
everything
```

because eventually you'll want to independently modify:

```text
retrieval
LLM
tools
graph
API
evaluation
```

without breaking the rest.

---

# 43. What We'll Build Next

I recommend **not jumping straight into more code** yet.

The proper learning sequence for this project should be:

```text
PHASE 1
Basic RAG
   ↓
PHASE 2
LangGraph fundamentals
   ↓
PHASE 3
CRAG
   ↓
PHASE 4
Agentic RAG
   ↓
PHASE 5
Query rewriting
   ↓
PHASE 6
Reranking
   ↓
PHASE 7
Self-correction / retries
   ↓
PHASE 8
RAG evaluation
   ↓
PHASE 9
LangSmith tracing
   ↓
PHASE 10
FastAPI + production architecture
   ↓
PHASE 11
Docker
   ↓
PHASE 12
Azure AI Search
   ↓
PHASE 13
Interview-level system design
```

**For your interview preparation, the most important thing is that we don't treat this as a copy-paste project.** We should build it node-by-node and I'll explain the **state, prompt, LLM decision, graph transition, and actual execution** at every step.

The first milestone should therefore be:

```text
PDF
 ↓
Loader
 ↓
Chunking
 ↓
Embedding
 ↓
Chroma
 ↓
Retriever
 ↓
LangGraph State
 ↓
Retrieve Node
 ↓
Grade Node
 ↓
Conditional Edge
 ↓
Web Search Node
 ↓
Generate Node
```

Once that works, we'll upgrade it into a **proper Agentic CRAG with query rewriting + reranking + answer evaluation + retry loops + LangSmith + FastAPI**, which is much closer to something you can confidently discuss in a GenAI interview.

[1]: https://langchain-ai.github.io/langgraph/reference/?utm_source=chatgpt.com "langgraph | LangChain Reference"
[2]: https://langchain-ai.github.io/langgraph/cloud/deployment/setup_pyproject/?utm_source=chatgpt.com "How to set up an application with pyproject.toml - Docs by LangChain"
[3]: https://langchain-ai.github.io/langgraph/reference/checkpoints/?h=langgraph+checkpoint+sqlite+import+saver&utm_source=chatgpt.com "checkpoints | langgraph | LangChain Reference"
