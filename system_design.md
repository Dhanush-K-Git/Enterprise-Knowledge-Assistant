# System Design Document
## Enterprise Knowledge Assistant

---

## 1. High-Level Architecture

The system is structured as three layers:

**Ingestion Layer** — runs once (or on demand) to process raw documents into a searchable index.

**Retrieval and Generation Layer** — runs on every user query to find relevant content and generate an answer.

**Presentation Layer** — the Streamlit UI and FastAPI that expose the system to users.

```
┌─────────────────────────────────────────────────────────────────┐
│                        PRESENTATION LAYER                       │
│                                                                 │
│   Streamlit UI (port 8501)      FastAPI (port 8000)            │
│   - Chat interface              - /ask, /ingest, /upload        │
│   - Document upload             - /health, /evaluate            │
│   - Source display              - /memory/{session_id}          │
└──────────────────────────┬──────────────────────────────────────┘
                           │ HTTP (REST)
┌──────────────────────────▼──────────────────────────────────────┐
│                    RETRIEVAL & GENERATION LAYER                 │
│                                                                 │
│  Query Rewriting        Hybrid Search          Answer Gen       │
│  (Claude)               (BM25 + Semantic       (Claude Sonnet)  │
│                          + RRF fusion)                          │
│                                                                 │
│  Conversation Memory                                            │
│  (in-process, per session_id)                                   │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                         STORAGE LAYER                           │
│                                                                 │
│   ChromaDB (persistent)         BM25 Index (in-memory)         │
│   - Vector embeddings           - Keyword scoring              │
│   - Document text               - Rebuilt per query            │
│   - Metadata (source, page)                                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Data Flow

### Ingestion Flow

```
Raw Document (PDF / DOCX / TXT)
        │
        ▼
Document Loader (PyPDF2 / python-docx)
        │  extracts text + page numbers
        ▼
Chunker (500 words, 50-word overlap)
        │  splits into overlapping chunks
        ▼
Sentence Transformer (all-MiniLM-L6-v2)
        │  generates 384-dim embedding per chunk
        ▼
ChromaDB upsert
        │  stores text + embedding + metadata
        ▼
        Done — chunks are indexed and searchable
```

### Query Flow

```
User Question
        │
        ▼
Query Rewriter (Claude)          ← only if chat history exists
        │  produces standalone query
        ▼
Hybrid Search
   ├── Semantic Search (ChromaDB cosine similarity)
   └── Keyword Search (BM25 over all stored chunks)
        │
        ▼
Reciprocal Rank Fusion (RRF, k=60)
        │  merges and re-ranks both result lists
        ▼
Top-N Chunks selected (default N=5)
        │
        ▼
Prompt Assembly
        │  system prompt + chat history + context chunks + question
        ▼
Claude Sonnet (answer generation)
        │
        ▼
Response returned with answer + sources + confidence score
        │
        ▼
Conversation Memory updated (question + answer saved)
```

---

## 3. Component Explanation

### api/main.py — FastAPI Application
Exposes all system capabilities as REST endpoints. Handles request validation via Pydantic models, routes to the correct service functions, and returns structured JSON responses. CORS middleware is enabled to allow the Streamlit frontend to communicate freely.

### src/ingestion.py — Document Processing Pipeline
Responsible for loading, chunking, embedding, and storing documents. Uses a singleton pattern for the ChromaDB client and embedding model to avoid reloading heavy resources on every request. Chunk IDs are MD5 hashes of the source + page + chunk index, enabling safe upserts (re-ingesting a document does not create duplicates).

### src/retriever.py — Hybrid Search
Implements three search modes:
- **Semantic search**: encodes the query with Sentence Transformers, queries ChromaDB by cosine similarity.
- **Keyword search (BM25)**: fetches all stored chunks, builds a BM25 index in memory, scores all chunks against the query.
- **Hybrid (RRF)**: combines the ranked lists from both methods. Each chunk gets a score of `1 / (k + rank)` from each list; scores are summed and the top N are returned. This rewards chunks that appear highly in both lists.

### src/rag_chain.py — RAG Orchestration
The central pipeline. Calls query rewriting when history is present, retrieves chunks via hybrid search, formats context with source labels, builds the prompt with system instructions and chat history, and calls Claude for generation. Returns the answer, sources, confidence score, and chunk count.

### src/memory.py — Conversation Memory
A simple in-process store keyed by `session_id`. Each session holds up to 10 exchanges. The memory is passed into the RAG chain on each call so Claude can resolve references to prior answers. Memory is cleared via the DELETE endpoint.

### src/evaluator.py — Evaluation Suite
Runs a fixed set of test questions through the full RAG pipeline and scores each answer on:
- **Keyword coverage**: fraction of expected keywords present in the answer.
- **Citation presence**: whether at least one source was returned.
- **Hallucination safety**: absence of hedging phrases that suggest fabrication.
- **LLM-as-judge scores**: Claude evaluates relevance, clarity, citation quality, and hallucination risk on a 0–1 scale.

### app.py — Streamlit Frontend
Renders the chat interface, handles document upload, calls the FastAPI backend for all operations, and displays answers with expandable source citations and metadata (confidence, chunks used, rewritten query).

---

## 4. Scalability Considerations

| Concern | Current Approach | Production Path |
|---|---|---|
| Vector store | ChromaDB local file | Pinecone / Weaviate / pgvector (hosted, multi-instance) |
| BM25 index | Rebuilt in memory per query | Pre-built and persisted; updated incrementally on new ingestion |
| Conversation memory | In-process Python dict | Redis with TTL per session |
| Embedding model | Loaded once per process | Dedicated embedding service (e.g., FastAPI microservice or batch queue) |
| Document ingestion | Synchronous, blocking | Background task queue (Celery, RQ) with status polling |
| API scaling | Single uvicorn process | Multiple workers behind a load balancer (Gunicorn + uvicorn workers) |
| Authentication | None | API key middleware or OAuth2 via FastAPI dependency injection |

The current architecture is well-suited for a single-team deployment of up to a few hundred documents. Migrating to a hosted vector DB and Redis for session storage would allow the system to scale to thousands of concurrent users with no changes to the core RAG logic.
