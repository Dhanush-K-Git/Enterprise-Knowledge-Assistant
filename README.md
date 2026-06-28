# Enterprise Knowledge Assistant

A production-oriented RAG (Retrieval Augmented Generation) system that allows employees to ask natural language questions and receive accurate, cited answers from a company's internal document knowledge base.

---

## Architecture Overview

```
User Question
     │
     ▼
┌─────────────┐     ┌──────────────────────────────────────────────┐
│  Streamlit  │────▶│              FastAPI Backend                  │
│     UI      │◀────│                                              │
└─────────────┘     │  1. Query Rewriting (Claude)                 │
                    │  2. Hybrid Search (BM25 + Semantic + RRF)    │
                    │  3. Context Assembly                          │
                    │  4. Answer Generation (Claude)               │
                    │  5. Source Citation                          │
                    └──────────────┬───────────────────────────────┘
                                   │
                    ┌──────────────▼───────────────────────────────┐
                    │           ChromaDB (Vector Store)            │
                    │   Sentence Transformer Embeddings            │
                    │   BM25 Index (in-memory)                     │
                    └──────────────────────────────────────────────┘
```

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- An Anthropic API key

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd enterprise-knowledge-assistant

# Create and activate a virtual environment
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project root:

```
ANTHROPIC_API_KEY=your_api_key_here
```

### Running the Application

**Step 1** — Start the FastAPI backend:

```bash
uvicorn api.main:app --reload
```

**Step 2** — In a separate terminal, start the Streamlit frontend:

```bash
streamlit run app.py
```

**Step 3** — Open `http://localhost:8501` in your browser.

**Step 4** — Upload documents via the sidebar or place them in the `/documents` folder and click "Ingest from Folder".

**Step 5** — Ask questions in the chat input.

> Note: If `localhost` does not connect, use `http://127.0.0.1:8501` for the UI and ensure the backend is on `http://127.0.0.1:8000`.

---

## Technology Choices

| Component | Technology | Reason |
|---|---|---|
| LLM | Claude Sonnet (Anthropic) | Strong instruction-following, low hallucination rate |
| Embeddings | all-MiniLM-L6-v2 (Sentence Transformers) | Fast, lightweight, runs locally with no API cost |
| Vector Store | ChromaDB (persistent) | Simple to run locally, no external service needed |
| Keyword Search | BM25 (rank-bm25) | Catches exact keyword matches that semantic search misses |
| API Framework | FastAPI | Async, auto-generates OpenAPI docs, production-ready |
| UI | Streamlit | Rapid chat interface development |

---

## Design Decisions

### Hybrid Search with Reciprocal Rank Fusion (RRF)
Pure semantic search fails on queries with specific terms (product codes, names, policy numbers). Pure keyword search misses paraphrased questions. Combining both with RRF (k=60) consistently outperforms either approach alone.

### Chunking Strategy
Documents are split into 500-word chunks with a 50-word overlap. The overlap ensures sentences at chunk boundaries are not lost and preserves context across splits. Word-based splitting (rather than character-based) keeps chunk sizes semantically consistent.

### Query Rewriting
When conversation history exists, the user's follow-up question is rewritten into a standalone query before retrieval. This prevents "it" or "that policy" from being sent to the vector store without context.

### Conversation Memory
Each session maintains up to 10 exchanges (20 messages) in memory. Older messages are dropped to stay within the model's context window. Memory is keyed by `session_id`, allowing multiple independent sessions.

### LLM-as-Judge Evaluation
Answer quality is evaluated using Claude itself as a judge, scoring relevance, clarity, citation, and hallucination risk. This is combined with keyword coverage scoring and a hallucination phrase detector for a multi-signal evaluation.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| POST | `/ask` | Ask a question |
| POST | `/ingest` | Ingest documents from `/documents` folder |
| POST | `/upload` | Upload and ingest a single document |
| DELETE | `/memory/{session_id}` | Clear conversation memory |
| GET | `/evaluate` | Run evaluation suite |

Interactive docs available at `http://127.0.0.1:8000/docs`.

---

## Project Structure

```
enterprise-knowledge-assistant/
├── api/
│   └── main.py          # FastAPI routes
├── src/
│   ├── ingestion.py     # Document loading, chunking, embedding, storage
│   ├── retriever.py     # Semantic search, BM25, hybrid RRF search
│   ├── rag_chain.py     # Query rewriting, prompt building, answer generation
│   ├── memory.py        # Conversation memory management
│   └── evaluator.py     # Evaluation metrics and LLM-as-judge
├── documents/           # Place documents here for ingestion
├── chroma_db/           # ChromaDB persistent storage (auto-created)
├── app.py               # Streamlit frontend
├── requirements.txt
└── .env                 # API keys (not committed)
```

---

## Bonus Features Implemented

- Hybrid search (BM25 + semantic + RRF)
- Query rewriting for multi-turn conversations
- Conversation memory per session
- LLM-as-judge evaluation with multiple metrics
- Evaluation metrics endpoint
- FastAPI with full OpenAPI documentation

---

## Limitations

- BM25 index is rebuilt in-memory on every query (not persisted). This is acceptable for moderate document volumes but becomes slow at scale.
- Conversation memory is stored in-process. It resets if the server restarts. A database-backed store (Redis, PostgreSQL) would be needed for production.
- ChromaDB is running in local persistent mode. For multi-instance or cloud deployment, a hosted vector DB (Pinecone, Weaviate) would be required.
- PDF text extraction uses PyPDF2, which may struggle with scanned PDFs or complex layouts. OCR support is not included.
- Confidence score is derived from retrieval RRF scores and is an approximation, not a calibrated probability.

---

## Future Improvements

- Add OCR support for scanned PDFs
- Persist BM25 index to avoid recomputation on each query
- Add re-ranking step (cross-encoder) after retrieval for higher precision
- Replace in-process memory with Redis for production persistence
- Add user feedback collection (thumbs up/down) to improve retrieval over time
- Support multi-document reasoning across sources in a single answer
- Add authentication (API keys or OAuth) for production deployment
- Containerize with Docker for one-command deployment
