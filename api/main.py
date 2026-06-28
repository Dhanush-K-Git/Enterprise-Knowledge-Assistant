import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import shutil
from pathlib import Path

from src.rag_chain import ask
from src.ingestion import ingest_documents
from src.memory import get_memory, clear_memory
from src.evaluator import run_evaluation, print_evaluation_report

# ── App Setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Enterprise Knowledge Assistant API",
    description="RAG-powered API for answering questions from enterprise documents",
    version="1.0.0"
)

# Allow Streamlit to talk to FastAPI
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# ── Request/Response Models ───────────────────────────────────────────────────
class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = "default"
    n_results: Optional[int] = 5

class QuestionResponse(BaseModel):
    answer: str
    sources: List[dict]
    confidence: float
    rewritten_query: str
    chunks_used: int
    session_id: str

class IngestResponse(BaseModel):
    message: str
    chunks_stored: int

class ClearMemoryResponse(BaseModel):
    message: str
    session_id: str


# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/")
def root():
    return {
        "message": "Enterprise Knowledge Assistant API is running",
        "endpoints": [
            "POST /ask - Ask a question",
            "POST /ingest - Ingest documents",
            "POST /upload - Upload a document",
            "DELETE /memory/{session_id} - Clear conversation memory",
            "GET /health - Health check",
            "GET /evaluate - Run evaluation"
        ]
    }


@app.get("/health")
def health_check():
    return {"status": "healthy", "version": "1.0.0"}


@app.post("/ask", response_model=QuestionResponse)
def ask_question(request: QuestionRequest):
    """
    Main endpoint — accepts a question and returns an answer with sources.
    Maintains conversation history per session_id.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        # Get conversation memory for this session
        memory = get_memory(request.session_id)
        chat_history = memory.get_history()

        # Run RAG pipeline
        result = ask(
            question=request.question,
            chat_history=chat_history,
            n_results=request.n_results
        )

        # Save exchange to memory
        memory.add_exchange(request.question, result["answer"])

        return QuestionResponse(
            answer=result["answer"],
            sources=result["sources"],
            confidence=result["confidence"],
            rewritten_query=result["rewritten_query"],
            chunks_used=result["chunks_used"],
            session_id=request.session_id
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse)
def ingest(documents_folder: str = "./documents"):
    """
    Trigger document ingestion from the documents folder.
    """
    try:
        chunks_stored = ingest_documents(documents_folder)
        return IngestResponse(
            message=f"Successfully ingested documents",
            chunks_stored=chunks_stored
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload")
def upload_document(file: UploadFile = File(...)):
    """
    Upload a document directly via API.
    Saves it to the documents folder and triggers ingestion.
    """
    allowed_extensions = [".pdf", ".docx", ".txt"]
    ext = Path(file.filename).suffix.lower()

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {allowed_extensions}"
        )

    try:
        # Save uploaded file
        save_path = Path("./documents") / file.filename
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        # Ingest the new document
        chunks_stored = ingest_documents("./documents")

        return {
            "message": f"File '{file.filename}' uploaded and ingested successfully",
            "chunks_stored": chunks_stored
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/memory/{session_id}", response_model=ClearMemoryResponse)
def clear_session_memory(session_id: str):
    """Clear conversation memory for a specific session."""
    clear_memory(session_id)
    return ClearMemoryResponse(
        message=f"Memory cleared for session",
        session_id=session_id
    )


@app.get("/evaluate")
def evaluate():
    """
    Run evaluation on default test cases.
    Returns metrics on answer quality.
    """
    try:
        from src.rag_chain import ask as ask_fn
        results = run_evaluation(ask_fn)
        return {
            "total_tests": len(results),
            "results": results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))