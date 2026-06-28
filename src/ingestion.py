import os
import hashlib
from pathlib import Path
from typing import List, Dict, Any

import PyPDF2
import docx
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv

load_dotenv()

# ── Singleton pattern (same as your SAP project) ──────────────────────────────
_chroma_client = None
_embedding_model = None

def get_chroma_client():
    global _chroma_client
    if _chroma_client is None:
        _chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return _chroma_client

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        print("Loading embedding model...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding model loaded.")
    return _embedding_model

# ── Document Loaders ──────────────────────────────────────────────────────────
def load_pdf(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from PDF with page metadata."""
    pages = []
    with open(file_path, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({
                    "text": text,
                    "page": page_num,
                    "source": Path(file_path).name
                })
    return pages

def load_docx(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from Word documents."""
    doc = docx.Document(file_path)
    full_text = "\n".join([para.text for para in doc.paragraphs if para.text.strip()])
    return [{
        "text": full_text,
        "page": 1,
        "source": Path(file_path).name
    }]

def load_txt(file_path: str) -> List[Dict[str, Any]]:
    """Extract text from plain text files."""
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return [{
        "text": text,
        "page": 1,
        "source": Path(file_path).name
    }]

def load_document(file_path: str) -> List[Dict[str, Any]]:
    """Route to correct loader based on file extension."""
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".docx":
        return load_docx(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    else:
        print(f"Unsupported file type: {ext}")
        return []

# ── Chunking ──────────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """
    Split text into overlapping chunks.
    - chunk_size: number of words per chunk
    - overlap: words shared between consecutive chunks (preserves context)
    """
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

# ── Ingestion Pipeline ────────────────────────────────────────────────────────
def ingest_documents(documents_folder: str = "./documents") -> int:
    """
    Full pipeline: load → chunk → embed → store in ChromaDB.
    Returns number of chunks stored.
    """
    client = get_chroma_client()
    model = get_embedding_model()

    # Get or create collection
    collection = client.get_or_create_collection(
        name="enterprise_knowledge",
        metadata={"hnsw:space": "cosine"}
    )

    all_chunks = []
    all_embeddings = []
    all_metadatas = []
    all_ids = []

    # Walk through all files in documents folder
    supported = [".pdf", ".docx", ".txt"]
    files = [f for f in Path(documents_folder).iterdir()
             if f.suffix.lower() in supported]

    if not files:
        print("No documents found in the documents folder.")
        return 0

    for file_path in files:
        print(f"Processing: {file_path.name}")
        pages = load_document(str(file_path))

        for page_data in pages:
            chunks = chunk_text(page_data["text"])
            for i, chunk in enumerate(chunks):
                if not chunk.strip():
                    continue

                # Unique ID using file name + page + chunk index
                chunk_id = hashlib.md5(
                    f"{page_data['source']}_{page_data['page']}_{i}".encode()
                ).hexdigest()

                all_chunks.append(chunk)
                all_metadatas.append({
                    "source": page_data["source"],
                    "page": page_data["page"],
                    "chunk_index": i
                })
                all_ids.append(chunk_id)

    if not all_chunks:
        print("No text extracted from documents.")
        return 0

    # Generate embeddings in batch
    print(f"Generating embeddings for {len(all_chunks)} chunks...")
    all_embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()

    # Store in ChromaDB (upsert avoids duplicates on re-ingestion)
    collection.upsert(
        documents=all_chunks,
        embeddings=all_embeddings,
        metadatas=all_metadatas,
        ids=all_ids
    )

    print(f"Successfully stored {len(all_chunks)} chunks in ChromaDB.")
    return len(all_chunks)


def get_collection():
    """Return the ChromaDB collection for querying."""
    client = get_chroma_client()
    return client.get_or_create_collection(
        name="enterprise_knowledge",
        metadata={"hnsw:space": "cosine"}
    )