import os
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from src.ingestion import get_collection, get_embedding_model


# ── Semantic Search ───────────────────────────────────────────────────────────
def semantic_search(query: str, n_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search ChromaDB using vector similarity.
    Converts the query to an embedding and finds closest chunks.
    """
    model = get_embedding_model()
    collection = get_collection()

    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )

    chunks = []
    for i in range(len(results["documents"][0])):
        chunks.append({
            "text": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],  # cosine similarity
            "search_type": "semantic"
        })

    return chunks


# ── Keyword Search (BM25) ─────────────────────────────────────────────────────
def keyword_search(query: str, n_results: int = 5) -> List[Dict[str, Any]]:
    """
    Search using BM25 keyword matching.
    Fetches all chunks from ChromaDB and ranks them by keyword relevance.
    """
    collection = get_collection()

    # Fetch all stored chunks
    all_data = collection.get(include=["documents", "metadatas"])

    if not all_data["documents"]:
        return []

    # Tokenize all documents for BM25
    tokenized_corpus = [doc.lower().split() for doc in all_data["documents"]]
    bm25 = BM25Okapi(tokenized_corpus)

    # Score query against all chunks
    tokenized_query = query.lower().split()
    scores = bm25.get_scores(tokenized_query)

    # Get top n results
    top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:n_results]

    chunks = []
    for idx in top_indices:
        if scores[idx] > 0:  # Only include relevant results
            chunks.append({
                "text": all_data["documents"][idx],
                "metadata": all_data["metadatas"][idx],
                "score": float(scores[idx]),
                "search_type": "keyword"
            })

    return chunks


# ── Hybrid Search ─────────────────────────────────────────────────────────────
def hybrid_search(query: str, n_results: int = 5) -> List[Dict[str, Any]]:
    """
    Combine semantic + keyword search results using Reciprocal Rank Fusion (RRF).
    RRF gives each chunk a combined score based on its rank in both result lists.
    This is better than either search alone.
    """
    semantic_results = semantic_search(query, n_results=n_results)
    keyword_results = keyword_search(query, n_results=n_results)

    # RRF constant (60 is standard)
    k = 60
    rrf_scores = {}
    chunk_map = {}

    # Score semantic results
    for rank, chunk in enumerate(semantic_results):
        chunk_id = chunk["text"][:100]  # Use first 100 chars as key
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        chunk_map[chunk_id] = chunk

    # Score keyword results
    for rank, chunk in enumerate(keyword_results):
        chunk_id = chunk["text"][:100]
        rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k + rank + 1)
        chunk_map[chunk_id] = chunk

    # Sort by combined RRF score
    sorted_ids = sorted(rrf_scores, key=lambda x: rrf_scores[x], reverse=True)

    final_results = []
    for chunk_id in sorted_ids[:n_results]:
        chunk = chunk_map[chunk_id]
        chunk["rrf_score"] = rrf_scores[chunk_id]
        chunk["search_type"] = "hybrid"
        final_results.append(chunk)

    return final_results
