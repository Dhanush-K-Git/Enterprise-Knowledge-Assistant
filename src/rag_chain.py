import os
from typing import List, Dict, Any
from anthropic import Anthropic
from dotenv import load_dotenv
from src.retriever import hybrid_search

load_dotenv()

client = Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ── Query Rewriting ───────────────────────────────────────────────────────────
def rewrite_query(original_query: str, chat_history: List[Dict] = []) -> str:
    """
    Rewrite the user query to be more specific and searchable.
    This is a bonus feature that improves retrieval quality.
    """
    if not chat_history:
        return original_query

    history_text = "\n".join([
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in chat_history[-4:]  # Last 2 exchanges
    ])

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=200,
        messages=[{
            "role": "user",
            "content": f"""Given this conversation history:
{history_text}

Rewrite this follow-up question to be a standalone, specific search query:
"{original_query}"

Return ONLY the rewritten query, nothing else."""
        }]
    )

    return response.content[0].text.strip()


# ── Format Context ────────────────────────────────────────────────────────────
def format_context(chunks: List[Dict[str, Any]]) -> str:
    """Format retrieved chunks into a readable context block for Claude."""
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        source = chunk["metadata"].get("source", "Unknown")
        page = chunk["metadata"].get("page", "N/A")
        context_parts.append(
            f"[Source {i}: {source}, Page {page}]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


# ── Source Formatter ──────────────────────────────────────────────────────────
def extract_sources(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract unique sources from retrieved chunks."""
    seen = set()
    sources = []
    for chunk in chunks:
        source = chunk["metadata"].get("source", "Unknown")
        page = chunk["metadata"].get("page", "N/A")
        key = f"{source}_{page}"
        if key not in seen:
            seen.add(key)
            sources.append({
                "document": source,
                "page": page
            })
    return sources


# ── Main RAG Chain ────────────────────────────────────────────────────────────
def ask(
    question: str,
    chat_history: List[Dict] = [],
    n_results: int = 5
) -> Dict[str, Any]:
    """
    Full RAG pipeline:
    1. Rewrite query for better retrieval
    2. Hybrid search for relevant chunks
    3. Build prompt with context
    4. Claude generates answer
    5. Return answer + sources
    """

    # Step 1: Rewrite query if there's chat history
    rewritten_query = rewrite_query(question, chat_history)

    # Step 2: Retrieve relevant chunks
    chunks = hybrid_search(rewritten_query, n_results=n_results)

    if not chunks:
        return {
            "answer": "I could not find any relevant information in the knowledge base to answer your question.",
            "sources": [],
            "rewritten_query": rewritten_query,
            "confidence": 0.0
        }

    # Step 3: Format context
    context = format_context(chunks)

    # Step 4: Build system prompt
    system_prompt = """You are an Enterprise Knowledge Assistant. Answer employee questions accurately and thoroughly using only the provided document context.

Guidelines:
- Base your answer strictly on the provided context. Do not draw on outside knowledge.
- If the context is insufficient, respond with: "I don't have enough information in the knowledge base to answer this question."
- Give complete, well-structured answers. Use numbered steps for procedures, bullet points for lists, and plain prose for explanations. Do not truncate your response.
- Cite the source document and page number for every key claim, e.g. "(Source: HR Policy Manual, Page 4)".
- Do not invent, infer, or extrapolate facts that are not explicitly stated in the context.
- If the question is ambiguous, state your interpretation and ask for clarification.
- Write in plain, professional English. Do not use emojis, filler phrases, or unnecessary preamble."""

    # Step 5: Build messages with chat history
    messages = []

    # Add previous chat history
    for msg in chat_history[-6:]:  # Last 3 exchanges
        messages.append({
            "role": msg["role"],
            "content": msg["content"]
        })

    # Add current question with context
    messages.append({
        "role": "user",
        "content": f"""Context from knowledge base:
{context}

Question: {question}

Please answer based on the context above."""
    })

    # Step 6: Call Claude
    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1000,
        system=system_prompt,
        messages=messages
    )

    answer = response.content[0].text.strip()

    # Step 7: Calculate confidence based on retrieval scores
    avg_score = sum(c.get("rrf_score", c.get("score", 0)) for c in chunks) / len(chunks)
    confidence = min(round(avg_score * 10, 2), 1.0)  # Normalize to 0-1

    return {
        "answer": answer,
        "sources": extract_sources(chunks),
        "rewritten_query": rewritten_query,
        "confidence": confidence,
        "chunks_used": len(chunks)
    }