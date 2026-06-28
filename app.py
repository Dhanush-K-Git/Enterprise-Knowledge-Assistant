import streamlit as st
import requests
import json
from pathlib import Path
import time

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    layout="wide"
)

# ── Constants ─────────────────────────────────────────────────────────────────
API_URL = "http://127.0.0.1:8000"
SESSION_ID = "streamlit_session"

# ── Session State ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "ingested" not in st.session_state:
    st.session_state.ingested = False


# ── Helper Functions ──────────────────────────────────────────────────────────
def ask_question(question: str) -> dict:
    """Send question to FastAPI and return response."""
    try:
        response = requests.post(
            f"{API_URL}/ask",
            json={
                "question": question,
                "session_id": SESSION_ID,
                "n_results": 5
            },
            timeout=60
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def ingest_documents() -> dict:
    """Trigger document ingestion via API."""
    try:
        response = requests.post(
            f"{API_URL}/ingest",
            timeout=120
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def upload_file(file) -> dict:
    """Upload a file via API."""
    try:
        response = requests.post(
            f"{API_URL}/upload",
            files={"file": (file.name, file.getvalue(), file.type)},
            timeout=120
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def clear_memory() -> dict:
    """Clear conversation memory via API."""
    try:
        response = requests.delete(
            f"{API_URL}/memory/{SESSION_ID}",
            timeout=30
        )
        return response.json()
    except Exception as e:
        return {"error": str(e)}


def check_api_health() -> bool:
    """Check if FastAPI is running."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Knowledge Assistant")
    st.markdown("---")

    # API Health Check
    api_healthy = check_api_health()
    if api_healthy:
        st.success("API Connected")
    else:
        st.error("API Not Running")
        st.info("Run: `uvicorn api.main:app --reload` in a separate terminal")

    st.markdown("---")

    # Document Upload Section
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload PDF, DOCX, or TXT files",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True
    )

    if uploaded_files:
        if st.button("Upload & Ingest", type="primary"):
            for file in uploaded_files:
                with st.spinner(f"Uploading {file.name}..."):
                    result = upload_file(file)
                    if "error" in result:
                        st.error(f"Error: {result['error']}")
                    else:
                        st.success(f"{file.name} ingested!")
                        st.session_state.ingested = True

    st.markdown("---")

    # Ingest from documents folder
    st.subheader("Ingest from Folder")
    st.caption("Ingests all files from the /documents folder")
    if st.button("Ingest Documents"):
        with st.spinner("Ingesting documents..."):
            result = ingest_documents()
            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                st.success(f"{result.get('chunks_stored', 0)} chunks stored!")
                st.session_state.ingested = True

    st.markdown("---")

    # Clear Memory
    st.subheader("Conversation Memory")
    if st.button("Clear Memory"):
        result = clear_memory()
        st.session_state.messages = []
        st.success("Memory cleared!")
        st.rerun()

    st.markdown("---")

    # Evaluation
    st.subheader("Evaluation")
    if st.button("Run Evaluation"):
        with st.spinner("Running evaluation..."):
            try:
                response = requests.get(f"{API_URL}/evaluate", timeout=120)
                eval_results = response.json()
                st.session_state.eval_results = eval_results
                st.success("Evaluation complete!")
            except Exception as e:
                st.error(f"Error: {e}")

    if "eval_results" in st.session_state:
        results = st.session_state.eval_results
        st.metric("Total Tests", results.get("total_tests", 0))


# ── Main Chat Interface ───────────────────────────────────────────────────────
st.title("Enterprise Knowledge Assistant")
st.caption("Ask questions about your company documents")

# Warning if not ingested
if not st.session_state.ingested:
    st.warning("No documents ingested yet. Upload documents from the sidebar first.")

st.markdown("---")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        # Show sources if assistant message
        if message["role"] == "assistant" and "sources" in message:
            if message["sources"]:
                with st.expander("Sources"):
                    for source in message["sources"]:
                        st.markdown(f"- **{source.get('document', 'Unknown')}** — Page {source.get('page', 'N/A')}")

            # Show metadata
            col1, col2, col3 = st.columns(3)
            with col1:
                st.caption(f"Confidence: {message.get('confidence', 0):.2f}")
            with col2:
                st.caption(f"Chunks used: {message.get('chunks_used', 0)}")
            with col3:
                if message.get('rewritten_query') != message.get('original_question'):
                    st.caption(f"Rewritten: {message.get('rewritten_query', '')}")

# ── Chat Input ────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask a question about your documents..."):

    if not api_healthy:
        st.error("API is not running. Please start the FastAPI server first.")
    else:
        # Add user message
        st.session_state.messages.append({
            "role": "user",
            "content": prompt
        })

        with st.chat_message("user"):
            st.markdown(prompt)

        # Get response
        with st.chat_message("assistant"):
            with st.spinner("Searching knowledge base..."):
                result = ask_question(prompt)

            if "error" in result:
                st.error(f"Error: {result['error']}")
            else:
                answer = result.get("answer", "No answer found")
                sources = result.get("sources", [])
                confidence = result.get("confidence", 0)
                chunks_used = result.get("chunks_used", 0)
                rewritten_query = result.get("rewritten_query", prompt)

                # Display answer
                st.markdown(answer)

                # Display sources
                if sources:
                    with st.expander("Sources"):
                        for source in sources:
                            st.markdown(f"- **{source.get('document', 'Unknown')}** — Page {source.get('page', 'N/A')}")

                # Display metadata
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.caption(f"Confidence: {confidence:.2f}")
                with col2:
                    st.caption(f"Chunks used: {chunks_used}")
                with col3:
                    if rewritten_query != prompt:
                        st.caption(f"Rewritten: {rewritten_query}")

                # Save to session state
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "confidence": confidence,
                    "chunks_used": chunks_used,
                    "rewritten_query": rewritten_query,
                    "original_question": prompt
                })