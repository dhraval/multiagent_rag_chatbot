"""Streamlit interface for the document-based RAG chatbot."""

from pathlib import Path

import streamlit as st

from config import (
    APP_NAME, DEFAULT_TOP_K, OPENAI_API_KEY, SERPAPI_API_KEY,
    SUPPORTED_EXTENSIONS, UPLOAD_DIRECTORY,
)
from services.document_processor import load_and_split_document
from services.orchestrator import RAGOrchestrator
from services.sql_service import SQLService
from services.vector_store import VectorStoreService
from utils.file_utils import calculate_sha256, safe_filename
from logging_config import setup_logging

setup_logging() 
st.set_page_config(page_title=APP_NAME, page_icon="📄", layout="wide")
UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)


@st.cache_resource(show_spinner=False)
def get_vector_store() -> VectorStoreService:
    """Keep one Chroma client alive across Streamlit reruns."""
    return VectorStoreService()


@st.cache_resource(show_spinner=False)
def get_sql_service() -> SQLService:
    """Keep the SQL model client across Streamlit reruns."""
    return SQLService()


def current_store():
    if not OPENAI_API_KEY:
        return None
    try:
        return get_vector_store()
    except Exception as exc:
        st.sidebar.error(f"Could not open vector database: {exc}")
        return None


def save_upload(uploaded_file) -> tuple[Path, bytes]:
    content = uploaded_file.getvalue()
    filename = safe_filename(uploaded_file.name)
    path = UPLOAD_DIRECTORY / filename
    path.write_bytes(content)
    return path, content


def process_uploads(uploaded_files, store: VectorStoreService) -> tuple[int, int]:
    indexed = unchanged = 0
    for uploaded_file in uploaded_files:
        try:
            path, content = save_upload(uploaded_file)
            chunks = load_and_split_document(path)
            outcome = store.index_document(path.name, calculate_sha256(content), chunks)
            indexed += outcome == "indexed"
            unchanged += outcome == "unchanged"
        except Exception as exc:
            st.error(f"Could not process {uploaded_file.name}: {exc}")
    return indexed, unchanged


st.title("📄 Document RAG Chatbot")
st.caption("Ask questions about uploaded documents or records in a configured MySQL database.")

with st.sidebar:
    st.header(APP_NAME)
    st.subheader("Upload documents")
    uploads = st.file_uploader(
        "Choose PDF, DOCX, or TXT files",
        type=list(SUPPORTED_EXTENSIONS),
        accept_multiple_files=True,
    )
    process_clicked = st.button("Process Documents", type="primary", use_container_width=True)
    top_k = st.slider("Retrieved chunks per question", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    saved_uploads = sorted(
        path.name for path in UPLOAD_DIRECTORY.iterdir() if path.is_file() and path.name != ".gitkeep"
    )
    staged_names = [safe_filename(item.name) for item in (uploads or [])]
    uploaded_names = list(dict.fromkeys([*saved_uploads, *staged_names]))
    st.caption("Uploaded files")
    if uploaded_names:
        for filename in uploaded_names:
            st.write(f"- {filename}")
    else:
        st.caption("No uploaded files yet.")
    if not OPENAI_API_KEY:
        st.warning("Set OPENAI_API_KEY in your .env file to enable indexing and chat.")

    store = current_store()
    sql_service = get_sql_service() if OPENAI_API_KEY else None
    if sql_service and sql_service.configured:
        st.caption(f"MySQL database: {sql_service.database_name}")
    else:
        st.caption("MySQL database: Not configured")
    st.caption("Web search: " + ("SerpApi connected" if SERPAPI_API_KEY else "Not configured"))
    if process_clicked:
        if not uploads:
            st.info("Choose one or more documents first.")
        elif store:
            with st.spinner("Extracting, chunking, and indexing documents..."):
                added, skipped = process_uploads(uploads, store)
            if added or skipped:
                st.success(f"Indexed {added} document(s); skipped {skipped} unchanged document(s).")
            st.rerun()

    st.subheader("Indexed documents")
    records = store.indexed_documents() if store else {}
    if records:
        for doc_id, details in records.items():
            left, right = st.columns([4, 1])
            left.write(details["name"])
            if right.button("Remove", key=f"remove-{doc_id}", help=f"Remove {details['name']}"):
                store.remove_document(details["name"])
                saved_file = UPLOAD_DIRECTORY / details["name"]
                if saved_file.exists():
                    saved_file.unlink()
                st.rerun()
    else:
        st.caption("No indexed documents yet.")

    st.metric("Indexed chunks", store.chunk_count() if store else 0)
    st.caption("Vector database: " + ("Connected" if store else "Unavailable"))

st.markdown("Ask about your indexed files or records in MySQL. Answers show their document or table sources.")
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            st.caption("Sources: " + ", ".join(message["sources"]))
        if message.get("sql_query"):
            with st.expander("SQL query used"):
                st.code(message["sql_query"], language="sql")

question = st.chat_input("Ask about your documents or MySQL data")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        sql_query = ""
        if not OPENAI_API_KEY:
            answer, sources = "Set OPENAI_API_KEY in your .env file to use the chatbot.", []
            st.error(answer)
        else:
            try:
                with st.spinner("Orchestrating document and database tools..."):
                    previous_chat = st.session_state.messages[:-1]
                    print(f"Orchestrator received question: {question}")
                    answer, sources, sql_queries = RAGOrchestrator(
                        vector_store=store,
                        sql_service=sql_service,
                        top_k=top_k,
                    ).answer(question, chat_history=previous_chat)
                    sql_query = "\n\n".join(sql_queries)
                st.markdown(answer)
                if sql_query:
                    with st.expander("SQL query used"):
                        st.code(sql_query, language="sql")
                if sources and "Sources for this question:" not in answer:
                    st.caption("Sources: " + ", ".join(sources))
            except Exception as exc:
                answer, sources = f"I couldn't answer that question: {exc}", []
                st.error(answer)
        st.session_state.messages.append({
            "role": "assistant", "content": answer, "sources": sources, "sql_query": sql_query,
        })
