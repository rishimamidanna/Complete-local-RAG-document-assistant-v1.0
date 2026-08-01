import os
import streamlit as st
from pathlib import Path
from dataclasses import dataclass
from typing import Literal
from app.config import UPLOAD_DIRECTORY, DEFAULT_TOP_K
from app.ingestion.pipeline import ingest_document, IngestionResult
from app.rag_pipeline import answer_question, RAGResponse
from langchain_core.documents import Document
from app.retrieval.document_manager import (
    StoredDocument,
    list_stored_documents,
    delete_stored_document,
)

@dataclass(frozen=True)
class ChatEntry:
    """Represents a single message entry in the session chat history."""
    role: Literal["user", "assistant"]
    content: str
    sources: tuple[tuple[Document, float], ...] = ()

def save_uploaded_file(uploaded_file) -> Path:
    """
    Saves an uploaded file locally to the UPLOAD_DIRECTORY.

    Args:
        uploaded_file: The Streamlit uploaded file object.

    Returns:
        Path: The absolute path to the saved file.

    Raises:
        ValueError: If the file name is empty or has an unsupported extension.
        RuntimeError: If directory creation or file writing fails.
    """
    if not uploaded_file or not hasattr(uploaded_file, "name"):
        raise ValueError("Invalid uploaded file object.")

    # Remove any directory path components to prevent path traversal
    filename = Path(uploaded_file.name).name
    if not filename or filename.strip() == "":
        raise ValueError("Filename cannot be empty.")

    # Verify extension case-insensitively
    suffix = Path(filename).suffix.lower()
    allowed_extensions = {".txt", ".pdf", ".docx"}
    if suffix not in allowed_extensions:
        raise ValueError(
            f"Unsupported file extension '{suffix}'. Only .txt, .pdf, and .docx files are allowed."
        )

    try:
        UPLOAD_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise RuntimeError(f"Failed to create upload directory at {UPLOAD_DIRECTORY}: {e}")

    saved_path = UPLOAD_DIRECTORY / filename

    try:
        with open(saved_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
    except Exception as e:
        raise RuntimeError(f"Failed to write uploaded file '{filename}' to disk: {e}")

    return saved_path.resolve()

def process_uploaded_file(uploaded_file) -> IngestionResult:
    """
    Saves the uploaded file locally and ingests it.

    Args:
        uploaded_file: The Streamlit uploaded file object.

    Returns:
        IngestionResult: The result from document ingestion.
    """
    saved_path = save_uploaded_file(uploaded_file)
    return ingest_document(saved_path)

def process_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> RAGResponse:
    """
    Passes the question to the RAG pipeline to generate an answer.

    Args:
        question: User query string.
        top_k: Number of document chunks to retrieve.

    Returns:
        RAGResponse: The generated answer and retrieved sources.
    """
    return answer_question(question, top_k=top_k)

def render_sources(
    sources: list[tuple[Document, float]],
) -> None:
    """
    Renders the retrieved source documents and metadata in the UI.

    Args:
        sources: A list of tuples containing Document objects and relevance scores.
    """
    if not sources:
        st.info("No relevant sources were retrieved.")
        return

    for idx, (doc, score) in enumerate(sources, start=1):
        filename = doc.metadata.get("filename", "Unknown file")
        title = f"Source {idx} — {filename}"
        
        with st.expander(title):
            st.write(f"Relevance Score: {score:.4f}")
            
            page_number = doc.metadata.get("page_number")
            if page_number is not None:
                st.write(f"Page: {page_number}")
                
            chunk_number = doc.metadata.get("chunk_number")
            if chunk_number is not None:
                st.write(f"Chunk: {chunk_number}")
                
            st.write(doc.page_content)

def get_chat_history() -> list[ChatEntry]:
    """
    Retrieves or initializes the list of chat entries from Streamlit session state.

    Returns:
        list[ChatEntry]: The persistent chat history list.
    """
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    return st.session_state["chat_history"]

def add_chat_entry(
    role: Literal["user", "assistant"],
    content: str,
    sources: list[tuple[Document, float]] | None = None,
) -> ChatEntry:
    """
    Strips content, creates a ChatEntry, and appends it to the chat history.

    Args:
        role: Either "user" or "assistant".
        content: Message text.
        sources: Optional list of source documents and scores.

    Returns:
        ChatEntry: The created chat entry.

    Raises:
        ValueError: If content is empty.
    """
    stripped_content = content.strip()
    if not stripped_content:
        raise ValueError("Message content cannot be empty.")

    sources_tuple = tuple(sources) if sources is not None else ()
    entry = ChatEntry(role=role, content=stripped_content, sources=sources_tuple)
    
    history = get_chat_history()
    history.append(entry)
    
    return entry

def render_chat_history(
    history: list[ChatEntry] | None = None,
) -> None:
    """
    Renders the chat history in chronological order.

    Args:
        history: Optional list of ChatEntry objects. If not supplied,
                 uses the default chat history from session state.
    """
    if history is None:
        history = get_chat_history()

    for entry in history:
        with st.chat_message(entry.role):
            st.write(entry.content)
            if entry.role == "assistant" and entry.sources:
                st.subheader("Retrieved Sources")
                render_sources(list(entry.sources))

def clear_chat_history() -> None:
    """Replaces the stored chat history with an empty list."""
    st.session_state["chat_history"] = []

def format_document_label(
    document: StoredDocument,
) -> str:
    """
    Formats the label of a StoredDocument for rendering in lists/selectbox.

    Args:
        document: The StoredDocument object.

    Returns:
        str: Renders formatted "filename — file_type — N chunks" or "1 chunk".
    """
    chunks_str = "1 chunk" if document.chunk_count == 1 else f"{document.chunk_count} chunks"
    return f"{document.filename} — {document.file_type} — {chunks_str}"

def process_document_deletion(
    source: str,
) -> int:
    """
    Executes deletion of the document chunks corresponding to the source path.

    Args:
        source: The absolute path string of the source document.

    Returns:
        int: The number of deleted chunks.
    """
    return delete_stored_document(source)

def render_document_management() -> None:
    """Renders the document management UI in the sidebar."""
    if "document_delete_notice" in st.session_state:
        st.success(st.session_state["document_delete_notice"])
        del st.session_state["document_delete_notice"]

    st.header("Manage Stored Documents")

    try:
        stored_docs = list_stored_documents()
    except RuntimeError as e:
        st.error(str(e))
        return

    if not stored_docs:
        st.info("No documents are currently stored.")
        return

    st.write(f"Total stored documents: {len(stored_docs)}")

    selected_doc = st.selectbox(
        "Select a document to manage",
        options=stored_docs,
        format_func=format_document_label
    )

    if selected_doc:
        st.write(f"**Filename:** {selected_doc.filename}")
        st.write(f"**File Type:** {selected_doc.file_type}")
        st.write(f"**Chunk Count:** {selected_doc.chunk_count}")
        st.write(f"**Source:** {selected_doc.source}")

        confirmed = st.checkbox(f"Confirm deletion of {selected_doc.filename}")

        if st.button("Delete Selected Document", disabled=not confirmed):
            try:
                deleted_chunks = process_document_deletion(selected_doc.source)
                if deleted_chunks > 0:
                    st.session_state["document_delete_notice"] = (
                        f"Successfully deleted {selected_doc.filename} ({deleted_chunks} chunks)."
                    )
                    st.rerun()
                else:
                    st.warning(f"No chunks were deleted for {selected_doc.filename}.")
            except (ValueError, RuntimeError) as e:
                st.error(str(e))

def main() -> None:
    """Main function rendering the Streamlit UI."""
    st.set_page_config(
        page_title="Rishi RAG Document Assistant",
        layout="centered"
    )

    # Render document management inside the sidebar
    with st.sidebar:
        render_document_management()

    st.title("Rishi RAG Document Assistant")

    st.write(
        "All uploaded documents and AI models run locally on your system. "
        "Your data never leaves this machine."
    )

    uploaded_file = st.file_uploader(
        "Upload a document to ingest",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False
    )

    if st.button("Ingest Document"):
        if uploaded_file is None:
            st.warning("Please select a file to upload first.")
        else:
            with st.spinner("Ingesting document..."):
                try:
                    result = process_uploaded_file(uploaded_file)
                    st.success("Document ingested successfully!")
                    st.write(f"**Filename:** {uploaded_file.name}")
                    st.write(f"**Documents loaded:** {result.documents_loaded}")
                    st.write(f"**Chunks created:** {result.chunks_created}")
                    st.write(f"**Chunks newly stored:** {result.chunks_stored}")
                    
                    if result.chunks_stored == 0:
                        st.info(
                            "This document has already been ingested. No new chunks were added."
                        )
                except (ValueError, FileNotFoundError, RuntimeError) as e:
                    st.error(str(e))
                except Exception as e:
                    st.error("An unexpected error occurred during ingestion.")

    st.divider()
    
    # Initialize chat history
    get_chat_history()

    col1, col2 = st.columns([4, 1])
    with col1:
        st.header("Ask Your Documents")
    with col2:
        if st.button("Clear Chat"):
            clear_chat_history()
            st.success("Cleared!")
            st.rerun()

    st.write("Ensure your local LM Studio server is running and the configured model is loaded.")

    # Render chronological chat history before the input box
    render_chat_history()

    question = st.chat_input("Ask a question about your documents")

    if question:
        # Add and display user message
        user_entry = add_chat_entry("user", question)
        with st.chat_message("user"):
            st.write(user_entry.content)
            
        with st.spinner("Processing question..."):
            try:
                # Call process_question exactly once
                result = process_question(question)
                
                # Add and display assistant response
                assistant_entry = add_chat_entry("assistant", result.answer, result.sources)
                with st.chat_message("assistant"):
                    st.write(assistant_entry.content)
                    st.subheader("Retrieved Sources")
                    render_sources(list(assistant_entry.sources))
            except (ValueError, FileNotFoundError, RuntimeError) as e:
                st.error(str(e))
            except Exception as e:
                st.error("An unexpected error occurred while generating the answer.")
