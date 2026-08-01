import hashlib
from pathlib import Path
from dataclasses import dataclass
from langchain_core.documents import Document
from langchain_chroma import Chroma
from app.config import VECTOR_DB_DIRECTORY, CHROMA_COLLECTION_NAME
from app.retrieval.embeddings import get_embedding_model

@dataclass(frozen=True)
class DocumentSyncResult:
    """Dataclass holding results of a document synchronization run."""
    added_count: int
    deleted_count: int
    unchanged_count: int

def get_vector_store() -> Chroma:
    """
    Initializes and returns the persistent Chroma vector store.
    Creates the vector database directory if it does not exist.

    Returns:
        A Chroma vector store instance.

    Raises:
        RuntimeError: If initialization fails.
    """
    try:
        VECTOR_DB_DIRECTORY.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to create vector database directory at {VECTOR_DB_DIRECTORY}: {e}"
        )

    try:
        embedding_model = get_embedding_model()
        return Chroma(
            collection_name=CHROMA_COLLECTION_NAME,
            embedding_function=embedding_model,
            persist_directory=str(VECTOR_DB_DIRECTORY)
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize Chroma vector store: {e}"
        )

def generate_document_id(document: Document) -> str:
    """
    Generates a deterministic SHA-256 ID based on the document's
    source path, page number, start index, and page content.

    Args:
        document: The LangChain Document object.

    Returns:
        A deterministic SHA-256 hash string.
    """
    source = document.metadata.get("source", "")
    page_number = document.metadata.get("page_number", 1)
    start_index = document.metadata.get("start_index", 0)
    content = document.page_content
    
    # Construct a unique string representation
    unique_string = f"{source}::page_{page_number}::start_{start_index}::content_{content}"
    
    return hashlib.sha256(unique_string.encode("utf-8")).hexdigest()

def store_documents(
    documents: list[Document],
    vector_store: Chroma | None = None,
) -> int:
    """
    Stores documents in the Chroma vector database, ignoring duplicates.

    Args:
        documents: A non-empty list of LangChain Document objects.
        vector_store: Optional Chroma vector store instance. If not provided,
                       retrieved via get_vector_store().

    Returns:
        The number of newly stored documents.

    Raises:
        ValueError: If documents is empty or any document has empty page_content.
    """
    if not documents:
        raise ValueError("The documents list cannot be empty.")
        
    for doc in documents:
        if not doc.page_content or not doc.page_content.strip():
            raise ValueError("Cannot store a document with empty page content.")

    if vector_store is None:
        vector_store = get_vector_store()

    # Generate IDs for all input documents
    doc_ids = [generate_document_id(doc) for doc in documents]

    try:
        # Query existing IDs
        existing_docs = vector_store.get_by_ids(doc_ids)
        existing_ids = {d.id for d in existing_docs if d.id}
    except Exception as e:
        raise RuntimeError(f"Error querying existing IDs from vector store: {e}")

    new_documents = []
    new_ids = []
    seen_ids = set()

    for doc, doc_id in zip(documents, doc_ids):
        if doc_id not in existing_ids and doc_id not in seen_ids:
            new_documents.append(doc)
            new_ids.append(doc_id)
            seen_ids.add(doc_id)

    if new_documents:
        try:
            vector_store.add_documents(new_documents, ids=new_ids)
        except Exception as e:
            raise RuntimeError(f"Failed to add documents to vector store: {e}")

    return len(new_documents)

def synchronize_documents(
    documents: list[Document],
    vector_store: Chroma | None = None,
) -> DocumentSyncResult:
    """
    Synchronizes document chunks for a single source, adding new chunks
    and deleting stale ones from ChromaDB.

    Args:
        documents: Non-empty list of Document objects representing the new state.
        vector_store: Optional Chroma vector store instance.

    Returns:
        DocumentSyncResult: Added, deleted, and unchanged chunk counts.

    Raises:
        ValueError: If documents list is empty, contains empty/whitespace content,
                    missing source metadata, or multiple sources.
        RuntimeError: If vector store interactions fail.
    """
    if not documents:
        raise ValueError("The documents list cannot be empty.")

    # Validate each document's content and metadata
    first_source = None
    for idx, doc in enumerate(documents):
        if not doc.page_content or not doc.page_content.strip():
            raise ValueError(f"Document at index {idx} has empty page content.")
            
        source = doc.metadata.get("source")
        if not source or not isinstance(source, str) or not source.strip():
            raise ValueError(f"Document at index {idx} is missing a non-empty source metadata.")

        if first_source is None:
            first_source = source
        elif source != first_source:
            raise ValueError(
                f"All documents must have the same source. Found '{first_source}' and '{source}'."
            )

    if vector_store is None:
        vector_store = get_vector_store()

    # Deduplicate input documents by generated ID
    seen_ids = set()
    unique_docs = []
    for doc in documents:
        doc_id = generate_document_id(doc)
        if doc_id not in seen_ids:
            seen_ids.add(doc_id)
            unique_docs.append((doc_id, doc))

    new_ids_set = seen_ids

    # Query all stored document metadatas
    try:
        res = vector_store.get(include=["metadatas"])
    except Exception as e:
        raise RuntimeError(f"Database error during document synchronization fetch: {e}")

    existing_ids = res.get("ids", [])
    existing_metadatas = res.get("metadatas") or []

    # Get IDs belonging to the same source in the database
    stored_source_ids = []
    for doc_id, meta in zip(existing_ids, existing_metadatas):
        if meta and meta.get("source") == first_source:
            stored_source_ids.append(doc_id)
    stored_source_ids_set = set(stored_source_ids)

    # Compute changes
    missing_ids = [doc_id for doc_id, _ in unique_docs if doc_id not in stored_source_ids_set]
    missing_docs = [doc for doc_id, doc in unique_docs if doc_id not in stored_source_ids_set]
    
    stale_ids = [doc_id for doc_id in stored_source_ids if doc_id not in new_ids_set]
    
    unchanged_ids = [doc_id for doc_id in stored_source_ids if doc_id in new_ids_set]

    # Add missing documents first
    if missing_docs:
        try:
            vector_store.add_documents(missing_docs, ids=missing_ids)
        except Exception as e:
            raise RuntimeError(f"Failed to add new documents during synchronization: {e}")

    # Delete stale document IDs next
    if stale_ids:
        try:
            vector_store.delete(ids=stale_ids)
        except Exception as e:
            raise RuntimeError(f"Failed to delete stale documents during synchronization: {e}")

    return DocumentSyncResult(
        added_count=len(missing_ids),
        deleted_count=len(stale_ids),
        unchanged_count=len(unchanged_ids),
    )
