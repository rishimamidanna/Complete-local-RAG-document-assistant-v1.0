from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from langchain_chroma import Chroma
from app.retrieval.vector_store import get_vector_store

@dataclass(frozen=True)
class StoredDocument:
    """Dataclass holding high-level information for a stored document."""
    source: str
    filename: str
    file_type: str
    chunk_count: int

def list_stored_documents(
    vector_store: Chroma | None = None,
) -> list[StoredDocument]:
    """
    Retrieves and summarizes all unique stored documents in the vector database.

    Args:
        vector_store: Optional Chroma vector store instance.

    Returns:
        list[StoredDocument]: Summarized unique documents sorted alphabetically by filename.

    Raises:
        RuntimeError: If retrieving documents from the database fails.
    """
    if vector_store is None:
        vector_store = get_vector_store()

    try:
        res = vector_store.get(include=["metadatas"])
    except Exception as e:
        raise RuntimeError(f"Database error during document listing: {e}")

    metadatas = res.get("metadatas")
    if not metadatas:
        return []

    # Group by source
    groups = defaultdict(lambda: {"filename": None, "file_type": None, "chunk_count": 0})
    for meta in metadatas:
        if not meta:
            continue
        source = meta.get("source")
        if not source or not isinstance(source, str) or source.strip() == "":
            continue

        group = groups[source]
        group["chunk_count"] += 1

        # Retrieve filename from metadata, fallback to Path(source).name
        filename = meta.get("filename")
        if filename:
            group["filename"] = filename
        elif not group["filename"]:
            group["filename"] = Path(source).name

        # Retrieve file_type from metadata, fallback to "unknown"
        file_type = meta.get("file_type")
        if file_type:
            group["file_type"] = file_type
        elif not group["file_type"]:
            group["file_type"] = "unknown"

    stored_docs = []
    for source, info in groups.items():
        stored_docs.append(
            StoredDocument(
                source=source,
                filename=info["filename"],
                file_type=info["file_type"],
                chunk_count=info["chunk_count"],
            )
        )

    # Sort results case-insensitively by filename
    stored_docs.sort(key=lambda doc: doc.filename.lower())
    return stored_docs

def delete_stored_document(
    source: str,
    vector_store: Chroma | None = None,
) -> int:
    """
    Deletes all document chunks belonging to a specific source path from the vector store.

    Args:
        source: The document source string.
        vector_store: Optional Chroma vector store instance.

    Returns:
        int: The number of deleted document chunks.

    Raises:
        ValueError: If the source string is empty or invalid.
        RuntimeError: If retrieving or deleting from the database fails.
    """
    if not source or not isinstance(source, str):
        raise ValueError("Source must be a non-empty string.")

    cleaned_source = source.strip()
    if not cleaned_source:
        raise ValueError("Source cannot be empty or only whitespace.")

    if vector_store is None:
        vector_store = get_vector_store()

    try:
        res = vector_store.get(include=["metadatas"])
    except Exception as e:
        raise RuntimeError(f"Database error during document retrieval for deletion: {e}")

    ids = res.get("ids", [])
    metadatas = res.get("metadatas") or []

    matching_ids = []
    for doc_id, meta in zip(ids, metadatas):
        if meta and meta.get("source") == cleaned_source:
            matching_ids.append(doc_id)

    if not matching_ids:
        return 0

    try:
        vector_store.delete(ids=matching_ids)
    except Exception as e:
        raise RuntimeError(f"Database error during document deletion: {e}")

    return len(matching_ids)
