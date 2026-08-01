from dataclasses import dataclass
from pathlib import Path
from app.ingestion.loader import load_document
from app.ingestion.chunker import chunk_documents
from app.retrieval.vector_store import synchronize_documents

@dataclass(frozen=True)
class IngestionResult:
    """Dataclass holding the statistics of the ingestion run."""
    source: str
    documents_loaded: int
    chunks_created: int
    chunks_stored: int

def ingest_document(
    file_path: str | Path,
) -> IngestionResult:
    """
    Orchestrates loading, chunking, and storing of a document file.

    Args:
        file_path: Path to the document file.

    Returns:
        IngestionResult: The counts of documents, chunks and stored records.
    """
    path = Path(file_path)
    
    # 1. Load document (performs file validation internally)
    docs = load_document(path)
    
    # 2. Chunk documents
    chunks = chunk_documents(docs)
    
    # 3. Synchronize chunks in vector database
    sync_result = synchronize_documents(chunks)
    
    # Absolute resolved file path for the source
    resolved_path = path.resolve()
    
    return IngestionResult(
        source=str(resolved_path),
        documents_loaded=len(docs),
        chunks_created=len(chunks),
        chunks_stored=sync_result.added_count,
    )
