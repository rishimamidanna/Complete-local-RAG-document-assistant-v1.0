import pytest
from pathlib import Path
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.ingestion.pipeline import ingest_document, IngestionResult

from app.retrieval.vector_store import DocumentSyncResult

def test_loader_receives_provided_file_path(monkeypatch):
    """1. Loader receives the provided file path."""
    mock_load = MagicMock(return_value=[])
    mock_chunk = MagicMock(return_value=[])
    mock_sync = MagicMock(return_value=DocumentSyncResult(added_count=0, deleted_count=0, unchanged_count=0))
    
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync)
    
    ingest_document("test_file.txt")
    
    mock_load.assert_called_once_with(Path("test_file.txt"))

def test_loaded_docs_passed_unchanged_to_chunk_documents(monkeypatch):
    """2. Loaded Documents are passed unchanged to chunk_documents."""
    expected_docs = [Document(page_content="doc1"), Document(page_content="doc2")]
    mock_load = MagicMock(return_value=expected_docs)
    mock_chunk = MagicMock(return_value=[])
    mock_sync = MagicMock(return_value=DocumentSyncResult(added_count=0, deleted_count=0, unchanged_count=0))
    
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync)
    
    ingest_document("test_file.txt")
    
    mock_chunk.assert_called_once_with(expected_docs)

def test_chunks_passed_unchanged_to_store_documents(monkeypatch):
    """3. Chunks are passed unchanged to store_documents."""
    expected_chunks = [Document(page_content="chunk1", metadata={"source": "test"}), Document(page_content="chunk2", metadata={"source": "test"})]
    mock_load = MagicMock(return_value=[])
    mock_chunk = MagicMock(return_value=expected_chunks)
    mock_sync = MagicMock(return_value=DocumentSyncResult(added_count=2, deleted_count=0, unchanged_count=0))
    
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync)
    
    ingest_document("test_file.txt")
    
    mock_sync.assert_called_once_with(expected_chunks)

def test_result_contains_correct_source_and_counts(monkeypatch):
    """4. Result contains the correct absolute source and counts."""
    docs = [Document(page_content="doc")]
    chunks = [Document(page_content="chunk1", metadata={"source": "test"}), Document(page_content="chunk2", metadata={"source": "test"})]
    
    mock_load = MagicMock(return_value=docs)
    mock_chunk = MagicMock(return_value=chunks)
    mock_sync = MagicMock(return_value=DocumentSyncResult(added_count=2, deleted_count=1, unchanged_count=3))
    
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync)
    
    result = ingest_document("test_file.txt")
    
    assert isinstance(result, IngestionResult)
    assert result.source == str(Path("test_file.txt").resolve())
    assert result.documents_loaded == 1
    assert result.chunks_created == 2
    assert result.chunks_stored == 2

def test_exceptions_propagate(monkeypatch):
    """5. Exceptions from loader, chunker and storage propagate."""
    # 5a: Loader raises FileNotFoundError
    mock_load_fnf = MagicMock(side_effect=FileNotFoundError("file missing"))
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load_fnf)
    with pytest.raises(FileNotFoundError, match="file missing"):
        ingest_document("test_file.txt")
        
    # 5b: Chunker raises ValueError
    mock_load = MagicMock(return_value=[])
    mock_chunk_val = MagicMock(side_effect=ValueError("bad size"))
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk_val)
    with pytest.raises(ValueError, match="bad size"):
        ingest_document("test_file.txt")
        
    # 5c: Storage raises RuntimeError
    mock_chunk = MagicMock(return_value=[])
    mock_sync_run = MagicMock(side_effect=RuntimeError("db failed"))
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync_run)
    with pytest.raises(RuntimeError, match="db failed"):
        ingest_document("test_file.txt")
