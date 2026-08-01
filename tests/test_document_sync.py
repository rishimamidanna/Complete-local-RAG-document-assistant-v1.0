import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.retrieval.vector_store import generate_document_id, synchronize_documents, DocumentSyncResult

def test_identical_chunks_zero_changes():
    """1. Identical chunks produce zero additions/deletions."""
    doc = Document(page_content="exact text", metadata={"source": "/path/to/doc.txt"})
    doc_id = generate_document_id(doc)
    
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "ids": [doc_id],
        "metadatas": [{"source": "/path/to/doc.txt"}]
    }
    
    res = synchronize_documents([doc], vector_store=mock_vs)
    
    assert res.added_count == 0
    assert res.deleted_count == 0
    assert res.unchanged_count == 1
    
    mock_vs.add_documents.assert_not_called()
    mock_vs.delete.assert_not_called()

def test_changed_chunks_sync():
    """2. Changed chunks are added and stale chunks deleted."""
    old_doc = Document(page_content="old text", metadata={"source": "/path/to/doc.txt"})
    old_id = generate_document_id(old_doc)
    
    new_doc = Document(page_content="new text", metadata={"source": "/path/to/doc.txt"})
    new_id = generate_document_id(new_doc)
    
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "ids": [old_id],
        "metadatas": [{"source": "/path/to/doc.txt"}]
    }
    
    res = synchronize_documents([new_doc], vector_store=mock_vs)
    
    assert res.added_count == 1
    assert res.deleted_count == 1
    assert res.unchanged_count == 0
    
    mock_vs.add_documents.assert_called_once_with([new_doc], ids=[new_id])
    mock_vs.delete.assert_called_once_with(ids=[old_id])

def test_other_sources_untouched():
    """3. Records belonging to other sources are untouched."""
    doc_a = Document(page_content="text A", metadata={"source": "/path/to/a.txt"})
    doc_a_id = generate_document_id(doc_a)
    
    stored_b_id = "some_b_hash_id"
    
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "ids": [stored_b_id],
        "metadatas": [{"source": "/path/to/b.txt"}]
    }
    
    res = synchronize_documents([doc_a], vector_store=mock_vs)
    
    assert res.added_count == 1
    assert res.deleted_count == 0
    assert res.unchanged_count == 0
    
    mock_vs.add_documents.assert_called_once_with([doc_a], ids=[doc_a_id])
    mock_vs.delete.assert_not_called()

def test_validation_errors():
    """4. Empty input, missing source and multiple sources raise ValueError."""
    # Empty list
    with pytest.raises(ValueError, match="cannot be empty"):
        synchronize_documents([])
        
    # Missing source metadata
    with pytest.raises(ValueError, match="missing a non-empty source"):
        synchronize_documents([Document(page_content="text", metadata={})])
        
    # Multiple sources
    doc1 = Document(page_content="text 1", metadata={"source": "a.txt"})
    doc2 = Document(page_content="text 2", metadata={"source": "b.txt"})
    with pytest.raises(ValueError, match="same source"):
        synchronize_documents([doc1, doc2])
        
    # Empty/whitespace content
    with pytest.raises(ValueError, match="empty page content"):
        synchronize_documents([Document(page_content="   ", metadata={"source": "a.txt"})])

def test_ingest_document_uses_sync_and_reports_added_count(monkeypatch):
    """5. ingest_document uses synchronization and reports added_count."""
    from app.ingestion.pipeline import ingest_document
    
    mock_load = MagicMock(return_value=[Document(page_content="doc")])
    mock_chunk = MagicMock(return_value=[Document(page_content="chunk", metadata={"source": "doc.txt"})])
    mock_sync = MagicMock(return_value=DocumentSyncResult(added_count=3, deleted_count=2, unchanged_count=1))
    
    monkeypatch.setattr("app.ingestion.pipeline.load_document", mock_load)
    monkeypatch.setattr("app.ingestion.pipeline.chunk_documents", mock_chunk)
    monkeypatch.setattr("app.ingestion.pipeline.synchronize_documents", mock_sync)
    
    result = ingest_document("doc.txt")
    
    assert result.chunks_stored == 3
    mock_sync.assert_called_once_with(mock_chunk.return_value)
