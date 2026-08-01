import pytest
from unittest.mock import MagicMock
from app.retrieval.document_manager import StoredDocument, list_stored_documents, delete_stored_document

def test_chunks_grouped_and_counted():
    """1. Chunks with the same source are grouped and counted."""
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"source": "/path/to/a.txt", "filename": "a.txt", "file_type": "txt"},
            {"source": "/path/to/a.txt", "filename": "a.txt", "file_type": "txt"},
            {"source": "/path/to/b.txt", "filename": "b.txt", "file_type": "txt"},
        ]
    }
    
    results = list_stored_documents(vector_store=mock_vs)
    
    assert len(results) == 2
    assert results[0].source == "/path/to/a.txt"
    assert results[0].chunk_count == 2
    assert results[1].source == "/path/to/b.txt"
    assert results[1].chunk_count == 1

def test_multiple_documents_returned_alphabetically():
    """2. Multiple documents are returned alphabetically."""
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"source": "/path/to/c.txt", "filename": "c.txt", "file_type": "txt"},
            {"source": "/path/to/a.txt", "filename": "A.txt", "file_type": "txt"},
            {"source": "/path/to/b.txt", "filename": "b.txt", "file_type": "txt"},
        ]
    }
    
    results = list_stored_documents(vector_store=mock_vs)
    
    assert len(results) == 3
    assert results[0].filename == "A.txt"
    assert results[1].filename == "b.txt"
    assert results[2].filename == "c.txt"

def test_missing_metadata_defaults():
    """3. Missing filename and file_type metadata use safe defaults."""
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "metadatas": [
            {"source": "/path/to/doc.pdf"},  # filename and file_type missing
        ]
    }
    
    results = list_stored_documents(vector_store=mock_vs)
    
    assert len(results) == 1
    assert results[0].filename == "doc.pdf"
    assert results[0].file_type == "unknown"

def test_deletion_removes_matching_ids():
    """4. Deletion removes only ids matching the requested source."""
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "ids": ["id1", "id2", "id3"],
        "metadatas": [
            {"source": "/path/to/a.txt"},
            {"source": "/path/to/b.txt"},
            {"source": "/path/to/a.txt"},
        ]
    }
    
    deleted = delete_stored_document("/path/to/a.txt", vector_store=mock_vs)
    
    assert deleted == 2
    mock_vs.delete.assert_called_once_with(ids=["id1", "id3"])

def test_invalid_and_missing_sources():
    """5. Empty source raises ValueError; missing source returns 0."""
    mock_vs = MagicMock()
    mock_vs.get.return_value = {
        "ids": ["id1"],
        "metadatas": [{"source": "/path/to/a.txt"}]
    }
    
    # Empty or whitespace-only source raises ValueError
    with pytest.raises(ValueError):
        delete_stored_document("", vector_store=mock_vs)
        
    with pytest.raises(ValueError):
        delete_stored_document("   ", vector_store=mock_vs)
        
    # Unmatched/missing source returns 0 and does not trigger delete
    deleted = delete_stored_document("/path/to/unknown.txt", vector_store=mock_vs)
    assert deleted == 0
    mock_vs.delete.assert_not_called()
