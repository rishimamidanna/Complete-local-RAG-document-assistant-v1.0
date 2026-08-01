import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.retrieval.vector_store import get_vector_store, generate_document_id, store_documents

def test_vector_store_receives_config(monkeypatch):
    """1. Vector store receives the configured collection, embedding model and persistence path."""
    mock_embeddings = MagicMock()
    monkeypatch.setattr("app.retrieval.vector_store.get_embedding_model", lambda: mock_embeddings)
    
    mock_chroma_class = MagicMock()
    monkeypatch.setattr("app.retrieval.vector_store.Chroma", mock_chroma_class)
    
    from app.config import CHROMA_COLLECTION_NAME, VECTOR_DB_DIRECTORY
    
    get_vector_store()
    
    mock_chroma_class.assert_called_once_with(
        collection_name=CHROMA_COLLECTION_NAME,
        embedding_function=mock_embeddings,
        persist_directory=str(VECTOR_DB_DIRECTORY)
    )

def test_identical_documents_generate_same_id():
    """2. Identical Documents generate the same ID."""
    doc1 = Document(page_content="test content A", metadata={"source": "doc.txt", "page_number": 2, "start_index": 10})
    doc2 = Document(page_content="test content A", metadata={"source": "doc.txt", "page_number": 2, "start_index": 10})
    
    assert generate_document_id(doc1) == generate_document_id(doc2)

def test_changed_content_generates_different_id():
    """3. Changed content generates a different ID."""
    doc1 = Document(page_content="test content A", metadata={"source": "doc.txt", "page_number": 2, "start_index": 10})
    doc2 = Document(page_content="test content B", metadata={"source": "doc.txt", "page_number": 2, "start_index": 10})
    doc3 = Document(page_content="test content A", metadata={"source": "doc2.txt", "page_number": 2, "start_index": 10})
    doc4 = Document(page_content="test content A", metadata={"source": "doc.txt", "page_number": 3, "start_index": 10})
    doc5 = Document(page_content="test content A", metadata={"source": "doc.txt", "page_number": 2, "start_index": 15})
    
    id1 = generate_document_id(doc1)
    id2 = generate_document_id(doc2)
    id3 = generate_document_id(doc3)
    id4 = generate_document_id(doc4)
    id5 = generate_document_id(doc5)
    
    assert id1 != id2
    assert id1 != id3
    assert id1 != id4
    assert id1 != id5

def test_new_documents_added_with_ids(monkeypatch):
    """4. New Documents are added with deterministic IDs and metadata preserved."""
    mock_vector_store = MagicMock()
    mock_vector_store.get_by_ids.return_value = []
    
    doc1 = Document(page_content="Content 1", metadata={"source": "doc1.txt", "filename": "doc1.txt"})
    doc2 = Document(page_content="Content 2", metadata={"source": "doc2.txt", "filename": "doc2.txt"})
    
    expected_id1 = generate_document_id(doc1)
    expected_id2 = generate_document_id(doc2)
    
    result = store_documents([doc1, doc2], vector_store=mock_vector_store)
    
    assert result == 2
    mock_vector_store.get_by_ids.assert_called_once_with([expected_id1, expected_id2])
    mock_vector_store.add_documents.assert_called_once_with(
        [doc1, doc2],
        ids=[expected_id1, expected_id2]
    )

def test_empty_input_raises_value_error_and_duplicates_ignored(monkeypatch):
    """5. Empty input raises ValueError and existing IDs are not added again."""
    mock_vector_store = MagicMock()
    
    # Empty documents list raises ValueError
    with pytest.raises(ValueError, match="documents list cannot be empty"):
        store_documents([], vector_store=mock_vector_store)
        
    # Document with empty page_content raises ValueError
    bad_doc = Document(page_content="", metadata={})
    with pytest.raises(ValueError, match="empty page content"):
        store_documents([bad_doc], vector_store=mock_vector_store)
        
    # Verify duplicates ignoring logic
    doc_existing = Document(page_content="Existing Content", metadata={"source": "ex.txt"})
    doc_new = Document(page_content="New Content", metadata={"source": "new.txt"})
    
    existing_id = generate_document_id(doc_existing)
    new_id = generate_document_id(doc_new)
    
    mock_retrieved_doc = Document(page_content="Existing Content", metadata={"source": "ex.txt"}, id=existing_id)
    mock_vector_store.get_by_ids.return_value = [mock_retrieved_doc]
    
    result = store_documents([doc_existing, doc_new], vector_store=mock_vector_store)
    
    assert result == 1
    mock_vector_store.get_by_ids.assert_called_with([existing_id, new_id])
    mock_vector_store.add_documents.assert_called_once_with([doc_new], ids=[new_id])
