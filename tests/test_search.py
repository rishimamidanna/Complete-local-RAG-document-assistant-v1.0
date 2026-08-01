import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.retrieval.search import search_documents

def test_valid_query_and_top_k_passed_to_chroma(monkeypatch):
    """1. Valid query and top_k are passed to Chroma."""
    mock_vector_store = MagicMock()
    mock_vector_store.similarity_search_with_relevance_scores.return_value = []
    
    search_documents("  valid query  ", top_k=5, vector_store=mock_vector_store)
    
    mock_vector_store.similarity_search_with_relevance_scores.assert_called_once_with(
        "valid query",
        k=5
    )

def test_results_and_scores_returned_without_modification():
    """2. Results and scores are returned without modification."""
    mock_vector_store = MagicMock()
    expected_results = [
        (Document(page_content="doc1", metadata={"source": "doc1.txt"}), 0.95),
        (Document(page_content="doc2", metadata={"source": "doc2.txt"}), 0.85)
    ]
    mock_vector_store.similarity_search_with_relevance_scores.return_value = expected_results
    
    results = search_documents("some query", top_k=2, vector_store=mock_vector_store)
    
    assert results == expected_results

def test_empty_or_whitespace_query_raises_value_error():
    """3. Empty or whitespace-only query raises ValueError."""
    with pytest.raises(ValueError, match="Query string cannot be empty"):
        search_documents("")
        
    with pytest.raises(ValueError, match="Query string cannot be empty or contain only whitespace"):
        search_documents("   ")

def test_top_k_invalid_raises_value_error():
    """4. top_k <= 0 raises ValueError."""
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        search_documents("query", top_k=0)
        
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        search_documents("query", top_k=-2)

def test_default_vector_store_used_when_none_supplied(monkeypatch):
    """5. The default vector store is used when none is supplied."""
    mock_vector_store = MagicMock()
    mock_vector_store.similarity_search_with_relevance_scores.return_value = []
    
    monkeypatch.setattr("app.retrieval.search.get_vector_store", lambda: mock_vector_store)
    
    search_documents("query")
    
    mock_vector_store.similarity_search_with_relevance_scores.assert_called_once()
