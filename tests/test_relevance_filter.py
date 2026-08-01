import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.retrieval.search import filter_search_results, search_documents

def test_results_below_threshold_removed():
    """1. Results below the threshold are removed."""
    docs = [
        (Document(page_content="doc1"), 0.90),
        (Document(page_content="doc2"), 0.60),
        (Document(page_content="doc3"), 0.20),
    ]
    
    filtered = filter_search_results(docs, minimum_score=0.35)
    assert len(filtered) == 2
    assert filtered[0][1] == 0.90
    assert filtered[1][1] == 0.60

def test_score_equal_to_threshold_retained():
    """2. A score equal to the threshold is retained."""
    docs = [
        (Document(page_content="doc1"), 0.35),
        (Document(page_content="doc2"), 0.34),
    ]
    
    filtered = filter_search_results(docs, minimum_score=0.35)
    assert len(filtered) == 1
    assert filtered[0][1] == 0.35

def test_result_order_and_document_identity_preserved():
    """3. Result order and Document identity are preserved."""
    doc1 = Document(page_content="first")
    doc2 = Document(page_content="second")
    docs = [
        (doc1, 0.80),
        (doc2, 0.70),
    ]
    
    filtered = filter_search_results(docs, minimum_score=0.50)
    
    assert len(filtered) == 2
    assert filtered[0][0] is doc1
    assert filtered[0][1] == 0.80
    assert filtered[1][0] is doc2
    assert filtered[1][1] == 0.70

def test_invalid_thresholds_raise_value_error():
    """4. Invalid thresholds raise ValueError."""
    # Score below 0
    with pytest.raises(ValueError, match="minimum_score must be between 0 and 1"):
        filter_search_results([], minimum_score=-0.1)

    # Score above 1
    with pytest.raises(ValueError, match="minimum_score must be between 0 and 1"):
        filter_search_results([], minimum_score=1.01)

    # search_documents also validates threshold bounds
    with pytest.raises(ValueError, match="minimum_score must be between 0 and 1"):
        search_documents("query", minimum_score=-0.05)

    with pytest.raises(ValueError, match="minimum_score must be between 0 and 1"):
        search_documents("query", minimum_score=1.5)

def test_search_documents_filters_raw_chroma_results(monkeypatch):
    """5. search_documents filters raw Chroma results."""
    mock_vs = MagicMock()
    raw_docs = [
        (Document(page_content="good"), 0.85),
        (Document(page_content="borderline"), 0.35),
        (Document(page_content="bad"), 0.15),
    ]
    mock_vs.similarity_search_with_relevance_scores.return_value = raw_docs
    monkeypatch.setattr("app.retrieval.search.get_vector_store", lambda: mock_vs)

    results = search_documents("some query", minimum_score=0.35)

    assert len(results) == 2
    assert results[0][0].page_content == "good"
    assert results[0][1] == 0.85
    assert results[1][0].page_content == "borderline"
    assert results[1][1] == 0.35

    mock_vs.similarity_search_with_relevance_scores.assert_called_once_with(
        "some query",
        k=4
    )
