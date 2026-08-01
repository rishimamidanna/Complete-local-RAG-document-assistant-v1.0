import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.rag_pipeline import answer_question, RAGResponse

def test_question_stripped_before_search(monkeypatch):
    """1. Question is stripped before semantic search."""
    mock_search = MagicMock(return_value=[])
    mock_build = MagicMock()
    mock_generate = MagicMock(return_value="Answer")
    
    monkeypatch.setattr("app.rag_pipeline.search_documents", mock_search)
    monkeypatch.setattr("app.rag_pipeline.build_rag_prompt", mock_build)
    monkeypatch.setattr("app.rag_pipeline.generate_answer", mock_generate)
    
    answer_question("  stripped query  ")
    
    mock_search.assert_called_once_with("stripped query", top_k=4)

def test_top_k_passed_correctly_to_search(monkeypatch):
    """2. top_k is passed correctly to semantic search."""
    mock_search = MagicMock(return_value=[])
    mock_build = MagicMock()
    mock_generate = MagicMock(return_value="Answer")
    
    monkeypatch.setattr("app.rag_pipeline.search_documents", mock_search)
    monkeypatch.setattr("app.rag_pipeline.build_rag_prompt", mock_build)
    monkeypatch.setattr("app.rag_pipeline.generate_answer", mock_generate)
    
    answer_question("query", top_k=7)
    
    mock_search.assert_called_once_with("query", top_k=7)

def test_search_results_passed_unchanged_to_prompt_builder(monkeypatch):
    """3. Search results are passed unchanged to the prompt builder."""
    expected_sources = [(Document(page_content="grounded fact"), 0.95)]
    mock_search = MagicMock(return_value=expected_sources)
    mock_build = MagicMock()
    mock_generate = MagicMock(return_value="Answer")
    
    monkeypatch.setattr("app.rag_pipeline.search_documents", mock_search)
    monkeypatch.setattr("app.rag_pipeline.build_rag_prompt", mock_build)
    monkeypatch.setattr("app.rag_pipeline.generate_answer", mock_generate)
    
    answer_question("query")
    
    mock_build.assert_called_once_with("query", expected_sources)

def test_prompt_passed_to_generate_answer_and_response_fields(monkeypatch):
    """4. Generated prompt is passed to generate_answer and the response contains answer and sources."""
    mock_sources = [(Document(page_content="doc content"), 0.92)]
    mock_search = MagicMock(return_value=mock_sources)
    mock_prompt = MagicMock()
    mock_build = MagicMock(return_value=mock_prompt)
    mock_generate = MagicMock(return_value="Cleaned response content")
    
    monkeypatch.setattr("app.rag_pipeline.search_documents", mock_search)
    monkeypatch.setattr("app.rag_pipeline.build_rag_prompt", mock_build)
    monkeypatch.setattr("app.rag_pipeline.generate_answer", mock_generate)
    
    result = answer_question("query")
    
    mock_generate.assert_called_once_with(mock_prompt)
    assert isinstance(result, RAGResponse)
    assert result.answer == "Cleaned response content"
    assert result.sources == mock_sources

def test_empty_question_and_invalid_top_k_raise_value_error():
    """5. Empty question and invalid top_k raise ValueError."""
    # Empty question
    with pytest.raises(ValueError, match="Question cannot be empty"):
        answer_question("")
        
    # Whitespace-only question
    with pytest.raises(ValueError, match="Question cannot be empty or contain only whitespace"):
        answer_question("   ")
        
    # top_k <= 0
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        answer_question("query", top_k=0)
        
    with pytest.raises(ValueError, match="top_k must be greater than 0"):
        answer_question("query", top_k=-3)
