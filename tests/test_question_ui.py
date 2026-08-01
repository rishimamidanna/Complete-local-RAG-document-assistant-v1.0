import pytest
from unittest.mock import MagicMock
from langchain_core.documents import Document
from app.rag_pipeline import RAGResponse
from app.ui.streamlit_app import process_question, render_sources

def test_process_question_forwards_arguments(monkeypatch):
    """1. process_question passes question and top_k to answer_question."""
    mock_answer = MagicMock()
    monkeypatch.setattr("app.ui.streamlit_app.answer_question", mock_answer)
    
    process_question("What is RAG?", top_k=5)
    
    mock_answer.assert_called_once_with("What is RAG?", top_k=5)

def test_process_question_returns_same_response(monkeypatch):
    """2. process_question returns the same RAGResponse."""
    expected_response = RAGResponse(answer="RAG is retrieval-based.", sources=[])
    monkeypatch.setattr("app.ui.streamlit_app.answer_question", lambda q, top_k: expected_response)
    
    result = process_question("dummy query")
    
    assert result is expected_response

def test_render_sources_displays_details(monkeypatch):
    """3. render_sources displays filename, score, content and metadata."""
    mock_st = MagicMock()
    mock_expander_instance = MagicMock()
    mock_st.expander.return_value = mock_expander_instance
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    doc = Document(
        page_content="RAG retrieves relevant document chunks before answering.",
        metadata={
            "filename": "guide.pdf",
            "page_number": 2,
            "chunk_number": 5
        }
    )
    
    render_sources([(doc, 0.9876)])
    
    # Verify title and content
    mock_st.expander.assert_called_once_with("Source 1 — guide.pdf")
    mock_st.write.assert_any_call("Relevance Score: 0.9876")
    mock_st.write.assert_any_call("Page: 2")
    mock_st.write.assert_any_call("Chunk: 5")
    mock_st.write.assert_any_call("RAG retrieves relevant document chunks before answering.")

def test_render_sources_missing_metadata_handled_safely(monkeypatch):
    """4. Missing filename/page/chunk metadata is handled safely."""
    mock_st = MagicMock()
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    doc = Document(page_content="No metadata here.", metadata={})
    
    render_sources([(doc, 0.85)])
    
    # Expander title defaults to "Unknown file"
    mock_st.expander.assert_called_once_with("Source 1 — Unknown file")
    
    # Relevance score and page content displayed
    mock_st.write.assert_any_call("Relevance Score: 0.8500")
    mock_st.write.assert_any_call("No metadata here.")
    
    # Page and Chunk numbers should not be displayed/written
    for call_args in mock_st.write.call_args_list:
        arg = call_args[0][0]
        assert "Page:" not in arg
        assert "Chunk:" not in arg

def test_render_sources_empty_displays_info(monkeypatch):
    """5. Empty source list displays an informational message."""
    mock_st = MagicMock()
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    render_sources([])
    
    mock_st.info.assert_called_once()
    mock_st.expander.assert_not_called()
