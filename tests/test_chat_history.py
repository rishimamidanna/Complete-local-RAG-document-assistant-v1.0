import pytest
from unittest.mock import MagicMock, call
from langchain_core.documents import Document
from app.ui.streamlit_app import ChatEntry, get_chat_history, add_chat_entry, render_chat_history, clear_chat_history

def test_chat_history_initialization(monkeypatch):
    """1. Missing history is initialized without overwriting existing history."""
    mock_st = MagicMock()
    mock_st.session_state = {}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    # Missing session state -> initializes to []
    history1 = get_chat_history()
    assert history1 == []
    assert mock_st.session_state["chat_history"] == []
    
    # Existing session state -> remains unmodified
    existing_entry = ChatEntry(role="user", content="hello")
    mock_st.session_state["chat_history"] = [existing_entry]
    history2 = get_chat_history()
    assert history2 == [existing_entry]

def test_user_entries_appended_correctly(monkeypatch):
    """2. User entries are appended correctly."""
    mock_st = MagicMock()
    mock_st.session_state = {"chat_history": []}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    entry = add_chat_entry("user", "  What is RAG?  ")
    
    assert isinstance(entry, ChatEntry)
    assert entry.role == "user"
    assert entry.content == "What is RAG?"
    assert entry.sources == ()
    
    history = mock_st.session_state["chat_history"]
    assert len(history) == 1
    assert history[0] is entry
    
    # Empty messages should raise ValueError
    with pytest.raises(ValueError):
        add_chat_entry("user", "   ")

def test_assistant_entries_preserve_sources(monkeypatch):
    """3. Assistant entries preserve sources unchanged."""
    mock_st = MagicMock()
    mock_st.session_state = {"chat_history": []}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    mock_sources = [(Document(page_content="retrieved evidence", metadata={"filename": "doc.pdf"}), 0.95)]
    entry = add_chat_entry("assistant", "The answer text.", sources=mock_sources)
    
    assert entry.role == "assistant"
    assert entry.content == "The answer text."
    assert entry.sources == tuple(mock_sources)
    assert entry.sources[0][0].page_content == "retrieved evidence"
    assert entry.sources[0][1] == 0.95

def test_history_renders_chronologically(monkeypatch):
    """4. History renders in chronological order with assistant sources."""
    mock_st = MagicMock()
    mock_expander = MagicMock()
    mock_st.expander.return_value = mock_expander
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    doc = Document(page_content="doc source text", metadata={"filename": "doc.pdf"})
    history = [
        ChatEntry(role="user", content="Question 1"),
        ChatEntry(role="assistant", content="Answer 1", sources=((doc, 0.99),))
    ]
    
    render_chat_history(history)
    
    # Assert messages rendered chronologically
    assert mock_st.chat_message.call_args_list == [call("user"), call("assistant")]
    
    # Verify contents and sources displayed
    mock_st.write.assert_any_call("Question 1")
    mock_st.write.assert_any_call("Answer 1")
    mock_st.subheader.assert_called_once_with("Retrieved Sources")
    mock_st.expander.assert_called_once_with("Source 1 — doc.pdf")
    mock_st.write.assert_any_call("Relevance Score: 0.9900")
    mock_st.write.assert_any_call("doc source text")

def test_clear_chat_history(monkeypatch):
    """5. Clear chat replaces history with an empty list."""
    mock_st = MagicMock()
    mock_st.session_state = {"chat_history": ["entry1", "entry2"]}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    
    clear_chat_history()
    
    assert mock_st.session_state["chat_history"] == []
