import pytest
from unittest.mock import MagicMock
from app.retrieval.document_manager import StoredDocument
from app.ui.streamlit_app import (
    format_document_label,
    process_document_deletion,
    render_document_management,
)

def test_format_document_label():
    """1. Label contains filename, type and correct singular/plural count."""
    # Singular count
    doc1 = StoredDocument(source="/path/to/a.txt", filename="a.txt", file_type="txt", chunk_count=1)
    assert format_document_label(doc1) == "a.txt — txt — 1 chunk"

    # Plural count
    doc2 = StoredDocument(source="/path/to/b.docx", filename="b.docx", file_type="docx", chunk_count=12)
    assert format_document_label(doc2) == "b.docx — docx — 12 chunks"

def test_process_document_deletion_forwards_args(monkeypatch):
    """2. process_document_deletion forwards source and returns count."""
    mock_delete = MagicMock(return_value=5)
    monkeypatch.setattr("app.ui.streamlit_app.delete_stored_document", mock_delete)

    res = process_document_deletion("/path/to/delete.pdf")
    assert res == 5
    mock_delete.assert_called_once_with("/path/to/delete.pdf")

def test_empty_document_list_displays_info(monkeypatch):
    """3. Empty document list displays an informational message."""
    mock_st = MagicMock()
    mock_st.session_state = {}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)
    monkeypatch.setattr("app.ui.streamlit_app.list_stored_documents", lambda: [])

    render_document_management()

    mock_st.info.assert_called_once()
    mock_st.selectbox.assert_not_called()

def test_stored_documents_appear_in_selector(monkeypatch):
    """4. Stored documents appear in the selector with their details."""
    mock_st = MagicMock()
    mock_st.session_state = {}
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)

    doc = StoredDocument(source="/path/to/doc.pdf", filename="doc.pdf", file_type="pdf", chunk_count=4)
    monkeypatch.setattr("app.ui.streamlit_app.list_stored_documents", lambda: [doc])
    mock_st.selectbox.return_value = doc

    render_document_management()

    mock_st.selectbox.assert_called_once()
    mock_st.write.assert_any_call("**Filename:** doc.pdf")
    mock_st.write.assert_any_call("**File Type:** pdf")
    mock_st.write.assert_any_call("**Chunk Count:** 4")
    mock_st.write.assert_any_call("**Source:** /path/to/doc.pdf")

def test_confirmed_deletion_success_and_zero_deleted(monkeypatch):
    """5. Confirmed deletion stores the notice and triggers rerun; zero deletions display a warning."""
    # 5a: Confirmed deletion with >0 deleted chunks stores notice and reruns
    mock_st = MagicMock()
    mock_st.session_state = {}
    mock_st.checkbox.return_value = True
    mock_st.button.return_value = True

    doc = StoredDocument(source="/path/to/doc.pdf", filename="doc.pdf", file_type="pdf", chunk_count=4)
    monkeypatch.setattr("app.ui.streamlit_app.list_stored_documents", lambda: [doc])
    mock_st.selectbox.return_value = doc

    monkeypatch.setattr("app.ui.streamlit_app.process_document_deletion", lambda s: 4)
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st)

    render_document_management()

    assert mock_st.session_state["document_delete_notice"] == "Successfully deleted doc.pdf (4 chunks)."
    mock_st.rerun.assert_called_once()

    # 5b: Deletion returning 0 chunks displays a warning
    mock_st_zero = MagicMock()
    mock_st_zero.session_state = {}
    mock_st_zero.checkbox.return_value = True
    mock_st_zero.button.return_value = True
    mock_st_zero.selectbox.return_value = doc

    monkeypatch.setattr("app.ui.streamlit_app.process_document_deletion", lambda s: 0)
    monkeypatch.setattr("app.ui.streamlit_app.st", mock_st_zero)

    render_document_management()

    assert "document_delete_notice" not in mock_st_zero.session_state
    mock_st_zero.warning.assert_called_once()
    mock_st_zero.rerun.assert_not_called()
