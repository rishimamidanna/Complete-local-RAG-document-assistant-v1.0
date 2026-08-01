import pytest
from pathlib import Path
from unittest.mock import MagicMock
from app.ui.streamlit_app import save_uploaded_file, process_uploaded_file

def test_uploaded_bytes_saved_in_upload_dir(tmp_path, monkeypatch):
    """1. Uploaded bytes are saved in UPLOAD_DIRECTORY."""
    monkeypatch.setattr("app.ui.streamlit_app.UPLOAD_DIRECTORY", tmp_path)
    
    mock_file = MagicMock()
    mock_file.name = "test_note.txt"
    mock_file.getbuffer.return_value = b"This is the file content bytes."
    
    saved_path = save_uploaded_file(mock_file)
    
    assert saved_path == (tmp_path / "test_note.txt").resolve()
    assert saved_path.exists()
    assert saved_path.read_bytes() == b"This is the file content bytes."

def test_directory_components_removed_from_filename(tmp_path, monkeypatch):
    """2. Directory components are removed from the filename."""
    monkeypatch.setattr("app.ui.streamlit_app.UPLOAD_DIRECTORY", tmp_path)
    
    mock_file = MagicMock()
    mock_file.name = "../../path/traversal/notes.docx"
    mock_file.getbuffer.return_value = b"test bytes"
    
    saved_path = save_uploaded_file(mock_file)
    
    assert saved_path.name == "notes.docx"
    assert saved_path.parent == tmp_path.resolve()

def test_unsupported_extensions_raise_value_error(tmp_path, monkeypatch):
    """3. Unsupported extensions raise ValueError."""
    monkeypatch.setattr("app.ui.streamlit_app.UPLOAD_DIRECTORY", tmp_path)
    
    mock_file = MagicMock()
    mock_file.name = "image.png"
    mock_file.getbuffer.return_value = b"png bytes"
    
    with pytest.raises(ValueError, match="Unsupported file extension"):
        save_uploaded_file(mock_file)
        
    # Check case-insensitivity: uppercase .PDF must be accepted
    mock_file.name = "document.PDF"
    mock_file.getbuffer.return_value = b"pdf bytes"
    saved_path = save_uploaded_file(mock_file)
    assert saved_path.name == "document.PDF"

def test_saved_path_passed_to_ingest_document_unchanged(monkeypatch):
    """4. Saved path is passed to ingest_document unchanged."""
    expected_path = Path("/absolute/path/uploads/document.pdf")
    mock_save = MagicMock(return_value=expected_path)
    mock_ingest = MagicMock()
    
    monkeypatch.setattr("app.ui.streamlit_app.save_uploaded_file", mock_save)
    monkeypatch.setattr("app.ui.streamlit_app.ingest_document", mock_ingest)
    
    mock_file = MagicMock()
    process_uploaded_file(mock_file)
    
    mock_save.assert_called_once_with(mock_file)
    mock_ingest.assert_called_once_with(expected_path)

def test_ingestion_result_returned_unchanged(monkeypatch):
    """5. IngestionResult is returned unchanged."""
    from app.ingestion.pipeline import IngestionResult
    
    expected_result = IngestionResult(
        source="/absolute/path/uploads/document.pdf",
        documents_loaded=1,
        chunks_created=5,
        chunks_stored=3
    )
    
    monkeypatch.setattr("app.ui.streamlit_app.save_uploaded_file", lambda f: Path("/absolute/path/uploads/document.pdf"))
    monkeypatch.setattr("app.ui.streamlit_app.ingest_document", lambda p: expected_result)
    
    mock_file = MagicMock()
    result = process_uploaded_file(mock_file)
    
    assert result is expected_result
