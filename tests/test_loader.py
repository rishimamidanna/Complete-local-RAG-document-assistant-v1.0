import pytest
from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfWriter
# pyrefly: ignore [missing-import]
from docx import Document as WordDocument
from app.ingestion.loader import load_document

# ================= TXT Loader Tests =================

def test_load_successful_txt(tmp_path):
    # Create a temporary sample.txt file
    sample_file = tmp_path / "sample.txt"
    content = "Hello, this is a test document content for Milestone 2."
    sample_file.write_text(content, encoding="utf-8")
    
    # Load the document
    docs = load_document(sample_file)
    
    # Verify results
    assert isinstance(docs, list)
    assert len(docs) == 1
    doc = docs[0]
    assert isinstance(doc, Document)
    assert doc.page_content == content
    assert doc.metadata["filename"] == "sample.txt"
    assert doc.metadata["source"] == str(sample_file.resolve())

def test_missing_file_raises_error():
    # Pass a path that does not exist
    non_existent_file = Path("non_existent_file_xyz_123.txt")
    with pytest.raises(FileNotFoundError):
        load_document(non_existent_file)

def test_empty_file_raises_error(tmp_path):
    # Create an empty file (0 bytes)
    empty_file = tmp_path / "empty.txt"
    empty_file.touch()
    
    with pytest.raises(ValueError):
        load_document(empty_file)

def test_unsupported_file_type_raises_error(tmp_path):
    # Create a file with unsupported extension (e.g. .xlsx)
    unsupported_file = tmp_path / "test.xlsx"
    unsupported_file.write_text("dummy content", encoding="utf-8")
    
    with pytest.raises(ValueError):
        load_document(unsupported_file)

def test_directory_as_file_path_raises_error(tmp_path):
    # Pass a directory path instead of a file
    with pytest.raises(ValueError):
        load_document(tmp_path)


# ================= PDF Loader Tests =================

def test_pdf_two_pages(tmp_path, monkeypatch):
    """1. Two-page PDF returns two Documents with correct metadata."""
    pdf_path = tmp_path / "test.pdf"
    pdf_path.write_bytes(b"%PDF-1.4 dummy pdf bytes")
    
    class DummyPage:
        def __init__(self, text):
            self.text = text
        def extract_text(self):
            return self.text
            
    class DummyReader:
        def __init__(self, path):
            self.is_encrypted = False
            self.pages = [DummyPage("Page 1 text content"), DummyPage("Page 2 text content")]
            
    monkeypatch.setattr("app.ingestion.loader.PdfReader", DummyReader)
    
    docs = load_document(pdf_path)
    assert isinstance(docs, list)
    assert len(docs) == 2
    
    # Check page 1
    assert docs[0].page_content == "Page 1 text content"
    assert docs[0].metadata["source"] == str(pdf_path.resolve())
    assert docs[0].metadata["filename"] == "test.pdf"
    assert docs[0].metadata["file_type"] == "pdf"
    assert docs[0].metadata["page_number"] == 1
    assert docs[0].metadata["total_pages"] == 2
    
    # Check page 2
    assert docs[1].page_content == "Page 2 text content"
    assert docs[1].metadata["source"] == str(pdf_path.resolve())
    assert docs[1].metadata["filename"] == "test.pdf"
    assert docs[1].metadata["file_type"] == "pdf"
    assert docs[1].metadata["page_number"] == 2
    assert docs[1].metadata["total_pages"] == 2

def test_pdf_uppercase_accepted(tmp_path, monkeypatch):
    """2. Uppercase .PDF is accepted."""
    pdf_path = tmp_path / "GUIDE.PDF"
    pdf_path.write_bytes(b"%PDF-1.4 dummy pdf bytes")
    
    class DummyPage:
        def extract_text(self):
            return "Sample text in uppercase PDF"
            
    class DummyReader:
        def __init__(self, path):
            self.is_encrypted = False
            self.pages = [DummyPage()]
            
    monkeypatch.setattr("app.ingestion.loader.PdfReader", DummyReader)
    
    docs = load_document(pdf_path)
    assert len(docs) == 1
    assert docs[0].page_content == "Sample text in uppercase PDF"
    assert docs[0].metadata["filename"] == "GUIDE.PDF"
    assert docs[0].metadata["file_type"] == "pdf"

def test_pdf_corrupt_raises_error(tmp_path):
    """3. Corrupt PDF raises ValueError."""
    corrupt_file = tmp_path / "corrupt.pdf"
    corrupt_file.write_bytes(b"corrupt bytes that do not represent a valid pdf structure")
    
    with pytest.raises(ValueError):
        load_document(corrupt_file)

def test_pdf_blank_raises_error(tmp_path):
    """4. Blank PDF raises ValueError."""
    blank_file = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    with open(blank_file, "wb") as f:
        writer.write(f)
        
    with pytest.raises(ValueError):
        load_document(blank_file)


# ================= DOCX Loader Tests =================

def test_docx_paragraphs_and_table_order(tmp_path):
    """1. DOCX containing paragraphs and a table loads in the correct order."""
    docx_path = tmp_path / "test.docx"
    doc = WordDocument()
    doc.add_paragraph("First paragraph content.")
    table = doc.add_table(rows=2, cols=2)
    table.rows[0].cells[0].text = "Cell A1"
    table.rows[0].cells[1].text = "Cell B1"
    table.rows[1].cells[0].text = "Cell A2"
    table.rows[1].cells[1].text = "Cell B2"
    doc.add_paragraph("Second paragraph content.")
    doc.save(docx_path)
    
    docs = load_document(docx_path)
    assert isinstance(docs, list)
    assert len(docs) == 1
    
    doc_obj = docs[0]
    assert isinstance(doc_obj, Document)
    
    expected_content = (
        "First paragraph content.\n"
        "Cell A1 | Cell B1\n"
        "Cell A2 | Cell B2\n"
        "Second paragraph content."
    )
    assert doc_obj.page_content == expected_content
    assert doc_obj.metadata["source"] == str(docx_path.resolve())
    assert doc_obj.metadata["filename"] == "test.docx"
    assert doc_obj.metadata["file_type"] == "docx"

def test_docx_uppercase_accepted(tmp_path):
    """2. Uppercase .DOCX is accepted."""
    docx_path = tmp_path / "REPORT.DOCX"
    doc = WordDocument()
    doc.add_paragraph("Uppercase DOCX content.")
    doc.save(docx_path)
    
    docs = load_document(docx_path)
    assert len(docs) == 1
    assert docs[0].page_content == "Uppercase DOCX content."
    assert docs[0].metadata["filename"] == "REPORT.DOCX"
    assert docs[0].metadata["file_type"] == "docx"

def test_docx_empty_raises_value_error(tmp_path):
    """3. Empty DOCX raises ValueError."""
    docx_path = tmp_path / "empty.docx"
    doc = WordDocument()
    doc.save(docx_path)
    
    with pytest.raises(ValueError):
        load_document(docx_path)

def test_docx_corrupt_raises_value_error(tmp_path):
    """4. Corrupt DOCX raises ValueError."""
    docx_path = tmp_path / "corrupt.docx"
    docx_path.write_bytes(b"This is not a valid zipfile structure.")
    
    with pytest.raises(ValueError):
        load_document(docx_path)
