import pytest
from langchain_core.documents import Document
from app.ingestion.chunker import chunk_documents

def test_short_document_one_chunk():
    """1. Short Document produces one chunk."""
    doc = Document(
        page_content="This is a short document.",
        metadata={"source": "test.txt", "filename": "test.txt"}
    )
    chunks = chunk_documents([doc], chunk_size=100, chunk_overlap=10)
    
    assert len(chunks) == 1
    assert chunks[0].page_content == "This is a short document."
    assert chunks[0].metadata["source"] == "test.txt"
    assert chunks[0].metadata["filename"] == "test.txt"
    assert chunks[0].metadata["chunk_number"] == 1
    assert chunks[0].metadata["total_chunks"] == 1
    assert chunks[0].metadata["start_index"] == 0

def test_long_document_multiple_chunks():
    """2. Long Document produces multiple chunks within chunk_size."""
    # Long repeating string without spaces so it splits strictly on character count
    content = "abcdefghijklmnopqrstuvwxyz" * 10  # 260 characters
    doc = Document(
        page_content=content,
        metadata={"source": "test.txt", "filename": "test.txt"}
    )
    
    chunk_size = 50
    chunk_overlap = 10
    chunks = chunk_documents([doc], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    assert len(chunks) > 1
    assert chunks[0].metadata["total_chunks"] == len(chunks)
    
    for i, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= chunk_size
        assert chunk.metadata["chunk_number"] == i + 1
        assert chunk.metadata["total_chunks"] == len(chunks)
        assert "start_index" in chunk.metadata

def test_neighboring_chunks_overlap():
    """3. Neighboring chunks contain the configured overlap."""
    content = "abcdefghijklmnopqrstuvwxyz" * 10  # 260 characters
    doc = Document(
        page_content=content,
        metadata={"source": "test.txt", "filename": "test.txt"}
    )
    
    chunk_size = 50
    chunk_overlap = 10
    chunks = chunk_documents([doc], chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    
    # Verify that neighboring chunks have exactly the overlap content
    # Because there are no separators, the overlap should match exactly.
    for i in range(len(chunks) - 1):
        c1 = chunks[i].page_content
        c2 = chunks[i + 1].page_content
        # Check that the last 10 characters of c1 match the first 10 characters of c2
        assert c1[-chunk_overlap:] == c2[:chunk_overlap]

def test_metadata_preserved_on_all_chunks():
    """4. TXT/PDF/DOCX metadata is preserved in every chunk."""
    doc_txt = Document(
        page_content="a" * 100,
        metadata={"source": "doc.txt", "filename": "doc.txt"}
    )
    doc_pdf = Document(
        page_content="b" * 100,
        metadata={
            "source": "doc.pdf",
            "filename": "doc.pdf",
            "file_type": "pdf",
            "page_number": 2,
            "total_pages": 5
        }
    )
    doc_docx = Document(
        page_content="c" * 100,
        metadata={"source": "doc.docx", "filename": "doc.docx", "file_type": "docx"}
    )
    
    chunks = chunk_documents([doc_txt, doc_pdf, doc_docx], chunk_size=40, chunk_overlap=10)
    
    # Verify TXT chunk metadata
    txt_chunks = [c for c in chunks if c.metadata["filename"] == "doc.txt"]
    assert len(txt_chunks) > 0
    for chunk in txt_chunks:
        assert chunk.metadata["source"] == "doc.txt"
        assert "chunk_number" in chunk.metadata
        assert "total_chunks" in chunk.metadata
        
    # Verify PDF chunk metadata
    pdf_chunks = [c for c in chunks if c.metadata["filename"] == "doc.pdf"]
    assert len(pdf_chunks) > 0
    for chunk in pdf_chunks:
        assert chunk.metadata["source"] == "doc.pdf"
        assert chunk.metadata["file_type"] == "pdf"
        assert chunk.metadata["page_number"] == 2
        assert chunk.metadata["total_pages"] == 5
        
    # Verify DOCX chunk metadata
    docx_chunks = [c for c in chunks if c.metadata["filename"] == "doc.docx"]
    assert len(docx_chunks) > 0
    for chunk in docx_chunks:
        assert chunk.metadata["source"] == "doc.docx"
        assert chunk.metadata["file_type"] == "docx"

def test_invalid_inputs_raise_value_error():
    """5. Empty input and invalid size settings raise ValueError."""
    doc = Document(page_content="Some content", metadata={})
    
    # 1. Empty documents list
    with pytest.raises(ValueError, match="documents list cannot be empty"):
        chunk_documents([])
        
    # 2. chunk_size <= 0
    with pytest.raises(ValueError, match="chunk_size must be greater than 0"):
        chunk_documents([doc], chunk_size=0)
    with pytest.raises(ValueError, match="chunk_size must be greater than 0"):
        chunk_documents([doc], chunk_size=-5)
        
    # 3. chunk_overlap < 0
    with pytest.raises(ValueError, match="chunk_overlap must be non-negative"):
        chunk_documents([doc], chunk_overlap=-1)
        
    # 4. chunk_overlap >= chunk_size
    with pytest.raises(ValueError, match="must be strictly less than chunk_size"):
        chunk_documents([doc], chunk_size=50, chunk_overlap=50)
    with pytest.raises(ValueError, match="must be strictly less than chunk_size"):
        chunk_documents([doc], chunk_size=50, chunk_overlap=60)
