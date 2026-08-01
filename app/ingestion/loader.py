from pathlib import Path
from langchain_core.documents import Document
from pypdf import PdfReader
# pyrefly: ignore [missing-import]
from docx import Document as WordDocument
# pyrefly: ignore [missing-import]
from docx.text.paragraph import Paragraph
# pyrefly: ignore [missing-import]
from docx.table import Table
from app.config import SUPPORTED_EXTENSIONS

def load_document(file_path: str | Path) -> list[Document]:
    """
    Validates a file, extracts its text, and converts it into a list of
    LangChain Document objects. Supports .txt, .pdf, and .docx files.

    Args:
        file_path: Path to the document.

    Returns:
        A list of LangChain Document objects.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the path is not a file, the file is empty, or the file type is unsupported.
    """
    path = Path(file_path)
    
    # 1. Validate file existence
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
        
    # 2. Validate it is a file
    if not path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")
        
    # 3. Validate file extension
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type '{suffix}'. Supported types: {SUPPORTED_EXTENSIONS}")
        
    # 4. Validate file size (empty file)
    if path.stat().st_size == 0:
        raise ValueError(f"File is empty: {file_path}")
        
    resolved_path = path.resolve()
    
    # Dispatch based on extension
    if suffix == '.txt':
        return _load_txt(resolved_path, path.name)
    elif suffix == '.pdf':
        return _load_pdf(resolved_path, path.name)
    elif suffix == '.docx':
        return _load_docx(resolved_path, path.name)
    else:
        raise ValueError(f"Unsupported extension: {suffix}")

def _load_txt(resolved_path: Path, filename: str) -> list[Document]:
    """
    Private helper to load content from a text file.

    Args:
        resolved_path: Resolved Path object of the text file.
        filename: Original filename.

    Returns:
        A list containing a single LangChain Document object.
    """
    try:
        content = resolved_path.read_text(encoding='utf-8')
    except Exception as e:
        raise ValueError(f"Error reading file {resolved_path}: {e}")
        
    if not content.strip():
        raise ValueError(f"File content is empty or contains only whitespace: {resolved_path}")
        
    metadata = {
        "source": str(resolved_path),
        "filename": filename
    }
    return [Document(page_content=content, metadata=metadata)]

def _load_pdf(resolved_path: Path, filename: str) -> list[Document]:
    """
    Private helper to load content from a PDF file.

    Args:
        resolved_path: Resolved Path object of the PDF file.
        filename: Original filename.

    Returns:
        A list of LangChain Document objects, one for each page with text.
    """
    try:
        reader = PdfReader(resolved_path)
    except Exception as e:
        raise ValueError(f"Error parsing PDF file {resolved_path}: {e}")
        
    if reader.is_encrypted:
        raise ValueError(f"Encrypted PDFs are not supported: {resolved_path}")
        
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"PDF contains no pages: {resolved_path}")
        
    documents = []
    has_text = False
    
    for i, page in enumerate(reader.pages):
        try:
            page_text = page.extract_text()
        except Exception as e:
            raise ValueError(f"Error extracting text from PDF page {i+1}: {e}")
            
        if page_text and page_text.strip():
            has_text = True
            metadata = {
                "source": str(resolved_path),
                "filename": filename,
                "file_type": "pdf",
                "page_number": i + 1,
                "total_pages": total_pages
            }
            documents.append(Document(page_content=page_text, metadata=metadata))
            
    if not has_text:
        raise ValueError(f"PDF has no extractable text (it may be empty, image-only or scanned): {resolved_path}")
        
    return documents

def _load_docx(resolved_path: Path, filename: str) -> list[Document]:
    """
    Private helper to load content from a DOCX file.

    Args:
        resolved_path: Resolved Path object of the DOCX file.
        filename: Original filename.

    Returns:
        A list containing a single LangChain Document object.

    Raises:
        ValueError: If the file is corrupt, unreadable, or contains no text.
    """
    try:
        doc = WordDocument(resolved_path)
    except Exception as e:
        raise ValueError(f"Error parsing DOCX file {resolved_path}: {e}")
        
    blocks = []
    
    try:
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    blocks.append(text)
            elif isinstance(block, Table):
                for row in block.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells)
                    if row_text.strip():
                        blocks.append(row_text)
    except Exception as e:
        raise ValueError(f"Error reading contents of DOCX file {resolved_path}: {e}")
        
    if not blocks:
        raise ValueError(f"DOCX file has no extractable text (it may be empty or unreadable): {resolved_path}")
        
    content = "\n".join(blocks)
    
    metadata = {
        "source": str(resolved_path),
        "filename": filename,
        "file_type": "docx"
    }
    return [Document(page_content=content, metadata=metadata)]
