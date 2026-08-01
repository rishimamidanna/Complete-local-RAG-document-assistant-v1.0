from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from app.config import CHUNK_SIZE, CHUNK_OVERLAP

def chunk_documents(
    documents: list[Document],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[Document]:
    """
    Splits a list of Documents into chunks using RecursiveCharacterTextSplitter.
    Each document is processed separately to keep chunk numbering scoped.

    Args:
        documents: A non-empty list of LangChain Document objects to chunk.
        chunk_size: Maximum size of each chunk (characters).
        chunk_overlap: Overlap between consecutive chunks (characters).

    Returns:
        A list of chunked Document objects.

    Raises:
        ValueError: If documents list is empty, or size/overlap settings are invalid.
    """
    if not documents:
        raise ValueError("The documents list cannot be empty.")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be greater than 0. Got: {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative. Got: {chunk_overlap}")
    if chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be strictly less than chunk_size ({chunk_size})."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )

    all_chunks = []
    
    for doc in documents:
        # Split the document separately to track chunk numbering relative to this doc
        doc_chunks = splitter.split_documents([doc])
        total_chunks = len(doc_chunks)
        
        for i, chunk in enumerate(doc_chunks):
            # Preserving existing metadata + start_index and adding chunk numbering fields
            new_metadata = dict(chunk.metadata)
            new_metadata["chunk_number"] = i + 1
            new_metadata["total_chunks"] = total_chunks
            
            all_chunks.append(
                Document(
                    page_content=chunk.page_content,
                    metadata=new_metadata
                )
            )
            
    return all_chunks
