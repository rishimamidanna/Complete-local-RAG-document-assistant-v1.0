from dataclasses import dataclass
from langchain_core.documents import Document
from app.config import DEFAULT_TOP_K
from app.retrieval.search import search_documents
from app.generation.prompt_builder import build_rag_prompt
from app.generation.llm_client import generate_answer

@dataclass(frozen=True)
class RAGResponse:
    """Dataclass holding the grounded LLM answer and retrieved source chunks."""
    answer: str
    sources: list[tuple[Document, float]]

def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
) -> RAGResponse:
    """
    Executes the end-to-end RAG pipeline.
    Retrieves sources, builds the grounded prompt, and calls local LLM.

    Args:
        question: User query string.
        top_k: Number of document chunks to retrieve.

    Returns:
        RAGResponse: The generated answer and list of source document tuples.

    Raises:
        ValueError: If the question is empty or top_k <= 0.
    """
    if not question:
        raise ValueError("Question cannot be empty.")
        
    stripped_question = question.strip()
    if not stripped_question:
        raise ValueError("Question cannot be empty or contain only whitespace.")
        
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0. Got: {top_k}")

    # 1. Search for relevant context
    search_results = search_documents(stripped_question, top_k=top_k)
    
    # 2. Build RAG prompt from results
    prompt = build_rag_prompt(stripped_question, search_results)
    
    # 3. Generate answer from prompt
    answer = generate_answer(prompt)
    
    return RAGResponse(answer=answer, sources=search_results)
