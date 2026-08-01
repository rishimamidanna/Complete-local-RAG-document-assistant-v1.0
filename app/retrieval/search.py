from langchain_core.documents import Document
from langchain_chroma import Chroma
from app.config import DEFAULT_TOP_K, MIN_RELEVANCE_SCORE
from app.retrieval.vector_store import get_vector_store

def filter_search_results(
    search_results: list[tuple[Document, float]],
    minimum_score: float = MIN_RELEVANCE_SCORE,
) -> list[tuple[Document, float]]:
    """
    Filters search results, retaining only those with a score >= minimum_score.

    Args:
        search_results: List of (Document, score) tuples.
        minimum_score: Threshold relevance score between 0 and 1 inclusive.

    Returns:
        list[tuple[Document, float]]: The filtered list of results.

    Raises:
        ValueError: If minimum_score is outside [0, 1].
    """
    if not (0.0 <= minimum_score <= 1.0):
        raise ValueError(
            f"minimum_score must be between 0 and 1 inclusive. Got: {minimum_score}"
        )

    return [res for res in search_results if res[1] >= minimum_score]

def search_documents(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    vector_store: Chroma | None = None,
    minimum_score: float = MIN_RELEVANCE_SCORE,
) -> list[tuple[Document, float]]:
    """
    Performs semantic search on stored documents in the Chroma vector store
    and filters results using a relevance score threshold.

    Args:
        query: Query string.
        top_k: Number of documents to retrieve.
        vector_store: Optional Chroma vector store instance. If not provided,
                      retrieved via get_vector_store().
        minimum_score: Threshold score between 0 and 1 inclusive.

    Returns:
        A list of tuples containing (Document, relevance_score) that meet the threshold.

    Raises:
        ValueError: If the query is empty/whitespace, top_k <= 0, or minimum_score is outside [0, 1].
        RuntimeError: If the similarity search fails.
    """
    if not (0.0 <= minimum_score <= 1.0):
        raise ValueError(
            f"minimum_score must be between 0 and 1 inclusive. Got: {minimum_score}"
        )

    if not query:
        raise ValueError("Query string cannot be empty.")
        
    stripped_query = query.strip()
    if not stripped_query:
        raise ValueError("Query string cannot be empty or contain only whitespace.")
        
    if top_k <= 0:
        raise ValueError(f"top_k must be greater than 0. Got: {top_k}")

    if vector_store is None:
        vector_store = get_vector_store()

    try:
        # Call similarity search with relevance scores from langchain-chroma
        results = vector_store.similarity_search_with_relevance_scores(
            stripped_query,
            k=top_k
        )
        return filter_search_results(results, minimum_score=minimum_score)
    except Exception as e:
        raise RuntimeError(f"Failed to perform similarity search: {e}")
