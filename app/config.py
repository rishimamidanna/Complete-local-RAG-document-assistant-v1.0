from pathlib import Path

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_CACHE_DIR = PROJECT_ROOT / "models" / "embeddings"

VECTOR_DB_DIRECTORY = PROJECT_ROOT / "vector_db"
CHROMA_COLLECTION_NAME = "rishi_rag_documents"

DEFAULT_TOP_K = 4
MIN_RELEVANCE_SCORE = 0.35

LM_STUDIO_BASE_URL = "http://localhost:1234/v1"
LM_STUDIO_API_KEY = "lm-studio"
LM_STUDIO_MODEL_NAME = "qwen3-coder-next-reap-40b-a3b-i1"
LM_STUDIO_TEMPERATURE = 0.0
LM_STUDIO_TIMEOUT_SECONDS = 120
LM_STUDIO_MAX_RETRIES = 1

UPLOAD_DIRECTORY = PROJECT_ROOT / "data" / "uploads"


def validate_configuration() -> None:
    """
    Validates configuration variables.

    Raises:
        ValueError: If any configuration variable is invalid.
    """
    if CHUNK_SIZE <= 0:
        raise ValueError(f"CHUNK_SIZE must be greater than 0. Got: {CHUNK_SIZE}")
    if CHUNK_OVERLAP < 0:
        raise ValueError(f"CHUNK_OVERLAP must be 0 or greater. Got: {CHUNK_OVERLAP}")
    if CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            f"CHUNK_OVERLAP must be less than CHUNK_SIZE. Got overlap: {CHUNK_OVERLAP}, size: {CHUNK_SIZE}"
        )
    if DEFAULT_TOP_K <= 0:
        raise ValueError(f"DEFAULT_TOP_K must be greater than 0. Got: {DEFAULT_TOP_K}")
    if MIN_RELEVANCE_SCORE < 0.0 or MIN_RELEVANCE_SCORE > 1.0:
        raise ValueError(f"MIN_RELEVANCE_SCORE must be between 0 and 1. Got: {MIN_RELEVANCE_SCORE}")

    if not LM_STUDIO_BASE_URL or not LM_STUDIO_BASE_URL.strip():
        raise ValueError("LM_STUDIO_BASE_URL cannot be empty.")
    if not LM_STUDIO_MODEL_NAME or not LM_STUDIO_MODEL_NAME.strip():
        raise ValueError("LM_STUDIO_MODEL_NAME cannot be empty.")

