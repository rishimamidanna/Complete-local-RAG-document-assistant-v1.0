from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import EMBEDDING_MODEL_NAME, EMBEDDING_DEVICE, EMBEDDING_CACHE_DIR

@lru_cache(maxsize=1)
def get_embedding_model() -> HuggingFaceEmbeddings:
    """
    Loads, configures, and caches the local HuggingFace embeddings model.
    Creates the cache directory if it does not already exist.

    Returns:
        The HuggingFaceEmbeddings instance.

    Raises:
        RuntimeError: If the model fails to initialize or download, or if
                      the cache directory cannot be created.
    """
    try:
        # Create cache directory before loading the model
        EMBEDDING_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise RuntimeError(
            f"Failed to create cache directory at {EMBEDDING_CACHE_DIR}: {e}"
        )

    try:
        # Instantiate the HuggingFaceEmbeddings model with configured parameters
        model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL_NAME,
            cache_folder=str(EMBEDDING_CACHE_DIR),
            model_kwargs={"device": EMBEDDING_DEVICE},
            encode_kwargs={"normalize_embeddings": True}
        )
        return model
    except Exception as e:
        raise RuntimeError(
            f"Failed to initialize HuggingFace embeddings model '{EMBEDDING_MODEL_NAME}': {e}"
        )
