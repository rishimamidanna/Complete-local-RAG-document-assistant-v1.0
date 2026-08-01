import pytest
from unittest.mock import MagicMock
from app.retrieval.embeddings import get_embedding_model

@pytest.fixture(autouse=True)
def clear_embedding_cache():
    """Fixture to clear the lru_cache before and after each test."""
    get_embedding_model.cache_clear()
    yield
    get_embedding_model.cache_clear()

def test_correct_model_configuration_passed(monkeypatch):
    """1. Correct model configuration is passed."""
    mock_instance = MagicMock()
    mock_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("app.retrieval.embeddings.HuggingFaceEmbeddings", mock_class)
    
    from app.config import EMBEDDING_MODEL_NAME, EMBEDDING_DEVICE, EMBEDDING_CACHE_DIR
    
    model = get_embedding_model()
    
    mock_class.assert_called_once_with(
        model_name=EMBEDDING_MODEL_NAME,
        cache_folder=str(EMBEDDING_CACHE_DIR),
        model_kwargs={"device": EMBEDDING_DEVICE},
        encode_kwargs={"normalize_embeddings": True}
    )
    assert model is mock_instance

def test_cache_directory_is_created(tmp_path, monkeypatch):
    """2. Cache directory is created."""
    test_cache_dir = tmp_path / "models" / "embeddings"
    monkeypatch.setattr("app.retrieval.embeddings.EMBEDDING_CACHE_DIR", test_cache_dir)
    
    mock_instance = MagicMock()
    mock_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("app.retrieval.embeddings.HuggingFaceEmbeddings", mock_class)
    
    assert not test_cache_dir.exists()
    
    get_embedding_model()
    
    assert test_cache_dir.exists()

def test_repeated_calls_return_same_instance(monkeypatch):
    """3. Repeated calls return the same model instance."""
    mock_instance = MagicMock()
    mock_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("app.retrieval.embeddings.HuggingFaceEmbeddings", mock_class)
    
    model1 = get_embedding_model()
    model2 = get_embedding_model()
    
    assert model1 is model2
    assert model1 is mock_instance
    mock_class.assert_called_once()
