import pytest
import app.config
from app.config import validate_configuration


def test_current_config_is_valid():
    """1. Current configuration is valid."""
    # Calling it with default configuration should not raise any error.
    assert validate_configuration() is None


def test_invalid_chunk_settings(monkeypatch):
    """2. Invalid chunk settings raise ValueError."""
    # CHUNK_SIZE <= 0
    monkeypatch.setattr(app.config, "CHUNK_SIZE", 0)
    with pytest.raises(ValueError, match="CHUNK_SIZE must be greater than 0"):
        validate_configuration()

    monkeypatch.setattr(app.config, "CHUNK_SIZE", -10)
    with pytest.raises(ValueError, match="CHUNK_SIZE must be greater than 0"):
        validate_configuration()

    # Reset CHUNK_SIZE
    monkeypatch.setattr(app.config, "CHUNK_SIZE", 500)

    # CHUNK_OVERLAP < 0
    monkeypatch.setattr(app.config, "CHUNK_OVERLAP", -1)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP must be 0 or greater"):
        validate_configuration()

    # CHUNK_OVERLAP >= CHUNK_SIZE
    monkeypatch.setattr(app.config, "CHUNK_OVERLAP", 500)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP must be less than CHUNK_SIZE"):
        validate_configuration()

    monkeypatch.setattr(app.config, "CHUNK_OVERLAP", 600)
    with pytest.raises(ValueError, match="CHUNK_OVERLAP must be less than CHUNK_SIZE"):
        validate_configuration()


def test_invalid_retrieval_settings(monkeypatch):
    """3. Invalid retrieval settings raise ValueError."""
    # DEFAULT_TOP_K <= 0
    monkeypatch.setattr(app.config, "DEFAULT_TOP_K", 0)
    with pytest.raises(ValueError, match="DEFAULT_TOP_K must be greater than 0"):
        validate_configuration()

    monkeypatch.setattr(app.config, "DEFAULT_TOP_K", -5)
    with pytest.raises(ValueError, match="DEFAULT_TOP_K must be greater than 0"):
        validate_configuration()

    # Reset DEFAULT_TOP_K
    monkeypatch.setattr(app.config, "DEFAULT_TOP_K", 4)

    # MIN_RELEVANCE_SCORE outside 0 to 1
    monkeypatch.setattr(app.config, "MIN_RELEVANCE_SCORE", -0.1)
    with pytest.raises(ValueError, match="MIN_RELEVANCE_SCORE must be between 0 and 1"):
        validate_configuration()

    monkeypatch.setattr(app.config, "MIN_RELEVANCE_SCORE", 1.1)
    with pytest.raises(ValueError, match="MIN_RELEVANCE_SCORE must be between 0 and 1"):
        validate_configuration()


def test_empty_lm_studio_configuration(monkeypatch):
    """4. Empty LM Studio configuration raises ValueError."""
    # LM_STUDIO_BASE_URL is empty
    monkeypatch.setattr(app.config, "LM_STUDIO_BASE_URL", "")
    with pytest.raises(ValueError, match="LM_STUDIO_BASE_URL cannot be empty"):
        validate_configuration()

    monkeypatch.setattr(app.config, "LM_STUDIO_BASE_URL", "   ")
    with pytest.raises(ValueError, match="LM_STUDIO_BASE_URL cannot be empty"):
        validate_configuration()

    # Reset LM_STUDIO_BASE_URL
    monkeypatch.setattr(app.config, "LM_STUDIO_BASE_URL", "http://localhost:1234/v1")

    # LM_STUDIO_MODEL_NAME is empty
    monkeypatch.setattr(app.config, "LM_STUDIO_MODEL_NAME", "")
    with pytest.raises(ValueError, match="LM_STUDIO_MODEL_NAME cannot be empty"):
        validate_configuration()

    monkeypatch.setattr(app.config, "LM_STUDIO_MODEL_NAME", "   ")
    with pytest.raises(ValueError, match="LM_STUDIO_MODEL_NAME cannot be empty"):
        validate_configuration()
