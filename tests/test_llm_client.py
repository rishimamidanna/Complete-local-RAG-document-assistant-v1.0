import pytest
from unittest.mock import MagicMock
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.messages import SystemMessage, HumanMessage
from app.generation.llm_client import get_chat_model, generate_answer

@pytest.fixture(autouse=True)
def clear_chat_cache():
    """Fixture to clear the lru_cache before and after each test."""
    get_chat_model.cache_clear()
    yield
    get_chat_model.cache_clear()

def test_chat_openai_receives_config(monkeypatch):
    """1. ChatOpenAI receives every configured value."""
    # Test valid configuration
    mock_instance = MagicMock()
    mock_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("app.generation.llm_client.ChatOpenAI", mock_class)
    
    from app.config import (
        LM_STUDIO_MODEL_NAME,
        LM_STUDIO_BASE_URL,
        LM_STUDIO_API_KEY,
        LM_STUDIO_TEMPERATURE,
        LM_STUDIO_TIMEOUT_SECONDS,
        LM_STUDIO_MAX_RETRIES,
    )
    
    model = get_chat_model()
    
    mock_class.assert_called_once_with(
        model=LM_STUDIO_MODEL_NAME,
        base_url=LM_STUDIO_BASE_URL,
        api_key=LM_STUDIO_API_KEY,
        temperature=LM_STUDIO_TEMPERATURE,
        timeout=LM_STUDIO_TIMEOUT_SECONDS,
        max_retries=LM_STUDIO_MAX_RETRIES,
        use_responses_api=False,
    )
    assert model is mock_instance
    
    # Test invalid empty model name
    get_chat_model.cache_clear()
    monkeypatch.setattr("app.generation.llm_client.LM_STUDIO_MODEL_NAME", "")
    with pytest.raises(ValueError, match="model name.*cannot be empty"):
        get_chat_model()

def test_repeated_get_chat_model_returns_same_instance(monkeypatch):
    """2. Repeated get_chat_model calls return the same instance."""
    mock_instance = MagicMock()
    mock_class = MagicMock(return_value=mock_instance)
    monkeypatch.setattr("app.generation.llm_client.ChatOpenAI", mock_class)
    
    model1 = get_chat_model()
    model2 = get_chat_model()
    
    assert model1 is model2
    assert model1 is mock_instance
    mock_class.assert_called_once()

def test_generate_answer_sends_prompt_messages_and_strips_content():
    """3. generate_answer sends prompt messages and returns stripped text."""
    # Mock prompt
    mock_messages = [SystemMessage(content="sys"), HumanMessage(content="hum")]
    mock_prompt = MagicMock(spec=ChatPromptValue)
    mock_prompt.to_messages.return_value = mock_messages
    
    # Mock chat model
    mock_chat_model = MagicMock()
    mock_response = MagicMock()
    mock_response.content = "   This is the generated answer.   "
    mock_chat_model.invoke.return_value = mock_response
    
    result = generate_answer(mock_prompt, chat_model=mock_chat_model)
    
    mock_chat_model.invoke.assert_called_once_with(mock_messages)
    assert result == "This is the generated answer."

def test_model_failures_and_empty_responses_raise_runtime_error():
    """4. Model failures and empty responses raise RuntimeError."""
    mock_prompt = MagicMock(spec=ChatPromptValue)
    mock_prompt.to_messages.return_value = []
    
    mock_chat_model = MagicMock()
    
    # Case 4a: invoke raises an error (unreachable / download failure)
    mock_chat_model.invoke.side_effect = Exception("Connection refused")
    with pytest.raises(RuntimeError, match="LM Studio server"):
        generate_answer(mock_prompt, chat_model=mock_chat_model)
        
    # Case 4b: empty/whitespace response content
    mock_response_empty = MagicMock()
    mock_response_empty.content = "   "
    mock_chat_model.invoke.side_effect = None
    mock_chat_model.invoke.return_value = mock_response_empty
    with pytest.raises(RuntimeError, match="empty response"):
        generate_answer(mock_prompt, chat_model=mock_chat_model)
        
    # Case 4c: unsupported response format (e.g. content is not a string)
    mock_response_unsupported = MagicMock()
    mock_response_unsupported.content = 123
    mock_chat_model.invoke.return_value = mock_response_unsupported
    with pytest.raises(RuntimeError, match="unsupported response format"):
        generate_answer(mock_prompt, chat_model=mock_chat_model)
