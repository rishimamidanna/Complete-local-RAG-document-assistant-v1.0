from functools import lru_cache

# pyrefly: ignore [missing-import]
from langchain_openai import ChatOpenAI
from langchain_core.language_models import BaseChatModel
from langchain_core.prompt_values import ChatPromptValue

from app.config import (
    LM_STUDIO_API_KEY,
    LM_STUDIO_BASE_URL,
    LM_STUDIO_MAX_RETRIES,
    LM_STUDIO_MODEL_NAME,
    LM_STUDIO_TEMPERATURE,
    LM_STUDIO_TIMEOUT_SECONDS,
)


@lru_cache(maxsize=1)
def get_chat_model() -> ChatOpenAI:
    """Create and cache the chat model configured for LM Studio."""
    if not LM_STUDIO_MODEL_NAME.strip():
        raise ValueError(
            "LM Studio model name cannot be empty."
        )

    return ChatOpenAI(
        model=LM_STUDIO_MODEL_NAME,
        base_url=LM_STUDIO_BASE_URL,
        api_key=LM_STUDIO_API_KEY,
        temperature=LM_STUDIO_TEMPERATURE,
        timeout=LM_STUDIO_TIMEOUT_SECONDS,
        max_retries=LM_STUDIO_MAX_RETRIES,
        use_responses_api=False,
    )


def generate_answer(
    prompt: ChatPromptValue,
    chat_model: BaseChatModel | None = None,
) -> str:
    """Generate an answer from LM Studio using a grounded prompt."""
    if prompt is None:
        raise ValueError("Prompt cannot be empty.")

    try:
        model = chat_model or get_chat_model()
        response = model.invoke(prompt.to_messages())
    except Exception as error:
        raise RuntimeError(
            "Failed to generate an answer. Start the LM Studio server "
            f"at {LM_STUDIO_BASE_URL} and load the configured model "
            f"'{LM_STUDIO_MODEL_NAME}'. Original error: {error}"
        ) from error

    if not isinstance(response.content, str):
        raise RuntimeError(
            "LM Studio returned an unsupported response format."
        )

    answer = response.content.strip()

    if not answer:
        raise RuntimeError(
            "LM Studio returned an empty response."
        )

    return answer