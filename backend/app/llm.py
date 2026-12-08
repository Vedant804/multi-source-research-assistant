from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

from app.config import settings


def _build(model: str, temperature: float, streaming: bool) -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=model,
        google_api_key=settings.google_api_key or None,
        temperature=temperature,
        disable_streaming=not streaming,
        timeout=120,
        max_retries=5,
    )


def _fallback_model() -> str:
    fb = getattr(settings, "llm_fallback_model", "") or ""
    return fb if fb and fb != settings.llm_model else ""


def get_llm(temperature: float = 0.2, streaming: bool = False):
    primary = _build(settings.llm_model, temperature, streaming)
    fb = _fallback_model()
    if not fb:
        return primary
    return primary.with_fallbacks([_build(fb, temperature, streaming)])


def structured(schema, temperature: float = 0.0):
    """LLM constrained to a Pydantic schema (function-calling mode is the most portable)."""
    primary = _build(settings.llm_model, temperature, False).with_structured_output(
        schema, method="function_calling"
    )
    fb = _fallback_model()
    if not fb:
        return primary
    backup = _build(fb, temperature, False).with_structured_output(schema, method="function_calling")
    return primary.with_fallbacks([backup])


def get_embeddings() -> GoogleGenerativeAIEmbeddings:
    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key or None,
        output_dimensionality=settings.embedding_dim,
    )