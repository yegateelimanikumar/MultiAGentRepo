"""LLM provider factory."""
from app.config import Settings
from app.llm.base import LLMClient, LLMError

__all__ = ["LLMClient", "LLMError", "get_llm"]


def get_llm(settings: Settings) -> LLMClient:
    provider = settings.llm_provider
    if provider == "gemini":
        from app.llm.gemini import GeminiLLM
        return GeminiLLM(settings)
    if provider == "ollama":
        from app.llm.ollama import OllamaLLM
        return OllamaLLM(settings)
    from app.llm.heuristic import HeuristicLLM
    return HeuristicLLM()
