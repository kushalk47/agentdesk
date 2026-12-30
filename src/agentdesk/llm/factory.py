from __future__ import annotations

from agentdesk.config import Settings
from agentdesk.llm.base import LLM


def make_llm(settings: Settings) -> LLM:
    provider = settings.llm_provider.lower()
    if provider == "fake":
        from agentdesk.llm.fake import FakeLLM

        return FakeLLM()
    if provider == "gemini":
        from agentdesk.llm.gemini import GeminiLLM

        return GeminiLLM(settings.gemini_api_key, settings.gemini_model)
    if provider == "openai":
        from agentdesk.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(settings.openai_api_key, settings.openai_model,
                               settings.openai_base_url)
    raise ValueError(f"unknown LLM_PROVIDER {settings.llm_provider!r}")
