from __future__ import annotations

from parameter_lab.models import ApiMode, ConnectionConfig
from parameter_lab.providers.base import ModelProvider
from parameter_lab.providers.ollama import OllamaProvider
from parameter_lab.providers.openai_compatible import OpenAICompatibleProvider
from parameter_lab.providers.openai_responses import OpenAIResponsesProvider


def build_provider(connection: ConnectionConfig) -> ModelProvider:
    if connection.api_mode == ApiMode.OPENAI:
        return OpenAICompatibleProvider(connection)
    if connection.api_mode == ApiMode.OPENAI_RESPONSES:
        return OpenAIResponsesProvider(connection)
    if connection.api_mode == ApiMode.OLLAMA:
        return OllamaProvider(connection)
    raise ValueError(f"暂不支持的 API Mode: {connection.api_mode}")