from __future__ import annotations

from abc import ABC, abstractmethod
from time import perf_counter
from typing import Any

import requests

from parameter_lab.models import ConnectionConfig, FixedParameters, PromptConfig, ProviderResponse, normalize_base_url


class ProviderError(RuntimeError):
    pass


class ModelProvider(ABC):
    def __init__(self, connection: ConnectionConfig) -> None:
        self.connection = connection

    @abstractmethod
    def test_connection(self) -> ProviderResponse:
        raise NotImplementedError

    @abstractmethod
    def run_prompt(self, prompt: PromptConfig, parameters: FixedParameters) -> ProviderResponse:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.connection.api_key:
            headers["Authorization"] = f"Bearer {self.connection.api_key}"
        return headers

    def _post_json(self, path: str, payload: dict[str, Any]) -> tuple[dict[str, Any], int]:
        url = f"{normalize_base_url(self.connection.base_url)}{path}"
        start = perf_counter()
        try:
            response = requests.post(url, headers=self._headers(), json=payload, timeout=90)
            latency_ms = int((perf_counter() - start) * 1000)
            response.raise_for_status()
            return response.json(), latency_ms
        except requests.RequestException as exc:
            detail = exc.response.text if exc.response is not None else str(exc)
            raise ProviderError(detail) from exc