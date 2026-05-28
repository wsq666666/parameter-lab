from __future__ import annotations

from typing import Any

from parameter_lab.models import FixedParameters, PromptConfig, ProviderResponse
from parameter_lab.providers.base import ModelProvider


def _extract_output_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text

    parts: list[str] = []
    for item in data.get("output", []):
        if not isinstance(item, dict):
            continue
        for content in item.get("content", []):
            if isinstance(content, dict) and content.get("type") in {"output_text", "text"}:
                parts.append(str(content.get("text", "")))
    return "\n".join(part for part in parts if part)


class OpenAIResponsesProvider(ModelProvider):
    def test_connection(self) -> ProviderResponse:
        prompt = PromptConfig(
            system_prompt="You are a connection tester.",
            user_prompt="Reply with ok.",
            source_text="",
        )
        parameters = FixedParameters(max_output_tokens=8, reasoning_effort="minimal")
        return self.run_prompt(prompt, parameters)

    def run_prompt(self, prompt: PromptConfig, parameters: FixedParameters) -> ProviderResponse:
        payload: dict[str, Any] = {
            "model": self.connection.model_id,
            "input": [
                {
                    "role": "system",
                    "content": [{"type": "input_text", "text": prompt.system_prompt.strip()}],
                },
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": prompt.build_user_content()}],
                },
            ],
            "temperature": parameters.temperature,
            "top_p": parameters.top_p,
            "max_output_tokens": parameters.max_output_tokens,
            "reasoning": {"effort": parameters.reasoning_effort},
        }
        data, latency_ms = self._post_json("/responses", payload)
        usage = data.get("usage", {})
        return ProviderResponse(
            output_text=_extract_output_text(data),
            latency_ms=latency_ms,
            total_tokens=usage.get("total_tokens"),
            prompt_tokens=usage.get("input_tokens") or usage.get("prompt_tokens"),
            completion_tokens=usage.get("output_tokens") or usage.get("completion_tokens"),
            finish_reason=data.get("status"),
            raw_response=data,
        )