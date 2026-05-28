from __future__ import annotations

from typing import Any

from parameter_lab.models import FixedParameters, PromptConfig, ProviderResponse
from parameter_lab.providers.base import ModelProvider


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in {"text", "output_text", "input_text"}:
                parts.append(str(item.get("text", "")))
        return "\n".join(part for part in parts if part)
    return str(content)


class OpenAICompatibleProvider(ModelProvider):
    def test_connection(self) -> ProviderResponse:
        prompt = PromptConfig(
            system_prompt="You are a connection tester.",
            user_prompt="Reply with ok.",
            source_text="",
        )
        parameters = FixedParameters(max_output_tokens=8)
        return self.run_prompt(prompt, parameters)

    def run_prompt(self, prompt: PromptConfig, parameters: FixedParameters) -> ProviderResponse:
        payload = {
            "model": self.connection.model_id,
            "messages": [
                {"role": "system", "content": prompt.system_prompt.strip()},
                {"role": "user", "content": prompt.build_user_content()},
            ],
            "temperature": parameters.temperature,
            "top_p": parameters.top_p,
            "max_tokens": parameters.max_output_tokens,
            "frequency_penalty": parameters.frequency_penalty,
            "presence_penalty": parameters.presence_penalty,
        }
        data, latency_ms = self._post_json("/chat/completions", payload)
        choices = data.get("choices", [])
        message = choices[0].get("message", {}) if choices else {}
        usage = data.get("usage", {})
        return ProviderResponse(
            output_text=_content_to_text(message.get("content", "")),
            latency_ms=latency_ms,
            total_tokens=usage.get("total_tokens"),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choices[0].get("finish_reason") if choices else None,
            raw_response=data,
        )