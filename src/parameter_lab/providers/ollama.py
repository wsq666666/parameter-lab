from __future__ import annotations

from parameter_lab.models import FixedParameters, PromptConfig, ProviderResponse
from parameter_lab.providers.base import ModelProvider


class OllamaProvider(ModelProvider):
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
            "stream": False,
            "messages": [
                {"role": "system", "content": prompt.system_prompt.strip()},
                {"role": "user", "content": prompt.build_user_content()},
            ],
            "options": {
                "temperature": parameters.temperature,
                "top_p": parameters.top_p,
                "top_k": parameters.top_k,
                "num_predict": parameters.max_output_tokens,
                "repeat_penalty": parameters.repetition_penalty,
            },
        }
        data, latency_ms = self._post_json("/api/chat", payload)
        return ProviderResponse(
            output_text=data.get("message", {}).get("content", ""),
            latency_ms=latency_ms,
            total_tokens=(data.get("prompt_eval_count") or 0) + (data.get("eval_count") or 0),
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            finish_reason=data.get("done_reason"),
            raw_response=data,
        )