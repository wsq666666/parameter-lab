from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum
from typing import Any


class ApiMode(str, Enum):
    OPENAI = "openai"
    OPENAI_RESPONSES = "openai-responses"
    OLLAMA = "ollama"


class ExperimentParameter(str, Enum):
    TEMPERATURE = "temperature"
    TOP_P = "top_p"
    TOP_K = "top_k"
    MAX_OUTPUT_TOKENS = "max_output_tokens"
    REPETITION_PENALTY = "repetition_penalty"
    FREQUENCY_PENALTY = "frequency_penalty"
    PRESENCE_PENALTY = "presence_penalty"
    REASONING_EFFORT = "reasoning_effort"


API_MODE_LABELS = {
    ApiMode.OPENAI: "OpenAI 兼容接口",
    ApiMode.OPENAI_RESPONSES: "OpenAI Responses",
    ApiMode.OLLAMA: "Ollama",
}


API_MODE_NOTES = {
    ApiMode.OPENAI: "OpenAI 兼容接口。",
    ApiMode.OPENAI_RESPONSES: "适合 Responses 风格接口，第一阶段重点实验输出长度和 Reasoning Effort。",
    ApiMode.OLLAMA: "适合本地模型实验，第一阶段重点实验 Temperature、Top P、Top K 和 Repetition Penalty。",
}


PARAMETER_LABELS = {
    ExperimentParameter.TEMPERATURE: "Temperature",
    ExperimentParameter.TOP_P: "Top P",
    ExperimentParameter.TOP_K: "Top K",
    ExperimentParameter.MAX_OUTPUT_TOKENS: "Max Tokens / Max Completion Tokens",
    ExperimentParameter.REPETITION_PENALTY: "Repetition Penalty",
    ExperimentParameter.FREQUENCY_PENALTY: "Frequency Penalty",
    ExperimentParameter.PRESENCE_PENALTY: "Presence Penalty",
    ExperimentParameter.REASONING_EFFORT: "Reasoning Effort",
}


PARAMETER_HELP_TEXTS = {
    ExperimentParameter.TEMPERATURE: "控制输出随机性。任务型实验通常先从 0 到 0.3 开始。",
    ExperimentParameter.TOP_P: "控制候选词的概率范围。适合观察回答是更保守还是更发散。",
    ExperimentParameter.TOP_K: "只从前 K 个候选中采样。更适合本地模型或 Ollama 风格实验。",
    ExperimentParameter.MAX_OUTPUT_TOKENS: "控制输出上限。适合观察回答是否被截断，以及长度放开后的变化。",
    ExperimentParameter.REPETITION_PENALTY: "抑制复读。更适合观察本地模型是否减少重复。",
    ExperimentParameter.FREQUENCY_PENALTY: "减少高频词重复。适合观察表达是否更分散。",
    ExperimentParameter.PRESENCE_PENALTY: "鼓励引入新内容。适合观察回答是否更发散。",
    ExperimentParameter.REASONING_EFFORT: "控制推理强度。重点观察结构完整性、深度和耗时变化。",
}


DEFAULT_BASE_URLS = {
    ApiMode.OPENAI: "https://api.openai.com/v1",
    ApiMode.OPENAI_RESPONSES: "https://api.openai.com/v1",
    ApiMode.OLLAMA: "http://localhost:11434",
}


SUPPORTED_PARAMETERS_BY_MODE = {
    ApiMode.OPENAI: [
        ExperimentParameter.TEMPERATURE,
        ExperimentParameter.TOP_P,
        ExperimentParameter.MAX_OUTPUT_TOKENS,
        ExperimentParameter.FREQUENCY_PENALTY,
        ExperimentParameter.PRESENCE_PENALTY,
    ],
    ApiMode.OPENAI_RESPONSES: [
        ExperimentParameter.TEMPERATURE,
        ExperimentParameter.TOP_P,
        ExperimentParameter.MAX_OUTPUT_TOKENS,
        ExperimentParameter.REASONING_EFFORT,
    ],
    ApiMode.OLLAMA: [
        ExperimentParameter.TEMPERATURE,
        ExperimentParameter.TOP_P,
        ExperimentParameter.TOP_K,
        ExperimentParameter.MAX_OUTPUT_TOKENS,
        ExperimentParameter.REPETITION_PENALTY,
    ],
}


DEFAULT_CANDIDATE_VALUE_TEXT = {
    ExperimentParameter.TEMPERATURE: "0, 0.2, 0.5, 0.8, 1.0",
    ExperimentParameter.TOP_P: "1.0, 0.95, 0.85, 0.7",
    ExperimentParameter.TOP_K: "20, 40, 100",
    ExperimentParameter.MAX_OUTPUT_TOKENS: "128, 256, 512, 1024",
    ExperimentParameter.REPETITION_PENALTY: "1.0, 1.1, 1.2",
    ExperimentParameter.FREQUENCY_PENALTY: "0, 0.5, 1.0",
    ExperimentParameter.PRESENCE_PENALTY: "0, 0.5, 1.0",
    ExperimentParameter.REASONING_EFFORT: "minimal, low, medium, high",
}


REASONING_EFFORT_OPTIONS = ["minimal", "low", "medium", "high", "max"]


@dataclass(frozen=True)
class ConnectionConfig:
    api_mode: ApiMode
    base_url: str
    api_key: str
    model_id: str


@dataclass(frozen=True)
class PromptConfig:
    system_prompt: str
    user_prompt: str
    source_text: str

    def build_user_content(self) -> str:
        if self.source_text.strip():
            return f"{self.user_prompt.strip()}\n\n{self.source_text.strip()}"
        return self.user_prompt.strip()


@dataclass(frozen=True)
class FixedParameters:
    temperature: float = 0.2
    top_p: float = 1.0
    top_k: int = 40
    max_output_tokens: int = 512
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    reasoning_effort: str = "medium"

    def with_override(self, parameter: ExperimentParameter, value: Any) -> "FixedParameters":
        return replace(self, **{parameter.value: value})


@dataclass(frozen=True)
class ExperimentPlan:
    connection: ConnectionConfig
    prompt: PromptConfig
    primary_parameter: ExperimentParameter
    candidate_values: list[Any]
    fixed_parameters: FixedParameters
    repeat_count: int
    include_baseline: bool


@dataclass(frozen=True)
class ProviderResponse:
    output_text: str
    latency_ms: int
    total_tokens: int | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None
    raw_response: dict[str, Any] | None = None


@dataclass(frozen=True)
class ExperimentResult:
    parameter_name: str
    parameter_value: str
    repeat_index: int
    is_baseline: bool
    output_text: str
    output_chars: int
    latency_ms: int | None
    total_tokens: int | None
    prompt_tokens: int | None
    completion_tokens: int | None
    finish_reason: str | None
    error_message: str | None
    raw_response: dict[str, Any] | None = None


def parse_candidate_values(parameter: ExperimentParameter, raw_text: str) -> list[Any]:
    parts = [item.strip() for item in raw_text.replace("，", ",").split(",") if item.strip()]
    if not parts:
        raise ValueError("请至少输入一个待测值。")

    if parameter == ExperimentParameter.REASONING_EFFORT:
        values = [item.lower() for item in parts]
        invalid = [item for item in values if item not in REASONING_EFFORT_OPTIONS]
        if invalid:
            raise ValueError(f"Reasoning Effort 不支持这些值: {', '.join(invalid)}")
        return values

    if parameter in {ExperimentParameter.TOP_K, ExperimentParameter.MAX_OUTPUT_TOKENS}:
        return [int(item) for item in parts]

    return [float(item) for item in parts]


def normalize_base_url(base_url: str) -> str:
    return base_url.rstrip("/")