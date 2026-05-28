from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import re


@dataclass(frozen=True)
class KnowledgeItem:
    category: str
    parameter: str
    chinese: str
    suggestion: str


@dataclass(frozen=True)
class ApiModeItem:
    mode: str
    request_path: str
    typical_platform: str
    scenario: str


TERM_CATEGORY_ORDER = ["基础配置", "采样", "推理", "稳定性", "供应商"]


KNOWLEDGE_ITEMS = [
    KnowledgeItem(
        category="基础配置",
        parameter="Global Base URL",
        chinese="全局基础地址，指向兼容推理服务的根地址",
        suggestion="当大部分模型都走同一个兼容服务时填写；如果每个模型地址不同，就留空改用模型级 Base URL",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Global API Key",
        chinese="全局鉴权密钥",
        suggestion="多个模型共用同一套密钥时填写；没有鉴权的本地服务可留空",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Delay (ms)",
        chinese="请求之间的固定间隔",
        suggestion="接口有限流、容易 429、或者需要控制请求节奏时设置；一般可从 0 开始，必要时设 200 到 1000",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Read File Lines",
        chinese="读取文件时默认读取多少行",
        suggestion="只想让模型自行决定读取范围时保持 0；需要减少一次性读入内容时再手动限制",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Context Length",
        chinese="模型最大上下文长度",
        suggestion="按模型真实上限填写，用于控制输入长度，不要超过模型能力",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Max Tokens",
        chinese="最大生成长度",
        suggestion="需要控制输出长度时设置；短回答可用 256 到 512，普通总结 512 到 2048，长文再上调",
    ),
    KnowledgeItem(
        category="基础配置",
        parameter="Max Completion Tokens",
        chinese="最大输出 token 数",
        suggestion="新版 OpenAI 标准优先看这个；如果同时设置了 Max Tokens，它会优先生效",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Temperature",
        chinese="随机性强弱",
        suggestion="任务型 Agent、代码、抽取、流程问答：0 到 0.3；普通对话：0.3 到 0.7；创意写作：0.7 到 1.2",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Top P",
        chinese="概率截断范围",
        suggestion="想让回答更稳时用 0.8 到 0.95；默认稳妥值通常是 1.0",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Top K",
        chinese="只从前 K 个候选里采样",
        suggestion="只有模型或后端支持时再用；想收窄候选范围时可调小，创意任务可放宽",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Min P",
        chinese="最低概率阈值",
        suggestion="用于过滤低概率候选；模型支持且你希望减少奇怪输出时再调，默认通常不改",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Frequency Penalty",
        chinese="频率惩罚",
        suggestion="发现模型总是重复同一个词时再提高；一般从 0 开始，必要时小幅上调",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Presence Penalty",
        chinese="存在惩罚",
        suggestion="需要更发散、更多新话题时使用；严谨问答、代码任务通常保持 0",
    ),
    KnowledgeItem(
        category="采样",
        parameter="Repetition Penalty",
        chinese="重复惩罚",
        suggestion="本地模型复读明显时有用；常见轻微值是 1.05 到 1.2，默认 1 即可",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Thinking Budget",
        chinese="思维链预算",
        suggestion="复杂推理、多步规划可调大；简单任务可以调小以节省成本和延迟",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Thinking Type",
        chinese="是否把 thinking.type 写进请求体",
        suggestion="只在后端支持这种字段时开启；不支持就关掉",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Enable Thinking",
        chinese="是否开启 thinking 相关能力",
        suggestion="模型/供应商明确支持思考模式时开启；纯文本接口或不需要推理时关闭",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Include Reasoning",
        chinese="是否把 reasoning_content 回传给上层",
        suggestion="需要读取模型推理内容时开启；只要最终答案时关闭更省事",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Reasoning Enabled",
        chinese="是否启用 reasoning 参数",
        suggestion="OpenRouter 等支持 reasoning 参数时开启；不支持时关闭",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Reasoning Effort",
        chinese="推理强度",
        suggestion="复杂推理用 High、XHigh 或 Max；日常任务用 Medium；追求速度用 Low 或 Minimal；不确定可选 Auto",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Reasoning Effort (OpenAI)",
        chinese="OpenAI 的默认推理强度",
        suggestion="简单任务选 Low / Minimal；复杂任务选 High / XHigh / Max；不想在 Copilot 里显示该项可留空",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Reasoning Exclude",
        chinese="是否显式传入 reasoning.exclude",
        suggestion="只有你明确知道供应商需要这个字段时再开；不确定时一般关闭",
    ),
    KnowledgeItem(
        category="推理",
        parameter="Reasoning Max Tokens",
        chinese="推理部分最大 token 数",
        suggestion="当推理太长、成本太高时限制它；复杂任务可适当放宽",
    ),
    KnowledgeItem(
        category="稳定性",
        parameter="Enable Retry",
        chinese="是否启用失败重试",
        suggestion="网络不稳、接口偶发 429 或 5xx 时建议开启",
    ),
    KnowledgeItem(
        category="稳定性",
        parameter="Max Attempts",
        chinese="最大重试次数",
        suggestion="一般 2 到 5 次足够；不要太高，否则会拖慢整体响应",
    ),
    KnowledgeItem(
        category="稳定性",
        parameter="Retry Interval (ms)",
        chinese="重试间隔",
        suggestion="遇到限流或临时故障时，通常设 1000 到 3000 毫秒更稳",
    ),
    KnowledgeItem(
        category="稳定性",
        parameter="Retry Status Codes (comma separated)",
        chinese="额外纳入重试的 HTTP 状态码",
        suggestion="常见会加 429、500、502、503、504；如果供应商有特殊定义就按其文档补充",
    ),
    KnowledgeItem(
        category="稳定性",
        parameter="Delay (ms)",
        chinese="请求间固定延迟",
        suggestion="需要限速或避免连续打接口时使用；调试时通常设 0",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Provider ID",
        chinese="模型供应商标识",
        suggestion="多供应商并存时用于区分来源；按实际平台填写",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Model ID",
        chinese="模型 ID",
        suggestion="按供应商文档填写真实模型名，例如 gpt-4、claude-3 之类",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Config ID",
        chinese="同一模型的配置编号",
        suggestion="想把同一模型拆成不同策略时使用，例如 thinking 和 no-thinking",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Base URL",
        chinese="模型级基础地址",
        suggestion="某个模型单独走不同地址、代理或私有网关时填写",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Display Name",
        chinese="显示名称",
        suggestion="只影响界面展示，便于区分即可",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Model Family",
        chinese="模型家族",
        suggestion="用来帮助系统识别 gpt-4、claude-3、gemini 这类家族，尽量填对",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Supports Vision",
        chinese="是否支持视觉输入",
        suggestion="需要看图、截图、图文混合输入时开启；纯文本模型关闭",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="API Mode",
        chinese="接口模式",
        suggestion="按接口类型选择，见下表",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Custom Headers (JSON)",
        chinese="自定义请求头",
        suggestion="当供应商要求额外请求头，或需要做兼容、鉴权扩展时使用",
    ),
    KnowledgeItem(
        category="供应商",
        parameter="Extra Parameters (JSON)",
        chinese="额外请求体参数",
        suggestion="当默认字段不够用，需要补充供应商私有参数时使用",
    ),
]


API_MODE_ITEMS = [
    ApiModeItem(
        mode="openai",
        request_path="/chat/completions",
        typical_platform="OpenAI 兼容接口、很多第三方兼容服务",
        scenario="传统聊天补全接口；大多数兼容服务优先选这个",
    ),
    ApiModeItem(
        mode="openai-responses",
        request_path="/responses",
        typical_platform="OpenAI 新版 Responses 接口",
        scenario="需要使用新接口能力，且服务端明确支持 responses 时使用",
    ),
    ApiModeItem(
        mode="ollama",
        request_path="/api/chat",
        typical_platform="Ollama",
        scenario="本地模型、局域网模型服务，接口是 Ollama 风格时使用",
    ),
    ApiModeItem(
        mode="anthropic",
        request_path="/v1/messages",
        typical_platform="Anthropic、Claude 原生接口",
        scenario="接 Claude 原生或兼容 Anthropic 协议的服务时使用",
    ),
    ApiModeItem(
        mode="gemini",
        request_path="/v1beta/models/{model}:streamGenerateContent?alt=sse",
        typical_platform="Gemini",
        scenario="接 Google Gemini 原生接口时使用",
    ),
]


API_MODE_ORDER = [item.mode for item in API_MODE_ITEMS]


def _normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).casefold()


def search_knowledge_items(query: str = "", categories: Sequence[str] | None = None) -> list[KnowledgeItem]:
    normalized_query = _normalize(query)
    category_filter = set(categories or TERM_CATEGORY_ORDER)
    matched_items: list[KnowledgeItem] = []

    for item in KNOWLEDGE_ITEMS:
        if item.category not in category_filter:
            continue
        if normalized_query:
            haystack = _normalize(" ".join([item.category, item.parameter, item.chinese, item.suggestion]))
            if normalized_query not in haystack:
                continue
        matched_items.append(item)

    return matched_items


def search_api_mode_items(query: str = "") -> list[ApiModeItem]:
    normalized_query = _normalize(query)
    matched_items: list[ApiModeItem] = []

    for item in API_MODE_ITEMS:
        if normalized_query:
            haystack = _normalize(" ".join([item.mode, item.request_path, item.typical_platform, item.scenario]))
            if normalized_query not in haystack:
                continue
        matched_items.append(item)

    return matched_items
