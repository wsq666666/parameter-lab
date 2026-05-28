from __future__ import annotations

from collections import OrderedDict
from html import escape
import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
LEGACY_CONNECTION_SETTINGS_PATH = ROOT / ".streamlit" / "connection_settings.json"
CONNECTION_SETTINGS_PATH = ROOT / ".local" / "connection_settings.json"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from parameter_lab.models import (  # noqa: E402
    API_MODE_LABELS,
    API_MODE_NOTES,
    DEFAULT_BASE_URLS,
    DEFAULT_CANDIDATE_VALUE_TEXT,
    PARAMETER_HELP_TEXTS,
    PARAMETER_LABELS,
    REASONING_EFFORT_OPTIONS,
    SUPPORTED_PARAMETERS_BY_MODE,
    ApiMode,
    ConnectionConfig,
    ExperimentParameter,
    ExperimentPlan,
    FixedParameters,
    PromptConfig,
    parse_candidate_values,
)
from parameter_lab.knowledge_base import (  # noqa: E402
    TERM_CATEGORY_ORDER,
    search_api_mode_items,
    search_knowledge_items,
)
from parameter_lab.providers import build_provider  # noqa: E402
from parameter_lab.runner import build_summary, run_experiment_plan  # noqa: E402
from parameter_lab.templates import DEFAULT_TEMPLATE_NAME, TASK_TEMPLATES, get_template  # noqa: E402


st.set_page_config(
    page_title="参数实验工具",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_connection_settings_from_file() -> dict[str, str]:
    settings_path = CONNECTION_SETTINGS_PATH
    if not settings_path.exists() and LEGACY_CONNECTION_SETTINGS_PATH.exists():
        settings_path = LEGACY_CONNECTION_SETTINGS_PATH

    if not settings_path.exists():
        return {}

    try:
        payload = json.loads(settings_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}

    if not isinstance(payload, dict):
        return {}

    api_mode_value = str(payload.get("api_mode", "")).strip()
    if api_mode_value not in {mode.value for mode in ApiMode}:
        return {}

    return {
        "api_mode": api_mode_value,
        "base_url": str(payload.get("base_url", "")).strip(),
        "api_key": str(payload.get("api_key", "")).strip(),
        "model_id": str(payload.get("model_id", "")).strip(),
    }


def _save_connection_settings_to_file(connection: ConnectionConfig) -> None:
    CONNECTION_SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONNECTION_SETTINGS_PATH.write_text(
        json.dumps(
            {
                "api_mode": connection.api_mode.value,
                "base_url": connection.base_url,
                "api_key": connection.api_key,
                "model_id": connection.model_id,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def ensure_state() -> None:
    st.session_state.setdefault("api_mode", ApiMode.OPENAI.value)
    st.session_state.setdefault("last_api_mode", ApiMode.OPENAI.value)
    st.session_state.setdefault("base_url", DEFAULT_BASE_URLS[ApiMode.OPENAI])
    st.session_state.setdefault("api_key", "")
    st.session_state.setdefault("model_id", "")
    st.session_state.setdefault("selected_template", DEFAULT_TEMPLATE_NAME)
    st.session_state.setdefault("last_primary_parameter", ExperimentParameter.TEMPERATURE.value)
    st.session_state.setdefault("primary_parameter", ExperimentParameter.TEMPERATURE.value)
    st.session_state.setdefault(
        "candidate_values",
        DEFAULT_CANDIDATE_VALUE_TEXT[ExperimentParameter.TEMPERATURE],
    )
    st.session_state.setdefault("repeat_count", 1)
    st.session_state.setdefault("include_baseline", True)
    st.session_state.setdefault("temperature", 0.2)
    st.session_state.setdefault("top_p", 1.0)
    st.session_state.setdefault("top_k", 40)
    st.session_state.setdefault("max_output_tokens", 512)
    st.session_state.setdefault("repetition_penalty", 1.0)
    st.session_state.setdefault("frequency_penalty", 0.0)
    st.session_state.setdefault("presence_penalty", 0.0)
    st.session_state.setdefault("reasoning_effort", "medium")
    st.session_state.setdefault("results", [])
    st.session_state.setdefault("summary", "")
    st.session_state.setdefault("manual_notes", "")
    st.session_state.setdefault("input_request_json", None)
    st.session_state.setdefault("connection_feedback", None)
    st.session_state.setdefault("last_connection_signature", None)
    st.session_state.setdefault("connection_settings_loaded", False)
    st.session_state.setdefault("last_persisted_connection_signature", None)
    st.session_state.setdefault("show_connection_settings_dialog", False)
    st.session_state.setdefault("show_knowledge_base_dialog", False)
    st.session_state.setdefault("show_task_template_help", False)

    if not st.session_state["connection_settings_loaded"]:
        persisted_connection = _load_connection_settings_from_file()
        if persisted_connection:
            st.session_state["api_mode"] = persisted_connection["api_mode"]
            st.session_state["last_api_mode"] = persisted_connection["api_mode"]
            st.session_state["base_url"] = persisted_connection["base_url"]
            st.session_state["api_key"] = persisted_connection["api_key"]
            st.session_state["model_id"] = persisted_connection["model_id"]
            st.session_state["last_persisted_connection_signature"] = (
                persisted_connection["api_mode"],
                persisted_connection["base_url"],
                persisted_connection["api_key"],
                persisted_connection["model_id"],
            )
        st.session_state["connection_settings_loaded"] = True

    _load_template_fields(st.session_state["selected_template"], overwrite=False)


def _load_template_fields(template_name: str, overwrite: bool = True) -> None:
    template = get_template(template_name)
    for key, value in {
        "system_prompt": template.system_prompt,
        "user_prompt": template.user_prompt,
        "source_text": template.source_text,
    }.items():
        if overwrite or key not in st.session_state:
            st.session_state[key] = value


def _build_fixed_parameters() -> FixedParameters:
    return FixedParameters(
        temperature=float(st.session_state["temperature"]),
        top_p=float(st.session_state["top_p"]),
        top_k=int(st.session_state["top_k"]),
        max_output_tokens=int(st.session_state["max_output_tokens"]),
        repetition_penalty=float(st.session_state["repetition_penalty"]),
        frequency_penalty=float(st.session_state["frequency_penalty"]),
        presence_penalty=float(st.session_state["presence_penalty"]),
        reasoning_effort=str(st.session_state["reasoning_effort"]),
    )


def _build_connection() -> ConnectionConfig:
    return ConnectionConfig(
        api_mode=ApiMode(st.session_state["api_mode"]),
        base_url=st.session_state["base_url"].strip(),
        api_key=st.session_state["api_key"].strip(),
        model_id=st.session_state["model_id"].strip(),
    )


def _build_prompt() -> PromptConfig:
    return PromptConfig(
        system_prompt=st.session_state["system_prompt"].strip(),
        user_prompt=st.session_state["user_prompt"].strip(),
        source_text=st.session_state["source_text"].strip(),
    )


def _reset_candidate_values(primary_parameter_value: str) -> None:
    primary_parameter = ExperimentParameter(primary_parameter_value)
    st.session_state["candidate_values"] = DEFAULT_CANDIDATE_VALUE_TEXT[primary_parameter]


def _validate_connection(connection: ConnectionConfig) -> None:
    if not connection.base_url:
        raise ValueError("请点击实验计划标题右侧的齿轮图标进入连接设置并填写 Base URL。")
    if not connection.model_id:
        raise ValueError("请点击实验计划标题右侧的齿轮图标进入连接设置并填写 Model ID。")
    if connection.api_mode != ApiMode.OLLAMA and not connection.api_key:
        raise ValueError("当前 API Mode 需要 API Key。请点击实验计划标题右侧的齿轮图标完成配置。")


def _clear_results() -> None:
    st.session_state["results"] = []
    st.session_state["summary"] = ""
    st.session_state["manual_notes"] = ""
    st.session_state["input_request_json"] = None


def _format_connection_feedback(
    connection: ConnectionConfig,
    output_text: str,
    latency_ms: int | None,
    total_tokens: int | None,
) -> str:
    parts = [
        f"模式: {API_MODE_LABELS[connection.api_mode]}",
        f"模型: {connection.model_id}",
    ]
    if latency_ms is not None:
        parts.append(f"耗时: {latency_ms} ms")
    if total_tokens is not None:
        parts.append(f"总 tokens: {total_tokens}")
    parts.append(f"返回长度: {len(output_text.strip())} 个字符")
    return " | ".join(parts)


def _connection_signature(connection: ConnectionConfig) -> tuple[str, str, str, str]:
    return (
        connection.api_mode.value,
        connection.base_url,
        connection.api_key,
        connection.model_id,
    )


def _sync_connection_feedback(connection: ConnectionConfig) -> None:
    signature = _connection_signature(connection)
    if st.session_state.get("last_connection_signature") != signature:
        st.session_state["connection_feedback"] = None
        st.session_state["last_connection_signature"] = signature


def _sync_connection_settings_file(connection: ConnectionConfig) -> None:
    signature = _connection_signature(connection)
    if st.session_state.get("last_persisted_connection_signature") == signature:
        return

    try:
        _save_connection_settings_to_file(connection)
        st.session_state["last_persisted_connection_signature"] = signature
    except OSError:
        return


def _is_connection_configured(connection: ConnectionConfig) -> bool:
    if not connection.base_url or not connection.model_id:
        return False
    if connection.api_mode != ApiMode.OLLAMA and not connection.api_key:
        return False
    return True


def _get_connection_status_info(connection: ConnectionConfig) -> tuple[str, str, str]:
    feedback = st.session_state.get("connection_feedback")
    if feedback:
        level, message = feedback
        if level == "success":
            return "已连接", "toolbar-status-ok", message
        return "连接异常", "toolbar-status-error", message

    if _is_connection_configured(connection):
        return "待测试", "toolbar-status-pending", "连接信息已填写，点击实验计划标题右侧的齿轮图标进行连接测试。"

    return "未配置", "toolbar-status-muted", "连接配置未完成，请点击实验计划标题右侧的齿轮图标填写 API Mode、Base URL、API Key 和 Model ID。"


def _inject_layout_styles() -> None:
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
            padding-top: 3.25rem;
        }

        .top-menu-title {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.4rem;
        }

        .top-menu-meta-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }

        .top-menu-note {
            font-size: 0.84rem;
            line-height: 1.4;
            color: #475569;
        }

        .toolbar-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #64748b;
            margin-bottom: 0.4rem;
        }

        .toolbar-status-row {
            display: flex;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-bottom: 0.35rem;
        }

        .toolbar-pill {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            padding: 0.3rem 0.65rem;
            font-size: 0.8rem;
            font-weight: 700;
            line-height: 1;
            white-space: nowrap;
        }

        .toolbar-status-ok {
            background: #dcfce7;
            color: #166534;
        }

        .toolbar-status-error {
            background: #fee2e2;
            color: #991b1b;
        }

        .toolbar-status-pending {
            background: #fef3c7;
            color: #92400e;
        }

        .toolbar-status-muted {
            background: #e2e8f0;
            color: #334155;
        }

        .toolbar-meta {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            border-radius: 999px;
            padding: 0.3rem 0.65rem;
            font-size: 0.8rem;
            line-height: 1;
            background: #f8fafc;
            color: #334155;
            border: 1px solid rgba(15, 23, 42, 0.08);
            white-space: nowrap;
        }

        .toolbar-detail {
            font-size: 0.84rem;
            line-height: 1.4;
            color: #475569;
        }

        .plan-row-title {
            display: flex;
            align-items: center;
            justify-content: flex-end;
            min-height: 2.5rem;
            padding-right: 0.35rem;
            text-align: right;
            font-size: 0.82rem;
            font-weight: 700;
            color: #334155;
            white-space: nowrap;
        }

        .plan-row-note {
            display: flex;
            align-items: center;
            min-height: 2.5rem;
            font-size: 0.78rem;
            line-height: 1.35;
            color: #64748b;
        }

        .plan-row-value {
            margin-top: 0.15rem;
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
        }

        .plan-row-action {
            display: flex;
            align-items: center;
            min-height: 2.5rem;
        }

        .plan-footer-shell {
            display: inline-flex;
            align-items: baseline;
            gap: 0.45rem;
            padding: 0.45rem 0.7rem;
            border-radius: 0.75rem;
            background: #f8fafc;
            border: 1px solid rgba(15, 23, 42, 0.08);
        }

        .plan-footer-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: #64748b;
            white-space: nowrap;
        }

        .plan-footer-value {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0f172a;
            white-space: nowrap;
        }

        .plan-footer-note {
            display: flex;
            align-items: center;
            min-height: 2.5rem;
            font-size: 0.8rem;
            line-height: 1.4;
            color: #64748b;
        }

        div[data-testid="stPopover"] > button {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: auto;
            min-width: 0;
            min-height: 0;
            height: auto;
            padding: 0;
            border-radius: 0;
            border: none !important;
            background: transparent !important;
            color: #334155;
            font-size: 1rem;
            font-weight: 500;
            box-shadow: none !important;
            outline: none !important;
            appearance: none;
            -webkit-appearance: none;
            line-height: 1;
        }

        div[data-testid="stPopover"] > button p {
            margin: 0;
            line-height: 1;
        }

        div[data-testid="stPopover"] > button:hover {
            background: transparent !important;
            color: #0f172a;
        }

        div[data-testid="stPopover"] > button:focus,
        div[data-testid="stPopover"] > button:focus-visible,
        div[data-testid="stPopover"] > button:active {
            background: transparent !important;
            border: none !important;
            box-shadow: none !important;
            outline: none !important;
        }

        div[data-testid="stPopover"] > button svg {
            display: none;
        }

        div[data-testid="stButton"] > button {
            min-width: 0;
            min-height: 2.5rem;
            height: 2.5rem;
            width: auto;
            border-radius: 0.5rem;
            font-size: 0.875rem;
            font-weight: 600;
            white-space: nowrap;
        }

        @media (max-width: 900px) {
            div[data-testid="stPopover"] > button {
                font-size: 0.95rem;
            }

            div[data-testid="stButton"] > button {
                min-height: 2.25rem;
                height: 2.25rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _request_connection_settings_dialog() -> None:
    st.session_state["show_connection_settings_dialog"] = True
    st.session_state["show_knowledge_base_dialog"] = False


def _dismiss_connection_settings_dialog() -> None:
    st.session_state["show_connection_settings_dialog"] = False


def _request_knowledge_base_dialog() -> None:
    st.session_state["show_knowledge_base_dialog"] = True
    st.session_state["show_connection_settings_dialog"] = False


def _dismiss_knowledge_base_dialog() -> None:
    st.session_state["show_knowledge_base_dialog"] = False


def _dismiss_all_dialogs() -> None:
    st.session_state["show_connection_settings_dialog"] = False
    st.session_state["show_knowledge_base_dialog"] = False


def _toggle_task_template_help() -> None:
    st.session_state["show_task_template_help"] = not st.session_state["show_task_template_help"]


def _render_connection_settings_content() -> None:
    st.caption("连接配置属于低频设置，适合集中放在这里。")

    connection_tab, fixed_tab, advanced_tab = st.tabs(["连接配置", "固定参数", "高级参数"])

    with connection_tab:
        api_mode_options = [mode.value for mode in ApiMode]
        current_api_mode_value = str(st.session_state["api_mode"])
        api_mode_value = st.selectbox(
            "API Mode",
            options=api_mode_options,
            format_func=lambda value: API_MODE_LABELS[ApiMode(value)],
            index=api_mode_options.index(current_api_mode_value) if current_api_mode_value in api_mode_options else 0,
            key="api_mode",
        )
        api_mode = ApiMode(api_mode_value)

        if st.session_state["last_api_mode"] != api_mode_value:
            st.session_state["base_url"] = DEFAULT_BASE_URLS[api_mode]
            st.session_state["last_api_mode"] = api_mode_value

        st.caption(API_MODE_NOTES[api_mode])
        st.text_input("Base URL", value=str(st.session_state["base_url"]), key="base_url")
        st.text_input("API Key", value=str(st.session_state["api_key"]), key="api_key", type="password")
        st.text_input("Model ID", value=str(st.session_state["model_id"]), key="model_id")

        if api_mode == ApiMode.OLLAMA:
            st.caption("Ollama 本地模式通常不需要 API Key。")
        else:
            st.caption("在线接口模式通常需要 API Key。")

        _sync_connection_settings_file(_build_connection())

        if st.button("测试连接", use_container_width=True):
            try:
                connection = _build_connection()
                _validate_connection(connection)
                provider = build_provider(connection)
                response = provider.test_connection()
                st.session_state["connection_feedback"] = (
                    "success",
                    _format_connection_feedback(
                        connection,
                        response.output_text,
                        response.latency_ms,
                        response.total_tokens,
                    ),
                )
            except Exception as exc:
                st.session_state["connection_feedback"] = ("error", str(exc))

        feedback = st.session_state.get("connection_feedback")
        if feedback:
            level, message = feedback
            if level == "success":
                st.success(message)
            else:
                st.error(message)

    supported_parameters = SUPPORTED_PARAMETERS_BY_MODE[ApiMode(st.session_state["api_mode"])]

    with fixed_tab:
        st.caption("这些参数会作为实验的固定基线参数参与对比。")
        st.slider(
            "Temperature",
            0.0,
            2.0,
            value=float(st.session_state["temperature"]),
            key="temperature",
            step=0.1,
            disabled=ExperimentParameter.TEMPERATURE not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.TEMPERATURE],
        )
        st.slider(
            "Top P",
            0.1,
            1.0,
            value=float(st.session_state["top_p"]),
            key="top_p",
            step=0.05,
            disabled=ExperimentParameter.TOP_P not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.TOP_P],
        )
        st.number_input(
            "Top K",
            min_value=1,
            max_value=500,
            value=int(st.session_state["top_k"]),
            step=1,
            key="top_k",
            disabled=ExperimentParameter.TOP_K not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.TOP_K],
        )
        st.number_input(
            "Max Tokens / Max Completion Tokens",
            min_value=16,
            max_value=4096,
            value=int(st.session_state["max_output_tokens"]),
            step=16,
            key="max_output_tokens",
            disabled=ExperimentParameter.MAX_OUTPUT_TOKENS not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.MAX_OUTPUT_TOKENS],
        )

    with advanced_tab:
        st.caption("这些参数用于更细粒度的控制，适合在基础参数之外做微调。")
        st.slider(
            "Repetition Penalty",
            0.8,
            2.0,
            value=float(st.session_state["repetition_penalty"]),
            key="repetition_penalty",
            step=0.05,
            disabled=ExperimentParameter.REPETITION_PENALTY not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.REPETITION_PENALTY],
        )
        st.slider(
            "Frequency Penalty",
            -2.0,
            2.0,
            value=float(st.session_state["frequency_penalty"]),
            key="frequency_penalty",
            step=0.1,
            disabled=ExperimentParameter.FREQUENCY_PENALTY not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.FREQUENCY_PENALTY],
        )
        st.slider(
            "Presence Penalty",
            -2.0,
            2.0,
            value=float(st.session_state["presence_penalty"]),
            key="presence_penalty",
            step=0.1,
            disabled=ExperimentParameter.PRESENCE_PENALTY not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.PRESENCE_PENALTY],
        )
        st.selectbox(
            "Reasoning Effort",
            options=REASONING_EFFORT_OPTIONS,
            index=REASONING_EFFORT_OPTIONS.index(st.session_state["reasoning_effort"])
            if st.session_state["reasoning_effort"] in REASONING_EFFORT_OPTIONS
            else 0,
            key="reasoning_effort",
            disabled=ExperimentParameter.REASONING_EFFORT not in supported_parameters,
            help=PARAMETER_HELP_TEXTS[ExperimentParameter.REASONING_EFFORT],
        )


@st.dialog("系统配置", width="medium", on_dismiss=_dismiss_connection_settings_dialog)
def _show_connection_settings_dialog() -> None:
    _render_connection_settings_content()
    st.divider()
    if st.button(
        "关闭",
        use_container_width=True,
        key="close_connection_settings_dialog",
    ):
        st.session_state["show_connection_settings_dialog"] = False
        st.rerun()


def _render_connection_settings() -> None:
    st.button(
        ":material/settings:",
        key="open_connection_settings_dialog",
        help="系统配置",
        on_click=_request_connection_settings_dialog,
        use_container_width=False,
    )


def _render_top_menu(
    connection: ConnectionConfig,
    primary_parameter: ExperimentParameter,
    estimated_calls: int,
) -> tuple[bool, bool]:
    return False, False


def _render_result_card(result) -> None:
    title = "基线结果" if result.is_baseline else f"{result.parameter_name}={result.parameter_value} / 第 {result.repeat_index} 次"
    with st.container(border=True):
        st.subheader(title)
        meta: list[str] = []
        if result.latency_ms is not None:
            meta.append(f"耗时: {result.latency_ms} ms")
        meta.append(f"字符数: {result.output_chars}")
        if result.total_tokens is not None:
            meta.append(f"总 tokens: {result.total_tokens}")
        if result.finish_reason:
            meta.append(f"finish_reason: {result.finish_reason}")
        st.caption(" | ".join(meta))

        if result.error_message:
            st.error(result.error_message)
        else:
            st.write(result.output_text or "(空输出)")
            if result.raw_response:
                with st.expander("查看原始响应"):
                    st.json(result.raw_response)


def _render_result_overview(results) -> None:
    success_count = len([item for item in results if not item.error_message])
    failure_count = len([item for item in results if item.error_message])
    avg_latency = 0
    latency_items = [item.latency_ms for item in results if item.latency_ms is not None]
    if latency_items:
        avg_latency = int(sum(latency_items) / len(latency_items))

    col1, col2, col3 = st.columns(3)
    col1.metric("成功结果", success_count)
    col2.metric("失败结果", failure_count)
    col3.metric("平均耗时", f"{avg_latency} ms")


def _render_knowledge_base() -> None:
    st.caption("数据来源：概念.md。可按分类、关键词和建议值检索术语。")

    search_query = st.text_input(
        "搜索术语",
        placeholder="例如 Temperature、Reasoning、1.0",
        key="knowledge_base_search_query",
    )
    selected_categories = st.multiselect(
        "筛选分类",
        options=TERM_CATEGORY_ORDER,
        default=TERM_CATEGORY_ORDER,
        key="knowledge_base_categories",
    )

    matched_terms = search_knowledge_items(search_query, selected_categories)
    if matched_terms:
        term_rows = [
            {
                "分类": item.category,
                "参数": item.parameter,
                "中文理解": item.chinese,
                "建议值/使用建议": item.suggestion,
            }
            for item in matched_terms
        ]
        st.dataframe(term_rows, use_container_width=True, hide_index=True)

        detail_options = [f"{item.category}｜{item.parameter}" for item in matched_terms]
        selected_detail = st.selectbox(
            "查看术语详情",
            options=detail_options,
            key="knowledge_base_term_detail",
        )
        selected_term = matched_terms[detail_options.index(selected_detail)]
        with st.container(border=True):
            st.markdown(f"**{selected_term.parameter}**")
            st.write(f"分类：{selected_term.category}")
            st.write(f"中文理解：{selected_term.chinese}")
            st.write(f"建议值/使用建议：{selected_term.suggestion}")
    else:
        st.info("没有找到匹配的术语，可以尝试清空搜索词或切换分类。")

    st.divider()
    st.subheader("API Mode 对照")
    api_mode_query = st.text_input(
        "搜索接口模式",
        placeholder="例如 openai、Ollama、responses",
        key="knowledge_base_api_mode_search_query",
    )
    matched_modes = search_api_mode_items(api_mode_query)
    if matched_modes:
        mode_rows = [
            {
                "接口类型": item.mode,
                "请求路径": item.request_path,
                "典型平台": item.typical_platform,
                "适合场景": item.scenario,
            }
            for item in matched_modes
        ]
        st.dataframe(mode_rows, use_container_width=True, hide_index=True)
    else:
        st.info("没有找到匹配的接口模式。")


def _render_input_overview(
    request_payload: dict[str, object] | None,
) -> None:
    with st.container(border=True):
        if request_payload:
            st.json(request_payload)
        else:
            st.info("还没有原始请求数据。请先点击“开始实验”，或在清空数据后重新运行实验。")


def _build_input_request_payload(
    connection: ConnectionConfig,
    primary_parameter: ExperimentParameter,
    candidate_values: list[str],
) -> dict[str, object]:
    return {
        "connection": {
            "api_mode": connection.api_mode.value,
            "base_url": connection.base_url,
            "api_key": "***" if connection.api_key else "",
            "model_id": connection.model_id,
        },
        "experiment": {
            "primary_parameter": primary_parameter.value,
            "candidate_values": candidate_values,
            "repeat_count": int(st.session_state["repeat_count"]),
            "include_baseline": bool(st.session_state["include_baseline"]),
        },
        "prompt": {
            "system_prompt": st.session_state.get("system_prompt", ""),
            "user_prompt": st.session_state.get("user_prompt", ""),
            "source_text": st.session_state.get("source_text", ""),
        },
        "fixed_parameters": {
            "temperature": float(st.session_state["temperature"]),
            "top_p": float(st.session_state["top_p"]),
            "top_k": int(st.session_state["top_k"]),
            "max_output_tokens": int(st.session_state["max_output_tokens"]),
            "repetition_penalty": float(st.session_state["repetition_penalty"]),
            "frequency_penalty": float(st.session_state["frequency_penalty"]),
            "presence_penalty": float(st.session_state["presence_penalty"]),
            "reasoning_effort": str(st.session_state["reasoning_effort"]),
        },
    }


def _group_results_by_parameter_value(results):
    groups = OrderedDict()
    for item in results:
        groups.setdefault(item.parameter_value, []).append(item)
    return groups


def _render_mode_hint(api_mode: ApiMode, supported_parameters: list[ExperimentParameter]) -> None:
    supported_labels = "、".join(PARAMETER_LABELS[item] for item in supported_parameters)
    st.info(f"{API_MODE_NOTES[api_mode]}\n\n第一阶段支持的主实验参数: {supported_labels}")


def _render_task_template_header(api_mode: ApiMode, supported_parameters: list[ExperimentParameter]) -> None:
    supported_labels = "、".join(PARAMETER_LABELS[item] for item in supported_parameters)
    title_col, help_col = st.columns([6, 1], vertical_alignment="center")
    with title_col:
        st.markdown("### 任务模板")
    with help_col:
        st.button(
            ":material/history:",
            key="task_template_help_button",
            help="版本说明",
            on_click=_toggle_task_template_help,
            use_container_width=False,
        )

    if st.session_state["show_task_template_help"]:
        st.caption("项目版本说明")
        st.caption("当前实现是参数实验工具的第一阶段，重点是单页实验台、真实 API 连接、固定参数对比和结果总结。")
        st.caption(f"第一阶段支持的主实验参数: {supported_labels}")


def _render_parameter_caption(primary_parameter: ExperimentParameter) -> None:
    st.caption(PARAMETER_HELP_TEXTS[primary_parameter])


@st.dialog("术语查询", width="medium", on_dismiss=_dismiss_knowledge_base_dialog)
def _show_knowledge_base_dialog() -> None:
    _render_knowledge_base()
    st.divider()
    if st.button(
        "关闭",
        use_container_width=True,
        key="close_knowledge_base_dialog",
    ):
        st.session_state["show_knowledge_base_dialog"] = False
        st.rerun()


def _render_knowledge_base_popover() -> None:
    st.button(
        ":material/help:",
        key="open_knowledge_base_dialog",
        help="术语查询",
        on_click=_request_knowledge_base_dialog,
        use_container_width=False,
    )


def _render_experiment_plan_panel(supported_parameters: list[ExperimentParameter]) -> tuple[bool, bool]:
    with st.container(border=True):
        current_status_label, current_status_class, _ = _get_connection_status_info(current_connection)
        title_col, status_col, action_col = st.columns([6, 2.5, 1.6], vertical_alignment="center")
        with title_col:
            st.markdown("### 实验计划")
        with status_col:
            st.markdown(
                f"""
                <div class="top-menu-meta-row" style="margin-bottom: 0; justify-content: flex-end;">
                    <span class="toolbar-pill {current_status_class}">{escape(current_status_label)}</span>
                    <span class="toolbar-meta">{escape(API_MODE_LABELS[current_connection.api_mode])}</span>
                    <span class="toolbar-meta">{escape(current_connection.model_id or '模型未设置')}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with action_col:
            settings_col, help_col = st.columns([1, 1])
            with settings_col:
                _render_connection_settings()
            with help_col:
                _render_knowledge_base_popover()
        if ExperimentParameter(st.session_state["primary_parameter"]) not in supported_parameters:
            st.session_state["primary_parameter"] = supported_parameters[0].value

        st.caption("当前主实验参数在实验运行时会被待测值覆盖；固定参数里的同名字段只影响基线结果。")

        row_template = [1.8, 4.0, 2.6, 1.4]

        parameter_row = st.columns(row_template, vertical_alignment="center")
        with parameter_row[0]:
            st.markdown('<div class="plan-row-title">主实验参数</div>', unsafe_allow_html=True)
        with parameter_row[1]:
            primary_parameter_value = st.selectbox(
                "主实验参数",
                options=[parameter.value for parameter in supported_parameters],
                format_func=lambda value: PARAMETER_LABELS[ExperimentParameter(value)],
                key="primary_parameter",
                label_visibility="collapsed",
            )
        with parameter_row[2]:
            st.markdown(f'<div class="plan-row-note">{PARAMETER_HELP_TEXTS[ExperimentParameter(primary_parameter_value)]}</div>', unsafe_allow_html=True)
        with parameter_row[3]:
            st.markdown('<div class="plan-row-action"></div>', unsafe_allow_html=True)
        primary_parameter = ExperimentParameter(primary_parameter_value)

        if st.session_state["last_primary_parameter"] != primary_parameter_value:
            st.session_state["candidate_values"] = DEFAULT_CANDIDATE_VALUE_TEXT[primary_parameter]
            st.session_state["last_primary_parameter"] = primary_parameter_value

        values_row = st.columns([1.8, 4.0, 1.5, 2.5], vertical_alignment="center")
        with values_row[0]:
            st.markdown('<div class="plan-row-title">待测值列表</div>', unsafe_allow_html=True)
        with values_row[1]:
            st.text_input(
                "待测值列表",
                key="candidate_values",
                help="用英文逗号分隔，例如 0, 0.2, 0.5",
                label_visibility="collapsed",
            )
        with values_row[2]:
            st.button(
                "恢复默认",
                key="reset_candidate_values",
                use_container_width=True,
                on_click=_reset_candidate_values,
                args=(primary_parameter_value,),
            )
        with values_row[3]:
            st.markdown('<div class="plan-row-note">用英文逗号分隔，例如 0, 0.2, 0.5</div>', unsafe_allow_html=True)

        repeat_row = st.columns(row_template, vertical_alignment="center")
        with repeat_row[0]:
            st.markdown('<div class="plan-row-title">每个值重复次数</div>', unsafe_allow_html=True)
        with repeat_row[1]:
            st.number_input(
                "每个值重复次数",
                min_value=1,
                max_value=3,
                step=1,
                key="repeat_count",
                label_visibility="collapsed",
            )
        with repeat_row[2]:
            st.markdown('<div class="plan-row-note">建议先从 1 开始，便于观察差异</div>', unsafe_allow_html=True)
        with repeat_row[3]:
            st.markdown('<div class="plan-row-action"></div>', unsafe_allow_html=True)

        options_row = st.columns(row_template, vertical_alignment="center")
        with options_row[0]:
            st.markdown('<div class="plan-row-title">自动生成基线</div>', unsafe_allow_html=True)
        with options_row[1]:
            st.checkbox("自动生成基线", key="include_baseline", label_visibility="collapsed")
        with options_row[2]:
            st.markdown('<div class="plan-row-note">开启后会先补一条基线，便于结果对比</div>', unsafe_allow_html=True)
        with options_row[3]:
            st.markdown('<div class="plan-row-action"></div>', unsafe_allow_html=True)

        estimated_calls = (1 if st.session_state["include_baseline"] else 0) + max(
            1,
            len([item for item in st.session_state["candidate_values"].split(",") if item.strip()]),
        ) * int(st.session_state["repeat_count"])

        button_row = st.columns([2.1, 2.7, 1.2, 1.2], vertical_alignment="center")
        with button_row[0]:
            st.markdown(
                f'<div class="plan-footer-shell"><span class="plan-footer-label">预计请求次数</span><span class="plan-footer-value">{estimated_calls}</span></div>',
                unsafe_allow_html=True,
            )
        with button_row[1]:
            st.markdown('<div class="plan-footer-note">会随待测值数量和重复次数自动变化</div>', unsafe_allow_html=True)
        with button_row[2]:
            start_run = st.button(
                "开始实验",
                use_container_width=True,
                type="primary",
                on_click=_dismiss_all_dialogs,
            )
        with button_row[3]:
            clear_results = st.button(
                "清空数据",
                use_container_width=True,
                on_click=_dismiss_all_dialogs,
            )

    return start_run, clear_results


ensure_state()

current_connection = _build_connection()
_sync_connection_feedback(current_connection)

api_mode = ApiMode(st.session_state["api_mode"])
supported_parameters = SUPPORTED_PARAMETERS_BY_MODE[api_mode]
if ExperimentParameter(st.session_state["primary_parameter"]) not in supported_parameters:
    st.session_state["primary_parameter"] = supported_parameters[0].value

_inject_layout_styles()

start_run, clear_results = _render_experiment_plan_panel(supported_parameters)

if st.session_state["show_connection_settings_dialog"]:
    _show_connection_settings_dialog()
elif st.session_state["show_knowledge_base_dialog"]:
    _show_knowledge_base_dialog()

with st.sidebar:
    _render_task_template_header(api_mode, supported_parameters)
    selected_template = st.selectbox(
        "任务模板",
        options=list(TASK_TEMPLATES.keys()),
        key="selected_template",
        label_visibility="collapsed",
    )
    st.caption(TASK_TEMPLATES[selected_template].description)
    if st.button("载入模板内容", use_container_width=True):
        _load_template_fields(selected_template, overwrite=True)
    st.text_area("System Prompt", key="system_prompt", height=100)
    st.text_area("User Prompt", key="user_prompt", height=100)
    st.text_area("原始材料", key="source_text", height=180)

if clear_results:
    _clear_results()

if start_run:
    progress = st.progress(0, text="准备实验计划...")
    try:
        connection = _build_connection()
        _validate_connection(connection)
        prompt = _build_prompt()
        if not prompt.user_prompt:
            raise ValueError("User Prompt 不能为空。")

        primary_parameter = ExperimentParameter(st.session_state["primary_parameter"])
        candidate_values = parse_candidate_values(primary_parameter, st.session_state["candidate_values"])
        plan = ExperimentPlan(
            connection=connection,
            prompt=prompt,
            primary_parameter=primary_parameter,
            candidate_values=candidate_values,
            fixed_parameters=_build_fixed_parameters(),
            repeat_count=int(st.session_state["repeat_count"]),
            include_baseline=bool(st.session_state["include_baseline"]),
        )
        st.session_state["input_request_json"] = _build_input_request_payload(
            connection,
            primary_parameter,
            candidate_values,
        )
        provider = build_provider(connection)

        def on_progress(completed: int, total: int, message: str) -> None:
            progress.progress(completed / total if total else 1.0, text=message)

        results = run_experiment_plan(provider, plan, progress_callback=on_progress)
        st.session_state["results"] = results
        st.session_state["summary"] = build_summary(results, plan.primary_parameter)
        st.session_state["manual_notes"] = ""
        progress.progress(1.0, text="实验完成")
    except Exception as exc:
        st.session_state["results"] = []
        st.session_state["summary"] = ""
        progress.empty()
        st.error(str(exc))

tab_input, tab_compare, tab_metrics, tab_summary = st.tabs(["输入展示", "输出对比", "指标汇总", "结论总结"])
results = st.session_state.get("results", [])

with tab_input:
    _render_input_overview(st.session_state.get("input_request_json"))

with tab_compare:
    if not results:
        st.info("还没有实验结果。请先在顶部工具菜单完成连接设置，然后点击“开始实验”。")
    else:
        _render_result_overview(results)
        baseline_results = [item for item in results if item.is_baseline]
        non_baseline_results = [item for item in results if not item.is_baseline]

        if baseline_results:
            st.markdown("### 基线")
            _render_result_card(baseline_results[0])

        if non_baseline_results:
            st.markdown("### 参数对比")
            grouped_results = _group_results_by_parameter_value(non_baseline_results)
            for parameter_value, group in grouped_results.items():
                label = PARAMETER_LABELS[ExperimentParameter(group[0].parameter_name)]
                with st.expander(f"{label} = {parameter_value}", expanded=len(grouped_results) == 1):
                    columns = st.columns(2)
                    for index, item in enumerate(group):
                        with columns[index % 2]:
                            _render_result_card(item)

with tab_metrics:
    if not results:
        st.info("运行实验后，这里会显示统一的结果指标。")
    else:
        _render_result_overview(results)
        rows = []
        for item in results:
            rows.append(
                {
                    "是否成功": "否" if item.error_message else "是",
                    "是否基线": "是" if item.is_baseline else "否",
                    "参数": PARAMETER_LABELS[ExperimentParameter(item.parameter_name)],
                    "参数值": item.parameter_value,
                    "重复次数": item.repeat_index,
                    "字符数": item.output_chars,
                    "耗时(ms)": item.latency_ms,
                    "总 tokens": item.total_tokens,
                    "prompt tokens": item.prompt_tokens,
                    "completion tokens": item.completion_tokens,
                    "finish reason": item.finish_reason,
                    "错误": item.error_message,
                }
            )
        st.dataframe(rows, use_container_width=True, hide_index=True)

with tab_summary:
    if not results:
        st.info("运行实验后，这里会生成规则化总结。")
    else:
        st.markdown("### 自动总结")
        st.write(st.session_state.get("summary", ""))
        st.markdown("### 人工观察记录")
        st.text_area("请记录你观察到的变化，例如“更稳”“更发散”“更完整”", key="manual_notes", height=140)
        st.markdown("### 人工观察建议")
        st.write("1. 先看输出是否更稳定。")
        st.write("2. 再看长度、耗时和 finish reason 是否明显变化。")
        st.write("3. 最后结合任务类型判断结果是更好，还是只是更长。")
