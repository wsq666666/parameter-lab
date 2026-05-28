from __future__ import annotations

from statistics import mean
from typing import Any, Callable

from parameter_lab.models import ExperimentPlan, ExperimentResult, ExperimentParameter, PARAMETER_LABELS
from parameter_lab.providers.base import ModelProvider, ProviderError


ProgressCallback = Callable[[int, int, str], None]


def run_experiment_plan(
    provider: ModelProvider,
    plan: ExperimentPlan,
    progress_callback: ProgressCallback | None = None,
) -> list[ExperimentResult]:
    results: list[ExperimentResult] = []
    total_steps = (1 if plan.include_baseline else 0) + len(plan.candidate_values) * plan.repeat_count
    completed = 0

    if plan.include_baseline:
        results.append(_run_once(provider, plan, is_baseline=True, parameter_value="baseline", repeat_index=1))
        completed += 1
        _notify(progress_callback, completed, total_steps, "已完成基线结果")

    for value in plan.candidate_values:
        overridden = plan.fixed_parameters.with_override(plan.primary_parameter, value)
        for repeat_index in range(1, plan.repeat_count + 1):
            results.append(
                _run_once(
                    provider,
                    plan,
                    is_baseline=False,
                    parameter_value=str(value),
                    repeat_index=repeat_index,
                    overridden_parameters=overridden,
                )
            )
            completed += 1
            _notify(progress_callback, completed, total_steps, f"已完成 {plan.primary_parameter.value}={value} 第 {repeat_index} 次")

    return results


def build_summary(results: list[ExperimentResult], parameter: ExperimentParameter) -> str:
    baseline = next((item for item in results if item.is_baseline and not item.error_message), None)
    successes = [item for item in results if not item.is_baseline and not item.error_message]
    failures = [item for item in results if item.error_message]
    success_count = len(results) - len(failures)

    if not results:
        return "还没有实验结果。"

    lines = [f"本次实验共生成 {len(results)} 条结果，成功 {success_count} 条，失败 {len(failures)} 条。"]

    if failures:
        lines.append(f"其中 {len(failures)} 条请求失败，建议先检查接口地址、模型名和参数兼容性。")

    if baseline:
        lines.append(f"基线结果长度为 {baseline.output_chars} 个字符，耗时约 {baseline.latency_ms or 0} ms。")

    if successes:
        avg_chars = int(mean(item.output_chars for item in successes))
        avg_latency = int(mean(item.latency_ms or 0 for item in successes))
        lines.append(f"非基线结果平均长度约 {avg_chars} 个字符，平均耗时约 {avg_latency} ms。")

        longest = max(successes, key=lambda item: item.output_chars)
        shortest = min(successes, key=lambda item: item.output_chars)
        slowest = max(successes, key=lambda item: item.latency_ms or 0)
        fastest = min(successes, key=lambda item: item.latency_ms or 0)

        lines.append(
            f"当前实验中最长输出出现在 {PARAMETER_LABELS[parameter]}={longest.parameter_value}，约 {longest.output_chars} 个字符；"
            f"最短输出出现在 {PARAMETER_LABELS[parameter]}={shortest.parameter_value}，约 {shortest.output_chars} 个字符。"
        )
        lines.append(
            f"响应最快的是 {PARAMETER_LABELS[parameter]}={fastest.parameter_value}，约 {fastest.latency_ms or 0} ms；"
            f"最慢的是 {PARAMETER_LABELS[parameter]}={slowest.parameter_value}，约 {slowest.latency_ms or 0} ms。"
        )

    if parameter == ExperimentParameter.MAX_OUTPUT_TOKENS:
        lines.append("这组实验应重点观察回答是否被截断，以及长度上限放宽后内容是否更完整。")
    elif parameter in {ExperimentParameter.TEMPERATURE, ExperimentParameter.TOP_P, ExperimentParameter.TOP_K}:
        lines.append("这组实验应重点观察结果是否更稳定，还是更发散。")
    elif parameter in {ExperimentParameter.REPETITION_PENALTY, ExperimentParameter.FREQUENCY_PENALTY, ExperimentParameter.PRESENCE_PENALTY}:
        lines.append("这组实验应重点观察重复是否减少，以及表达是否变得生硬。")
    elif parameter == ExperimentParameter.REASONING_EFFORT:
        lines.append("这组实验应重点观察回答结构、思考深度和响应耗时的变化。")

    lines.append(f"当前主实验参数为 {PARAMETER_LABELS[parameter]}，建议结合输出内容进行人工判断。")
    return "\n".join(lines)


def _run_once(
    provider: ModelProvider,
    plan: ExperimentPlan,
    is_baseline: bool,
    parameter_value: str,
    repeat_index: int,
    overridden_parameters: Any | None = None,
) -> ExperimentResult:
    parameters = overridden_parameters or plan.fixed_parameters
    try:
        response = provider.run_prompt(plan.prompt, parameters)
        return ExperimentResult(
            parameter_name=plan.primary_parameter.value,
            parameter_value=parameter_value,
            repeat_index=repeat_index,
            is_baseline=is_baseline,
            output_text=response.output_text,
            output_chars=len(response.output_text),
            latency_ms=response.latency_ms,
            total_tokens=response.total_tokens,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
            finish_reason=response.finish_reason,
            error_message=None,
            raw_response=response.raw_response,
        )
    except ProviderError as exc:
        return ExperimentResult(
            parameter_name=plan.primary_parameter.value,
            parameter_value=parameter_value,
            repeat_index=repeat_index,
            is_baseline=is_baseline,
            output_text="",
            output_chars=0,
            latency_ms=None,
            total_tokens=None,
            prompt_tokens=None,
            completion_tokens=None,
            finish_reason=None,
            error_message=str(exc),
            raw_response=None,
        )


def _notify(callback: ProgressCallback | None, completed: int, total: int, message: str) -> None:
    if callback is not None:
        callback(completed, total, message)