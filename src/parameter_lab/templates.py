from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TaskTemplate:
    name: str
    description: str
    system_prompt: str
    user_prompt: str
    source_text: str


TASK_TEMPLATES = {
    "概括": TaskTemplate(
        name="概括",
        description="适合观察输出稳定性和长度变化。",
        system_prompt="你是一个信息整理助手。",
        user_prompt="请用 3 点概括下面内容，尽量简洁，不要扩展新信息。",
        source_text="参数实验可以帮助初学者观察不同配置对输出风格、长度和稳定性的影响。",
    ),
    "改写": TaskTemplate(
        name="改写",
        description="适合观察随机性和表达风格变化。",
        system_prompt="你是一个中文润色助手。",
        user_prompt="请把下面这段话改写得更自然，保留原意。",
        source_text="这份说明适合零基础用户一步一步体验参数设置带来的变化。",
    ),
    "信息抽取": TaskTemplate(
        name="信息抽取",
        description="适合观察低温度下的稳定输出。",
        system_prompt="你是一个结构化信息抽取助手。",
        user_prompt="请提取下面内容中的时间、地点和任务，并用 3 条列表返回。",
        source_text="学生会通知：请各班班长于周五前提交运动会报名表，并于周四下午到办公室领取号码布。",
    ),
    "创意写作": TaskTemplate(
        name="创意写作",
        description="适合观察高温度和 Top P 对发散性的影响。",
        system_prompt="你是一个创意写作助手。",
        user_prompt="请根据下面的主题写一段短文，语气自然，允许适度发挥。",
        source_text="主题：第一次接触参数实验时，如何从混乱到建立直觉。",
    ),
}


DEFAULT_TEMPLATE_NAME = "概括"


def get_template(name: str) -> TaskTemplate:
    return TASK_TEMPLATES.get(name, TASK_TEMPLATES[DEFAULT_TEMPLATE_NAME])