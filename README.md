# 参数实验工具（第一阶段骨架）

这个子项目用于承接“真实 API 版参数实验工具”的第一阶段实现。

## 第一阶段目标

1. 能填写 API Mode、Base URL、API Key、Model ID。
2. 能测试连接。
3. 能配置任务模板或自定义提示词。
4. 能一次只选择 1 个主实验参数。
5. 能批量运行同一参数的多组值。
6. 能显示基线结果、输出对比和自动总结。
7. 能在项目内直接查询 [概念.md](../概念.md) 提炼出的术语、中文理解和建议值。

## 目录结构

```text
parameter_lab/
  app.py
  requirements.txt
  .streamlit/
    config.toml
  src/
    parameter_lab/
      __init__.py
      models.py
      templates.py
      runner.py
      providers/
        __init__.py
        base.py
        openai_compatible.py
        openai_responses.py
        ollama.py
```

## 快速开始

推荐使用 Python 3.10、3.11 或 3.12。

如果你已经用其他 Python 版本创建过 `.venv`，并且安装依赖时报了解析冲突，建议先删除现有 `.venv` 再重建。

```powershell
cd parameter_lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

如果你想避免激活虚拟环境，也可以直接这样执行：

```powershell
cd parameter_lab
python -m venv .venv
.\.venv\Scripts\python -m pip install --upgrade pip
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.headless true
```

## 当前范围

当前骨架优先面向第一阶段，已按以下模式留出适配层：

1. OpenAI 兼容接口
2. OpenAI Responses
3. Ollama

## 连接设置持久化

连接设置中的 API Mode、Base URL、API Key、Model ID 会自动保存到项目独立的 [parameter_lab/.local/connection_settings.json](parameter_lab/.local/connection_settings.json) 本地配置文件中。

应用会优先读取这个 .local 文件；如果你之前已经在旧位置保存过配置，也会自动兼容读取一次。

.local 目录已经加入忽略列表，不会默认进入版本控制。

第二阶段和第三阶段能力请参考 [项目版本说明.md](../项目版本说明.md)。