# DeepSeek Tool Calling & Multi-Protocol Agent Proxy (v2.0)

本代理为本地部署的 DeepSeek 模型（如 DeepSeek-V4-Flash / V3 / R1 / vLLM / SGLang / Ollama 等）提供全套**最新 Agent 工具调用规范**、**深度思考增强**、**1M 超长上下文防溢出与长文本无缝自动续写**，以及 **OpenAI Chat / OpenAI Responses / Anthropic Messages 三协议全兼容**。

同时提供 **Windows 独立桌面软件 (EXE)**、**Docker / 飞牛 NAS 容器部署** 与 **Android 原生 Kotlin APK (`android-app/`)**。

---

## 🌟 v2.0 核心能力总览

### 1. 最新 Agent 协议与工具调用全兼容
- **OpenAI Chat Completions** (`/v1/chat/completions`, `/v1/models`)：支持 `tools`、`tool_choice`、`parallel_tool_calls`、`reasoning_effort`、`reasoning`、`enable_thinking`、`response_format` (`json_schema` / `json_object`)，大参数（如 50KB 代码文件）自动分块平滑流式下发。
- **Anthropic Messages** (`/v1/messages`, `/anthropic/v1/messages`, `/v1/messages/count_tokens`)：兼容 Claude Code、Anthropic SDK，支持 `thinking: {type: "enabled"|"adaptive"|"disabled", budget_tokens}`、`output_config.effort`、内置工具 Schema（`text_editor_*` / `str_replace_editor`、`bash_*`、`web_search_*`、`web_fetch_*`、`computer_*`、`memory_*`）、`redacted_thinking` 与 `cache_control` 字段兼容。
- **OpenAI Responses API** (`/v1/responses`, `/v1/responses/{id}`, `/v1/responses/{id}/input_items`, `/v1/responses/input_tokens`)：兼容 Codex CLI 与 OpenAI Agents SDK，支持 `previous_response_id`、`reasoning.summary` 事件流（`response.reasoning_summary_text.delta/done`）、`text.format` 结构化输出，以及 `custom`（如 `apply_patch`）、`shell` / `local_shell` 工具调用。
- **多形态容错解析 + 深度 Schema 校验自修正**：
  - 兼容 XML `<tool_calls>`、DeepSeek 原生标记、DSML、Qwen/Mistral/JSON 代码块围栏、截断 JSON 闭合、词序颠倒/拼写模糊匹配及 `enum` 吸附。
  - 深层校验 `required`、JSON 类型（含 `bool` 与 `int` 严格区分）、`enum`、`minimum`/`maximum`、`minItems` 与畸形 XML 抢救；校验失败自动携带精确 Schema 反馈发起多轮自修正重试（默认最多 2 次）。
  - 无外部工具时可选开启零依赖代理内置 `WebSearch / WebFetch` 多轮联网闭环（客户端自带 `tools` 时自动让渡执行权）。

### 2. 深度思考增强 (`thinking_mode` / `default_reasoning_effort`)
- 支持全局模式 `auto` / `always` / `off` 与强度 `low` / `medium` / `high` / `max`，自动衔接客户端 `reasoning_effort`、`thinking`、`output_config.effort`、`enable_thinking` 参数（上游若报 HTTP 400 不支持推理字段则自动降级剥离重试）。
- 兼容 `<think>`、`<reasoning>`、`<thought>`、`<|thought|>` 多种思考标签，并具备**未闭合 `<think>` 抢救机制**：若模型在思考中忘记写 `</think>` 直接发起 `<tool_calls>`，流式状态机会自动闭合思考块并精准解析工具调用。

### 3. 长文本与 1M 超长上下文韧性 (`context_manager.py`)
- **DeepSeek-V4-Flash 原生规格默认护航**：默认 `context_length = 1048576` (1M)、`max_output_tokens = 393216` (384K)，内置中英文+代码感知的精确 Token 估算器。
- **主动 + 被动双层长上下文防溢出压缩 (`enable_context_compression`)**：
  - 主动压缩：永不破坏系统提示词与最新对话，按阶段对历史冗长 `<tool_response>` 执行首尾保留折叠、必要时汇总最早中间轮次。
  - 被动恢复：若上游真实窗口小于配置并抛出 HTTP 400 `maximum context length` / `context_length_exceeded`，代理自动解析真实上限、即时压缩历史消息并重试，避免 Agent 长会话崩溃。
- **长文本截断无缝自动续写 (`enable_auto_continue`)**：纯长文本生成触顶（`finish_reason == "length"`）时自动发起续写轮次，并在拼接处进行智能前缀重叠去重（最高默认 3 轮）。
- **流式心跳保活 (`enable_sse_keepalive`)**：在 1M 上下文 Prefill 或长时间深度思考静默期间定时下发 SSE 心跳（OpenAI/Responses `: keep-alive`、Anthropic `event: ping`），防止客户端超时断流。

### 4. 可视化控制台与实时监控
- 网页后台 (`http://127.0.0.1:5002/admin`)：实时指标卡片（总请求/活跃流/工具解析/自动纠错/长文本续写/上下文压缩/估算 Token）、实时日志面板、上游测速、一键“思考 + Tool Calling”端到端诊断按钮及全项配置热更新。
- 桌面端 GUI (`gui_app.py` / `ToolProxy.exe`)：支持启动后自动最小化到系统托盘、Windows 开机自启与全配置项管理。

---

## 💻 快速运行与打包

```bash
# 1. 复制配置模板并修改上游地址
cp config.example.json config.json

# 2. 启动桌面 GUI 控制台（自动托盘驻留）
python gui_app.py

# 3. 无界面命令行模式
python main.py

# 4. 运行完整自动化测试套件
python -m unittest test_suite.py test_leak_prevention.py test_agent_resilience.py -v

# 5. 编译 Windows 独立 EXE
python build_exe.py
```

### Docker 部署
```bash
docker compose up -d --build
```

### Android 原生 APK
参见仓库根目录的 `android-app/README.md` 与 GitHub Actions 自动构建工作流 `.github/workflows/build-android.yml`。
