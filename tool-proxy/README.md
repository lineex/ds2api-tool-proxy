# Tool Calling & Multi-Protocol Proxy for Local DeepSeek API

本代理服务用于为你机房部署的本地 DeepSeek 模型（或任意不支持原生 Tool Calling 的模型）添加全套 **Tool Calling**、**Anthropic (Claude) 协议** 以及 **OpenAI Responses API 协议** 支持。同时支持 Windows 桌面运行与飞牛 NAS (fnOS / Docker) 容器化部署。

---

## 🌟 核心特性与架构优化

- 🛠️ **全套 Tool Calling 原生解析引擎**：
  - 自动识别并提取 XML (`<tool_calls>`, `<invoke>`)、DeepSeek 原生格式 (`<｜tool calls begin｜>...`)、Hermes/Qwen JSON、代码块 JSON 等多形态工具调用。
  - 支持多参数复杂数据类型自动反序列化（数字、负浮点数、布尔值、嵌套 JSON 对象、列表）。
  - 支持多轮工具调用闭环与自动合并连续工具返回，严格匹配大模型对话交替轮次规范。
  - 支持 `<think>...</think>` 推理内容与工具调用的清晰解耦与实时流式折叠推送 (`reasoning_content` / Anthropic `thinking` 块)。
- 🔄 **三协议无缝兼容**：
  - **OpenAI Chat Completions** (`/v1/chat/completions`)：流式与非流式全支持，流式输出自动填充每个工具项的 `index`，兼容 Cursor、Roo Code、Chatbox、Cherry Studio 等。
  - **Anthropic Claude Messages** (`/v1/messages` / `/anthropic/v1/messages`)：无缝支持 Claude Code 与 Anthropic SDK，提供 `tool_use`、`tool_result` 及 `thinking` 原生块。
  - **OpenAI Responses API** (`/v1/responses`)：支持新一代 Responses 格式，含 `function_call_output` 输入解析与标准事件流。
- ⚡ **超弹性双向流驱动架构**：
  - 针对机房部署的 vLLM / MTP Speculative 推理后端优化，使用线程流适配器保障网络抗抖动，彻底杜绝 `WinError 10054`、连接过早重置及网关超时问题。
  - 自动规避局域网/IDC 私网 IP 被系统本地代理/VPN 意外拦截的问题 (`trust_env=False`)。
- 🖥️ **全平台部署支持**：
  - **飞牛 NAS (fnOS)**：提供一键部署脚本、`Dockerfile` 及 `docker-compose.yml`，一键部署在 NAS Docker 编排中。
  - **Windows 独立 EXE 软件**：内置暗色调图形化控制界面，提供可视化状态监控、托盘驻留与开机自启。
  - **网页 Web 控制台**：访问 `http://<IP>:5002/admin` 即可在线热更新配置。

---

## 🚀 部署至飞牛 NAS (192.168.1.100)

### 方式一：使用一键自动化部署脚本（推荐）

在你的本地终端或命令行中执行：
```bash
python deploy_fnos.py <NAS用户名> [NAS密码]
```
脚本会自动：
1. 打包最新代理服务代码及配置文件
2. 通过 SSH/SFTP 上传至飞牛 NAS (`192.168.1.100`)
3. 在 NAS 上自动执行 `docker compose up -d --build` 构建并启动容器
4. 验证局域网健康状态并输出所有访问端点

### 方式二：飞牛 NAS Web 界面 (Docker 编排) 部署

1. 打开飞牛 NAS 管理网页：`http://192.168.1.100:5666`
2. 打开“Docker”应用 -> 点击左侧“项目 (Compose)” -> 点击“创建项目”
3. 项目名称填写 `deepseek-tool-proxy`，在路径中选择新建一个文件夹（例如 `docker/tool-proxy`）
4. 将本项目根目录下的 `docker-compose.yml`、`Dockerfile`、`requirements.txt`、`config.json` 以及代码文件放入该目录
5. 点击“构建并启动”即可在后台运行。

### 方式三：NAS 终端手动部署

登录 NAS 终端后执行：
```bash
mkdir -p /vol1/1000/docker/tool-proxy
cd /vol1/1000/docker/tool-proxy
# 上传代码至该目录后执行：
docker compose up -d --build
```

---

## 💻 本地 Windows 运行

### 方式一：运行打包好的独立可执行软件 (EXE)
1. 进入目录 `dist/ToolProxy/` 
2. 双击运行 **`ToolProxy.exe`**，点击“▶ 启动服务”即可。

### 方式二：命令行启动
```bash
# 启动 GUI 界面
python gui_app.py

# 纯命令行模式运行
python main.py
```

---

## 🧪 测试套件与验证

本代理内置双层完备测试：

1. **协议单元测试**（测试工具解析、类型还原、多轮对话）：
```bash
python test_suite.py
```

2. **上游真实模型联调测试**（对接机房真实 DeepSeek 模型）：
```bash
python test_live_upstream.py
```

---

## ⚙️ 配置文件说明 (`config.json`)

```json
{
  "upstream_base_url": "http://10.240.232.106:9600",
  "upstream_api_key": "",
  "proxy_port": 5002,
  "proxy_host": "0.0.0.0",
  "proxy_api_keys": [
    "sk-tool-proxy-secret"
  ],
  "default_model": "dsv4",
  "timeout_seconds": 3000
}
```

---

## 🔌 客户端接入示例

服务部署后，服务地址为 `http://192.168.1.100:5002`（如果运行在飞牛 NAS）或 `http://127.0.0.1:5002`（如果运行在本地电脑）：

### 1. 接入 Claude Code / Anthropic SDK
```bash
export ANTHROPIC_BASE_URL="http://192.168.1.100:5002"
export ANTHROPIC_API_KEY="sk-tool-proxy-secret"
```

### 2. 接入 Cursor / Roo Code / Cherry Studio / OpenAI SDK
- **Base URL**: `http://192.168.1.100:5002/v1`
- **API Key**: `sk-tool-proxy-secret`
- **模型名称**: `dsv4` 或 `deepseek-chat`
