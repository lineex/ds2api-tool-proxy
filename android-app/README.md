# DeepSeek Tool Proxy - Android 原生 APK 版 (`android-app`)

`android-app` 是针对 Android 手机/平板打造的**路线 1：Kotlin 原生轻量代理工程**，直接把 `tool-proxy` 的核心多协议代理与工具调用增强引擎原生移植到 Android 端运行。

## 核心特性

1. **纯原生轻量 HTTP/SSE 服务**：采用 Kotlin Coroutines + Ktor CIO + OkHttp，免 Python 运行时，兼容 OpenAI (`/v1/chat/completions`)、OpenAI Responses (`/v1/responses`)、Anthropic (`/anthropic/v1/messages`、`/v1/messages`)。
2. **完整移植 Tool-Calling 增强引擎**：
   - 多格式解析（XML `<tool_calls>`、DeepSeek 原生标记、DSML、Qwen/Mistral/JSON 围栏、截断修复与零泄露流式状态机 `UnifiedStreamParser`）
   - 模糊工具名匹配（词序调换/拼写纠偏）+ 参数键名与 `enum` 值自动吸附
   - Schema 校验与 1 次异常自修正重试（`enable_auto_repair`）
   - 无客户端工具时可选开启代理内置 `WebSearch / WebFetch`（`enable_builtin_websearch`）
   - DeepSeek-V4-Flash 默认上下文/输出防护（`1048576` / `393216`）与上游 HTTP 400 自动降级重试
3. **Android 后台常驻保活**：
   - 前台服务 `ProxyForegroundService`（`foregroundServiceType="dataSync"`）+ 通知栏实时状态与“重启/停止”快捷按钮
   - `PARTIAL_WAKE_LOCK` + Wi-Fi 低延迟锁防止息屏断流
   - 一键“忽略电池优化”跳转 + `BOOT_COMPLETED` 开机自启
4. **离线 WebView 控制台**：内置 [admin.html](file:///d:/AIcodex/ds2api/android-app/app/src/main/assets/admin.html)，支持查看本机 `127.0.0.1` 与局域网 Wi-Fi IP 地址、一键复制、实时日志查看与上游测试。

## 构建 APK 的两种方式

### 方式 A：GitHub Actions 云端零配置编译（推荐，无需本地装 SDK）
工作流文件位于 [build-android.yml](file:///d:/AIcodex/ds2api/.github/workflows/build-android.yml)。将仓库推送到 GitHub 后，在 Actions 页面运行 **Build Android APK**，即可直接下载编译好的 `DeepSeekToolProxy-debug-apk`（可直接手机安装）。

### 方式 B：本机 Windows 编译
1. 安装 **JDK 17** 与 **Android Studio / Android SDK 35**（并在环境变量配置 `JAVA_HOME`、`ANDROID_HOME`）。
2. 用 Android Studio 直接打开 `android-app` 目录，或安装 Gradle 8.10.2 后在 `android-app` 目录执行：
   ```powershell
   powershell -ExecutionPolicy Bypass -File .\build_apk.ps1
   ```
   编译产物会输出到 `android-app/dist/DeepSeekToolProxy-debug.apk`。
