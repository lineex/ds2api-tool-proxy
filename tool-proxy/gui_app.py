import os
import sys
import json
import time
import queue
import threading
import webbrowser
import httpx
import uvicorn
import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext

import pystray
from PIL import Image, ImageDraw

# Ensure current directory is in sys.path
from pathlib import Path
if getattr(sys, 'frozen', False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import config, save_config, CONFIG_FILE
from main import app
from autostart import is_auto_start_enabled, set_auto_start


def create_tray_icon_image():
    """Create a stylized program icon for the Windows system tray."""
    width, height = 64, 64
    image = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    # Background rounded rectangle
    draw.rounded_rectangle((2, 2, 62, 62), radius=16, fill="#4f46e5", outline="#38bdf8", width=3)
    # Stylized lightning bolt in center
    draw.polygon([(34, 8), (18, 34), (32, 34), (28, 56), (46, 28), (34, 28)], fill="#ffffff")
    return image

class QueueStdout:
    """Redirect stdout/stderr to a thread-safe Queue for Tkinter GUI display."""
    def __init__(self, log_queue, original_stream):
        self.log_queue = log_queue
        self.original_stream = original_stream

    def write(self, text):
        if self.original_stream:
            try:
                self.original_stream.write(text)
            except Exception:
                pass
        if text:
            self.log_queue.put(text)

    def flush(self):
        if self.original_stream:
            try:
                self.original_stream.flush()
            except Exception:
                pass

class ToolProxyGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("DeepSeek Tool Calling Proxy v2.0 控制台")
        self.root.geometry("940x860")
        self.root.minsize(850, 760)

        # Apply dark theme palette
        self.bg_color = "#0f172a"
        self.card_bg = "#1e293b"
        self.text_color = "#f8fafc"
        self.accent_color = "#6366f1"
        self.border_color = "#334155"

        self.root.configure(bg=self.bg_color)

        self.server_thread = None
        self.uvicorn_server = None
        self.is_running = False
        self.tray_icon = None

        self.log_queue = queue.Queue()

        self._setup_styles()
        self._build_ui()
        self._load_config_to_inputs()

        # Redirect stdout/stderr to GUI
        sys.stdout = QueueStdout(self.log_queue, sys.__stdout__)
        sys.stderr = QueueStdout(self.log_queue, sys.__stderr__)

        # Start log polling timer
        self.root.after(100, self._poll_logs)

        # Initialize System Tray
        self._setup_tray()

        # Intercept window close (X) to minimize to tray instead of quitting
        self.root.protocol("WM_DELETE_WINDOW", self.hide_to_tray)

        # Auto-start proxy on launch
        self.start_server()

        # Auto-minimize window to tray on launch
        self.root.after(500, self.hide_to_tray)

    def _setup_styles(self):
        style = ttk.Style()
        style.theme_use("clam")
        
        style.configure(".", background=self.bg_color, foreground=self.text_color)
        style.configure("TLabel", background=self.bg_color, foreground=self.text_color, font=("Microsoft YaHei", 9))
        style.configure("Header.TLabel", background=self.bg_color, foreground=self.text_color, font=("Microsoft YaHei", 14, "bold"))
        style.configure("SubHeader.TLabel", background=self.bg_color, foreground="#94a3b8", font=("Microsoft YaHei", 9))
        style.configure("StatusRun.TLabel", background="#166534", foreground="#4ade80", font=("Microsoft YaHei", 9, "bold"), padding=5)
        style.configure("StatusStop.TLabel", background="#991b1b", foreground="#fca5a5", font=("Microsoft YaHei", 9, "bold"), padding=5)

        style.configure("TButton", font=("Microsoft YaHei", 9, "bold"), padding=6, borderwidth=0)
        style.map("Primary.TButton", background=[("active", "#4f46e5"), ("!disabled", "#6366f1")], foreground=[("!disabled", "#ffffff")])
        style.map("Success.TButton", background=[("active", "#15803d"), ("!disabled", "#22c55e")], foreground=[("!disabled", "#ffffff")])
        style.map("Danger.TButton", background=[("active", "#b91c1c"), ("!disabled", "#ef4444")], foreground=[("!disabled", "#ffffff")])
        style.map("Secondary.TButton", background=[("active", "#475569"), ("!disabled", "#334155")], foreground=[("!disabled", "#ffffff")])

        style.configure("TEntry", fieldbackground="#0f172a", foreground="#ffffff", insertcolor="#ffffff")

    def _build_ui(self):
        # Header bar
        header_frame = tk.Frame(self.root, bg=self.bg_color, pady=10, padx=20)
        header_frame.pack(fill="x")

        title_sub_frame = tk.Frame(header_frame, bg=self.bg_color)
        title_sub_frame.pack(side="left")

        ttk.Label(title_sub_frame, text="⚡ DeepSeek Tool Calling Proxy", style="Header.TLabel").pack(anchor="w")
        ttk.Label(title_sub_frame, text="支持 OpenAI Chat / Responses 以及 Claude (Anthropic) 协议与 Tool Calling", style="SubHeader.TLabel").pack(anchor="w")

        self.status_label = ttk.Label(header_frame, text=" ● 服务未启动 ", style="StatusStop.TLabel")
        self.status_label.pack(side="right")

        # Main content split (Config Form Top / Log Box Bottom)
        main_frame = tk.Frame(self.root, bg=self.bg_color, padx=20, pady=5)
        main_frame.pack(fill="both", expand=True)

        # Config Card Frame
        config_card = tk.LabelFrame(main_frame, text=" ⚙️ 代理服务配置 ", bg=self.card_bg, fg=self.text_color, font=("Microsoft YaHei", 10, "bold"), padx=15, pady=10, bd=1, relief="solid")
        config_card.pack(fill="x", pady=5)

        # Row 1: Upstream Base URL & Upstream API Key
        row1 = tk.Frame(config_card, bg=self.card_bg)
        row1.pack(fill="x", pady=4)
        
        tk.Label(row1, text="上游 Base URL:", bg=self.card_bg, fg=self.text_color, width=15, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_upstream_url = ttk.Entry(row1)
        self.entry_upstream_url.pack(side="left", fill="x", expand=True, padx=(0, 15))

        tk.Label(row1, text="上游 API Key:", bg=self.card_bg, fg=self.text_color, width=12, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_upstream_key = ttk.Entry(row1, show="*")
        self.entry_upstream_key.pack(side="left", fill="x", expand=True)

        # Row 2: Default Model, Upstream Proxy & Timeout
        row2 = tk.Frame(config_card, bg=self.card_bg)
        row2.pack(fill="x", pady=4)

        tk.Label(row2, text="默认模型名称:", bg=self.card_bg, fg=self.text_color, width=15, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_default_model = ttk.Entry(row2, width=18)
        self.entry_default_model.pack(side="left", fill="x", expand=True, padx=(0, 12))

        tk.Label(row2, text="上游代理:", bg=self.card_bg, fg=self.text_color, width=9, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_upstream_proxy = ttk.Entry(row2, width=20)
        self.entry_upstream_proxy.pack(side="left", fill="x", expand=True, padx=(0, 12))

        tk.Label(row2, text="超时(s):", bg=self.card_bg, fg=self.text_color, width=8, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_timeout = ttk.Entry(row2, width=8)
        self.entry_timeout.pack(side="left")

        # Row 3: Proxy Port, Proxy Host, Proxy API Keys
        row3 = tk.Frame(config_card, bg=self.card_bg)
        row3.pack(fill="x", pady=4)

        tk.Label(row3, text="代理监听端口:", bg=self.card_bg, fg=self.text_color, width=15, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_proxy_port = ttk.Entry(row3, width=10)
        self.entry_proxy_port.pack(side="left", padx=(0, 15))

        tk.Label(row3, text="监听 IP 地址:", bg=self.card_bg, fg=self.text_color, width=12, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_proxy_host = ttk.Entry(row3, width=12)
        self.entry_proxy_host.pack(side="left", padx=(0, 15))

        tk.Label(row3, text="代理 API Key:", bg=self.card_bg, fg=self.text_color, width=12, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_proxy_keys = ttk.Entry(row3)
        self.entry_proxy_keys.pack(side="left", fill="x", expand=True)

        # Row 3b: Context Window & Max Output Tokens (DeepSeek V4 Flash defaults)
        row3b = tk.Frame(config_card, bg=self.card_bg)
        row3b.pack(fill="x", pady=4)

        tk.Label(row3b, text="上下文长度:", bg=self.card_bg, fg=self.text_color, width=15, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_context_length = ttk.Entry(row3b, width=14)
        self.entry_context_length.pack(side="left", padx=(0, 15))

        tk.Label(row3b, text="最大输出:", bg=self.card_bg, fg=self.text_color, width=12, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.entry_max_output = ttk.Entry(row3b, width=14)
        self.entry_max_output.pack(side="left", padx=(0, 15))

        tk.Label(row3b, text="(DeepSeek-V4-Flash: 1M=1048576 / 384K=393216)", bg=self.card_bg, fg="#94a3b8", anchor="w", font=("Microsoft YaHei", 8)).pack(side="left")

        # Row 3c: Thinking Mode & Reasoning Effort
        row3c = tk.Frame(config_card, bg=self.card_bg)
        row3c.pack(fill="x", pady=4)

        tk.Label(row3c, text="深度思考模式:", bg=self.card_bg, fg=self.text_color, width=15, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.var_thinking_mode = tk.StringVar(value=getattr(config, "thinking_mode", "auto"))
        self.combo_thinking_mode = ttk.Combobox(row3c, textvariable=self.var_thinking_mode, values=["auto", "always", "off"], state="readonly", width=12)
        self.combo_thinking_mode.pack(side="left", padx=(0, 15))

        tk.Label(row3c, text="思考强度:", bg=self.card_bg, fg=self.text_color, width=12, anchor="w", font=("Microsoft YaHei", 9)).pack(side="left")
        self.var_reasoning_effort = tk.StringVar(value=getattr(config, "default_reasoning_effort", "high"))
        self.combo_reasoning_effort = ttk.Combobox(row3c, textvariable=self.var_reasoning_effort, values=["low", "medium", "high", "max"], state="readonly", width=12)
        self.combo_reasoning_effort.pack(side="left", padx=(0, 15))

        self.var_force_model = tk.BooleanVar(value=bool(getattr(config, "force_default_model", False)))
        tk.Checkbutton(
            row3c,
            text="🎯 强制映射到默认模型",
            variable=self.var_force_model,
            bg=self.card_bg,
            fg="#e2e8f0",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#e2e8f0",
            font=("Microsoft YaHei", 9),
            cursor="hand2"
        ).pack(side="left")

        # Row 4: Auto-start on boot
        row4 = tk.Frame(config_card, bg=self.card_bg)
        row4.pack(fill="x", pady=(8, 2))

        self.var_autostart = tk.BooleanVar(value=is_auto_start_enabled())
        self.chk_autostart = tk.Checkbutton(
            row4,
            text="🚀 开机自动启动 (Windows 登录后自动在后台托盘静默运行)",
            variable=self.var_autostart,
            command=self.toggle_autostart,
            bg=self.card_bg,
            fg="#38bdf8",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#38bdf8",
            font=("Microsoft YaHei", 9, "bold"),
            cursor="hand2"
        )
        self.chk_autostart.pack(side="left")

        # Row 5: Enhanced agent & built-in search toggles
        row5 = tk.Frame(config_card, bg=self.card_bg)
        row5.pack(fill="x", pady=(4, 2))

        self.var_auto_repair = tk.BooleanVar(value=getattr(config, "enable_auto_repair", True))
        self.chk_auto_repair = tk.Checkbutton(
            row5,
            text="🛠️ 工具异常自动纠错重试 (Schema 校验 + 自修正)",
            variable=self.var_auto_repair,
            bg=self.card_bg,
            fg="#34d399",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#34d399",
            font=("Microsoft YaHei", 9, "bold"),
            cursor="hand2"
        )
        self.chk_auto_repair.pack(side="left", padx=(0, 18))

        self.var_builtin_websearch = tk.BooleanVar(value=getattr(config, "enable_builtin_websearch", False))
        self.chk_builtin_websearch = tk.Checkbutton(
            row5,
            text="🌐 无外部工具时启用内置 WebSearch / WebFetch",
            variable=self.var_builtin_websearch,
            bg=self.card_bg,
            fg="#fbbf24",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#fbbf24",
            font=("Microsoft YaHei", 9, "bold"),
            cursor="hand2"
        )
        self.chk_builtin_websearch.pack(side="left")

        # Row 6: Long-text & long-context resilience toggles
        row6 = tk.Frame(config_card, bg=self.card_bg)
        row6.pack(fill="x", pady=(4, 2))

        self.var_auto_continue = tk.BooleanVar(value=bool(getattr(config, "enable_auto_continue", True)))
        tk.Checkbutton(
            row6,
            text="📜 长文本截断自动续写 (length 去重续写)",
            variable=self.var_auto_continue,
            bg=self.card_bg,
            fg="#c084fc",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#c084fc",
            font=("Microsoft YaHei", 9, "bold"),
            cursor="hand2"
        ).pack(side="left", padx=(0, 18))

        self.var_context_compression = tk.BooleanVar(value=bool(getattr(config, "enable_context_compression", True)))
        tk.Checkbutton(
            row6,
            text="🗜️ 超长上下文防溢出压缩 + 流式心跳保活",
            variable=self.var_context_compression,
            bg=self.card_bg,
            fg="#60a5fa",
            selectcolor="#0f172a",
            activebackground=self.card_bg,
            activeforeground="#60a5fa",
            font=("Microsoft YaHei", 9, "bold"),
            cursor="hand2"
        ).pack(side="left")


        # Toolbar Frame for Control Buttons
        btn_frame = tk.Frame(main_frame, bg=self.bg_color, pady=8)
        btn_frame.pack(fill="x")

        self.btn_start = ttk.Button(btn_frame, text="▶ 启动服务", style="Success.TButton", command=self.start_server)
        self.btn_start.pack(side="left", padx=4)

        self.btn_stop = ttk.Button(btn_frame, text="⏹ 停止服务", style="Danger.TButton", command=self.stop_server)
        self.btn_stop.pack(side="left", padx=4)

        self.btn_restart = ttk.Button(btn_frame, text="🔄 重启服务", style="Secondary.TButton", command=self.restart_server)
        self.btn_restart.pack(side="left", padx=4)

        self.btn_save = ttk.Button(btn_frame, text="💾 保存配置", style="Primary.TButton", command=self.save_config_action)
        self.btn_save.pack(side="left", padx=4)

        self.btn_test = ttk.Button(btn_frame, text="⚡ 测试上游", style="Secondary.TButton", command=self.test_upstream_action)
        self.btn_test.pack(side="left", padx=4)

        self.btn_tray = ttk.Button(btn_frame, text="📥 缩到托盘", style="Secondary.TButton", command=self.hide_to_tray)
        self.btn_tray.pack(side="left", padx=4)

        self.btn_web = ttk.Button(btn_frame, text="🌐 网页控制台", style="Secondary.TButton", command=self.open_web_admin)
        self.btn_web.pack(side="right", padx=4)

        # Log Window
        log_card = tk.LabelFrame(main_frame, text=" 📜 实时运行日志 ", bg=self.card_bg, fg=self.text_color, font=("Microsoft YaHei", 10, "bold"), padx=10, pady=5, bd=1, relief="solid")
        log_card.pack(fill="both", expand=True, pady=5)

        self.log_text = scrolledtext.ScrolledText(log_card, bg="#020617", fg="#38bdf8", insertbackground="#ffffff", font=("Consolas", 9), wrap="word")
        self.log_text.pack(fill="both", expand=True)

        log_bottom_bar = tk.Frame(log_card, bg=self.card_bg)
        log_bottom_bar.pack(fill="x", pady=2)
        ttk.Button(log_bottom_bar, text="🧹 清空日志", style="Secondary.TButton", command=self.clear_logs).pack(side="right")

    def _setup_tray(self):
        """Configure and start Windows system tray icon."""
        try:
            image = create_tray_icon_image()
            menu = pystray.Menu(
                pystray.MenuItem("显示控制台", self.show_window, default=True),
                pystray.MenuItem("打开网页控制台", self.open_web_admin),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("退出程序", self.exit_application)
            )
            self.tray_icon = pystray.Icon("ToolProxy", image, "DeepSeek Tool Calling Proxy", menu)
            threading.Thread(target=self.tray_icon.run, daemon=True).start()
        except Exception as e:
            print(f"[Tray Warning] 启动系统托盘失败: {e}")

    def hide_to_tray(self):
        """Minimize/hide main window to system tray."""
        self.root.withdraw()
        try:
            if self.tray_icon and getattr(self.tray_icon, "visible", False):
                self.tray_icon.notify("Tool Proxy 已最小化到系统托盘后台运行", "DeepSeek Tool Proxy")
        except Exception:
            pass

    def show_window(self, icon=None, item=None):
        """Restore window from system tray."""
        self.root.after(0, self._restore_window)

    def _restore_window(self):
        self.root.deiconify()
        self.root.lift()
        self.root.focus_force()

    def exit_application(self, icon=None, item=None):
        """Complete graceful application exit."""
        print("[Tool Proxy] 正在完全退出程序...")
        self.stop_server()
        try:
            if self.tray_icon:
                self.tray_icon.stop()
        except Exception:
            pass
        self.root.after(100, self.root.destroy)

    def _load_config_to_inputs(self):
        self.entry_upstream_url.delete(0, tk.END)
        self.entry_upstream_url.insert(0, config.upstream_base_url)

        self.entry_upstream_key.delete(0, tk.END)
        self.entry_upstream_key.insert(0, config.upstream_api_key)

        self.entry_default_model.delete(0, tk.END)
        self.entry_default_model.insert(0, config.default_model)

        self.entry_upstream_proxy.delete(0, tk.END)
        self.entry_upstream_proxy.insert(0, config.upstream_proxy or "")

        self.entry_timeout.delete(0, tk.END)
        self.entry_timeout.insert(0, str(config.timeout_seconds))

        self.entry_proxy_port.delete(0, tk.END)
        self.entry_proxy_port.insert(0, str(config.proxy_port))

        self.entry_proxy_host.delete(0, tk.END)
        self.entry_proxy_host.insert(0, config.proxy_host)

        self.entry_proxy_keys.delete(0, tk.END)
        self.entry_proxy_keys.insert(0, ", ".join(config.proxy_api_keys))

        self.entry_context_length.delete(0, tk.END)
        self.entry_context_length.insert(0, str(getattr(config, "context_length", 1048576)))

        self.entry_max_output.delete(0, tk.END)
        self.entry_max_output.insert(0, str(getattr(config, "max_output_tokens", 393216)))

        self.var_auto_repair.set(bool(getattr(config, "enable_auto_repair", True)))
        self.var_builtin_websearch.set(bool(getattr(config, "enable_builtin_websearch", False)))
        self.var_thinking_mode.set(getattr(config, "thinking_mode", "auto"))
        self.var_reasoning_effort.set(getattr(config, "default_reasoning_effort", "high"))
        self.var_force_model.set(bool(getattr(config, "force_default_model", False)))
        self.var_auto_continue.set(bool(getattr(config, "enable_auto_continue", True)))
        self.var_context_compression.set(bool(getattr(config, "enable_context_compression", True)))

    def _get_inputs_dict(self):
        keys_str = self.entry_proxy_keys.get().strip()
        keys_list = [k.strip() for k in keys_str.split(",") if k.strip()]
        proxy_val = self.entry_upstream_proxy.get().strip() or None
        return {
            "upstream_base_url": self.entry_upstream_url.get().strip(),
            "upstream_api_key": self.entry_upstream_key.get().strip(),
            "upstream_proxy": proxy_val,
            "default_model": self.entry_default_model.get().strip(),
            "force_default_model": bool(self.var_force_model.get()),
            "timeout_seconds": int(self.entry_timeout.get().strip() or 600),
            "proxy_port": int(self.entry_proxy_port.get().strip() or 5002),
            "proxy_host": self.entry_proxy_host.get().strip() or "0.0.0.0",
            "proxy_api_keys": keys_list,
            "context_length": int(self.entry_context_length.get().strip() or 1048576),
            "max_output_tokens": int(self.entry_max_output.get().strip() or 393216),
            "thinking_mode": self.var_thinking_mode.get().strip() or "auto",
            "default_reasoning_effort": self.var_reasoning_effort.get().strip() or "high",
            "enable_auto_repair": bool(self.var_auto_repair.get()),
            "enable_auto_continue": bool(self.var_auto_continue.get()),
            "enable_context_compression": bool(self.var_context_compression.get()),
            "enable_sse_keepalive": True,
            "enable_builtin_websearch": bool(self.var_builtin_websearch.get()),
        }

    def toggle_autostart(self):
        enabled = self.var_autostart.get()
        success = set_auto_start(enabled)
        if success:
            state_str = "已开启" if enabled else "已关闭"
            print(f"[AutoStart] 开机自动启动功能 {state_str}！")
            messagebox.showinfo("开机自启设置", f"开机自动启动功能{state_str}！\n下次 Windows 开机登录时将自动在后台托盘静默启动。")
        else:
            self.var_autostart.set(not enabled)
            messagebox.showerror("设置失败", "无法修改 Windows 开机自启注册表，请检查权限。")

    def save_config_action(self):
        try:
            cfg_dict = self._get_inputs_dict()
            save_config(cfg_dict)
            from http_client import refresh_sync_client
            refresh_sync_client()
            print(f"[GUI] 配置已保存至 config.json 并热重载连接池: {CONFIG_FILE}")
            messagebox.showinfo("成功", "配置已成功保存并立即生效！")
        except Exception as e:
            messagebox.showerror("错误", f"保存配置失败: {e}")

    def test_upstream_action(self):
        url = self.entry_upstream_url.get().strip().rstrip("/")
        key = self.entry_upstream_key.get().strip()
        proxy_url = self.entry_upstream_proxy.get().strip()

        print(f"[GUI] 正在测试上游连接: {url} ...")

        def run_test():
            headers = {}
            if key:
                headers["Authorization"] = f"Bearer {key}"
            target = f"{url}/v1/models" if not url.endswith("/v1") else f"{url}/models"
            start_time = time.time()
            try:
                client_kwargs = {"timeout": 10.0, "trust_env": False}
                if proxy_url:
                    client_kwargs["proxy"] = proxy_url
                with httpx.Client(**client_kwargs) as client:
                    resp = client.get(target, headers=headers)
                    latency = int((time.time() - start_time) * 1000)
                    if resp.is_success:
                        msg = f"✅ 上游连接成功！延迟: {latency}ms (HTTP {resp.status_code})"
                        print(f"[GUI] {msg}")
                        self.root.after(0, lambda: messagebox.showinfo("测试成功", msg))
                    else:
                        msg = f"⚠️ 上游返回错误 HTTP {resp.status_code}"
                        print(f"[GUI] {msg}")
                        self.root.after(0, lambda: messagebox.showwarning("测试异常", msg))
            except Exception as e:
                msg = f"❌ 无法连接到上游: {e}"
                print(f"[GUI] {msg}")
                self.root.after(0, lambda: messagebox.showerror("连接失败", msg))

        threading.Thread(target=run_test, daemon=True).start()

    def start_server(self):
        if self.is_running:
            return

        try:
            # Save latest inputs first
            cfg_dict = self._get_inputs_dict()
            save_config(cfg_dict)
            host = config.proxy_host
            port = config.proxy_port

            custom_log_config = {
                "version": 1,
                "disable_existing_loggers": False,
                "formatters": {
                    "default": {
                        "format": "%(asctime)s [%(levelname)s] %(message)s",
                        "datefmt": "%H:%M:%S",
                    },
                    "access": {
                        "format": "%(asctime)s [%(levelname)s] %(message)s",
                        "datefmt": "%H:%M:%S",
                    },
                },
                "handlers": {
                    "default": {
                        "formatter": "default",
                        "class": "logging.StreamHandler",
                        "stream": "ext://sys.stdout",
                    },
                    "access": {
                        "formatter": "access",
                        "class": "logging.StreamHandler",
                        "stream": "ext://sys.stdout",
                    },
                },
                "loggers": {
                    "uvicorn": {"handlers": ["default"], "level": "INFO"},
                    "uvicorn.error": {"level": "INFO"},
                    "uvicorn.access": {"handlers": ["access"], "level": "INFO", "propagate": False},
                },
            }

            uvi_config = uvicorn.Config(
                app=app,
                host=host,
                port=port,
                log_level="info",
                log_config=custom_log_config,
                loop="asyncio"
            )
            self.uvicorn_server = uvicorn.Server(uvi_config)

            def run():
                print(f"[Tool Proxy] 启动服务中... http://{host}:{port}")
                self.uvicorn_server.run()
                self.is_running = False
                self.root.after(0, self._update_status_stopped)
                print("[Tool Proxy] 服务已停止。")

            self.server_thread = threading.Thread(target=run, daemon=True)
            self.server_thread.start()

            self.is_running = True
            self._update_status_running()
        except Exception as e:
            print(f"[Tool Proxy Error] 启动失败: {e}")
            messagebox.showerror("启动失败", str(e))

    def stop_server(self):
        if not self.is_running or not self.uvicorn_server:
            return
        print("[Tool Proxy] 正在停止代理服务...")
        self.uvicorn_server.should_exit = True
        self.is_running = False
        self._update_status_stopped()

    def restart_server(self):
        self.stop_server()
        self.root.after(1000, self.start_server)

    def _update_status_running(self):
        self.status_label.config(text=f" ● 运行中 ({config.proxy_host}:{config.proxy_port}) ", style="StatusRun.TLabel")
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")

    def _update_status_stopped(self):
        self.status_label.config(text=" ● 服务已停止 ", style="StatusStop.TLabel")
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")

    def open_web_admin(self, icon=None, item=None):
        port = config.proxy_port
        url = f"http://127.0.0.1:{port}/admin"
        webbrowser.open(url)

    def clear_logs(self):
        self.log_text.delete("1.0", tk.END)

    def _poll_logs(self):
        while not self.log_queue.empty():
            try:
                msg = self.log_queue.get_nowait()
                self.log_text.insert(tk.END, msg)
                self.log_text.see(tk.END)
            except queue.Empty:
                break
        self.root.after(150, self._poll_logs)

def main():
    if "--cli" in sys.argv or "--headless" in sys.argv:
        print(f"Starting Tool Proxy in CLI Headless Mode on {config.proxy_host}:{config.proxy_port}...")
        uvicorn.run(app, host=config.proxy_host, port=config.proxy_port)
    else:
        root = tk.Tk()
        app_gui = ToolProxyGUI(root)
        root.mainloop()

if __name__ == "__main__":
    main()
