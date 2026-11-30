import os
import sys
from pathlib import Path

try:
    import winreg
    HAS_WINREG = True
except ImportError:
    winreg = None
    HAS_WINREG = False

REG_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
APP_NAME = "DeepSeekToolProxy"

def get_current_executable_cmd() -> str:
    if getattr(sys, 'frozen', False):
        return f'"{sys.executable}"'
    else:
        script_path = Path(__file__).parent / "gui_app.py"
        return f'"{sys.executable}" "{script_path}"'

def is_auto_start_enabled() -> bool:
    """Check if the application is registered in Windows Startup."""
    if not HAS_WINREG:
        return False
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_KEY_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, APP_NAME)
            return bool(val)
    except FileNotFoundError:
        return False
    except Exception:
        return False

def set_auto_start(enable: bool) -> bool:
    """Enable or disable Windows startup registry entry."""
    if not HAS_WINREG:
        return False
    cmd = get_current_executable_cmd()
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, REG_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
            if enable:
                winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, cmd)
            else:
                try:
                    winreg.DeleteValue(key, APP_NAME)
                except FileNotFoundError:
                    pass
        return True
    except Exception as e:
        print(f"[AutoStart Error] 注册表修改失败: {e}")
        return False
