import os
import sys
import shutil
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).parent.resolve()

def build():
    print("=" * 60)
    print("Starting Tool Proxy Executable Compilation (Windows EXE)...")
    print("=" * 60)

    pyinstaller_bin = r"C:\Users\ZhuanZ\AppData\Roaming\Python\Python314\Scripts\pyinstaller.exe"
    if not Path(pyinstaller_bin).exists():
        pyinstaller_bin = "pyinstaller"

    cmd = [
        pyinstaller_bin,
        "--noconfirm",
        "--onedir",
        "--windowed",
        "--name=ToolProxy",
        f"--add-data={BASE_DIR / 'static'};static",
        f"--add-data={BASE_DIR / 'config.json'};.",
        "--hidden-import=uvicorn.logging",
        "--hidden-import=uvicorn.loops",
        "--hidden-import=uvicorn.loops.auto",
        "--hidden-import=uvicorn.protocols",
        "--hidden-import=uvicorn.protocols.http",
        "--hidden-import=uvicorn.protocols.http.auto",
        "--hidden-import=uvicorn.protocols.websockets",
        "--hidden-import=uvicorn.protocols.websockets.auto",
        "--hidden-import=uvicorn.lifespan",
        "--hidden-import=uvicorn.lifespan.on",
        "--hidden-import=fastapi",
        "--hidden-import=pydantic",
        "--hidden-import=httpx",
        "--hidden-import=anthropic_handler",
        "--hidden-import=responses_handler",
        "--hidden-import=prompt_injector",
        "--hidden-import=tool_parser",
        "--hidden-import=tool_validator",
        "--hidden-import=web_search_executor",
        "--hidden-import=agent_loop",
        "--hidden-import=context_manager",
        "--hidden-import=metrics",
        "--hidden-import=stream_parser",
        "--hidden-import=message_converter",
        "--hidden-import=http_client",
        "--hidden-import=pystray",
        "--hidden-import=pystray._win32",
        "--hidden-import=PIL",
        "--hidden-import=PIL.Image",
        "--hidden-import=PIL.ImageDraw",
        "--hidden-import=autostart",
        "--hidden-import=winreg",
        str(BASE_DIR / "gui_app.py")
    ]



    print("Running command:", " ".join(cmd))
    res = subprocess.run(cmd, cwd=str(BASE_DIR))

    if res.returncode == 0:
        dist_dir = BASE_DIR / "dist" / "ToolProxy"
        print("=" * 60)
        print("Build success!")
        print(f"Executable directory: {dist_dir}")
        print(f"Main executable: {dist_dir / 'ToolProxy.exe'}")
        print("=" * 60)
        
        # Ensure default config.json exists in target output directory
        target_config = dist_dir / "config.json"
        if not target_config.exists() and (BASE_DIR / "config.json").exists():
            shutil.copy(BASE_DIR / "config.json", target_config)
            print("Copied default config.json to output directory.")
    else:
        print("Build failed. Check output log.")

if __name__ == "__main__":
    build()

