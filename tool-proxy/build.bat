@echo off
chcp 65001 > NUL
echo 正在开始打包 Tool Proxy 可执行软件...
python build_exe.py
pause
