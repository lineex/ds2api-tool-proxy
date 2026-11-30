"""
Feiniu NAS (fnOS) 自动远程部署脚本
将 tool-proxy 服务一键打包并部署至飞牛 NAS (192.168.1.100) 的 Docker 容器中
"""
import os
import sys
import tarfile
import paramiko
import time
import httpx

NAS_HOST = "192.168.1.100"
NAS_PORT = 22
LOCAL_DIR = os.path.dirname(os.path.abspath(__file__))
ARCHIVE_NAME = "tool-proxy.tar.gz"
ARCHIVE_PATH = os.path.join(LOCAL_DIR, ARCHIVE_NAME)

def make_tarfile():
    print(f"[1/4] 正在打包项目文件至 {ARCHIVE_NAME}...")
    exclude_dirs = {"__pycache__", "build", "dist", ".git", ".idea", ".vscode"}
    exclude_files = {ARCHIVE_NAME, "ToolProxy.exe"}

    with tarfile.open(ARCHIVE_PATH, "w:gz") as tar:
        for root, dirs, files in os.walk(LOCAL_DIR):
            dirs[:] = [d for d in dirs if d not in exclude_dirs]
            for file in files:
                if file in exclude_files or file.endswith((".pyc", ".log", ".tmp")):
                    continue
                file_path = os.path.join(root, file)
                rel_path = os.path.relpath(file_path, LOCAL_DIR)
                tar.add(file_path, arcname=rel_path)
    print(f"项目打包完成，体积: {os.path.getsize(ARCHIVE_PATH) / 1024:.1f} KB")

def deploy_to_nas(username: str, password: str = None, key_file: str = None):
    make_tarfile()

    print(f"[2/4] 正在通过 SSH 连接飞牛 NAS ({username}@{NAS_HOST}:{NAS_PORT})...")
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    try:
        connect_kwargs = {
            "hostname": NAS_HOST,
            "port": NAS_PORT,
            "username": username,
            "timeout": 15
        }
        if key_file and os.path.exists(key_file):
            connect_kwargs["key_filename"] = key_file
        elif password:
            connect_kwargs["password"] = password

        ssh.connect(**connect_kwargs)
        print("SSH 连接成功！")

        print("[3/4] 正在上传部署包至飞牛 NAS /tmp 目录...")
        sftp = ssh.open_sftp()
        sftp.put(ARCHIVE_PATH, "/tmp/tool-proxy.tar.gz")
        sftp.put(os.path.join(LOCAL_DIR, "deploy_fnos.sh"), "/tmp/deploy_fnos.sh")
        sftp.close()
        print("部署包与部署脚本上传成功！")

        print("[4/4] 正在 NAS 上执行容器构建与启动命令...")
        cmd = f"chmod +x /tmp/deploy_fnos.sh && echo '{password}' | sudo -S bash /tmp/deploy_fnos.sh"
        stdin, stdout, stderr = ssh.exec_command(cmd, get_pty=True)

        for line in iter(stdout.readline, ""):
            try:
                print(line, end="", flush=True)
            except UnicodeEncodeError:
                safe_line = line.encode(sys.stdout.encoding or "utf-8", errors="replace").decode(sys.stdout.encoding or "utf-8")
                print(safe_line, end="", flush=True)

        exit_code = stdout.channel.recv_exit_status()
        ssh.close()

        if exit_code == 0:
            print("\n正在从局域网验证服务健康状态...")
            time.sleep(2)
            try:
                with httpx.Client(trust_env=False, timeout=5.0) as client:
                    resp = client.get(f"http://{NAS_HOST}:5002/healthz")
                    if resp.status_code == 200:
                        print("==================================================")
                        print("  飞牛 NAS 部署完全成功并已上线！")
                        print(f"  - 网页管理后台: http://{NAS_HOST}:5002/admin")
                        print(f"  - OpenAI 接口:  http://{NAS_HOST}:5002/v1")
                        print(f"  - Claude 接口:  http://{NAS_HOST}:5002/v1/messages")
                        print(f"  - Responses 接口: http://{NAS_HOST}:5002/v1/responses")
                        print("==================================================")
                        return True
            except Exception as e:
                print(f"局域网健康检查提醒: {e}")
            return True
        else:
            print(f"部署脚本返回状态码: {exit_code}")
            return False

    except Exception as e:
        print(f"SSH 部署失败: {e}")
        return False
    finally:
        if os.path.exists(ARCHIVE_PATH):
            os.remove(ARCHIVE_PATH)

if __name__ == "__main__":
    if len(sys.argv) > 1:
        u = sys.argv[1]
        p = sys.argv[2] if len(sys.argv) > 2 else None
        deploy_to_nas(u, p)
    else:
        try:
            import getpass
            print("=== 飞牛 NAS (192.168.1.100) 自动部署向导 ===")
            u = input("请输入飞牛 NAS 的 SSH 用户名 (如 fnos / admin / root): ").strip()
            if not u:
                print("用户名不能为空")
                sys.exit(1)
            p = getpass.getpass(f"请输入 {u}@192.168.1.100 的 SSH 密码: ").strip()
            deploy_to_nas(u, p)
        except (KeyboardInterrupt, EOFError):
            print("\n已取消部署。")
