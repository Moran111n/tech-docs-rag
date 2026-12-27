"""One-click launcher for the Tech Docs RAG system.

Starts:
1. WSL 2 Ubuntu Docker services (rag_postgres + rag_redis) + lightweight keepalive
2. FastAPI backend (port 8000) via project .venv
3. Streamlit frontend (port 8501) via project .venv
4. Opens http://localhost:8501 in the default browser

Closing this window (or pressing Ctrl+C) cleanly stops child processes
started by this launcher.
"""

from __future__ import annotations

import argparse
import atexit
import base64
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

BACKEND_PORT = 8000
FRONTEND_PORT = 8501
HEALTH_URL = f"http://127.0.0.1:{BACKEND_PORT}/health"
DOCS_URL = f"http://127.0.0.1:{BACKEND_PORT}/docs"
FRONTEND_URL = f"http://localhost:{FRONTEND_PORT}"

_started_procs: list[tuple[str, subprocess.Popen]] = []
_log_files: list = []
_cleaned_up = False
_console_handler_ref = None


def get_project_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def to_wsl_path(win_path: Path) -> str:
    resolved = win_path.resolve()
    drive = resolved.drive.rstrip(":").lower()
    rest = resolved.as_posix().split(":", 1)[-1]
    return f"/mnt/{drive}{rest}"


def is_port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False


def wait_for_http(url: str, timeout_s: float = 40.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status < 500:
                    return True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.6)
    return False


def start_wsl_docker(project_root: Path) -> bool:
    wsl_dir = to_wsl_path(project_root)
    script = f"set -e\ncd '{wsl_dir}'\ndocker compose up -d --wait\n"
    b64 = base64.b64encode(script.encode("utf-8")).decode("ascii")
    print("[1/3] 正在唤醒 WSL 2 并启动 PostgreSQL (pgvector) 和 Redis...")
    result = subprocess.run(
        ["wsl.exe", "-d", "Ubuntu", "--", "bash", "-c", f"echo {b64} | base64 -d | bash"],
        check=False,
    )
    return result.returncode == 0


def start_wsl_keepalive() -> None:
    """Keep WSL 2 VM awake while the launcher is open to prevent idle shutdown."""
    proc = subprocess.Popen(
        ["wsl.exe", "-d", "Ubuntu", "--", "sleep", "infinity"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _started_procs.append(("wsl-keepalive", proc))


def start_backend(project_root: Path, venv_python: Path, logs_dir: Path) -> bool:
    if is_port_open(BACKEND_PORT):
        print(f"[2/3] 检测到端口 {BACKEND_PORT} 已在运行，直接复用现有 FastAPI 服务。")
        return wait_for_http(HEALTH_URL, timeout_s=10.0)

    log_path = logs_dir / "backend.log"
    log_file = open(log_path, "a", encoding="utf-8")
    _log_files.append(log_file)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    print(f"[2/3] 正在启动 FastAPI 后端 (日志: {log_path.name})...")
    proc = subprocess.Popen(
        [
            str(venv_python),
            "-m",
            "uvicorn",
            "app.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(BACKEND_PORT),
        ],
        cwd=str(project_root),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _started_procs.append(("backend", proc))

    ok = wait_for_http(HEALTH_URL, timeout_s=45.0)
    if not ok:
        print(f"[错误] 后端启动超时，请查看日志: {log_path}")
    return ok


def start_frontend(project_root: Path, venv_python: Path, logs_dir: Path) -> bool:
    if is_port_open(FRONTEND_PORT):
        print(f"[3/3] 检测到端口 {FRONTEND_PORT} 已在运行，直接复用现有 Streamlit 前端。")
        return True

    log_path = logs_dir / "frontend.log"
    log_file = open(log_path, "a", encoding="utf-8")
    _log_files.append(log_file)
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    print(f"[3/3] 正在启动 Streamlit 前端 (日志: {log_path.name})...")
    proc = subprocess.Popen(
        [
            str(venv_python),
            "-m",
            "streamlit",
            "run",
            "frontend.py",
            "--server.port",
            str(FRONTEND_PORT),
            "--server.address",
            "127.0.0.1",
            "--server.headless",
            "true",
        ],
        cwd=str(project_root),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    _started_procs.append(("frontend", proc))

    ok = wait_for_http(f"http://127.0.0.1:{FRONTEND_PORT}", timeout_s=35.0)
    if not ok:
        print(f"[错误] 前端启动超时，请查看日志: {log_path}")
    return ok


def cleanup() -> None:
    global _cleaned_up
    if _cleaned_up:
        return
    _cleaned_up = True

    if not _started_procs:
        return
    print("\n正在停止由启动器拉起的服务...")
    for name, proc in reversed(_started_procs):
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        print(f"  - 已停止 {name}")

    for fh in _log_files:
        try:
            fh.close()
        except Exception:
            pass
    _log_files.clear()


def _install_windows_close_handler() -> None:
    """Ensure clicking the console X button also cleans up child processes."""
    global _console_handler_ref
    if os.name != "nt":
        return
    try:
        import ctypes

        handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)

        def _ctrl_handler(ctrl_type: int) -> bool:
            if ctrl_type in (0, 1, 2, 5, 6):  # CTRL_C, BREAK, CLOSE, LOGOFF, SHUTDOWN
                cleanup()
            return False

        _console_handler_ref = handler_type(_ctrl_handler)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler_ref, True)
    except Exception:
        pass


def _handle_signal(signum, frame) -> None:  # noqa: ARG001
    cleanup()
    raise SystemExit(0)


def run_check(project_root: Path, venv_python: Path) -> int:
    print(f"PROJECT_ROOT:   {project_root}")
    print(f"WSL_PATH:       {to_wsl_path(project_root)}")
    print(f"VENV_PYTHON:    {venv_python} (exists={venv_python.exists()})")
    print(f"FRONTEND_PY:    {(project_root / 'frontend.py').exists()}")
    print(f"COMPOSE_YML:    {(project_root / 'docker-compose.yml').exists()}")
    print(f"BACKEND_8000:   {is_port_open(BACKEND_PORT)}")
    print(f"FRONTEND_8501:  {is_port_open(FRONTEND_PORT)}")
    ok = venv_python.exists() and (project_root / "frontend.py").exists() and (project_root / "docker-compose.yml").exists()
    print(f"CHECK_RESULT:   {'OK' if ok else 'MISSING_FILES'}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Tech Docs RAG One-Click Launcher")
    parser.add_argument("--check", action="store_true", help="Check paths and ports without starting services")
    parser.add_argument("--no-browser", action="store_true", help="Do not automatically open the browser")
    args = parser.parse_args()

    project_root = get_project_root()
    venv_python = project_root / ".venv" / "Scripts" / "python.exe"

    if args.check:
        return run_check(project_root, venv_python)

    atexit.register(cleanup)
    _install_windows_close_handler()
    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    print("=" * 56)
    print("  Tech Docs RAG 一键启动器")
    print("=" * 56)

    if not venv_python.exists():
        print(f"[错误] 找不到虚拟环境 Python：{venv_python}")
        print("请在项目根目录下运行启动器，并确认已创建 .venv。")
        input("按回车键退出...")
        return 1

    logs_dir = project_root / "logs"
    logs_dir.mkdir(exist_ok=True)

    if not start_wsl_docker(project_root):
        print("[错误] WSL 2 Docker 容器启动失败，请确认 Ubuntu 与 docker 服务正常。")
        input("按回车键退出...")
        return 1

    start_wsl_keepalive()

    if not start_backend(project_root, venv_python, logs_dir):
        input("按回车键退出...")
        return 1

    if not start_frontend(project_root, venv_python, logs_dir):
        input("按回车键退出...")
        return 1

    print()
    print("✅ 全部服务已就绪！")
    print(f"   前端问答界面 : {FRONTEND_URL}")
    print(f"   Swagger 文档 : {DOCS_URL}")
    print(f"   健康检查接口 : {HEALTH_URL}")
    print()
    print("提示：保持本窗口打开可防止 WSL 2 自动休眠；")
    print("      按 Ctrl+C 或关闭窗口会停止本启动器拉起的前后端服务。")
    print("      （PostgreSQL 与 Redis 容器会保留运行，数据不会丢失。）")
    print()

    if not args.no_browser:
        webbrowser.open(FRONTEND_URL)

    try:
        while True:
            time.sleep(1.0)
            for name, proc in _started_procs:
                if name != "wsl-keepalive" and proc.poll() is not None:
                    print(f"[警告] 进程 {name} 已退出 (code={proc.returncode})，请查看 logs/{name}.log")
                    return proc.returncode or 1
    except KeyboardInterrupt:
        pass
    finally:
        cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
