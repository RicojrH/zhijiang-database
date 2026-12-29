"""WSL2 vLLM 推理服务按需唤起、健康检查与优雅退出/WSL2 释放管理器."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

from .config import PROJECT_ROOT

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
LogCallback = Callable[[str], None]


def kill_process_tree(pid: int) -> None:
    """安全终止进程及其子进程，避免 watchdog 重启."""
    try:
        import psutil

        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        for ch in children:
            try:
                ch.terminate()
            except Exception:
                pass
        try:
            parent.terminate()
        except Exception:
            pass
        _, alive = psutil.wait_procs([parent, *children], timeout=5)
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass
    except Exception:
        pass


class VllmManager:
    """封装 WSL2 vLLM 服务的探测、静默启动、就绪等待与彻底退出."""

    def __init__(
        self,
        *,
        distro: str = "Ubuntu-ASR",
        port: int = 18923,
        startup_timeout_sec: int = 240,
    ) -> None:
        self.distro = distro
        self.port = int(port)
        self.startup_timeout_sec = int(startup_timeout_sec)
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None
        self.started_by_us: bool = False

    def check_health(self, timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        url = f"http://127.0.0.1:{self.port}/health"
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8", errors="replace"))
                    if isinstance(data, dict) and data.get("ok"):
                        return data
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None
        return None

    def ensure_started(
        self,
        log_cb: LogCallback,
        cancel_event: Optional[threading.Event] = None,
    ) -> Tuple[bool, bool]:
        """确保 vLLM 服务可用，返回 (is_ready, started_by_us)."""
        info = self.check_health(timeout=2.0)
        if info is not None:
            vram = info.get("vram_used_mb", "?")
            log_cb(f"[vLLM] 检测到服务已就绪 (port={self.port}, VRAM={vram}MB)，直接复用。")
            return True, False

        ps_script = PROJECT_ROOT / "scripts" / "start_wsl_vllm_server.ps1"
        if not ps_script.is_file():
            log_cb(f"[vLLM] 未找到启动脚本: {ps_script}")
            return False, False

        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps_script),
            "-DistroName",
            self.distro,
            "-Port",
            str(self.port),
        ]
        log_cb(f"[vLLM] 正在静默唤起 WSL2 ({self.distro}) vLLM 推理服务 (port={self.port})...")

        with self._lock:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=CREATE_NO_WINDOW,
            )
            self.started_by_us = True
            proc = self._proc

        def _pump_output(p: subprocess.Popen[str]) -> None:
            if not p.stdout:
                return
            for raw_line in p.stdout:
                line = raw_line.strip()
                if line and any(
                    k in line
                    for k in ("[vLLM]", "[WARN]", "ERROR", "Error", "就绪", "启动", "加载", "退出")
                ):
                    log_cb(f"  {line}")

        threading.Thread(target=_pump_output, args=(proc,), daemon=True).start()

        deadline = time.monotonic() + self.startup_timeout_sec
        last_beat = time.monotonic()
        while time.monotonic() < deadline:
            if cancel_event is not None and cancel_event.is_set():
                log_cb("[vLLM] 收到取消信号，正在中止 vLLM 启动并清理...")
                self.stop(log_cb, terminate_wsl=True)
                return False, False

            info = self.check_health(timeout=2.0)
            if info is not None:
                vram = info.get("vram_used_mb", "?")
                ram = info.get("wsl_ram_avail_mb", "?")
                log_cb(f"[vLLM] 服务已就绪！VRAM占用={vram}MB | WSL可用内存={ram}MB")
                return True, True

            if proc.poll() is not None:
                log_cb(f"[vLLM] 启动进程提前退出 (code={proc.returncode})。")
                self.started_by_us = False
                return False, False

            if time.monotonic() - last_beat >= 15.0:
                elapsed = int(self.startup_timeout_sec - max(0.0, deadline - time.monotonic()))
                log_cb(f"[vLLM] 模型加载与 CUDA Graph 预热中... ({elapsed}s)")
                last_beat = time.monotonic()
            time.sleep(2.0)

        log_cb(f"[vLLM] 等待就绪超时（{self.startup_timeout_sec}s），正在清理残留进程...")
        self.stop(log_cb, terminate_wsl=True)
        return False, False

    def stop(self, log_cb: LogCallback, *, terminate_wsl: bool = True) -> None:
        """优雅关闭 vLLM 推理服务，并按配置终止 WSL2 实例彻底释放内存与显存."""
        log_cb(f"[vLLM] 正在关闭 WSL2 ({self.distro}) vLLM 推理服务...")

        with self._lock:
            proc = self._proc
            self._proc = None
            self.started_by_us = False

        # 1. 先停守护 PowerShell，防止它把即将 SIGTERM 的 vLLM 自动重启
        if proc is not None and proc.poll() is None:
            kill_process_tree(proc.pid)

        # 2. 向 WSL2 内推理进程发 SIGTERM，等待优雅释放 CUDA 上下文
        self._run_wsl_hidden(
            [
                "wsl.exe", "-d", self.distro, "-u", "root", "--", "bash", "-c",
                "pkill -TERM -f '[w]sl_qwen3_vllm_server.py' 2>/dev/null || true; "
                "pkill -TERM -f '[V]LLM::EngineCore' 2>/dev/null || true",
            ],
            timeout=15,
        )

        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            if self.check_health(timeout=1.0) is None:
                break
            time.sleep(0.8)

        # 3. 强制兜底清理孤儿进程
        self._run_wsl_hidden(
            [
                "wsl.exe", "-d", self.distro, "-u", "root", "--", "bash", "-c",
                "pkill -KILL -f '[w]sl_qwen3_vllm_server.py' 2>/dev/null || true; "
                "pkill -KILL -f '[V]LLM::EngineCore' 2>/dev/null || true",
            ],
            timeout=10,
        )

        # 4. 可选终止整个 WSL2 发行版，彻底归还 Windows 物理内存与显存
        if terminate_wsl:
            rc = self._run_wsl_hidden(["wsl.exe", "--terminate", self.distro], timeout=20)
            if rc == 0:
                log_cb(f"[vLLM] 已关闭 vLLM 并终止 WSL2 ({self.distro})，显存与内存已彻底释放。")
            else:
                log_cb(f"[vLLM] 已关闭 vLLM 进程（wsl --terminate 返回 {rc}）。")
        else:
            log_cb("[vLLM] 已关闭 vLLM 推理进程（保留 WSL2 轻量待机），显存已释放。")

    @staticmethod
    def _run_wsl_hidden(cmd: list[str], timeout: int = 15) -> int:
        try:
            res = subprocess.run(
                cmd,
                cwd=str(PROJECT_ROOT),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                creationflags=CREATE_NO_WINDOW,
                check=False,
            )
            return res.returncode
        except Exception:
            return -1
