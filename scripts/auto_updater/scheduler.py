"""后台定时调度器、日志缓冲与状态控制器."""

from __future__ import annotations

import threading
import time
from collections import deque
from datetime import datetime
from typing import Any, Callable, Deque, Dict, List, Optional

from .config import (
    LOG_PATH,
    UpdaterConfig,
    load_updater_config,
    save_runtime_state,
    save_updater_config,
)
from .pipeline import UpdatePipeline, UpdateResult
from .vllm_manager import VllmManager

NotifyCallback = Callable[[str, str], None]  # (title, message)
StateChangeCallback = Callable[[Dict[str, Any]], None]
LogListener = Callable[[str], None]

MAX_LOG_BYTES = 5 * 1024 * 1024


class UpdaterController:
    """核心控制器：串联定时检查、手动暂停/恢复、立即触发、vLLM 启停与日志."""

    def __init__(self, cfg: Optional[UpdaterConfig] = None) -> None:
        self.cfg: UpdaterConfig = (cfg or load_updater_config()).normalized()
        self.vllm = VllmManager(
            distro=self.cfg.wsl_distro,
            port=self.cfg.vllm_port,
            startup_timeout_sec=self.cfg.vllm_startup_timeout_sec,
        )
        self.pipeline = UpdatePipeline(self.vllm)

        self._lock = threading.RLock()
        self._wake_event = threading.Event()
        self._stop_event = threading.Event()
        self._cancel_run_event = threading.Event()
        self._manual_trigger = False

        self._state: str = "paused" if self.cfg.paused else "idle"
        self._phase_text: str = "已手动暂停" if self.cfg.paused else "等待开机延迟检查"
        self._is_running: bool = False
        self._last_check_at: str = ""
        self._last_summary: str = "尚未执行检查"
        self._next_check_ts: Optional[float] = None
        self._vllm_busy: bool = False

        self._logs: Deque[str] = deque(maxlen=1500)
        self._log_listeners: List[LogListener] = []
        self._state_listeners: List[StateChangeCallback] = []
        self._notify_cb: Optional[NotifyCallback] = None
        self._thread: Optional[threading.Thread] = None

    def set_notify_callback(self, cb: Optional[NotifyCallback]) -> None:
        self._notify_cb = cb

    def add_log_listener(self, cb: LogListener) -> None:
        with self._lock:
            self._log_listeners.append(cb)

    def add_state_listener(self, cb: StateChangeCallback) -> None:
        with self._lock:
            self._state_listeners.append(cb)

    def get_recent_logs(self) -> List[str]:
        with self._lock:
            return list(self._logs)

    def log(self, message: str) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{ts}] {message}"
        with self._lock:
            self._logs.append(line)
            listeners = list(self._log_listeners)
        self._append_log_file(line)
        for cb in listeners:
            try:
                cb(line)
            except Exception:
                pass

    @staticmethod
    def _append_log_file(line: str) -> None:
        try:
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            if LOG_PATH.is_file() and LOG_PATH.stat().st_size > MAX_LOG_BYTES:
                bak = LOG_PATH.with_suffix(".log.1")
                if bak.exists():
                    bak.unlink(missing_ok=True)
                LOG_PATH.rename(bak)
            with LOG_PATH.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def get_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            nxt = self._next_check_ts
            next_str = (
                datetime.fromtimestamp(nxt).strftime("%H:%M:%S")
                if (nxt is not None and not self.cfg.paused and not self._is_running)
                else "-"
            )
            return {
                "state": self._state,
                "phase_text": self._phase_text,
                "paused": self.cfg.paused,
                "is_running": self._is_running,
                "vllm_busy": self._vllm_busy,
                "last_check_at": self._last_check_at or "-",
                "last_summary": self._last_summary,
                "next_check_ts": nxt,
                "next_check_str": next_str,
                "interval_minutes": self.cfg.interval_minutes,
            }

    def _emit_state(self) -> None:
        snap = self.get_snapshot()
        save_runtime_state(snap)
        with self._lock:
            listeners = list(self._state_listeners)
        for cb in listeners:
            try:
                cb(snap)
            except Exception:
                pass

    def _set_phase(self, state: str, phase_text: str) -> None:
        with self._lock:
            self._state = state
            self._phase_text = phase_text
        self._emit_state()

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            if self.cfg.paused:
                self._state = "paused"
                self._phase_text = "已手动暂停（开机不自动检查）"
                self._next_check_ts = None
            else:
                self._state = "idle"
                self._next_check_ts = time.time() + self.cfg.startup_delay_seconds
                self._phase_text = f"待机中（{self.cfg.startup_delay_seconds}s 后首次检查）"
            self._thread = threading.Thread(target=self._loop, name="UpdaterScheduler", daemon=True)
            self._thread.start()
        self.log(
            f"自动更新助手已启动 | 状态={'已暂停' if self.cfg.paused else '自动运行'} | "
            f"间隔={self.cfg.interval_minutes}分钟 | 上云={'开' if self.cfg.enable_cloud_sync else '关'}"
        )
        self._emit_state()

    def shutdown(self) -> None:
        self.log("正在退出自动更新助手...")
        self._stop_event.set()
        self._cancel_run_event.set()
        self.pipeline.cancel_active_process()
        self._wake_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=8)
        if self.vllm.started_by_us:
            self.vllm.stop(self.log, terminate_wsl=self.cfg.terminate_wsl_after_vllm)

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self.cfg.paused = bool(paused)
            save_updater_config(self.cfg)
            if self.cfg.paused:
                self._next_check_ts = None
                if not self._is_running:
                    self._state = "paused"
                    self._phase_text = "已手动暂停"
            else:
                if not self._is_running:
                    self._state = "idle"
                    self._next_check_ts = time.time() + self.cfg.interval_minutes * 60
                    self._phase_text = "已恢复自动更新"
        self.log("已手动暂停自动更新（重启电脑后保持暂停）" if paused else "已恢复定期自动更新")
        self._wake_event.set()
        self._emit_state()

    def update_config(self, new_cfg: UpdaterConfig) -> None:
        with self._lock:
            self.cfg = new_cfg.normalized()
            save_updater_config(self.cfg)
            self.vllm.distro = self.cfg.wsl_distro
            self.vllm.port = self.cfg.vllm_port
            self.vllm.startup_timeout_sec = self.cfg.vllm_startup_timeout_sec
            if not self.cfg.paused and not self._is_running:
                self._next_check_ts = time.time() + self.cfg.interval_minutes * 60
        self.log(
            f"配置已保存：每 {self.cfg.interval_minutes} 分钟检查 | "
            f"上云={'开' if self.cfg.enable_cloud_sync else '关'} | "
            f"退vLLM并关WSL2={'开' if self.cfg.terminate_wsl_after_vllm else '关'}"
        )
        self._wake_event.set()
        self._emit_state()

    def trigger_now(self) -> bool:
        with self._lock:
            if self._is_running:
                return False
            self._manual_trigger = True
        self.log("收到「立即检查更新」指令，马上开始执行...")
        self._wake_event.set()
        return True

    def cancel_current(self) -> None:
        with self._lock:
            if not self._is_running:
                return
            self._cancel_run_event.set()
        self.log("正在中止当前更新任务...")
        self.pipeline.cancel_active_process()

    def start_vllm_manual(self) -> None:
        def _worker() -> None:
            with self._lock:
                if self._vllm_busy or self._is_running:
                    return
                self._vllm_busy = True
            self._emit_state()
            try:
                self.vllm.distro = self.cfg.wsl_distro
                self.vllm.port = self.cfg.vllm_port
                self.vllm.ensure_started(self.log)
            finally:
                with self._lock:
                    self._vllm_busy = False
                self._emit_state()

        threading.Thread(target=_worker, daemon=True).start()

    def stop_vllm_manual(self) -> None:
        def _worker() -> None:
            with self._lock:
                if self._vllm_busy:
                    return
                self._vllm_busy = True
            self._emit_state()
            try:
                self.vllm.distro = self.cfg.wsl_distro
                self.vllm.port = self.cfg.vllm_port
                self.vllm.stop(self.log, terminate_wsl=self.cfg.terminate_wsl_after_vllm)
            finally:
                with self._lock:
                    self._vllm_busy = False
                self._emit_state()

        threading.Thread(target=_worker, daemon=True).start()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            should_run = False
            wait_sec = 5.0
            with self._lock:
                if self._manual_trigger:
                    self._manual_trigger = False
                    should_run = True
                elif not self.cfg.paused:
                    now = time.time()
                    if self._next_check_ts is None:
                        self._next_check_ts = now + self.cfg.interval_minutes * 60
                    remain = self._next_check_ts - now
                    if remain <= 0:
                        should_run = True
                    else:
                        wait_sec = min(10.0, remain)
                else:
                    wait_sec = 10.0

            if should_run:
                self._execute_cycle()
                continue

            self._wake_event.wait(timeout=wait_sec)
            self._wake_event.clear()

    def _execute_cycle(self) -> None:
        with self._lock:
            self._is_running = True
            self._cancel_run_event.clear()
            self._next_check_ts = None
            cfg_snapshot = UpdaterConfig(**self.cfg.__dict__)
        self._set_phase("running", "正在初始化检查...")

        result: Optional[UpdateResult] = None
        try:
            result = self.pipeline.run(
                cfg_snapshot,
                self.log,
                self._set_phase,
                self._cancel_run_event,
            )
        except Exception as exc:
            self.log(f"[ERROR] 本轮更新出现未捕获异常: {exc}")
            result = UpdateResult(ok=False, summary=f"更新异常: {exc}")
        finally:
            now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with self._lock:
                self._is_running = False
                self._last_check_at = now_str
                if result is not None:
                    self._last_summary = result.summary
                if self.cfg.paused:
                    self._state = "paused"
                    self._phase_text = "已手动暂停"
                    self._next_check_ts = None
                else:
                    self._next_check_ts = time.time() + self.cfg.interval_minutes * 60
                    if result is not None and not result.ok and not result.cancelled:
                        self._state = "error"
                        self._phase_text = "上次更新有异常，等待下次重试"
                    else:
                        self._state = "idle"
                        self._phase_text = "待机中"
            self._emit_state()

        if (
            result is not None
            and self.cfg.notify_on_update
            and self._notify_cb is not None
            and not result.cancelled
            and (result.updated or not result.ok)
        ):
            title = "枝江数据库 · 自动更新完成" if result.ok else "枝江数据库 · 自动更新告警"
            try:
                self._notify_cb(title, result.summary)
            except Exception:
                pass
