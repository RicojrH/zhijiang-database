"""完整自动更新流水线：抓新 -> 复检 -> 按需启停vLLM补录/融合 -> 纠错/场景/声纹 -> 增量上云."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .config import PROJECT_ROOT, UpdaterConfig
from .probe import probe_cloud_diff, probe_local_pending
from .vllm_manager import CREATE_NO_WINDOW, VllmManager, kill_process_tree

LogCallback = Callable[[str], None]
PhaseCallback = Callable[[str, str], None]  # (state_code, human_label)


@dataclass
class UpdateResult:
    ok: bool = True
    cancelled: bool = False
    updated: bool = False
    used_vllm: bool = False
    delta_parts: int = 0
    delta_subs: int = 0
    duration_sec: float = 0.0
    summary: str = ""


class UpdatePipeline:
    """线程安全的单次更新执行器，支持随时取消与 vLLM 强制回收."""

    def __init__(self, vllm: VllmManager) -> None:
        self.vllm = vllm
        self._proc_lock = threading.Lock()
        self._active_proc: Optional[subprocess.Popen[str]] = None

    def cancel_active_process(self) -> None:
        with self._proc_lock:
            proc = self._active_proc
        if proc is not None and proc.poll() is None:
            kill_process_tree(proc.pid)

    def _build_env(self) -> Dict[str, str]:
        env = os.environ.copy()
        hf_dir = PROJECT_ROOT / "data" / "cache" / "huggingface"
        ms_dir = PROJECT_ROOT / "data" / "cache" / "modelscope"
        tmp_dir = PROJECT_ROOT / "data" / "tmp_asr"
        hf_dir.mkdir(parents=True, exist_ok=True)
        ms_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(hf_dir)
        env["MODELSCOPE_CACHE"] = str(ms_dir)
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "4"
        return env

    def _python_exe(self) -> str:
        venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
        return str(venv_py) if venv_py.is_file() else sys.executable

    def _run_cmd(
        self,
        cmd: List[str],
        log_cb: LogCallback,
        cancel_event: threading.Event,
    ) -> int:
        if cancel_event.is_set():
            return -2
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=self._build_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=CREATE_NO_WINDOW,
        )
        with self._proc_lock:
            self._active_proc = proc
        try:
            if proc.stdout:
                for raw in proc.stdout:
                    line = raw.rstrip()
                    if line:
                        log_cb(line)
                    if cancel_event.is_set():
                        kill_process_tree(proc.pid)
                        break
            return proc.wait()
        finally:
            with self._proc_lock:
                if self._active_proc is proc:
                    self._active_proc = None

    def run(
        self,
        cfg: UpdaterConfig,
        log_cb: LogCallback,
        phase_cb: PhaseCallback,
        cancel_event: threading.Event,
    ) -> UpdateResult:
        t0 = time.monotonic()
        res = UpdateResult()
        py = self._python_exe()
        warnings: List[str] = []

        self.vllm.distro = cfg.wsl_distro
        self.vllm.port = cfg.vllm_port
        self.vllm.startup_timeout_sec = cfg.vllm_startup_timeout_sec

        before = probe_local_pending(cfg.fuse_official_from)
        log_cb(
            f"=== 开始新一轮检查更新（当前库: {before.video_parts_ok} 分P / "
            f"{before.subtitles_total:,} 条字幕 / 最新 {before.date_max or '-'}）==="
        )

        # 1. 抓取最新回放
        phase_cb("running", "抓取 B 站最新回放字幕")
        rc1 = self._run_cmd(
            [py, "-u", "run.py", "ingest-up", "all", "--limit", str(cfg.ingest_limit)],
            log_cb,
            cancel_event,
        )
        if cancel_event.is_set():
            return self._finish_cancelled(res, t0)
        if rc1 != 0:
            warnings.append("抓新回放异常(可能Cookie过期)")

        # 2. 复检近期官方字幕
        if cfg.official_check_days > 0:
            phase_cb("running", f"复检近 {cfg.official_check_days} 天官方字幕")
            rc2 = self._run_cmd(
                [py, "-u", "run.py", "check-official-subtitles", "--days", str(cfg.official_check_days)],
                log_cb,
                cancel_event,
            )
            if cancel_event.is_set():
                return self._finish_cancelled(res, t0)
            if rc2 != 0:
                warnings.append("官方字幕复检异常")

        # 3. 探测是否有待补录 / 待融合分 P，有任务才按需唤起 vLLM
        mid = probe_local_pending(cfg.fuse_official_from)
        need_asr = mid.pending_asr > 0
        need_fuse = mid.pending_fuse > 0

        if need_asr or need_fuse:
            log_cb(
                f"检测到待处理 GPU 任务：无字幕补录 {mid.pending_asr} 分P，"
                f"官方字幕融合 {mid.pending_fuse} 分P -> 按需唤起 vLLM"
            )
            phase_cb("vllm", "正在唤起 WSL2 vLLM 服务")
            ready, started_by_us = self.vllm.ensure_started(log_cb, cancel_event)
            if cancel_event.is_set():
                return self._finish_cancelled(res, t0)
            if not ready:
                warnings.append("vLLM 启动失败")
                res.ok = False
            else:
                res.used_vllm = True
                try:
                    if need_asr and not cancel_event.is_set():
                        phase_cb("vllm", f"vLLM 补录无字幕分P ({mid.pending_asr})")
                        rc3 = self._run_cmd(
                            [
                                py, "-u", "run.py", "backfill-asr",
                                "--engine", "auto", "--limit", "0",
                                "--workers", "1", "--prefetch", "1",
                            ],
                            log_cb,
                            cancel_event,
                        )
                        if rc3 != 0 and not cancel_event.is_set():
                            warnings.append("ASR补录部分失败")

                    if need_fuse and not cancel_event.is_set():
                        phase_cb("vllm", f"vLLM 融合官方字幕 ({mid.pending_fuse})")
                        rc4 = self._run_cmd(
                            [
                                py, "-u", "run.py", "backfill-asr",
                                "--engine", "qwen3", "--retranscribe", "official_fuse",
                                "--date-from", cfg.fuse_official_from,
                                "--limit", "0", "--workers", "1", "--prefetch", "1",
                            ],
                            log_cb,
                            cancel_event,
                        )
                        if rc4 != 0 and not cancel_event.is_set():
                            warnings.append("官方字幕融合部分失败")
                finally:
                    if started_by_us:
                        phase_cb("running", "正在退出 vLLM 并释放显存")
                        self.vllm.stop(log_cb, terminate_wsl=cfg.terminate_wsl_after_vllm)
                    else:
                        log_cb("[vLLM] 该实例在本次检查前已手动运行，保持其运行状态。")

            if cancel_event.is_set():
                return self._finish_cancelled(res, t0)
        else:
            log_cb("本次无待补录或待融合分P，跳过唤起 vLLM（零显存占用）。")

        # 4. 词表纠错 / 场景标签 / 声纹标注（此时 vLLM 已退出，显存完全释放）
        after_asr = probe_local_pending(cfg.fuse_official_from)
        local_changed = (
            res.used_vllm
            or after_asr.subtitles_total != before.subtitles_total
            or after_asr.video_parts_ok != before.video_parts_ok
        )
        if local_changed and not cancel_event.is_set():
            phase_cb("running", "执行词表纠错、异常自愈与场景初筛")
            self._run_cmd([py, "-u", "run.py", "normalize-corpus"], log_cb, cancel_event)
            if not cancel_event.is_set():
                self._run_cmd([py, "-u", "run.py", "clean-anomalies", "--days", "7"], log_cb, cancel_event)
            if not cancel_event.is_set():
                self._run_cmd([py, "-u", "run.py", "tag-scenes", "--only-unknown"], log_cb, cancel_event)
            if not cancel_event.is_set():
                self._run_cmd(
                    [py, "-u", "run.py", "audit-quality", "--days", "2", "--min-count", "2", "--top", "15"],
                    log_cb,
                    cancel_event,
                )

        if cfg.enable_voiceprint and after_asr.pending_voiceprint > 0 and not cancel_event.is_set():
            phase_cb("running", f"执行声纹标注 ({after_asr.pending_voiceprint} 分P)")
            rc_vp = self._run_cmd(
                [py, "-u", "run.py", "run-voiceprint", "--scope", "all", "--limit", "0", "--device", "auto"],
                log_cb,
                cancel_event,
            )
            if rc_vp == 0:
                local_changed = True
            elif not cancel_event.is_set():
                warnings.append("声纹标注异常")

        if cancel_event.is_set():
            return self._finish_cancelled(res, t0)

        # 5. 智能增量同步上云（仅本地或云端存在差异时触发，避免无谓重启线上服务）
        synced_cloud = False
        if cfg.enable_cloud_sync:
            phase_cb("running", "比对云端数据库差异")
            has_diff, diff_msg = probe_cloud_diff(log_cb)
            log_cb(f"[云端探测] {diff_msg}")
            if has_diff or local_changed:
                phase_cb("running", "正在热同步增量数据上云")
                ps_sync = PROJECT_ROOT / "scripts" / "sync_to_cloud.ps1"
                rc_sync = self._run_cmd(
                    [
                        "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                        "-File", str(ps_sync), "-SkipIngest",
                    ],
                    log_cb,
                    cancel_event,
                )
                if cancel_event.is_set():
                    return self._finish_cancelled(res, t0)
                if rc_sync == 0:
                    synced_cloud = True
                else:
                    res.ok = False
                    warnings.append("增量上云失败")

        final = probe_local_pending(cfg.fuse_official_from)
        res.delta_parts = final.video_parts_ok - before.video_parts_ok
        res.delta_subs = final.subtitles_total - before.subtitles_total
        res.updated = bool(local_changed or synced_cloud or res.delta_parts != 0 or res.delta_subs != 0)
        res.duration_sec = round(time.monotonic() - t0, 1)

        if warnings:
            res.summary = f"完成(有告警: {', '.join(warnings)}) · 耗时 {res.duration_sec}s"
        elif res.updated:
            vllm_tag = " · 已自动启停vLLM" if res.used_vllm else ""
            cloud_tag = " · 已同步上云" if synced_cloud else ""
            res.summary = (
                f"更新完成 (+{res.delta_parts}分P / +{res.delta_subs:,}条字幕"
                f"{vllm_tag}{cloud_tag}) · {res.duration_sec}s"
            )
        else:
            res.summary = f"无新内容，本地与云端均已最新 · {res.duration_sec}s"

        log_cb(f"=== {res.summary} ===")
        return res

    @staticmethod
    def _finish_cancelled(res: UpdateResult, t0: float) -> UpdateResult:
        res.ok = False
        res.cancelled = True
        res.duration_sec = round(time.monotonic() - t0, 1)
        res.summary = f"已手动中止本轮更新 · {res.duration_sec}s"
        return res
