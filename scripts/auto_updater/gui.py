"""枝江数据库自动更新助手 · Tkinter 主控制面板（关闭时最小化到系统托盘）."""

from __future__ import annotations

import os
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk
from typing import Any, Callable, Dict, Optional

from .autostart import is_autostart_enabled
from .config import TMP_ASR_DIR
from .scheduler import UpdaterController
from .settings_dialog import SettingsDialog
from .tray_icon import STATE_COLORS, STATE_LABELS


class ControlPanelApp:
    """运行在主线程的轻量控制面板，与后台托盘/调度器安全通信."""

    def __init__(
        self,
        controller: UpdaterController,
        *,
        start_minimized: bool = False,
        on_quit_request: Optional[Callable[[], None]] = None,
    ) -> None:
        self.controller = controller
        self._on_quit_request = on_quit_request
        self._closed = False
        self._vllm_text = "检测中..."

        self.root = tk.Tk()
        self.root.title("枝江数据库 · 自动更新助手")
        self.root.geometry("820x560")
        self.root.minsize(680, 440)
        self.root.protocol("WM_DELETE_WINDOW", self.hide_to_tray)

        self._auto_scroll = tk.BooleanVar(value=True)
        self._build_ui()

        self.controller.add_log_listener(lambda line: self._post(self._append_log, line))
        self.controller.add_state_listener(lambda snap: self._post(self._refresh_state, snap))

        for line in self.controller.get_recent_logs():
            self._append_log(line)
        self._refresh_state(self.controller.get_snapshot())

        if start_minimized:
            self.root.withdraw()

        self._schedule_vllm_poll()

    def _post(self, fn: Callable[..., Any], *args: Any) -> None:
        if self._closed:
            return
        try:
            self.root.after(0, fn, *args)
        except tk.TclError:
            pass

    def _build_ui(self) -> None:
        style = ttk.Style(self.root)
        try:
            style.theme_use("vista")
        except tk.TclError:
            pass

        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)

        # 顶部状态卡片
        header = ttk.LabelFrame(outer, text="运行状态", padding=12)
        header.pack(fill="x", pady=(0, 10))

        row1 = ttk.Frame(header)
        row1.pack(fill="x")
        self.lbl_badge = tk.Label(
            row1, text="自动更新运行中", fg="#FFFFFF", bg=STATE_COLORS["idle"],
            font=("Microsoft YaHei UI", 10, "bold"), padx=10, pady=3,
        )
        self.lbl_badge.pack(side="left")

        self.lbl_phase = ttk.Label(row1, text="", font=("Microsoft YaHei UI", 10))
        self.lbl_phase.pack(side="left", padx=(12, 0))

        self.lbl_vllm = ttk.Label(row1, text="vLLM: 离线", font=("Microsoft YaHei UI", 9))
        self.lbl_vllm.pack(side="right")

        row2 = ttk.Frame(header)
        row2.pack(fill="x", pady=(8, 0))
        self.lbl_meta = ttk.Label(row2, text="", foreground="#475569")
        self.lbl_meta.pack(side="left")

        self.lbl_summary = ttk.Label(header, text="上次结果: -", foreground="#334155")
        self.lbl_summary.pack(anchor="w", pady=(4, 0))

        # 操作按钮区
        bar = ttk.Frame(outer)
        bar.pack(fill="x", pady=(0, 10))

        self.btn_pause = ttk.Button(bar, text="暂停自动更新", command=self._toggle_pause, width=14)
        self.btn_pause.pack(side="left")

        self.btn_run = ttk.Button(bar, text="立即检查更新", command=self._trigger_or_cancel, width=14)
        self.btn_run.pack(side="left", padx=(8, 0))

        self.btn_vllm_start = ttk.Button(bar, text="启动 vLLM", command=self.controller.start_vllm_manual, width=11)
        self.btn_vllm_start.pack(side="left", padx=(8, 0))

        self.btn_vllm_stop = ttk.Button(bar, text="停止 vLLM", command=self.controller.stop_vllm_manual, width=11)
        self.btn_vllm_stop.pack(side="left", padx=(6, 0))

        ttk.Button(bar, text="设置", command=self._open_settings, width=8).pack(side="right")
        ttk.Button(bar, text="隐藏到托盘", command=self.hide_to_tray, width=11).pack(side="right", padx=(0, 8))

        # 日志区
        log_frame = ttk.LabelFrame(outer, text="实时运行日志", padding=8)
        log_frame.pack(fill="both", expand=True)

        self.txt_log = scrolledtext.ScrolledText(
            log_frame,
            wrap="word",
            state="disabled",
            bg="#0F172A",
            fg="#E2E8F0",
            insertbackground="#E2E8F0",
            font=("Consolas", 9),
            relief="flat",
            padx=8,
            pady=6,
        )
        self.txt_log.pack(fill="both", expand=True)

        # 底部工具栏
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(8, 0))
        ttk.Checkbutton(footer, text="自动滚动到底部", variable=self._auto_scroll).pack(side="left")
        ttk.Button(footer, text="清空视图", command=self._clear_log_view).pack(side="left", padx=(12, 0))
        ttk.Button(footer, text="打开日志目录", command=self._open_log_dir).pack(side="left", padx=(6, 0))
        ttk.Button(footer, text="彻底退出程序", command=self._confirm_quit).pack(side="right")

    def show_panel(self) -> None:
        self._post(self._do_show)

    def _do_show(self) -> None:
        if self._closed:
            return
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self.root.focus_force()

    def hide_to_tray(self) -> None:
        self.root.withdraw()

    def quit_app(self) -> None:
        self._post(self._do_quit)

    def _do_quit(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.root.quit()
            self.root.destroy()
        except tk.TclError:
            pass

    def _confirm_quit(self) -> None:
        snap = self.controller.get_snapshot()
        msg = (
            "当前正在执行更新任务，退出将中止任务并自动关闭本程序拉起的 vLLM，确定退出吗？"
            if snap["is_running"]
            else "确定彻底退出自动更新助手？（退出后不再定期检查更新；点右上角 X 可仅隐藏到托盘）"
        )
        if messagebox.askyesno("确认退出", msg, parent=self.root):
            if self._on_quit_request is not None:
                self._on_quit_request()
            else:
                self._do_quit()

    def _toggle_pause(self) -> None:
        paused = self.controller.get_snapshot()["paused"]
        self.controller.set_paused(not paused)

    def _trigger_or_cancel(self) -> None:
        if self.controller.get_snapshot()["is_running"]:
            self.controller.cancel_current()
        else:
            self.controller.trigger_now()

    def _open_settings(self) -> None:
        SettingsDialog(self.root, self.controller.cfg, self.controller.update_config)

    def _open_log_dir(self) -> None:
        TMP_ASR_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(TMP_ASR_DIR))  # type: ignore[attr-defined]
        except Exception:
            pass

    def _clear_log_view(self) -> None:
        self.txt_log.configure(state="normal")
        self.txt_log.delete("1.0", "end")
        self.txt_log.configure(state="disabled")

    def _append_log(self, line: str) -> None:
        if self._closed:
            return
        self.txt_log.configure(state="normal")
        self.txt_log.insert("end", line + "\n")
        if int(self.txt_log.index("end-1c").split(".")[0]) > 2000:
            self.txt_log.delete("1.0", "400.0")
        if self._auto_scroll.get():
            self.txt_log.see("end")
        self.txt_log.configure(state="disabled")

    def _refresh_state(self, snap: Dict[str, Any]) -> None:
        if self._closed:
            return
        st = snap["state"]
        self.lbl_badge.configure(
            text=STATE_LABELS.get(st, st),
            bg=STATE_COLORS.get(st, STATE_COLORS["idle"]),
        )
        self.lbl_phase.configure(text=snap["phase_text"])
        auto_str = "已开启" if is_autostart_enabled() else "未开启"
        self.lbl_meta.configure(
            text=(
                f"频率: 每 {snap['interval_minutes']} 分钟  |  "
                f"下次检查: {snap['next_check_str']}  |  "
                f"上次完成: {snap['last_check_at']}  |  "
                f"开机自启: {auto_str}"
            )
        )
        self.lbl_summary.configure(text=f"上次结果: {snap['last_summary']}")
        self.btn_pause.configure(text="恢复自动更新" if snap["paused"] else "暂停自动更新")
        self.btn_run.configure(text="中止当前更新" if snap["is_running"] else "立即检查更新")
        busy = bool(snap["is_running"] or snap["vllm_busy"])
        self.btn_vllm_start.configure(state="disabled" if busy else "normal")
        self.btn_vllm_stop.configure(state="disabled" if snap["vllm_busy"] else "normal")

    def _schedule_vllm_poll(self) -> None:
        if self._closed:
            return

        def _probe() -> None:
            info = self.controller.vllm.check_health(timeout=1.2)
            if info:
                vram = info.get("vram_used_mb", "?")
                txt = f"vLLM: 运行中 (VRAM {vram}MB)"
            else:
                txt = "vLLM: 离线 (零显存占用)"
            self._post(self._update_vllm_label, txt)

        threading.Thread(target=_probe, daemon=True).start()
        try:
            self.root.after(5000, self._schedule_vllm_poll)
        except tk.TclError:
            pass

    def _update_vllm_label(self, txt: str) -> None:
        if not self._closed:
            self.lbl_vllm.configure(text=txt)

    def run(self) -> None:
        self.root.mainloop()
