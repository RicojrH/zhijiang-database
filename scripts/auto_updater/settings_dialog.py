"""自动更新助手 · 设置弹窗（修改检查频率、vLLM/WSL2 策略与开机自启）."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import Callable

from .autostart import disable_autostart, enable_autostart, is_autostart_enabled
from .config import UpdaterConfig


class SettingsDialog(tk.Toplevel):
    """模态设置对话框."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: UpdaterConfig,
        on_save: Callable[[UpdaterConfig], None],
    ) -> None:
        super().__init__(parent)
        self.title("自动更新设置")
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        self._orig = cfg
        self._on_save = on_save

        frm = ttk.Frame(self, padding=16)
        frm.pack(fill="both", expand=True)

        self.var_interval = tk.StringVar(value=str(cfg.interval_minutes))
        self.var_delay = tk.StringVar(value=str(cfg.startup_delay_seconds))
        self.var_limit = tk.StringVar(value=str(cfg.ingest_limit))
        self.var_days = tk.StringVar(value=str(cfg.official_check_days))
        self.var_fuse = tk.StringVar(value=cfg.fuse_official_from)
        self.var_distro = tk.StringVar(value=cfg.wsl_distro)
        self.var_port = tk.StringVar(value=str(cfg.vllm_port))

        self.var_vp = tk.BooleanVar(value=cfg.enable_voiceprint)
        self.var_cloud = tk.BooleanVar(value=cfg.enable_cloud_sync)
        self.var_term_wsl = tk.BooleanVar(value=cfg.terminate_wsl_after_vllm)
        self.var_notify = tk.BooleanVar(value=cfg.notify_on_update)
        self.var_autostart = tk.BooleanVar(value=is_autostart_enabled())

        rows = [
            ("定期检查间隔（分钟）", self.var_interval),
            ("开机首次检查延迟（秒）", self.var_delay),
            ("每位成员拉取最近场数", self.var_limit),
            ("复检官方字幕天数（0=关闭）", self.var_days),
            ("官方字幕融合起始日期", self.var_fuse),
            ("WSL2 发行版名称", self.var_distro),
            ("vLLM 监听端口", self.var_port),
        ]
        for idx, (label, var) in enumerate(rows):
            ttk.Label(frm, text=label).grid(row=idx, column=0, sticky="w", pady=4, padx=(0, 12))
            ttk.Entry(frm, textvariable=var, width=22).grid(row=idx, column=1, sticky="ew", pady=4)

        sep_row = len(rows)
        ttk.Separator(frm, orient="horizontal").grid(
            row=sep_row, column=0, columnspan=2, sticky="ew", pady=10
        )

        checks = [
            ("自动执行声纹发言人标注", self.var_vp),
            ("发现变更时自动热同步上云", self.var_cloud),
            ("退出 vLLM 后终止 WSL2 彻底释放内存", self.var_term_wsl),
            ("更新完成或异常时弹出桌面通知", self.var_notify),
            ("Windows 开机自动启动（静默缩到托盘）", self.var_autostart),
        ]
        for i, (text, bvar) in enumerate(checks, start=sep_row + 1):
            ttk.Checkbutton(frm, text=text, variable=bvar).grid(
                row=i, column=0, columnspan=2, sticky="w", pady=3
            )

        btn_row = sep_row + len(checks) + 1
        btns = ttk.Frame(frm)
        btns.grid(row=btn_row, column=0, columnspan=2, sticky="e", pady=(14, 0))
        ttk.Button(btns, text="取消", command=self.destroy).pack(side="right", padx=(8, 0))
        ttk.Button(btns, text="保存设置", command=self._save).pack(side="right")

        self.bind("<Escape>", lambda _e: self.destroy())
        self.update_idletasks()
        self._center_to_parent(parent)

    def _center_to_parent(self, parent: tk.Misc) -> None:
        try:
            px = parent.winfo_rootx() + (parent.winfo_width() - self.winfo_width()) // 2
            py = parent.winfo_rooty() + (parent.winfo_height() - self.winfo_height()) // 2
            self.geometry(f"+{max(40, px)}+{max(40, py)}")
        except Exception:
            pass

    def _save(self) -> None:
        try:
            new_cfg = UpdaterConfig(
                paused=self._orig.paused,
                interval_minutes=int(self.var_interval.get().strip()),
                startup_delay_seconds=int(self.var_delay.get().strip()),
                ingest_limit=int(self.var_limit.get().strip()),
                official_check_days=int(self.var_days.get().strip()),
                fuse_official_from=self.var_fuse.get().strip(),
                enable_cloud_sync=bool(self.var_cloud.get()),
                enable_voiceprint=bool(self.var_vp.get()),
                terminate_wsl_after_vllm=bool(self.var_term_wsl.get()),
                wsl_distro=self.var_distro.get().strip() or "Ubuntu-ASR",
                vllm_port=int(self.var_port.get().strip()),
                vllm_startup_timeout_sec=self._orig.vllm_startup_timeout_sec,
                notify_on_update=bool(self.var_notify.get()),
            ).normalized()
        except ValueError:
            messagebox.showerror("输入格式错误", "请确认间隔、延迟、场数、天数和端口均为有效整数。", parent=self)
            return

        try:
            want_auto = bool(self.var_autostart.get())
            if want_auto and not is_autostart_enabled():
                enable_autostart()
            elif not want_auto and is_autostart_enabled():
                disable_autostart()
        except Exception as exc:
            messagebox.showwarning("开机自启设置提示", f"切换开机自启失败：{exc}", parent=self)

        self._on_save(new_cfg)
        self.destroy()
