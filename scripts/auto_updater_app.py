"""枝江数据库 · 开机自动更新与 vLLM 按需启停小软件入口.

用法:
  pythonw scripts/auto_updater_app.py                 # 启动并显示控制面板 + 托盘图标
  pythonw scripts/auto_updater_app.py --minimized     # 开机静默驻留系统托盘
  python  scripts/auto_updater_app.py --run-once      # 命令行执行单轮检查更新后退出
  python  scripts/auto_updater_app.py --install-autostart
  python  scripts/auto_updater_app.py --uninstall-autostart
"""

from __future__ import annotations

import argparse
import ctypes
import os
import sys
import threading
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.auto_updater.autostart import (
    disable_autostart,
    enable_autostart,
    is_autostart_enabled,
)
from scripts.auto_updater.config import SingleInstanceLock, load_updater_config
from scripts.auto_updater.pipeline import UpdatePipeline
from scripts.auto_updater.scheduler import UpdaterController
from scripts.auto_updater.vllm_manager import VllmManager


def _enable_windows_dpi_awareness() -> None:
    if os.name != "nt":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # type: ignore[attr-defined]
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass


def _run_once_cli() -> int:
    cfg = load_updater_config()
    vllm = VllmManager(
        distro=cfg.wsl_distro,
        port=cfg.vllm_port,
        startup_timeout_sec=cfg.vllm_startup_timeout_sec,
    )
    pipeline = UpdatePipeline(vllm)
    cancel = threading.Event()
    try:
        res = pipeline.run(
            cfg,
            log_cb=lambda m: print(m, flush=True),
            phase_cb=lambda st, txt: print(f"[{st}] {txt}", flush=True),
            cancel_event=cancel,
        )
        return 0 if res.ok else 1
    except KeyboardInterrupt:
        cancel.set()
        pipeline.cancel_active_process()
        if vllm.started_by_us:
            vllm.stop(lambda m: print(m, flush=True), terminate_wsl=cfg.terminate_wsl_after_vllm)
        return 130


def main() -> int:
    parser = argparse.ArgumentParser(description="枝江数据库 · 开机自动更新与 vLLM 按需启停助手")
    parser.add_argument("--minimized", action="store_true", help="启动时最小化到右下角系统托盘")
    parser.add_argument("--check-now", action="store_true", help="启动后跳过开机延迟，立即执行一轮检查更新")
    parser.add_argument("--run-once", action="store_true", help="无界面执行一轮完整更新后退出")
    parser.add_argument("--install-autostart", action="store_true", help="开启当前用户开机自动启动")
    parser.add_argument("--uninstall-autostart", action="store_true", help="关闭当前用户开机自动启动")
    args = parser.parse_args()

    if args.install_autostart:
        cmd = enable_autostart()
        print(f"[OK] 已开启开机自启: {cmd}")
        return 0
    if args.uninstall_autostart:
        removed = disable_autostart()
        print("[OK] 已关闭开机自启。" if removed else "[INFO] 当前未设置开机自启。")
        return 0
    if args.run_once:
        return _run_once_cli()

    lock = SingleInstanceLock()
    if not lock.acquire():
        # 已有实例运行中，静默退出避免重复托盘
        return 0

    _enable_windows_dpi_awareness()

    from scripts.auto_updater.gui import ControlPanelApp
    from scripts.auto_updater.tray_icon import TrayIconService

    controller = UpdaterController()
    tray_holder: list[TrayIconService] = []
    panel_holder: list[ControlPanelApp] = []
    quitting = threading.Event()

    def _shutdown_all() -> None:
        if quitting.is_set():
            return
        quitting.set()

        def _bg_stop() -> None:
            if tray_holder:
                tray_holder[0].stop()
            controller.shutdown()
            if panel_holder:
                panel_holder[0].quit_app()

        threading.Thread(target=_bg_stop, daemon=True).start()

    panel = ControlPanelApp(
        controller,
        start_minimized=args.minimized,
        on_quit_request=_shutdown_all,
    )
    panel_holder.append(panel)

    tray = TrayIconService(
        controller,
        on_open_panel=panel.show_panel,
        on_quit=_shutdown_all,
    )
    tray_holder.append(tray)

    try:
        controller.start()
        if args.check_now:
            controller.trigger_now()
        tray.start()
        if not is_autostart_enabled():
            controller.log("提示：可在右上角「设置」或托盘右键勾选「开机自动启动」。")
        panel.run()
    finally:
        if tray_holder:
            tray_holder[0].stop()
        if not quitting.is_set():
            controller.shutdown()
        lock.release()
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        import traceback
        crash_log = PROJECT_ROOT / "data" / "tmp_asr" / "auto_updater_crash.log"
        crash_log.parent.mkdir(parents=True, exist_ok=True)
        crash_log.write_text(traceback.format_exc(), encoding="utf-8")
        raise
