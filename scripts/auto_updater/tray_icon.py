"""Windows 系统托盘图标、动态状态徽章、右键菜单与桌面气泡通知."""

from __future__ import annotations

import os
import threading
from typing import Any, Callable, Dict, Optional

import pystray
from PIL import Image, ImageDraw

from .autostart import disable_autostart, enable_autostart, is_autostart_enabled
from .config import TMP_ASR_DIR
from .scheduler import UpdaterController

STATE_COLORS = {
    "idle": "#16A34A",     # 绿色：自动运行待机
    "running": "#2563EB",  # 蓝色：正在检查/同步
    "vllm": "#7C3AED",     # 紫色：vLLM GPU 推理中
    "paused": "#D97706",   # 琥珀：手动暂停
    "error": "#DC2626",    # 红色：上次异常
}

STATE_LABELS = {
    "idle": "自动更新运行中",
    "running": "正在执行更新",
    "vllm": "vLLM 推理运行中",
    "paused": "已手动暂停",
    "error": "上次更新有告警",
}


def render_tray_image(state: str = "idle", size: int = 64) -> Image.Image:
    """用 Pillow 绘制清晰矢量风格托盘状态图标（零外部图标文件依赖）."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    bg = STATE_COLORS.get(state, STATE_COLORS["idle"])
    pad = 4
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=16,
        fill=bg,
        outline="#FFFFFF",
        width=3,
    )

    if state == "paused":
        # 双竖杠暂停符号
        draw.rounded_rectangle([20, 18, 28, 46], radius=3, fill="#FFFFFF")
        draw.rounded_rectangle([36, 18, 44, 46], radius=3, fill="#FFFFFF")
    elif state == "error":
        # 感叹号
        draw.rounded_rectangle([28, 15, 36, 37], radius=3, fill="#FFFFFF")
        draw.ellipse([28, 42, 36, 50], fill="#FFFFFF")
    elif state == "vllm":
        # 闪电/加速符号
        pts = [(36, 13), (19, 34), (31, 34), (27, 51), (45, 29), (33, 29)]
        draw.polygon(pts, fill="#FEF08A")
    elif state == "running":
        # 双弧/同步指示点
        draw.arc([16, 16, 48, 48], start=35, end=315, fill="#FFFFFF", width=6)
        draw.polygon([(45, 16), (52, 27), (38, 25)], fill="#FFFFFF")
    else:
        # 正常待机：对勾
        draw.line([(18, 34), (28, 44), (47, 22)], fill="#FFFFFF", width=6, joint="curve")

    return img


class TrayIconService:
    """独立线程运行 pystray，所有 GUI 交互通过回调调度回 Tk 主线程."""

    def __init__(
        self,
        controller: UpdaterController,
        *,
        on_open_panel: Callable[[], None],
        on_quit: Callable[[], None],
    ) -> None:
        self.controller = controller
        self._on_open_panel = on_open_panel
        self._on_quit = on_quit
        self._icon: Optional[pystray.Icon] = None
        self._thread: Optional[threading.Thread] = None
        self._last_state = ""

    def start(self) -> None:
        snap = self.controller.get_snapshot()
        self._last_state = snap["state"]
        menu = pystray.Menu(
            pystray.MenuItem(self._status_title, None, enabled=False),
            pystray.MenuItem("打开控制面板", lambda icon, item: self._on_open_panel(), default=True),
            pystray.MenuItem(
                lambda item: "中止当前更新" if self.controller.get_snapshot()["is_running"] else "立即检查更新",
                self._on_trigger_or_cancel,
            ),
            pystray.MenuItem(
                lambda item: "恢复自动更新" if self.controller.get_snapshot()["paused"] else "暂停自动更新",
                self._on_toggle_pause,
            ),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem(
                "vLLM 推理服务",
                pystray.Menu(
                    pystray.MenuItem("手动启动 vLLM", lambda icon, item: self.controller.start_vllm_manual()),
                    pystray.MenuItem("停止 vLLM 并释放 WSL2", lambda icon, item: self.controller.stop_vllm_manual()),
                ),
            ),
            pystray.MenuItem(
                "开机自动启动",
                self._on_toggle_autostart,
                checked=lambda item: is_autostart_enabled(),
            ),
            pystray.MenuItem("打开日志目录", self._on_open_logs),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("退出程序", lambda icon, item: self._on_quit()),
        )

        self._icon = pystray.Icon(
            "ZhijiangAutoUpdater",
            render_tray_image(self._last_state),
            self._tooltip_text(snap),
            menu,
        )
        self.controller.set_notify_callback(self.notify)
        self.controller.add_state_listener(self.on_state_change)

        self._thread = threading.Thread(target=self._icon.run, name="TrayIconThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass

    def notify(self, title: str, message: str) -> None:
        if self._icon is not None:
            try:
                self._icon.notify(message[:240], title[:60])
            except Exception:
                pass

    def on_state_change(self, snap: Dict[str, Any]) -> None:
        if self._icon is None:
            return
        try:
            st = snap.get("state", "idle")
            if st != self._last_state:
                self._last_state = st
                self._icon.icon = render_tray_image(st)
            self._icon.title = self._tooltip_text(snap)
            self._icon.update_menu()
        except Exception:
            pass

    def _status_title(self, _item: Any) -> str:
        snap = self.controller.get_snapshot()
        label = STATE_LABELS.get(snap["state"], snap["state"])
        if snap["next_check_str"] != "-":
            return f"{label} · 下次 {snap['next_check_str']}"
        return f"{label} · {snap['phase_text']}"

    @staticmethod
    def _tooltip_text(snap: Dict[str, Any]) -> str:
        label = STATE_LABELS.get(snap["state"], snap["state"])
        nxt = snap.get("next_check_str", "-")
        if nxt != "-":
            return f"枝江数据库自动更新 · {label}（下次 {nxt}）"
        return f"枝江数据库自动更新 · {snap.get('phase_text', label)}"

    def _on_trigger_or_cancel(self, _icon: Any, _item: Any) -> None:
        if self.controller.get_snapshot()["is_running"]:
            self.controller.cancel_current()
        else:
            self.controller.trigger_now()

    def _on_toggle_pause(self, _icon: Any, _item: Any) -> None:
        paused = self.controller.get_snapshot()["paused"]
        self.controller.set_paused(not paused)

    def _on_toggle_autostart(self, _icon: Any, _item: Any) -> None:
        try:
            if is_autostart_enabled():
                disable_autostart()
                self.controller.log("已关闭 Windows 开机自动启动。")
            else:
                enable_autostart()
                self.controller.log("已开启 Windows 开机自动启动（登录桌面静默驻留托盘）。")
            if self._icon is not None:
                self._icon.update_menu()
        except Exception as exc:
            self.controller.log(f"[ERROR] 切换开机自启失败: {exc}")

    def _on_open_logs(self, _icon: Any, _item: Any) -> None:
        TMP_ASR_DIR.mkdir(parents=True, exist_ok=True)
        try:
            os.startfile(str(TMP_ASR_DIR))  # type: ignore[attr-defined]
        except Exception:
            pass
