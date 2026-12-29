"""Windows 当前用户开机自启管理（HKCU Run 注册表，无需管理员权限）."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .config import PROJECT_ROOT

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"
RUN_VALUE_NAME = "ZhijiangAutoUpdater"


def get_pythonw_executable() -> Path:
    """优先使用项目 .venv 的 pythonw.exe，静默无黑框启动."""
    venv_pyw = PROJECT_ROOT / ".venv" / "Scripts" / "pythonw.exe"
    if venv_pyw.is_file():
        return venv_pyw
    cur = Path(sys.executable)
    if cur.name.lower() == "python.exe":
        sib = cur.with_name("pythonw.exe")
        if sib.is_file():
            return sib
    return cur


def get_autostart_command() -> str:
    pyw = get_pythonw_executable()
    entry = PROJECT_ROOT / "scripts" / "auto_updater_app.py"
    return f'"{pyw}" "{entry}" --minimized'


def is_autostart_enabled() -> bool:
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            val, _ = winreg.QueryValueEx(key, RUN_VALUE_NAME)
            return bool(str(val or "").strip())
    except FileNotFoundError:
        return False
    except OSError:
        return False


def enable_autostart() -> str:
    """写入 HKCU Run 自启项并返回启动命令."""
    if os.name != "nt":
        raise RuntimeError("开机自启仅支持 Windows 系统")
    import winreg

    cmd = get_autostart_command()
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
        winreg.SetValueEx(key, RUN_VALUE_NAME, 0, winreg.REG_SZ, cmd)
    return cmd


def disable_autostart() -> bool:
    """移除 HKCU Run 自启项."""
    if os.name != "nt":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_SET_VALUE) as key:
            winreg.DeleteValue(key, RUN_VALUE_NAME)
        return True
    except FileNotFoundError:
        return False
