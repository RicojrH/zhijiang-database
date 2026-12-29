"""配置持久化、路径解析与单实例互斥锁."""

from __future__ import annotations

import ctypes
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TMP_ASR_DIR = PROJECT_ROOT / "data" / "tmp_asr"
CONFIG_PATH = TMP_ASR_DIR / "auto_updater_config.json"
STATE_PATH = TMP_ASR_DIR / "auto_updater_state.json"
LOG_PATH = TMP_ASR_DIR / "auto_updater.log"
CLOUD_ENV_PATH = PROJECT_ROOT / ".cloud_sync.env"


def read_cloud_sync_env(path: Path = CLOUD_ENV_PATH) -> Dict[str, str]:
    """读取项目根目录 .cloud_sync.env（不修改、不暴露内容到源码）."""
    conf: Dict[str, str] = {}
    if not path.is_file():
        return conf
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        conf[k.strip()] = v.strip()
    return conf


@dataclass
class UpdaterConfig:
    paused: bool = False
    interval_minutes: int = 15
    startup_delay_seconds: int = 120
    ingest_limit: int = 10
    official_check_days: int = 30
    fuse_official_from: str = "2026-12-17"
    enable_cloud_sync: bool = True
    enable_voiceprint: bool = True
    terminate_wsl_after_vllm: bool = True
    wsl_distro: str = "Ubuntu-ASR"
    vllm_port: int = 18923
    vllm_startup_timeout_sec: int = 240
    notify_on_update: bool = True

    def normalized(self) -> "UpdaterConfig":
        self.interval_minutes = max(5, min(1440, int(self.interval_minutes)))
        self.startup_delay_seconds = max(0, min(3600, int(self.startup_delay_seconds)))
        self.ingest_limit = max(1, min(100, int(self.ingest_limit)))
        self.official_check_days = max(0, min(365, int(self.official_check_days)))
        self.vllm_port = max(1024, min(65535, int(self.vllm_port)))
        self.vllm_startup_timeout_sec = max(30, min(900, int(self.vllm_startup_timeout_sec)))
        self.wsl_distro = str(self.wsl_distro or "Ubuntu-ASR").strip() or "Ubuntu-ASR"
        self.fuse_official_from = str(self.fuse_official_from or "").strip()
        return self


def load_updater_config(path: Path = CONFIG_PATH) -> UpdaterConfig:
    """加载持久化配置；首次运行时参考 .cloud_sync.env 默认值."""
    cfg = UpdaterConfig()
    cloud_env = read_cloud_sync_env()
    if cloud_env.get("INGEST_LIMIT"):
        try:
            cfg.ingest_limit = int(cloud_env["INGEST_LIMIT"])
        except ValueError:
            pass
    if cloud_env.get("FUSE_OFFICIAL_FROM"):
        cfg.fuse_official_from = cloud_env["FUSE_OFFICIAL_FROM"]

    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                valid_keys = set(asdict(cfg).keys())
                for k, v in raw.items():
                    if k in valid_keys:
                        setattr(cfg, k, v)
        except Exception:
            pass
    return cfg.normalized()


def save_updater_config(cfg: UpdaterConfig, path: Path = CONFIG_PATH) -> None:
    cfg.normalized()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(cfg), ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_runtime_state(state: Dict[str, Any], path: Path = STATE_PATH) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        pass


class SingleInstanceLock:
    """Windows 命名互斥锁，防止双击或开机自启产生重复托盘实例."""

    def __init__(self, name: str = "Global\\ZhijiangCorpusAutoUpdaterMutex") -> None:
        self._name = name
        self._handle: Optional[int] = None

    def acquire(self) -> bool:
        if os.name != "nt":
            return True
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        handle = kernel32.CreateMutexW(None, False, self._name)
        if not handle:
            return True
        last_err = kernel32.GetLastError()
        ERROR_ALREADY_EXISTS = 183
        if last_err == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = int(handle)
        return True

    def release(self) -> None:
        if self._handle and os.name == "nt":
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)  # type: ignore[attr-defined]
            except Exception:
                pass
            self._handle = None
