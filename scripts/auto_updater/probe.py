"""轻量只读探测：检查待补录 ASR、待融合官方字幕、待声纹标注及云端差异."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable, Dict, Tuple

from .config import PROJECT_ROOT, read_cloud_sync_env

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CREATE_NO_WINDOW = 0x08000000 if os.name == "nt" else 0
LogCallback = Callable[[str], None]


@dataclass
class PendingSummary:
    pending_asr: int = 0
    pending_fuse: int = 0
    pending_voiceprint: int = 0
    subtitles_total: int = 0
    video_parts_ok: int = 0
    date_max: str = ""


def probe_local_pending(fuse_official_from: str = "2026-12-17") -> PendingSummary:
    """毫秒级查询本地 SQLite 中的待处理任务数与当前库统计."""
    from zhijiang_corpus.asr_backfill import list_asr_targets
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB
    from zhijiang_corpus.voiceprint import list_voiceprint_targets

    cfg = load_config()
    db = CorpusDB(cfg.db_path)
    db.init_db()

    asr_targets = list_asr_targets(db, retranscribe_mode="none", limit=None)
    fuse_targets = (
        list_asr_targets(
            db,
            retranscribe_mode="official_fuse",
            date_from=fuse_official_from or None,
            limit=None,
        )
        if fuse_official_from
        else []
    )
    vp_targets = list_voiceprint_targets(db, scope="all", limit=0)
    stats = db.get_stats()

    return PendingSummary(
        pending_asr=len(asr_targets),
        pending_fuse=len(fuse_targets),
        pending_voiceprint=len(vp_targets),
        subtitles_total=int(stats.get("subtitles_total", 0) or 0),
        video_parts_ok=int(stats.get("video_parts_ok", 0) or 0),
        date_max=str(stats.get("date_max", "") or ""),
    )


def probe_cloud_diff(log_cb: LogCallback) -> Tuple[bool, str]:
    """通过 SSH 拉取云端清单并快速比对差异，无变化时避免无谓重启云端服务."""
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB
    from zhijiang_corpus.sync_delta import _is_part_changed, build_manifest

    conf = read_cloud_sync_env()
    cloud_host = conf.get("CLOUD_HOST", "").strip()
    cloud_dir = conf.get("CLOUD_APP_DIR", "/opt/zhijiang").strip() or "/opt/zhijiang"
    if not cloud_host:
        return False, "未配置 .cloud_sync.env 中的 CLOUD_HOST，跳过上云"

    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        cloud_host,
        f"cd {cloud_dir} && .venv/bin/python run.py sync-manifest",
    ]
    try:
        res = subprocess.run(
            cmd,
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=35,
            creationflags=CREATE_NO_WINDOW,
            check=False,
        )
    except Exception as exc:
        log_cb(f"[云端探测] SSH 执行异常: {exc}")
        return False, f"SSH 异常: {exc}"

    if res.returncode != 0 or not res.stdout.strip():
        err = (res.stderr or "").strip().splitlines()
        hint = err[-1] if err else f"exit={res.returncode}"
        log_cb(f"[云端探测] 拉取云端清单失败（请确认免密 SSH 密钥与网络）: {hint}")
        return False, f"SSH 失败: {hint}"

    try:
        remote_manifest: Dict[str, Dict[str, Any]] = json.loads(res.stdout)
    except ValueError as exc:
        log_cb(f"[云端探测] 解析云端清单 JSON 失败: {exc}")
        return False, "云端清单解析失败"

    cfg = load_config()
    db = CorpusDB(cfg.db_path)
    local_manifest = build_manifest(db)

    new_cnt = 0
    upd_cnt = 0
    for k, loc in local_manifest.items():
        rem = remote_manifest.get(k)
        if _is_part_changed(loc, rem):
            if rem is None:
                new_cnt += 1
            else:
                upd_cnt += 1

    del_cnt = sum(1 for k in remote_manifest if k not in local_manifest)
    if new_cnt > 0 or upd_cnt > 0 or del_cnt > 0:
        return True, f"发现云端差异（新增 {new_cnt} / 更新 {upd_cnt} / 删除 {del_cnt} 分P）"
    return False, "本地与云端分P清单完全一致"
