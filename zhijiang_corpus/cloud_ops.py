"""本地运维后台的云端同步、公告发布、纯标签热更新与 GPU ASR 进度管理模块.

安全设计：
  - 仅在本地管理模式（backend/routers/admin.py）中被调用，云端只读模式永不挂载。
  - SSH 密码仅在单次请求内存中传递，绝不写入任何磁盘文件、日志或 Git 仓库。
  - 服务器地址配置保存在本地 .cloud_sync.env（已在 .gitignore 中排除）。
  - 支持一键安装 ~/.ssh/id_ed25519 公钥到云端，实现长期免密同步。
"""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from .config import PROJECT_ROOT, load_config
from .db import CorpusDB
from .ingest import ingest_from_up, upgrade_asr_with_official_subtitles
from .normalizer import run_corpus_normalization
from .scene_tagger import run_scene_tagging
from .sync_delta import export_delta, export_scene_tags, export_speakers

LogCallback = Callable[[str], None]

CLOUD_CONF_PATH = PROJECT_ROOT / ".cloud_sync.env"
ANNOUNCEMENTS_PATH = PROJECT_ROOT / "config" / "announcements.json"
TMP_SYNC_DIR = PROJECT_ROOT / "data" / "tmp_asr"


def _default_ssh_key_paths() -> List[Path]:
    ssh_dir = Path.home() / ".ssh"
    return [ssh_dir / "id_ed25519", ssh_dir / "id_rsa"]


def find_local_ssh_key() -> Optional[Path]:
    for p in _default_ssh_key_paths():
        if p.exists():
            return p
    return None


def load_cloud_config() -> Dict[str, Any]:
    conf: Dict[str, Any] = {
        "cloud_host": "",
        "cloud_app_dir": "/opt/zhijiang",
        "public_url": "https://zjdb.mprlzy.top",
        "ingest_limit": 10,
    }
    if CLOUD_CONF_PATH.exists():
        for raw_line in CLOUD_CONF_PATH.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip().upper()
            v = v.strip()
            if k == "CLOUD_HOST":
                conf["cloud_host"] = v
            elif k == "CLOUD_APP_DIR" and v:
                conf["cloud_app_dir"] = v
            elif k == "PUBLIC_URL" and v:
                conf["public_url"] = v.rstrip("/")
            elif k == "INGEST_LIMIT" and v.isdigit():
                conf["ingest_limit"] = int(v)
    key_path = find_local_ssh_key()
    conf["has_ssh_key"] = key_path is not None
    conf["ssh_key_path"] = str(key_path) if key_path else ""
    return conf


def save_cloud_config(
    *,
    cloud_host: str,
    cloud_app_dir: str = "/opt/zhijiang",
    public_url: str = "https://zjdb.mprlzy.top",
    ingest_limit: int = 10,
) -> Dict[str, Any]:
    host = (cloud_host or "").strip()
    if host and "@" not in host:
        host = f"root@{host}"
    app_dir = (cloud_app_dir or "/opt/zhijiang").strip()
    pub = (public_url or "https://zjdb.mprlzy.top").strip().rstrip("/")
    lim = max(1, min(500, int(ingest_limit or 10)))
    lines = [
        f"CLOUD_HOST={host}",
        f"CLOUD_APP_DIR={app_dir}",
        f"PUBLIC_URL={pub}",
        f"INGEST_LIMIT={lim}",
    ]
    CLOUD_CONF_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return load_cloud_config()


ALLOWED_ANNOUNCEMENT_LEVELS = ("info", "change", "warn", "danger", "purple", "pink", "teal", "gray")


def load_announcements_file() -> List[Dict[str, Any]]:
    if not ANNOUNCEMENTS_PATH.exists():
        return []
    try:
        raw = json.loads(ANNOUNCEMENTS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = raw.get("items", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    out: List[Dict[str, Any]] = []
    for idx, it in enumerate(items):
        if not isinstance(it, dict):
            continue
        level = str(it.get("level", "info")).strip().lower()
        if level not in ALLOWED_ANNOUNCEMENT_LEVELS:
            level = "info"
        out.append(
            {
                "id": str(it.get("id") or f"ann-{idx + 1}").strip(),
                "tag": str(it.get("tag") or "公告").strip(),
                "level": level,
                "date": str(it.get("date") or datetime.now().strftime("%Y-%m-%d")).strip(),
                "pinned": bool(it.get("pinned", False)),
                "active": bool(it.get("active", True)),
                "content": str(it.get("content") or "").strip(),
            }
        )
    return out


def save_announcements_file(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    today = datetime.now().strftime("%Y-%m-%d")
    for idx, it in enumerate(items):
        content = str(it.get("content") or "").strip()
        if not content:
            continue
        level = str(it.get("level", "info")).strip().lower()
        if level not in ALLOWED_ANNOUNCEMENT_LEVELS:
            level = "info"
        cleaned.append(
            {
                "id": str(it.get("id") or f"{today}-{idx + 1}").strip(),
                "tag": str(it.get("tag") or "公告").strip(),
                "level": level,
                "date": str(it.get("date") or today).strip(),
                "pinned": bool(it.get("pinned", False)),
                "active": bool(it.get("active", True)),
                "content": content,
            }
        )
    ANNOUNCEMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    ANNOUNCEMENTS_PATH.write_text(
        json.dumps({"items": cleaned}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return cleaned


def get_scene_edit_summary(db: CorpusDB) -> Dict[str, Any]:
    """统计人工锁定场景标签总量与今日修改场次数（用于公告自动填充与核对）."""
    now_local = datetime.now().astimezone()
    local_midnight = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
    today_utc_iso = local_midnight.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with db.session() as conn:
        tot = conn.execute(
            """
            SELECT COUNT(*) AS parts, COUNT(DISTINCT bvid) AS bvids
              FROM videos
             WHERE scene_locked = 1
            """
        ).fetchone()
        tod = conn.execute(
            """
            SELECT COUNT(*) AS parts, COUNT(DISTINCT bvid) AS bvids
              FROM videos
             WHERE scene_locked = 1
               AND updated_at >= ?
            """,
            (today_utc_iso,),
        ).fetchone()
        by_sc = [
            dict(r)
            for r in conn.execute(
                """
                SELECT scene_type, COUNT(*) AS parts, COUNT(DISTINCT bvid) AS bvids
                  FROM videos
                 WHERE scene_locked = 1
                 GROUP BY scene_type
                 ORDER BY parts DESC
                """
            ).fetchall()
        ]
    return {
        "total_locked_parts": int(tot["parts"] or 0),
        "total_locked_bvids": int(tot["bvids"] or 0),
        "today_locked_parts": int(tod["parts"] or 0),
        "today_locked_bvids": int(tod["bvids"] or 0),
        "today_since_utc": today_utc_iso,
        "by_scene": by_sc,
    }


def get_asr_progress(db: CorpusDB) -> Dict[str, Any]:
    """统计本地无字幕待补录、Whisper 存量与 Qwen3-ASR 升级重录进度."""
    with db.session() as conn:
        nosub = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur
              FROM videos
             WHERE subtitle_status = 'no_subtitle' AND duration_sec >= 15
            """
        ).fetchone()
        asr_empty = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur
              FROM videos
             WHERE subtitle_status = 'asr_empty' AND duration_sec >= 15
            """
        ).fetchone()
        legacy = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan = 'asr-large-v3-turbo'
            """
        ).fetchone()
        v2 = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan = 'asr-v2-large-v3-turbo'
            """
        ).fetchone()
        qwen3 = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan LIKE 'asr-qwen3-%'
            """
        ).fetchone()
        qwen3_v2 = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan LIKE 'asr-qwen3-v2-%'
            """
        ).fetchone()
        qwen3_v1 = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur
              FROM videos
             WHERE subtitle_status = 'ok'
               AND subtitle_lan LIKE 'asr-qwen3-%'
               AND subtitle_lan NOT LIKE 'asr-qwen3-v2-%'
            """
        ).fetchone()
        asr_all = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%'
            """
        ).fetchone()
        fused_done = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan LIKE 'fused-%'
            """
        ).fetchone()
        official_unfused = conn.execute(
            """
            SELECT COUNT(*) AS parts, COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok'
               AND is_visible = 1
               AND subtitle_lan != ''
               AND subtitle_lan NOT LIKE 'asr%'
               AND subtitle_lan NOT LIKE 'fused-%'
               AND (duration_sec = 0 OR duration_sec >= 15)
            """
        ).fetchone()
        by_lan_rows = conn.execute(
            """
            SELECT subtitle_lan, COUNT(*) AS parts,
                   COALESCE(SUM(duration_sec), 0) AS dur,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%'
             GROUP BY subtitle_lan
             ORDER BY parts DESC
            """
        ).fetchall()

    legacy_parts = int(legacy["parts"] or 0)
    v2_parts = int(v2["parts"] or 0)
    qwen3_parts = int(qwen3["parts"] or 0)
    qwen3_v2_parts = int(qwen3_v2["parts"] or 0)
    qwen3_v1_parts = int(qwen3_v1["parts"] or 0)
    asr_all_parts = int(asr_all["parts"] or 0)
    whisper_parts = max(0, asr_all_parts - qwen3_parts)

    legacy_dur = int(legacy["dur"] or 0)
    v2_dur = int(v2["dur"] or 0)
    qwen3_dur = int(qwen3["dur"] or 0)
    qwen3_v2_dur = int(qwen3_v2["dur"] or 0)
    qwen3_v1_dur = int(qwen3_v1["dur"] or 0)
    asr_all_dur = int(asr_all["dur"] or 0)
    whisper_dur = max(0, asr_all_dur - qwen3_dur)

    total_retrans = legacy_parts + v2_parts
    total_dur = legacy_dur + v2_dur
    pct_parts = round((v2_parts / total_retrans) * 100, 1) if total_retrans > 0 else 100.0
    pct_dur = round((v2_dur / total_dur) * 100, 1) if total_dur > 0 else 100.0
    qwen3_pct_parts = round((qwen3_parts / asr_all_parts) * 100, 1) if asr_all_parts > 0 else 0.0
    qwen3_pct_hours = round((qwen3_dur / asr_all_dur) * 100, 1) if asr_all_dur > 0 else 0.0
    qwen3_v2_pct_parts = round((qwen3_v2_parts / asr_all_parts) * 100, 1) if asr_all_parts > 0 else 0.0
    qwen3_v2_pct_hours = round((qwen3_v2_dur / asr_all_dur) * 100, 1) if asr_all_dur > 0 else 0.0

    fused_parts = int(fused_done["parts"] or 0)
    fused_dur = int(fused_done["dur"] or 0)
    official_unfused_parts = int(official_unfused["parts"] or 0)
    official_unfused_dur = int(official_unfused["dur"] or 0)
    fuse_total_parts = fused_parts + official_unfused_parts
    fuse_total_dur = fused_dur + official_unfused_dur
    fuse_pct_parts = round((fused_parts / fuse_total_parts) * 100, 1) if fuse_total_parts > 0 else 100.0
    fuse_pct_hours = round((fused_dur / fuse_total_dur) * 100, 1) if fuse_total_dur > 0 else 100.0

    from .asr_backfill import is_qwen3_asr_available, is_whisper_asr_available

    return {
        "qwen3_ready": is_qwen3_asr_available(),
        "whisper_ready": is_whisper_asr_available(),
        "no_subtitle_parts": int(nosub["parts"] or 0),
        "no_subtitle_hours": round(int(nosub["dur"] or 0) / 3600.0, 1),
        "asr_empty_parts": int(asr_empty["parts"] or 0),
        "asr_empty_hours": round(int(asr_empty["dur"] or 0) / 3600.0, 1),
        "legacy_asr_remaining": legacy_parts,
        "legacy_hours_remaining": round(legacy_dur / 3600.0, 1),
        "v2_asr_done": v2_parts,
        "v2_hours_done": round(v2_dur / 3600.0, 1),
        "v2_lines_total": int(v2["lines"] or 0),
        "qwen3_asr_done": qwen3_parts,
        "qwen3_hours_done": round(qwen3_dur / 3600.0, 1),
        "qwen3_lines_total": int(qwen3["lines"] or 0),
        "qwen3_v2_asr_done": qwen3_v2_parts,
        "qwen3_v2_hours_done": round(qwen3_v2_dur / 3600.0, 1),
        "qwen3_v2_lines_total": int(qwen3_v2["lines"] or 0),
        "qwen3_v1_remaining": qwen3_v1_parts,
        "qwen3_v1_hours_remaining": round(qwen3_v1_dur / 3600.0, 1),
        "qwen3_v2_upgrade_pct_parts": qwen3_v2_pct_parts,
        "qwen3_v2_upgrade_pct_hours": qwen3_v2_pct_hours,
        "whisper_asr_remaining": whisper_parts,
        "whisper_hours_remaining": round(whisper_dur / 3600.0, 1),
        "asr_all_parts": asr_all_parts,
        "asr_all_hours": round(asr_all_dur / 3600.0, 1),
        "qwen3_upgrade_pct_parts": qwen3_pct_parts,
        "qwen3_upgrade_pct_hours": qwen3_pct_hours,
        "retrans_total": total_retrans,
        "retrans_pct_parts": pct_parts,
        "retrans_pct_hours": pct_dur,
        "fused_done_parts": fused_parts,
        "fused_done_hours": round(fused_dur / 3600.0, 1),
        "fused_done_lines": int(fused_done["lines"] or 0),
        "official_unfused_parts": official_unfused_parts,
        "official_unfused_hours": round(official_unfused_dur / 3600.0, 1),
        "official_fuse_total_parts": fuse_total_parts,
        "official_fuse_total_hours": round(fuse_total_dur / 3600.0, 1),
        "official_fuse_pct_parts": fuse_pct_parts,
        "official_fuse_pct_hours": fuse_pct_hours,
        "by_lan": [
            {
                "subtitle_lan": str(r["subtitle_lan"]),
                "parts": int(r["parts"] or 0),
                "hours": round(int(r["dur"] or 0) / 3600.0, 1),
                "lines": int(r["lines"] or 0),
            }
            for r in by_lan_rows
        ],
    }


def _parse_ssh_target(cloud_host: str) -> Tuple[str, str, int]:
    raw = (cloud_host or "").strip()
    if not raw:
        raise ValueError("请先填写云端服务器地址（例如 root@47.xx.xx.xx）")
    user = "root"
    host_part = raw
    if "@" in raw:
        user, host_part = raw.split("@", 1)
    port = 22
    if ":" in host_part:
        host_part, p_str = host_part.rsplit(":", 1)
        if p_str.isdigit():
            port = int(p_str)
    return user.strip(), host_part.strip(), port


def _open_ssh_client(cloud_host: str, password: Optional[str] = None):
    try:
        import paramiko
    except ImportError as exc:
        raise RuntimeError(
            "本地环境缺少 paramiko 依赖，请先执行 .\\.venv\\Scripts\\python.exe -m pip install paramiko"
        ) from exc

    user, hostname, port = _parse_ssh_target(cloud_host)
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())

    key_path = find_local_ssh_key()
    pwd = (password or "").strip() or None
    connect_kwargs: Dict[str, Any] = {
        "hostname": hostname,
        "port": port,
        "username": user,
        "timeout": 15,
        "banner_timeout": 15,
        "auth_timeout": 15,
    }
    if pwd:
        connect_kwargs["password"] = pwd
        connect_kwargs["look_for_keys"] = True
        connect_kwargs["allow_agent"] = True
    elif key_path:
        connect_kwargs["key_filename"] = str(key_path)
        connect_kwargs["look_for_keys"] = True
        connect_kwargs["allow_agent"] = True
    else:
        raise RuntimeError("尚未配置 SSH 免密密钥，请在界面中输入服务器 SSH 密码（或点击「一键配置免密登录」）。")

    client.connect(**connect_kwargs)
    return client


def _exec_remote(client, cmd: str, *, timeout: int = 300) -> Tuple[int, str, str]:
    try:
        _, stdout, stderr = client.exec_command(cmd, timeout=timeout)
        stdout.channel.settimeout(timeout)
        out = stdout.read().decode("utf-8", errors="replace")
        err = stderr.read().decode("utf-8", errors="replace")
        code = stdout.channel.recv_exit_status()
        return code, out, err
    except TimeoutError as exc:
        raise TimeoutError(f"云端 SSH 命令执行超时（>{timeout}s）") from exc


def _fetch_public_stats(public_url: str) -> Optional[Dict[str, Any]]:
    if not public_url:
        return None
    try:
        r = httpx.get(
            f"{public_url.rstrip('/')}/api/v1/stats",
            headers={"Cache-Control": "no-cache"},
            timeout=12.0,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        return None
    return None


def _restart_remote_service(client, log_cb: LogCallback) -> None:
    cmd = (
        "SVC=$(systemctl list-unit-files --type=service --no-legend "
        "| awk '{print $1}' | grep -iE 'zhijiang|zjdb' | head -n 1 || true); "
        "if [ -n \"$SVC\" ]; then "
        "  echo \"restarting:$SVC\"; "
        "  systemctl restart \"$SVC\"; "
        "  sleep 1; "
        "  systemctl is-active \"$SVC\"; "
        "else "
        "  echo 'no_service_found'; "
        "fi"
    )
    code, out, err = _exec_remote(client, cmd, timeout=45)
    if code != 0:
        raise RuntimeError(f"重启云端服务失败: {err or out}")
    for line in out.strip().splitlines():
        log_cb(f"[云端服务] {line}")


def _pull_remote_code(client, app_dir: str, log_cb: LogCallback) -> None:
    """在云端拉取最新代码（保护 config/announcements.json 不冲突，网络抖动时自动重试一次）."""
    cmd = (
        f"set -e; cd {app_dir}; "
        "git checkout -- config/announcements.json 2>/dev/null || true; "
        "GIT_TERMINAL_PROMPT=0 git -c http.lowSpeedLimit=1024 -c http.lowSpeedTime=30 "
        "pull --ff-only origin main"
    )
    last_exc: Optional[Exception] = None
    for attempt in (1, 2):
        try:
            code, out, err = _exec_remote(client, cmd, timeout=90)
            if code != 0:
                raise RuntimeError(f"云端 git pull 失败: {err or out}")
            for ln in out.strip().splitlines():
                log_cb(f"[git] {ln}")
            return
        except TimeoutError as exc:
            last_exc = exc
            if attempt == 1:
                log_cb("[git] 云端拉取 GitHub 超时（90s），正在自动重试一次...")
                continue
    raise TimeoutError(
        f"云端 git pull 连续 2 次超时（可能是云端访问 GitHub 网络抖动）：{last_exc}"
    )


def setup_ssh_key(cloud_host: str, password: str, log_cb: LogCallback) -> Dict[str, Any]:
    """一键在本地生成 ed25519 密钥并将公钥写入云端 authorized_keys，以后无需输密码."""
    if not (password or "").strip():
        raise ValueError("首次配置 SSH 免密登录需要输入一次服务器 SSH 密码。")

    ssh_dir = Path.home() / ".ssh"
    ssh_dir.mkdir(parents=True, exist_ok=True)
    priv_path = ssh_dir / "id_ed25519"
    pub_path = ssh_dir / "id_ed25519.pub"

    if not priv_path.exists() or not pub_path.exists():
        log_cb("正在本地生成 SSH Ed25519 密钥对 (~/.ssh/id_ed25519)...")
        ssh_keygen = shutil.which("ssh-keygen")
        if not ssh_keygen:
            raise RuntimeError("系统未找到 ssh-keygen 命令。")
        res = subprocess.run(
            [ssh_keygen, "-t", "ed25519", "-N", "", "-f", str(priv_path), "-C", "zhijiang-local-admin"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"生成 SSH 密钥失败: {res.stderr or res.stdout}")
    else:
        log_cb(f"检测到已有本机密钥: {priv_path}")

    pub_key = pub_path.read_text(encoding="utf-8").strip()
    if not pub_key:
        raise RuntimeError("读取本机公钥失败。")

    log_cb(f"正在连接 {cloud_host} 写入 ~/.ssh/authorized_keys ...")
    client = _open_ssh_client(cloud_host, password=password)
    try:
        safe_pub = pub_key.replace("'", "'\"'\"'")
        cmd = (
            "mkdir -p ~/.ssh && chmod 700 ~/.ssh && "
            "touch ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys && "
            f"grep -qxF '{safe_pub}' ~/.ssh/authorized_keys || echo '{safe_pub}' >> ~/.ssh/authorized_keys"
        )
        code, out, err = _exec_remote(client, cmd, timeout=30)
        if code != 0:
            raise RuntimeError(f"写入云端 authorized_keys 失败: {err or out}")
    finally:
        client.close()

    log_cb("正在验证免密 SSH 登录...")
    verify_client = _open_ssh_client(cloud_host, password=None)
    try:
        code, out, _ = _exec_remote(verify_client, "echo ssh_key_ok", timeout=15)
        if code != 0 or "ssh_key_ok" not in out:
            raise RuntimeError("免密登录验证未通过，请检查服务器 sshd PubkeyAuthentication 配置。")
    finally:
        verify_client.close()

    log_cb("✅ SSH 免密登录配置成功！以后在本地后台同步云端不再需要输入密码。")
    return {"ok": True, "key_path": str(priv_path)}


def deploy_code_and_announcements(
    conf: Dict[str, Any],
    password: Optional[str],
    log_cb: LogCallback,
) -> Dict[str, Any]:
    """仅更新云端代码与站点公告，绝不触碰云端数据库."""
    cloud_host = conf["cloud_host"]
    app_dir = conf["cloud_app_dir"]
    pub_url = conf["public_url"]

    log_cb(f"正在连接云端 {cloud_host} ({app_dir})...")
    client = _open_ssh_client(cloud_host, password=password)
    try:
        log_cb("拉取 GitHub 最新代码 (git pull --ff-only origin main)...")
        cmd = (
            f"set -e; cd {app_dir}; "
            "git checkout -- config/announcements.json 2>/dev/null || true; "
            "git pull --ff-only origin main"
        )
        code, out, err = _exec_remote(client, cmd, timeout=60)
        if code != 0:
            raise RuntimeError(f"云端 git pull 失败: {err or out}")
        for ln in out.strip().splitlines():
            log_cb(f"[git] {ln}")

        if ANNOUNCEMENTS_PATH.exists():
            log_cb("通过 SFTP 同步本地 config/announcements.json 到云端...")
            sftp = client.open_sftp()
            try:
                remote_ann = posixpath.join(app_dir, "config", "announcements.json")
                sftp.put(str(ANNOUNCEMENTS_PATH), remote_ann)
            finally:
                sftp.close()

        _restart_remote_service(client, log_cb)
    finally:
        client.close()

    time.sleep(0.8)
    live = _fetch_public_stats(pub_url)
    if live:
        ann_n = len(live.get("announcements") or [])
        log_cb(f"✅ 线上验收成功：{pub_url} 当前生效公告 {ann_n} 条，收录跨度 {live.get('date_min')} ~ {live.get('date_max')}")
    return {"mode": "code_and_announcements", "live_stats": live}


def sync_scene_tags_to_cloud(
    db: CorpusDB,
    conf: Dict[str, Any],
    password: Optional[str],
    *,
    only_locked: bool = True,
    also_publish_announcements: bool = True,
    log_cb: LogCallback,
) -> Dict[str, Any]:
    """极速同步人工修正的场景标签到云端（仅数 KB，不触碰字幕正文与正在跑的 ASR）."""
    cloud_host = conf["cloud_host"]
    app_dir = conf["cloud_app_dir"]
    pub_url = conf["public_url"]

    TMP_SYNC_DIR.mkdir(parents=True, exist_ok=True)
    patch_file = TMP_SYNC_DIR / "scene_tags_patch.json.gz"
    exp = export_scene_tags(db, patch_file, only_locked=only_locked)
    log_cb(
        f"已导出纯场景标签补丁：{exp['parts_exported']} 个分P（{exp['bvids_exported']} 场直播），"
        f"补丁体积仅 {exp['patch_size_kb']} KB"
    )

    client = _open_ssh_client(cloud_host, password=password)
    try:
        sftp = client.open_sftp()
        try:
            remote_patch = "/tmp/zhijiang_scene_tags.json.gz"
            log_cb("正在通过 SFTP 上传轻量标签补丁...")
            sftp.put(str(patch_file), remote_patch)
            if also_publish_announcements and ANNOUNCEMENTS_PATH.exists():
                log_cb("同步本地 config/announcements.json 到云端...")
                sftp.put(str(ANNOUNCEMENTS_PATH), posixpath.join(app_dir, "config", "announcements.json"))
        finally:
            sftp.close()

        log_cb("正在云端热更新场景标签（纯数据零停服、不拉代码不重启）...")
        code, out, err = _exec_remote(
            client,
            f"set -e; cd {app_dir}; .venv/bin/python run.py apply-scene-tags /tmp/zhijiang_scene_tags.json.gz && rm -f /tmp/zhijiang_scene_tags.json.gz",
            timeout=120,
        )
        if code != 0:
            raise RuntimeError(f"云端应用标签补丁失败: {err or out}")
        apply_info = json.loads(out.strip())
        log_cb(
            f"✅ 云端标签热更新完成：实际变动 {apply_info.get('parts_updated', 0)} 个分P"
            f"（{apply_info.get('bvids_updated', 0)} 场直播），联动更新 {apply_info.get('subtitles_updated', 0):,} 条字幕标签。"
        )
    finally:
        client.close()
        patch_file.unlink(missing_ok=True)

    live = _fetch_public_stats(pub_url)
    return {
        "mode": "scene_tags_only",
        "exported": exp,
        "applied": apply_info,
        "live_stats": live,
    }


def sync_database_to_cloud(
    db: CorpusDB,
    conf: Dict[str, Any],
    password: Optional[str],
    *,
    run_ingest: bool = False,
    run_asr: bool = False,
    ingest_limit: int = 10,
    also_publish_announcements: bool = True,
    log_cb: LogCallback,
) -> Dict[str, Any]:
    """完整一键更新或纯差异增量同步本地数据库到云端（零停服 WAL 热写入）."""
    cloud_host = conf["cloud_host"]
    app_dir = conf["cloud_app_dir"]
    pub_url = conf["public_url"]

    before_stats = _fetch_public_stats(pub_url)
    if before_stats:
        log_cb(
            f"[同步前公网] 字幕 {before_stats.get('subtitles_total', 0):,} 条 | "
            f"分P {before_stats.get('video_parts_ok', 0):,} | "
            f"跨度 {before_stats.get('date_min')} ~ {before_stats.get('date_max')}"
        )

    if run_ingest:
        cfg = load_config(db_path=db.db_path)
        log_cb(f"==> [1/6] 增量抓取 6 位成员最新直播回放（每人检查最近 {ingest_limit} 场）...")
        for m in cfg.members:
            s = ingest_from_up(
                db,
                cfg,
                m.up_name,
                limit=ingest_limit,
                source="auto",
                progress_cb=log_cb,
            )
            if s.parts_ok > 0:
                log_cb(f"  [{m.up_name}] 新增 {s.parts_ok} 个分P / {s.lines_inserted:,} 条字幕")

        log_cb("==> [2/6] 复检近 30 天过往无字幕 / ASR 分P是否已生成 B 站官方字幕...")
        try:
            off_sum = upgrade_asr_with_official_subtitles(
                db,
                cfg,
                scope="all",
                days=30,
                dry_run=False,
                auto_tag_scenes=True,
                progress_cb=log_cb,
            )
            if off_sum.upgraded_from_asr > 0 or off_sum.filled_from_empty > 0:
                log_cb(
                    f"  官方字幕覆盖完成：替换 ASR {off_sum.upgraded_from_asr} 个分P，"
                    f"补齐无字幕 {off_sum.filled_from_empty} 个分P（写入 {off_sum.new_lines_inserted:,} 条）"
                )
        except Exception as exc:
            log_cb(f"  [WARN] 官方字幕复检跳过（{exc}）")

        if run_asr:
            from .asr_backfill import normalize_asr_engine, run_asr_backfill

            eff_eng = normalize_asr_engine("auto")
            log_cb(f"==> [3/6] 检查无字幕新分P，调用本地 GPU ASR（{eff_eng}）自动补录...")
            os.environ["HF_HOME"] = str(PROJECT_ROOT / "data" / "cache" / "huggingface")
            os.environ["TMP"] = str(TMP_SYNC_DIR)
            os.environ["TEMP"] = str(TMP_SYNC_DIR)
            run_asr_backfill(
                db,
                cfg,
                limit=0,
                engine=eff_eng,
                word_timestamps=True,
                workers=1,
                prefetch=1,
                progress_cb=log_cb,
            )
        else:
            log_cb("==> [3/6] 按选项跳过本地 GPU 补录")

        log_cb("==> [4/6] 执行枝江专有名词纠错与新视频场景初筛...")
        norm_stats = run_corpus_normalization(db, dry_run=False, progress_cb=log_cb)
        log_cb(
            f"  词表纠错完成：命中候选 {norm_stats.get('candidates', 0):,} 条，"
            f"修正 {norm_stats.get('updated', 0):,} 条，去重 {norm_stats.get('dedup_deleted', 0):,} 条。"
        )
        tagged = run_scene_tagging(db, cfg, only_unknown=True, dry_run=False)
        log_cb(f"  场景初筛完成：处理 {len(tagged)} 个分P。")

    log_cb("==> [5/6] 连接云端并同步全部增量内容..." if run_ingest else "==> 拉取云端清单并增量热同步数据库差异（零停服、不重启）...")
    TMP_SYNC_DIR.mkdir(parents=True, exist_ok=True)
    delta_file = TMP_SYNC_DIR / "web_admin_delta.json.gz"
    tags_file = TMP_SYNC_DIR / "web_admin_scene_tags.json.gz"
    speakers_file = TMP_SYNC_DIR / "web_admin_speakers.json.gz"
    for f in (delta_file, tags_file, speakers_file):
        f.unlink(missing_ok=True)

    client = _open_ssh_client(cloud_host, password=password)
    try:
        if run_ingest:
            log_cb("拉取云端最新代码 (git pull --ff-only origin main)...")
            _pull_remote_code(client, app_dir, log_cb)

        # 完整一键更新同时准备人工锁定场景标签补丁（确保标签/锁定状态 100% 一致）
        tags_exp = export_scene_tags(db, tags_file, only_locked=True) if run_ingest else None

        if (run_ingest or also_publish_announcements) and ANNOUNCEMENTS_PATH.exists():
            sftp_ann = client.open_sftp()
            try:
                log_cb("同步本地 config/announcements.json 到云端...")
                sftp_ann.put(str(ANNOUNCEMENTS_PATH), posixpath.join(app_dir, "config", "announcements.json"))
            finally:
                sftp_ann.close()

        if run_ingest and tags_exp and int(tags_exp.get("parts_exported", 0)) > 0:
            sftp_tag = client.open_sftp()
            try:
                log_cb(f"正在上传人工锁定场景标签补丁 ({tags_exp['patch_size_kb']} KB)...")
                sftp_tag.put(str(tags_file), "/tmp/zhijiang_full_tags.json.gz")
            finally:
                sftp_tag.close()

        # 分批差量导出与热合并（每批最多 100 个分P，适配 1.7GB~2GB 轻量云主机，防止单包 JSON 反序列化 OOM/Swap 抖动）
        delta_chunk_limit = 100
        batch_round = 0
        total_parts_applied = 0
        total_parts_deleted = 0
        total_subs_inserted = 0
        exp: Dict[str, Any] = {}

        while True:
            batch_round += 1
            code, out, err = _exec_remote(
                client,
                f"set -e; cd {app_dir}; .venv/bin/python run.py sync-manifest",
                timeout=120,
            )
            if code != 0:
                raise RuntimeError(f"拉取云端清单失败: {err or out}")
            remote_manifest = json.loads(out.strip()) if out.strip() else {}

            exp = export_delta(db, remote_manifest, delta_file, max_parts=delta_chunk_limit)
            parts_deleted_exp = int(exp.get("parts_deleted", 0))
            parts_remaining = int(exp.get("parts_remaining", 0))
            has_delta = int(exp["parts_changed"]) > 0 or parts_deleted_exp > 0

            if batch_round == 1:
                log_cb(
                    f"字幕差异比对完成：本地 {exp['local_parts']} / 云端 {exp['remote_parts']} | "
                    f"共需同步 {exp.get('parts_total_changed', exp['parts_changed'])} 个分P（新增 {exp['parts_new']}，更新 {exp['parts_updated']}，删除 {exp.get('parts_total_deleted', parts_deleted_exp)}）"
                )

            if not has_delta:
                if batch_round == 1:
                    log_cb("✅ 云端字幕库已与本地 100% 一致，无需上传字幕补丁。")
                break

            batch_tag = f"（第 {batch_round} 批，剩余 {parts_remaining} 分P）" if (batch_round > 1 or parts_remaining > 0) else ""
            log_cb(
                f"正在通过 SFTP 上传增量字幕补丁{batch_tag}：{exp['parts_changed']} 分P / "
                f"{exp['subtitles_exported']:,} 条字幕 ({exp['delta_size_kb']} KB)..."
            )
            remote_delta = "/tmp/zhijiang_delta.json.gz"
            sftp_d = client.open_sftp()
            try:
                sftp_d.put(str(delta_file), remote_delta)
            finally:
                sftp_d.close()

            log_cb(f"正在云端热合并字幕入库并增量更新 FTS5 索引{batch_tag}...")
            code, out, err = _exec_remote(
                client,
                f"set -e; cd {app_dir}; .venv/bin/python run.py apply-delta /tmp/zhijiang_delta.json.gz && rm -f /tmp/zhijiang_delta.json.gz",
                timeout=600,
            )
            if code != 0:
                raise RuntimeError(f"云端热合并失败: {err or out}")
            cur_apply = json.loads(out.strip())
            total_parts_applied += int(cur_apply.get("parts_applied", 0))
            total_parts_deleted += int(cur_apply.get("parts_deleted", 0))
            total_subs_inserted += int(cur_apply.get("subtitles_inserted", 0))

            if parts_remaining <= 0:
                break

        apply_info: Dict[str, Any] = {
            "parts_applied": total_parts_applied,
            "parts_deleted": total_parts_deleted,
            "subtitles_inserted": total_subs_inserted,
        }
        if total_parts_applied > 0 or total_parts_deleted > 0:
            del_note = f"，删除 {total_parts_deleted} 个分P" if total_parts_deleted else ""
            log_cb(
                f"✅ 字幕增量写入完成：{total_parts_applied} 个分P / "
                f"{total_subs_inserted:,} 条字幕{del_note}。"
            )

        if run_ingest:
            if tags_exp and int(tags_exp.get("parts_exported", 0)) > 0:
                code, out, err = _exec_remote(
                    client,
                    f"set -e; cd {app_dir}; .venv/bin/python run.py apply-scene-tags /tmp/zhijiang_full_tags.json.gz && rm -f /tmp/zhijiang_full_tags.json.gz",
                    timeout=120,
                )
                if code != 0:
                    raise RuntimeError(f"云端同步场景标签失败: {err or out}")
                t_ap = json.loads(out.strip())
                log_cb(
                    f"✅ 场景标签同步完成：更新 {t_ap.get('parts_updated', 0)} 个分P / "
                    f"{t_ap.get('subtitles_updated', 0):,} 条字幕标签。"
                )

            # 基于字幕入库后的最新云端清单，增量同步声纹发言人标注（含人工修改/清空）
            code, out, err = _exec_remote(
                client,
                f"set -e; cd {app_dir}; .venv/bin/python run.py sync-manifest",
                timeout=120,
            )
            if code != 0:
                raise RuntimeError(f"拉取云端最新清单失败: {err or out}")
            post_manifest = json.loads(out.strip()) if out.strip() else {}
            spk_exp = export_speakers(db, speakers_file, remote_manifest=post_manifest)
            if int(spk_exp.get("parts_exported", 0)) > 0:
                log_cb(
                    f"正在同步声纹发言人标注：{spk_exp['parts_exported']} 个分P / "
                    f"{spk_exp['lines_exported']:,} 条标签 ({spk_exp['patch_size_kb']} KB)..."
                )
                sftp2 = client.open_sftp()
                try:
                    sftp2.put(str(speakers_file), "/tmp/zhijiang_full_speakers.json.gz")
                finally:
                    sftp2.close()
                code, out, err = _exec_remote(
                    client,
                    f"set -e; cd {app_dir}; .venv/bin/python run.py apply-speakers /tmp/zhijiang_full_speakers.json.gz && rm -f /tmp/zhijiang_full_speakers.json.gz",
                    timeout=300,
                )
                if code != 0:
                    raise RuntimeError(f"云端同步声纹标注失败: {err or out}")
                s_ap = json.loads(out.strip())
                log_cb(
                    f"✅ 声纹标注同步完成：更新 {s_ap.get('parts_applied', 0)} 个分P / "
                    f"{s_ap.get('lines_updated', 0):,} 条发言人标签。"
                )
            else:
                log_cb("✅ 云端声纹发言人标注已与本地 100% 一致。")

            log_cb("==> [6/6] 正在重启云端 API 服务以确保最新代码、规则、公告与数据全部生效...")
            _restart_remote_service(client, log_cb)
    finally:
        client.close()
        for f in (delta_file, tags_file, speakers_file):
            f.unlink(missing_ok=True)

    after_stats = _fetch_public_stats(pub_url)
    if after_stats:
        d_sub = (
            after_stats.get("subtitles_total", 0) - before_stats.get("subtitles_total", 0)
            if before_stats
            else apply_info.get("subtitles_inserted", 0)
        )
        lv = after_stats.get("latest_video") or {}
        log_cb(
            f"[同步后公网] 字幕 {after_stats.get('subtitles_total', 0):,} 条（{d_sub:+,}）| "
            f"分P {after_stats.get('video_parts_ok', 0):,} | "
            f"最新录播: [{lv.get('up_name', '')}] {lv.get('title', '')}"
        )

    return {
        "mode": "full_sync" if run_ingest else "db_sync_only",
        "exported": exp,
        "applied": apply_info,
        "live_stats": after_stats,
    }


def backfill_cloud_metrics(
    conf: Dict[str, Any],
    password: Optional[str],
    log_cb: LogCallback,
) -> Dict[str, Any]:
    """从云端 Nginx 历史访问日志（/var/log/nginx/access.log*）幂等补回上线以来的真实访客数."""
    cloud_host = conf["cloud_host"]
    app_dir = conf["cloud_app_dir"]
    pub_url = conf["public_url"]

    log_cb(f"正在连接云端 {cloud_host} 拉取最新代码并解析 /var/log/nginx/access.log* ...")
    client = _open_ssh_client(cloud_host, password=password)
    try:
        # 先备份云端现行公告文件，避免 git checkout 覆盖掉未提交到 Git 的最新公告
        code, out, err = _exec_remote(
            client,
            f"set -e; cd {app_dir}; "
            "cp -f config/announcements.json /tmp/zj_ann_bak.json 2>/dev/null || true; "
            "git checkout -- config/announcements.json 2>/dev/null || true; "
            "git pull --ff-only -q origin main; "
            "if [ -f /tmp/zj_ann_bak.json ]; then mv -f /tmp/zj_ann_bak.json config/announcements.json; fi",
            timeout=60,
        )
        if code != 0:
            raise RuntimeError(f"云端拉取代码失败: {err or out}")

        if ANNOUNCEMENTS_PATH.exists():
            log_cb("同步本地最新 config/announcements.json 到云端...")
            sftp = client.open_sftp()
            try:
                sftp.put(str(ANNOUNCEMENTS_PATH), posixpath.join(app_dir, "config", "announcements.json"))
            finally:
                sftp.close()

        log_cb("正在云端极速解析 Nginx 历史访问与热搜日志...")
        code, out, err = _exec_remote(
            client,
            f"set -e; cd {app_dir}; .venv/bin/python run.py backfill-metrics --log-dir /var/log/nginx",
            timeout=300,
        )
        if code != 0:
            raise RuntimeError(f"云端回灌历史访问统计失败: {err or out}")
        info = json.loads(out.strip())
        v = info.get("visitors") or {}
        log_cb(
            f"✅ 扫描 {len(info.get('files_scanned') or [])} 个 Nginx 日志文件（{info.get('lines_scanned', 0):,} 行），"
            f"命中首页访问 {info.get('hits_matched', 0):,} 次，有效热搜 {info.get('hot_terms_imported', 0):,} 词。"
        )
        log_cb(
            f"✅ 历史访问统计已补齐：累计访客 {v.get('total_uv', 0):,} 人（今日 {v.get('today_uv', 0):,}），"
            f"累计访问 {v.get('total_pv', 0):,} 次！"
        )
    finally:
        client.close()

    live = _fetch_public_stats(pub_url)
    return {"mode": "backfill_metrics", "backfill": info, "live_stats": live}


def fetch_cloud_hot_searches(
    conf: Dict[str, Any],
    *,
    period: str = "7d",
    limit: int = 30,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """仅限本地后台调用：通过 SSH 读取云端 site_metrics.db 的真实热搜榜与访客/检索汇总."""
    cloud_host = str(conf.get("cloud_host") or "").strip()
    if not cloud_host:
        raise RuntimeError("尚未配置云端服务器地址，请先在上方填写并保存。")
    app_dir = str(conf.get("cloud_app_dir") or "/opt/zhijiang").strip()
    eff_period = period if period in ("today", "7d", "all") else "7d"
    raw_limit = 30 if limit is None else int(limit)
    eff_limit = 0 if raw_limit <= 0 else max(1, min(5000, raw_limit))

    client = _open_ssh_client(cloud_host, password=password)
    try:
        py_code = (
            "import json; "
            "from zhijiang_corpus.metrics import SiteMetricsDB; "
            "m = SiteMetricsDB('data/site_metrics.db'); "
            f"res = m.get_hot_searches(period={eff_period!r}, limit={eff_limit}); "
            "res['visitors'] = m.get_summary(); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        cmd = f'set -e; cd {app_dir}; .venv/bin/python -c "{py_code}"'
        code, out, err = _exec_remote(client, cmd, timeout=25)
        if code != 0:
            raise RuntimeError(f"拉取云端热搜失败: {err or out}")
        data = json.loads(out.strip())
        data["source"] = "cloud"
        return data
    finally:
        client.close()


def fetch_cloud_feedback_list(
    conf: Dict[str, Any],
    *,
    status: Optional[int] = None,
    is_accurate: Optional[int] = None,
    reason: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """通过 SSH 只读查询云端字幕反馈列表（仅本地后台调用）."""
    cloud_host = str(conf.get("cloud_host") or "").strip()
    if not cloud_host:
        raise RuntimeError("尚未配置云端服务器地址，请先在「云端同步」页填写并保存。")
    app_dir = str(conf.get("cloud_app_dir") or "/opt/zhijiang").strip()
    client = _open_ssh_client(cloud_host, password=password)
    try:
        cleaned_reason = str(reason or "").strip().lower() or None
        reason_kwarg = f"reason={cleaned_reason!r}, " if cleaned_reason is not None else ""
        py_code = (
            "import json, os; "
            "from zhijiang_corpus.db import CorpusDB; "
            "from zhijiang_corpus.feedback import FeedbackService, load_feedback_settings; "
            "svc = FeedbackService(CorpusDB('data/zhijiang_subtitles.db')); "
            f"res = svc.list_feedback(status={status!r}, is_accurate={is_accurate!r}, "
            f"{reason_kwarg}"
            f"limit={max(1, min(200, int(limit)))}, offset={max(0, int(offset))}); "
            "res['settings'] = load_feedback_settings(); "
            "res['settings']['envOverride'] = bool(os.getenv('ZJ_ENABLE_FEEDBACK', '').strip()); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        cmd = f'set -e; cd {app_dir}; .venv/bin/python -c "{py_code}"'
        code, out, err = _exec_remote(client, cmd, timeout=30)
        if code != 0:
            raise RuntimeError(f"读取云端字幕反馈失败: {err or out}")
        data = json.loads(out.strip())
        data["source"] = "cloud"
        return data
    finally:
        client.close()


def fetch_cloud_feedback_hotspots(
    conf: Dict[str, Any],
    *,
    limit: int = 50,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """通过 SSH 查询云端不准确反馈热点聚合（仅本地后台调用）."""
    cloud_host = str(conf.get("cloud_host") or "").strip()
    if not cloud_host:
        raise RuntimeError("尚未配置云端服务器地址，请先在「云端同步」页填写并保存。")
    app_dir = str(conf.get("cloud_app_dir") or "/opt/zhijiang").strip()
    client = _open_ssh_client(cloud_host, password=password)
    try:
        py_code = (
            "import json; "
            "from zhijiang_corpus.db import CorpusDB; "
            "from zhijiang_corpus.feedback import FeedbackService; "
            "svc = FeedbackService(CorpusDB('data/zhijiang_subtitles.db')); "
            f"res = svc.get_hotspots(limit={max(1, min(200, int(limit)))}); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        cmd = f'set -e; cd {app_dir}; .venv/bin/python -c "{py_code}"'
        code, out, err = _exec_remote(client, cmd, timeout=30)
        if code != 0:
            raise RuntimeError(f"读取云端反馈热点失败: {err or out}")
        data = json.loads(out.strip())
        data["source"] = "cloud"
        return data
    finally:
        client.close()


def patch_cloud_feedback_status(
    conf: Dict[str, Any],
    feedback_id: int,
    status: int,
    *,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """通过 SSH 更新云端单条反馈的处理状态（仅本地后台调用）."""
    cloud_host = str(conf.get("cloud_host") or "").strip()
    if not cloud_host:
        raise RuntimeError("尚未配置云端服务器地址，请先在「云端同步」页填写并保存。")
    app_dir = str(conf.get("cloud_app_dir") or "/opt/zhijiang").strip()
    client = _open_ssh_client(cloud_host, password=password)
    try:
        py_code = (
            "import json; "
            "from zhijiang_corpus.db import CorpusDB; "
            "from zhijiang_corpus.feedback import FeedbackService; "
            "svc = FeedbackService(CorpusDB('data/zhijiang_subtitles.db')); "
            f"res = svc.update_status({int(feedback_id)}, {int(status)}); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        cmd = f'set -e; cd {app_dir}; .venv/bin/python -c "{py_code}"'
        code, out, err = _exec_remote(client, cmd, timeout=30)
        if code != 0:
            raise RuntimeError(f"更新云端反馈状态失败: {err or out}")
        data = json.loads(out.strip())
        data["source"] = "cloud"
        return data
    finally:
        client.close()


def save_cloud_feedback_enabled(
    conf: Dict[str, Any],
    enable_feedback: bool,
    *,
    password: Optional[str] = None,
) -> Dict[str, Any]:
    """通过 SSH 原子更新云端反馈总开关，文件保存后公网接口即时生效."""
    cloud_host = str(conf.get("cloud_host") or "").strip()
    if not cloud_host:
        raise RuntimeError("尚未配置云端服务器地址，请先在「云端同步」页填写并保存。")
    app_dir = str(conf.get("cloud_app_dir") or "/opt/zhijiang").strip()
    client = _open_ssh_client(cloud_host, password=password)
    try:
        py_code = (
            "import json, os; "
            "from zhijiang_corpus.feedback import save_feedback_settings; "
            f"res = save_feedback_settings(enable_feedback={bool(enable_feedback)!r}); "
            "res['envOverride'] = bool(os.getenv('ZJ_ENABLE_FEEDBACK', '').strip()); "
            "print(json.dumps(res, ensure_ascii=False))"
        )
        cmd = f'set -e; cd {app_dir}; .venv/bin/python -c "{py_code}"'
        code, out, err = _exec_remote(client, cmd, timeout=30)
        if code != 0:
            raise RuntimeError(f"更新云端反馈开关失败: {err or out}")
        data = json.loads(out.strip())
        data["source"] = "cloud"
        return data
    finally:
        client.close()


def sync_speakers_to_cloud(
    db: CorpusDB,
    conf: Dict[str, Any],
    password: Optional[str],
    *,
    also_publish_announcements: bool = True,
    log_cb: LogCallback,
) -> Dict[str, Any]:
    """极速增量同步声纹发言人标注到云端（零 FTS5 重建、不重传字幕文本）."""
    cloud_host = conf["cloud_host"]
    app_dir = conf["cloud_app_dir"]
    pub_url = conf["public_url"]

    TMP_SYNC_DIR.mkdir(parents=True, exist_ok=True)
    patch_file = TMP_SYNC_DIR / "speakers_patch.json.gz"
    patch_file.unlink(missing_ok=True)

    log_cb(f"正在连接云端 {cloud_host} 拉取远端声纹进度清单（纯数据热同步，不拉代码不重启）...")
    client = _open_ssh_client(cloud_host, password=password)
    try:
        code, out, err = _exec_remote(
            client,
            f"set -e; cd {app_dir}; .venv/bin/python run.py sync-manifest",
            timeout=120,
        )
        if code != 0:
            raise RuntimeError(f"拉取云端清单失败: {err or out}")
        remote_manifest = json.loads(out.strip()) if out.strip() else {}

        exp = export_speakers(db, patch_file, remote_manifest=remote_manifest)
        log_cb(
            f"已打包增量声纹补丁：{exp['parts_exported']} 个新标注分P / "
            f"{exp['lines_exported']:,} 条发言人标签 | 补丁体积仅 {exp['patch_size_kb']} KB"
        )

        sftp = client.open_sftp()
        try:
            if also_publish_announcements and ANNOUNCEMENTS_PATH.exists():
                log_cb("同步本地 config/announcements.json 到云端...")
                sftp.put(str(ANNOUNCEMENTS_PATH), posixpath.join(app_dir, "config", "announcements.json"))

            apply_info: Dict[str, Any] = {"parts_applied": 0, "lines_updated": 0}
            if int(exp["parts_exported"]) > 0:
                log_cb("正在通过 SFTP 上传轻量声纹补丁...")
                sftp.put(str(patch_file), "/tmp/zhijiang_speakers.json.gz")
        finally:
            sftp.close()

        if int(exp["parts_exported"]) > 0:
            log_cb("正在云端热写入声纹标注（零停服、零 FTS5 重建）...")
            code, out, err = _exec_remote(
                client,
                f"set -e; cd {app_dir}; .venv/bin/python run.py apply-speakers /tmp/zhijiang_speakers.json.gz && rm -f /tmp/zhijiang_speakers.json.gz",
                timeout=300,
            )
            if code != 0:
                raise RuntimeError(f"云端应用声纹补丁失败: {err or out}")
            apply_info = json.loads(out.strip())
            log_cb(
                f"✅ 云端声纹同步完成：更新 {apply_info.get('parts_applied', 0)} 个分P / "
                f"{apply_info.get('lines_updated', 0):,} 条发言人标注！"
            )
        else:
            log_cb("✅ 云端声纹标注已与本地完全一致，无需上传。")
    finally:
        client.close()
        patch_file.unlink(missing_ok=True)

    live = _fetch_public_stats(pub_url)
    return {
        "mode": "speakers_only",
        "exported": exp,
        "applied": apply_info,
        "live_stats": live,
    }
