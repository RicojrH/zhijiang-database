"""字幕点击反馈的配置、限流、IP 解析与 SQLite 存取.

公网接口只保存预设标签，不接收用户自由文本正文。同 IP 对同一字幕在
24 小时内只落库一次；每 IP 每分钟最多尝试提交 10 次。
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Tuple

from fastapi import Request

from .config import (
    FEEDBACK_REASON_LABELS,
    FEEDBACK_REASON_OPTIONS,
    FEEDBACK_REASON_SET,
    FEEDBACK_REASONS,
    PROJECT_ROOT,
    SUBTITLE_FEEDBACK_REASON_SET,
)
from .db import CorpusDB, ensure_subtitle_feedback_schema

FEEDBACK_STATUSES = (0, 1, 2)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_MULTISPACE_RE = re.compile(r"\s+")
_UID_RE = re.compile(r"^\d{1,20}$")
_DEFAULT_BILIBILI_UID = "396896138"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return default


def clean_feedback_text(raw: Any, *, max_length: int = 128) -> str:
    """移除控制字符并折叠空白；超长文本直接判为无效，避免静默截断。"""
    text = "" if raw is None else str(raw)
    text = _CONTROL_CHARS_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    if len(text) > max_length:
        raise ValueError(f"search_query 不能超过 {max_length} 个字符")
    return text


def load_feedback_settings(
    project_root: Path = PROJECT_ROOT,
    *,
    env_prefix: str = "ZJ",
) -> Dict[str, Any]:
    """实时读取 JSON 配置，环境变量可覆盖；修改文件后无需重启服务。"""
    config_path = _feedback_config_path(project_root, env_prefix=env_prefix)

    file_data: Dict[str, Any] = {}
    try:
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            file_data = parsed
    except (OSError, ValueError, TypeError):
        pass

    file_enabled = file_data.get("enableFeedback", True)
    if not isinstance(file_enabled, bool):
        file_enabled = str(file_enabled).strip().lower() in ("1", "true", "yes", "on")

    file_uid = str(file_data.get("bilibiliUid", _DEFAULT_BILIBILI_UID)).strip()
    if not _UID_RE.fullmatch(file_uid):
        file_uid = _DEFAULT_BILIBILI_UID

    uid_raw = os.getenv(f"{env_prefix}_BILIBILI_UID", "").strip() or file_uid
    if not _UID_RE.fullmatch(uid_raw):
        uid_raw = file_uid

    return {
        "enableFeedback": _env_bool(f"{env_prefix}_ENABLE_FEEDBACK", bool(file_enabled)),
        "bilibiliUid": uid_raw,
    }


def _feedback_config_path(project_root: Path, *, env_prefix: str) -> Path:
    path_raw = os.getenv(f"{env_prefix}_FEEDBACK_CONFIG_PATH", "").strip()
    config_path = Path(path_raw) if path_raw else (project_root / "config" / "feedback.json")
    if not config_path.is_absolute():
        config_path = project_root / config_path
    return config_path


def save_feedback_settings(
    *,
    enable_feedback: Optional[bool] = None,
    bilibili_uid: Optional[str] = None,
    project_root: Path = PROJECT_ROOT,
    env_prefix: str = "ZJ",
) -> Dict[str, Any]:
    """原子更新反馈配置 JSON，管理台一键开关无需重启服务."""
    config_path = _feedback_config_path(project_root, env_prefix=env_prefix)
    data: Dict[str, Any] = {}
    try:
        parsed = json.loads(config_path.read_text(encoding="utf-8"))
        if isinstance(parsed, dict):
            data = parsed
    except (OSError, ValueError, TypeError):
        pass

    if enable_feedback is not None:
        data["enableFeedback"] = bool(enable_feedback)
    if bilibili_uid is not None:
        uid = str(bilibili_uid).strip()
        if not _UID_RE.fullmatch(uid):
            raise ValueError("bilibiliUid 必须是纯数字")
        data["bilibiliUid"] = uid
    if "bilibiliUid" not in data:
        data["bilibiliUid"] = _DEFAULT_BILIBILI_UID
    if "enableFeedback" not in data:
        data["enableFeedback"] = True

    config_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{config_path.name}.",
        suffix=".tmp",
        dir=str(config_path.parent),
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(tmp_name, config_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return load_feedback_settings(project_root, env_prefix=env_prefix)


def _parse_ip(raw: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    text = str(raw or "").strip()
    if text.startswith("[") and "]" in text:
        text = text[1 : text.index("]")]
    elif text.count(":") == 1 and "." in text:
        # 兼容 IPv4:port 形态
        text = text.rsplit(":", 1)[0]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _parse_networks(values: Iterable[str]) -> Tuple[ipaddress._BaseNetwork, ...]:
    networks: List[ipaddress._BaseNetwork] = []
    for raw in values:
        for token in str(raw or "").split(","):
            token = token.strip()
            if not token:
                continue
            try:
                networks.append(ipaddress.ip_network(token, strict=False))
            except ValueError:
                continue
    return tuple(networks)


@dataclass(frozen=True)
class FeedbackSecurityConfig:
    per_minute_limit: int = 10
    dedup_hours: int = 24
    trusted_proxy_cidrs: Tuple[ipaddress._BaseNetwork, ...] = field(
        default_factory=lambda: _parse_networks(("127.0.0.1/32", "::1/128"))
    )

    @classmethod
    def from_env(cls) -> "FeedbackSecurityConfig":
        raw_limit = os.getenv("ZJ_FEEDBACK_PER_MINUTE", "10").strip()
        raw_dedup = os.getenv("ZJ_FEEDBACK_DEDUP_HOURS", "24").strip()
        raw_proxies = os.getenv(
            "ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS",
            "127.0.0.1/32,::1/128",
        )
        try:
            limit = max(1, int(raw_limit))
        except ValueError:
            limit = 10
        try:
            dedup_hours = max(1, int(raw_dedup))
        except ValueError:
            dedup_hours = 24
        networks = _parse_networks((raw_proxies,))
        if not networks:
            networks = _parse_networks(("127.0.0.1/32", "::1/128"))
        return cls(
            per_minute_limit=limit,
            dedup_hours=dedup_hours,
            trusted_proxy_cidrs=networks,
        )


def _is_trusted_proxy(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    networks: Iterable[ipaddress._BaseNetwork],
) -> bool:
    return any(ip in network for network in networks)


def resolve_feedback_client_ip(
    request: Request,
    trusted_proxies: Iterable[ipaddress._BaseNetwork],
) -> str:
    """只信任来自显式可信代理的转发头，并从右向左取首个非代理地址。

    这样直连公网时刻意伪造 X-Forwarded-For 不会生效；经过同机 Caddy/Nginx
    时仍能读取真实访客 IP。Cloudflare 等上游可通过环境变量加入可信网段。
    """
    networks = tuple(trusted_proxies)
    peer_raw = request.client.host if request.client else ""
    peer = _parse_ip(peer_raw)
    if peer is None:
        return peer_raw.strip() or "unknown"
    if not _is_trusted_proxy(peer, networks):
        return str(peer)

    forwarded: List[ipaddress.IPv4Address | ipaddress.IPv6Address] = []
    for header_value in request.headers.getlist("x-forwarded-for"):
        for token in header_value.split(","):
            parsed = _parse_ip(token)
            if parsed is not None:
                forwarded.append(parsed)

    for candidate in reversed(forwarded):
        if not _is_trusted_proxy(candidate, networks):
            return str(candidate)
    if forwarded:
        return str(forwarded[0])

    real_ip = _parse_ip(request.headers.get("x-real-ip", ""))
    return str(real_ip or peer)


@dataclass(frozen=True)
class FeedbackRateDecision:
    allowed: bool
    remaining: int
    retry_after: int
    limit: int


class FeedbackRateLimiter:
    """线程安全的单进程固定窗口限流器，适合每 IP 10 次/分钟的低频反馈接口。"""

    def __init__(
        self,
        *,
        limit: int = 10,
        window_seconds: int = 60,
        max_keys: int = 20_000,
        clock=time.monotonic,
    ) -> None:
        self.limit = max(1, int(limit))
        self.window_seconds = max(1, int(window_seconds))
        self.max_keys = max(100, int(max_keys))
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: Dict[str, Deque[float]] = {}
        self._last_gc = self._clock()

    def _gc_locked(self, now: float) -> None:
        if now - self._last_gc < 30.0 and len(self._hits) <= self.max_keys:
            return
        self._last_gc = now
        cutoff = now - self.window_seconds
        for key in list(self._hits):
            dq = self._hits[key]
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if not dq:
                self._hits.pop(key, None)
        overflow = len(self._hits) - self.max_keys
        if overflow > 0:
            for key in list(self._hits)[: overflow + 128]:
                self._hits.pop(key, None)

    def check(self, client_ip: str) -> FeedbackRateDecision:
        now = self._clock()
        key = client_ip or "unknown"
        with self._lock:
            self._gc_locked(now)
            dq = self._hits.setdefault(key, deque())
            cutoff = now - self.window_seconds
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= self.limit:
                retry_after = max(1, int(math.ceil(dq[0] + self.window_seconds - now)))
                return FeedbackRateDecision(
                    allowed=False,
                    remaining=0,
                    retry_after=retry_after,
                    limit=self.limit,
                )
            dq.append(now)
            return FeedbackRateDecision(
                allowed=True,
                remaining=max(0, self.limit - len(dq)),
                retry_after=0,
                limit=self.limit,
            )


class SubtitleNotFoundError(LookupError):
    pass


class FeedbackNotFoundError(LookupError):
    pass


class FeedbackService:
    def __init__(self, db: CorpusDB) -> None:
        self.db = db

    @staticmethod
    def _utc_now() -> datetime:
        return datetime.now(timezone.utc)

    @staticmethod
    def _iso(moment: datetime) -> str:
        return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def submit(
        self,
        *,
        subtitle_id: int,
        search_query: str,
        is_accurate: int,
        reason: Optional[str],
        client_ip: str,
        dedup_hours: int = 24,
    ) -> Dict[str, Any]:
        cleaned_query = clean_feedback_text(search_query)
        accurate = int(is_accurate)
        normalized_reason: Optional[str]
        if accurate == 1:
            normalized_reason = None
        else:
            normalized_reason = (reason or "").strip() or None
            if normalized_reason not in SUBTITLE_FEEDBACK_REASON_SET:
                raise ValueError("不准确原因不在白名单内")

        now = self._utc_now()
        now_iso = self._iso(now)
        cutoff_iso = self._iso(now - timedelta(hours=max(1, int(dedup_hours))))

        conn = self.db.connect()
        try:
            # BEGIN IMMEDIATE 把“查重 + 插入”串行化，跨线程/多 worker 也不会重复落库。
            conn.execute("BEGIN IMMEDIATE")
            ensure_subtitle_feedback_schema(conn)
            sub_row = conn.execute(
                """
                SELECT bvid, page, pub_date, start_sec, end_sec, up_name, content
                  FROM subtitles
                 WHERE id = ? AND is_visible = 1
                """,
                (int(subtitle_id),),
            ).fetchone()
            if not sub_row:
                raise SubtitleNotFoundError("字幕不存在或当前不可见")

            snap_bvid = str(sub_row["bvid"] or "")
            snap_page = int(sub_row["page"] or 1)
            snap_pub_date = str(sub_row["pub_date"] or "")
            snap_start_sec = round(float(sub_row["start_sec"] or 0.0), 2)
            snap_end_sec = round(float(sub_row["end_sec"] or 0.0), 2)
            snap_up_name = str(sub_row["up_name"] or "")
            snap_content = str(sub_row["content"] or "")

            duplicate = conn.execute(
                """
                SELECT id, search_query, is_accurate, reason, status
                  FROM subtitle_feedback
                 WHERE client_ip = ? AND subtitle_id = ? AND created_at >= ?
                 ORDER BY id DESC
                 LIMIT 1
                """,
                (client_ip, int(subtitle_id), cutoff_iso),
            ).fetchone()
            if duplicate:
                old_accurate = int(duplicate["is_accurate"])
                old_reason = duplicate["reason"]
                old_query = str(duplicate["search_query"] or "")
                verdict_changed = (
                    old_accurate != accurate or old_reason != normalized_reason
                )
                query_changed = old_query != cleaned_query
                if verdict_changed:
                    conn.execute(
                        """
                        UPDATE subtitle_feedback
                           SET search_query = ?, is_accurate = ?, reason = ?,
                               status = 0,
                               bvid = CASE WHEN bvid = '' THEN ? ELSE bvid END,
                               page = CASE WHEN bvid = '' THEN ? ELSE page END,
                               pub_date = CASE WHEN pub_date = '' THEN ? ELSE pub_date END,
                               start_sec = CASE WHEN bvid = '' THEN ? ELSE start_sec END,
                               end_sec = CASE WHEN bvid = '' THEN ? ELSE end_sec END,
                               up_name = CASE WHEN up_name = '' THEN ? ELSE up_name END,
                               subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END,
                               updated_at = ?
                         WHERE id = ?
                        """,
                        (
                            cleaned_query,
                            accurate,
                            normalized_reason,
                            snap_bvid,
                            snap_page,
                            snap_pub_date,
                            snap_start_sec,
                            snap_end_sec,
                            snap_up_name,
                            snap_content,
                            now_iso,
                            int(duplicate["id"]),
                        ),
                    )
                elif query_changed:
                    conn.execute(
                        """
                        UPDATE subtitle_feedback
                           SET search_query = ?,
                               bvid = CASE WHEN bvid = '' THEN ? ELSE bvid END,
                               page = CASE WHEN bvid = '' THEN ? ELSE page END,
                               pub_date = CASE WHEN pub_date = '' THEN ? ELSE pub_date END,
                               start_sec = CASE WHEN bvid = '' THEN ? ELSE start_sec END,
                               end_sec = CASE WHEN bvid = '' THEN ? ELSE end_sec END,
                               up_name = CASE WHEN up_name = '' THEN ? ELSE up_name END,
                               subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END,
                               updated_at = ?
                         WHERE id = ?
                        """,
                        (
                            cleaned_query,
                            snap_bvid,
                            snap_page,
                            snap_pub_date,
                            snap_start_sec,
                            snap_end_sec,
                            snap_up_name,
                            snap_content,
                            now_iso,
                            int(duplicate["id"]),
                        ),
                    )
                conn.commit()
                return {
                    "id": int(duplicate["id"]),
                    "duplicate": True,
                    "updated": bool(verdict_changed or query_changed),
                    "message": "感谢反馈",
                }

            cur = conn.execute(
                """
                INSERT INTO subtitle_feedback (
                    subtitle_id, search_query, is_accurate, reason,
                    client_ip, status,
                    bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(subtitle_id),
                    cleaned_query,
                    accurate,
                    normalized_reason,
                    client_ip,
                    snap_bvid,
                    snap_page,
                    snap_pub_date,
                    snap_start_sec,
                    snap_end_sec,
                    snap_up_name,
                    snap_content,
                    now_iso,
                    now_iso,
                ),
            )
            feedback_id = int(cur.lastrowid)
            conn.commit()
            return {
                "id": feedback_id,
                "duplicate": False,
                "updated": False,
                "message": "感谢反馈",
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def submit_no_result(
        self,
        *,
        search_query: str,
        client_ip: str,
        up_name: str = "",
        speaker: str = "",
        scene_type: str = "",
        date_from: str = "",
        date_to: str = "",
        bvid: str = "",
        fuzzy: bool = True,
        dedup_hours: int = 24,
    ) -> Dict[str, Any]:
        """记录“搜索无匹配结果但确信说过”的缺词/漏词反馈（subtitle_id=0, reason='no_result'）."""
        cleaned_query = clean_feedback_text(search_query, max_length=128)
        if not cleaned_query:
            raise ValueError("search_query 不能为空")

        cleaned_up = clean_feedback_text(up_name, max_length=64)
        cleaned_speaker = clean_feedback_text(speaker, max_length=64)
        cleaned_scene = clean_feedback_text(scene_type, max_length=32)
        cleaned_from = clean_feedback_text(date_from, max_length=16)
        cleaned_to = clean_feedback_text(date_to, max_length=16)
        cleaned_bvid = clean_feedback_text(bvid, max_length=24)

        scope_parts: List[str] = []
        if cleaned_up:
            scope_parts.append(f"直播间：{cleaned_up}")
        if cleaned_speaker:
            scope_parts.append(f"发言人：{cleaned_speaker}")
        if cleaned_scene:
            scope_parts.append(f"场景：{cleaned_scene}")
        if cleaned_from or cleaned_to:
            scope_parts.append(f"日期：{cleaned_from or '不限'}~{cleaned_to or '不限'}")
        if cleaned_bvid:
            scope_parts.append(f"BV：{cleaned_bvid}")
        scope_parts.append("模糊扩展：开启" if fuzzy else "模糊扩展：关闭")
        scope_text = " · ".join(scope_parts) if scope_parts else "全库范围"
        context_summary = f"【搜索无结果反馈】搜索词：{cleaned_query}（{scope_text}）"

        now = self._utc_now()
        now_iso = self._iso(now)
        cutoff_iso = self._iso(now - timedelta(hours=max(1, int(dedup_hours))))

        conn = self.db.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            ensure_subtitle_feedback_schema(conn)
            duplicate = conn.execute(
                """
                SELECT id, subtitle_content, up_name, bvid
                  FROM subtitle_feedback
                 WHERE client_ip = ?
                   AND subtitle_id = 0
                   AND reason = 'no_result'
                   AND LOWER(search_query) = LOWER(?)
                   AND created_at >= ?
                 ORDER BY id DESC
                 LIMIT 1
                """,
                (client_ip, cleaned_query, cutoff_iso),
            ).fetchone()
            if duplicate:
                changed = (
                    str(duplicate["subtitle_content"] or "") != context_summary
                    or str(duplicate["up_name"] or "") != cleaned_up
                    or str(duplicate["bvid"] or "") != cleaned_bvid
                )
                if changed:
                    conn.execute(
                        """
                        UPDATE subtitle_feedback
                           SET up_name = ?, bvid = ?, subtitle_content = ?, updated_at = ?
                         WHERE id = ?
                        """,
                        (cleaned_up, cleaned_bvid, context_summary, now_iso, int(duplicate["id"])),
                    )
                conn.commit()
                return {
                    "id": int(duplicate["id"]),
                    "duplicate": True,
                    "updated": bool(changed),
                    "message": "已收到反馈，站长将根据你的反馈筛查并修正结果~",
                }

            cur = conn.execute(
                """
                INSERT INTO subtitle_feedback (
                    subtitle_id, search_query, is_accurate, reason,
                    client_ip, status,
                    bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content,
                    created_at, updated_at
                ) VALUES (0, ?, 0, 'no_result', ?, 0, ?, 1, '', 0.0, 0.0, ?, ?, ?, ?)
                """,
                (
                    cleaned_query,
                    client_ip,
                    cleaned_bvid,
                    cleaned_up,
                    context_summary,
                    now_iso,
                    now_iso,
                ),
            )
            feedback_id = int(cur.lastrowid)
            conn.commit()
            return {
                "id": feedback_id,
                "duplicate": False,
                "updated": False,
                "message": "已收到反馈，站长将根据你的反馈筛查并修正结果~",
            }
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def list_feedback(
        self,
        *,
        status: Optional[int] = None,
        is_accurate: Optional[int] = None,
        reason: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if status is not None:
            clauses.append("f.status = ?")
            params.append(int(status))
        if is_accurate is not None:
            clauses.append("f.is_accurate = ?")
            params.append(int(is_accurate))
        if reason is not None:
            cleaned_reason = str(reason).strip().lower()
            if cleaned_reason:
                if cleaned_reason not in FEEDBACK_REASON_SET:
                    raise ValueError("reason 不在预设白名单内")
                clauses.append("f.reason = ?")
                params.append(cleaned_reason)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        with self.db.session() as conn:
            ensure_subtitle_feedback_schema(conn)
            total = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM subtitle_feedback f {where_sql}",
                    params,
                ).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT f.id, f.subtitle_id, f.search_query, f.is_accurate, f.reason,
                       f.client_ip, f.status, f.created_at, f.updated_at,
                       CASE WHEN s.id IS NOT NULL THEN 1 ELSE 0 END AS subtitle_exists,
                       COALESCE(NULLIF(s.content, ''), f.subtitle_content, '') AS subtitle_content,
                       COALESCE(NULLIF(s.bvid, ''), f.bvid, '') AS bvid,
                       CASE WHEN s.id IS NOT NULL THEN s.page ELSE f.page END AS page,
                       COALESCE(NULLIF(s.pub_date, ''), f.pub_date, '') AS pub_date,
                       CASE WHEN s.id IS NOT NULL THEN s.start_sec ELSE f.start_sec END AS start_sec,
                       CASE WHEN s.id IS NOT NULL THEN s.end_sec ELSE f.end_sec END AS end_sec,
                       COALESCE(NULLIF(s.up_name, ''), f.up_name, '') AS up_name
                  FROM subtitle_feedback f
                  LEFT JOIN subtitles s
                         ON f.subtitle_id > 0
                        AND s.id = f.subtitle_id
                        AND (f.bvid = '' OR (s.bvid = f.bvid AND s.page = f.page))
                  {where_sql}
                 ORDER BY CASE WHEN f.status = 0 THEN 0 ELSE 1 END,
                          f.created_at DESC, f.id DESC
                 LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(200, int(limit))), max(0, int(offset))],
            ).fetchall()
            counts_row = conn.execute(
                """
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN status = 0 THEN 1 ELSE 0 END) AS pending,
                       SUM(CASE WHEN status = 1 THEN 1 ELSE 0 END) AS handled,
                       SUM(CASE WHEN status = 2 THEN 1 ELSE 0 END) AS ignored,
                       SUM(CASE WHEN is_accurate = 1 THEN 1 ELSE 0 END) AS accurate,
                       SUM(CASE WHEN is_accurate = 0 THEN 1 ELSE 0 END) AS inaccurate,
                       SUM(CASE WHEN reason = 'no_result' THEN 1 ELSE 0 END) AS no_result
                  FROM subtitle_feedback
                """
            ).fetchone()

        return {
            "total": total,
            "items": [dict(row) for row in rows],
            "counts": {
                key: int(counts_row[key] or 0)
                for key in ("total", "pending", "handled", "ignored", "accurate", "inaccurate", "no_result")
            },
        }

    def update_status(self, feedback_id: int, status: int) -> Dict[str, Any]:
        if int(status) not in FEEDBACK_STATUSES:
            raise ValueError("status 必须是 0、1 或 2")
        now_iso = self._iso(self._utc_now())
        with self.db.session() as conn:
            cur = conn.execute(
                "UPDATE subtitle_feedback SET status = ?, updated_at = ? WHERE id = ?",
                (int(status), now_iso, int(feedback_id)),
            )
            if cur.rowcount == 0:
                raise FeedbackNotFoundError("反馈记录不存在")
            row = conn.execute(
                "SELECT * FROM subtitle_feedback WHERE id = ?",
                (int(feedback_id),),
            ).fetchone()
        return dict(row)

    def get_hotspots(self, *, limit: int = 50) -> Dict[str, Any]:
        safe_limit = max(1, min(200, int(limit)))
        with self.db.session() as conn:
            ensure_subtitle_feedback_schema(conn)
            rows = conn.execute(
                """
                SELECT f.subtitle_id,
                       SUM(CASE WHEN f.is_accurate = 0 THEN 1 ELSE 0 END) AS inaccurate_count,
                       SUM(CASE WHEN f.is_accurate = 1 THEN 1 ELSE 0 END) AS accurate_count,
                       COUNT(*) AS total_count,
                       COUNT(DISTINCT CASE WHEN f.is_accurate = 0 THEN f.client_ip END) AS reporter_count,
                       COUNT(DISTINCT CASE WHEN f.is_accurate = 1 THEN f.client_ip END) AS accurate_reporter_count,
                       MAX(CASE WHEN f.is_accurate = 0 THEN f.created_at END) AS last_reported_at,
                       GROUP_CONCAT(DISTINCT CASE WHEN f.is_accurate = 0 THEN f.reason END) AS reasons_csv,
                       MAX(CASE WHEN s.id IS NOT NULL THEN 1 ELSE 0 END) AS subtitle_exists,
                       COALESCE(NULLIF(MAX(s.content), ''), MAX(f.subtitle_content), '') AS subtitle_content,
                       COALESCE(NULLIF(MAX(s.bvid), ''), MAX(f.bvid), '') AS bvid,
                       COALESCE(MAX(s.page), MAX(f.page), 1) AS page,
                       COALESCE(NULLIF(MAX(s.pub_date), ''), MAX(f.pub_date), '') AS pub_date,
                       COALESCE(MAX(s.start_sec), MAX(f.start_sec), 0) AS start_sec,
                       COALESCE(MAX(s.end_sec), MAX(f.end_sec), 0) AS end_sec,
                       COALESCE(NULLIF(MAX(s.up_name), ''), MAX(f.up_name), '') AS up_name,
                       CASE
                           WHEN f.subtitle_id = 0 THEN MAX(f.search_query)
                           ELSE (
                               SELECT f2.search_query
                                 FROM subtitle_feedback f2
                                WHERE f2.subtitle_id = f.subtitle_id
                                  AND (f.bvid = '' OR f2.bvid = f.bvid OR f2.bvid = '')
                                  AND f2.is_accurate = 0
                                  AND f2.search_query != ''
                                ORDER BY f2.created_at DESC, f2.id DESC
                                LIMIT 1
                           )
                       END AS latest_search_query
                  FROM subtitle_feedback f
                  LEFT JOIN subtitles s
                         ON f.subtitle_id > 0
                        AND s.id = f.subtitle_id
                        AND (f.bvid = '' OR (s.bvid = f.bvid AND s.page = f.page))
                 GROUP BY CASE
                              WHEN f.subtitle_id = 0 THEN 'no_result:' || LOWER(f.search_query)
                              WHEN s.id IS NOT NULL THEN 'id:' || s.id
                              ELSE 'snap:' || f.subtitle_id || ':' || f.bvid || ':' || f.page
                          END
                HAVING SUM(CASE WHEN f.is_accurate = 0 THEN 1 ELSE 0 END) > 0
                 ORDER BY inaccurate_count DESC, last_reported_at DESC
                 LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()

        items: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            reasons = [
                reason
                for reason in str(item.pop("reasons_csv", "") or "").split(",")
                if reason in FEEDBACK_REASON_SET
            ]
            item["reasons"] = sorted(set(reasons), key=FEEDBACK_REASONS.index)
            bad_count = int(item.get("inaccurate_count") or 0)
            good_count = int(item.get("accurate_count") or 0)
            total_count = bad_count + good_count
            item["inaccurate_ratio"] = (
                round((bad_count / total_count) * 100, 1) if total_count > 0 else 0.0
            )
            items.append(item)
        return {"items": items, "total": len(items)}
