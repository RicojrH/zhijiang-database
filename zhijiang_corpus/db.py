"""SQLite 数据库连接、建库、事务封装与增量写入工具."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from .config import FEEDBACK_REASONS, VALID_SCENE_TYPES
from .tokenizer import tokenize_for_fts

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
_BVID_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z])(BV[0-9A-Za-z]{8,14})(?![0-9A-Za-z])", re.IGNORECASE)
_SUBTITLE_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\ufeff\x00-\x08\x0b\x0c\x0e-\x1f]")
_SUBTITLE_MULTISPACE_RE = re.compile(r"\s+")
_FEEDBACK_COMPARE_STRIP_RE = re.compile(r"""[，。！？、,.!?;；:：'"“”‘’（）()【】\[\]\s]""")

# 人工精校/手工改字来源集合：在整分 P 融合、重录或批量词表清洗时受防覆盖保护
MANUAL_SUBTITLE_SOURCES: Tuple[str, ...] = (
    "manual_edited",
    "manual_verified",
    "manual_srt_verified",
)

# 人工定标发言人置信度阈值（模型声纹置信度严格封顶 <= 0.99，人工改发言人固定写入 1.0）
MANUAL_SPEAKER_CONF_THRESHOLD: float = 0.9999


def is_manual_subtitle_source(source: Any) -> bool:
    return str(source or "").strip().lower() in MANUAL_SUBTITLE_SOURCES


def is_manual_speaker_lock(speaker_name: Any, speaker_conf: Any) -> bool:
    if not str(speaker_name or "").strip():
        return False
    try:
        return float(speaker_conf or 0.0) >= MANUAL_SPEAKER_CONF_THRESHOLD
    except (TypeError, ValueError):
        return False

_FEEDBACK_SNAPSHOT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    ("bvid", "TEXT NOT NULL DEFAULT ''"),
    ("page", "INTEGER NOT NULL DEFAULT 1"),
    ("pub_date", "TEXT NOT NULL DEFAULT ''"),
    ("start_sec", "REAL NOT NULL DEFAULT 0.0"),
    ("end_sec", "REAL NOT NULL DEFAULT 0.0"),
    ("up_name", "TEXT NOT NULL DEFAULT ''"),
    ("subtitle_content", "TEXT NOT NULL DEFAULT ''"),
)


def _normalize_feedback_text(raw: Any) -> str:
    return _FEEDBACK_COMPARE_STRIP_RE.sub("", str(raw or "").lower())


def _subtitle_feedback_needs_reason_migration(conn: sqlite3.Connection) -> bool:
    row = conn.execute(
        "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'subtitle_feedback'"
    ).fetchone()
    if not row or not row["sql"]:
        return False
    ddl = str(row["sql"])
    if "CHECK" not in ddl.upper() or "reason" not in ddl.lower():
        return False
    return any(f"'{reason}'" not in ddl for reason in FEEDBACK_REASONS)


def _rebuild_subtitle_feedback_for_reasons(conn: sqlite3.Connection) -> None:
    """无损重建 subtitle_feedback 以放宽 reason CHECK 约束，完整保留存量记录与主键序列."""
    reason_literals = ", ".join(f"'{reason}'" for reason in FEEDBACK_REASONS)
    conn.execute("DROP TABLE IF EXISTS subtitle_feedback__new")
    conn.execute(
        f"""
        CREATE TABLE subtitle_feedback__new (
            id               INTEGER PRIMARY KEY AUTOINCREMENT,
            subtitle_id      INTEGER NOT NULL,
            search_query     TEXT    NOT NULL DEFAULT '',
            is_accurate      INTEGER NOT NULL DEFAULT 0 CHECK (is_accurate IN (0, 1)),
            reason           TEXT             CHECK (
                reason IS NULL OR reason IN ({reason_literals})
            ),
            client_ip        TEXT    NOT NULL,
            status           INTEGER NOT NULL DEFAULT 0 CHECK (status IN (0, 1, 2)),
            bvid             TEXT    NOT NULL DEFAULT '',
            page             INTEGER NOT NULL DEFAULT 1,
            pub_date         TEXT    NOT NULL DEFAULT '',
            start_sec        REAL    NOT NULL DEFAULT 0.0,
            end_sec          REAL    NOT NULL DEFAULT 0.0,
            up_name          TEXT    NOT NULL DEFAULT '',
            subtitle_content TEXT    NOT NULL DEFAULT '',
            created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
            updated_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
        )
        """
    )
    conn.execute(
        """
        INSERT INTO subtitle_feedback__new (
            id, subtitle_id, search_query, is_accurate, reason,
            client_ip, status,
            bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content,
            created_at, updated_at
        )
        SELECT id, subtitle_id, search_query, is_accurate, reason,
               client_ip, status,
               bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content,
               created_at, updated_at
          FROM subtitle_feedback
        """
    )
    conn.execute("DROP TABLE subtitle_feedback")
    conn.execute("ALTER TABLE subtitle_feedback__new RENAME TO subtitle_feedback")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_subtitle_feedback_status ON subtitle_feedback (status, created_at DESC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_subtitle_feedback_subtitle ON subtitle_feedback (subtitle_id, is_accurate)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_subtitle_feedback_ip_time ON subtitle_feedback (client_ip, created_at DESC)"
    )


def ensure_subtitle_feedback_schema(conn: sqlite3.Connection) -> bool:
    """无损迁移 subtitle_feedback 快照字段与 reason 约束，并对存量仍关联有效字幕的记录自动回填."""
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'subtitle_feedback'"
    ).fetchone()
    if not exists:
        return False

    f_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(subtitle_feedback)").fetchall()}
    added_any = False
    for col_name, col_ddl in _FEEDBACK_SNAPSHOT_COLUMNS:
        if col_name not in f_cols:
            conn.execute(f"ALTER TABLE subtitle_feedback ADD COLUMN {col_name} {col_ddl}")
            added_any = True

    if added_any:
        conn.execute(
            """
            UPDATE subtitle_feedback
               SET bvid = COALESCE((SELECT s.bvid FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), ''),
                   page = COALESCE((SELECT s.page FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), 1),
                   pub_date = COALESCE((SELECT s.pub_date FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), ''),
                   start_sec = COALESCE((SELECT s.start_sec FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), 0.0),
                   end_sec = COALESCE((SELECT s.end_sec FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), 0.0),
                   up_name = COALESCE((SELECT s.up_name FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), ''),
                   subtitle_content = COALESCE((SELECT s.content FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id), '')
             WHERE bvid = ''
               AND EXISTS (SELECT 1 FROM subtitles s WHERE s.id = subtitle_feedback.subtitle_id)
            """
        )

    if _subtitle_feedback_needs_reason_migration(conn):
        _rebuild_subtitle_feedback_for_reasons(conn)

    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_subtitle_feedback_bvid_page ON subtitle_feedback (bvid, page)"
    )
    try:
        repair_mismatched_feedback_refs(conn)
    except sqlite3.OperationalError:
        pass
    return True


def repair_mismatched_feedback_refs(conn: sqlite3.Connection) -> int:
    """自动修复跨库迁移/重放导致的 subtitle_id 错位（f.bvid 非空但当前 subtitle_id 缺失或指向了其他分P）."""
    rows = conn.execute(
        """
        SELECT f.id AS feedback_id,
               f.subtitle_id AS old_subtitle_id,
               f.bvid AS bvid,
               f.page AS page,
               f.pub_date AS pub_date,
               f.start_sec AS start_sec,
               f.end_sec AS end_sec,
               f.up_name AS up_name,
               f.subtitle_content AS content
          FROM subtitle_feedback f
          LEFT JOIN subtitles s ON s.id = f.subtitle_id
         WHERE f.bvid != ''
           AND (s.id IS NULL OR s.bvid != f.bvid OR s.page != f.page)
           AND EXISTS (
               SELECT 1
                 FROM subtitles s2
                WHERE s2.bvid = f.bvid AND s2.page = f.page
           )
        """
    ).fetchall()
    if not rows:
        return 0

    by_part: Dict[Tuple[str, int], List[Dict[str, Any]]] = {}
    for row in rows:
        key = (str(row["bvid"]), int(row["page"] or 1))
        by_part.setdefault(key, []).append(dict(row))

    repaired = 0
    for (bvid, page), refs in by_part.items():
        candidates = [
            dict(r)
            for r in conn.execute(
                """
                SELECT id, bvid, page, pub_date, start_sec, end_sec, up_name, content
                  FROM subtitles
                 WHERE bvid = ? AND page = ?
                 ORDER BY start_sec ASC, id ASC
                """,
                (bvid, int(page)),
            ).fetchall()
        ]
        if not candidates:
            continue
        for ref in refs:
            matched = _pick_remapped_subtitle(ref, candidates)
            if matched is None:
                continue
            conn.execute(
                """
                UPDATE subtitle_feedback
                   SET subtitle_id = ?,
                       bvid = ?,
                       page = ?,
                       pub_date = COALESCE(NULLIF(?, ''), pub_date),
                       start_sec = ?,
                       end_sec = ?,
                       up_name = COALESCE(NULLIF(?, ''), up_name),
                       subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END
                 WHERE id = ?
                """,
                (
                    int(matched["id"]),
                    str(matched["bvid"] or bvid),
                    int(matched["page"] or page),
                    str(matched["pub_date"] or ref.get("pub_date") or ""),
                    round(float(matched["start_sec"]), 2),
                    round(float(matched["end_sec"]), 2),
                    str(matched["up_name"] or ref.get("up_name") or ""),
                    str(ref.get("content") or matched["content"] or ""),
                    int(ref["feedback_id"]),
                ),
            )
            repaired += 1
    return repaired


def capture_part_manual_edits(
    conn: sqlite3.Connection,
    bvid: str,
    page: int,
) -> List[Dict[str, Any]]:
    """在整分 P 删除/重录前，捕获该分 P 内所有人工编辑正文行与人工定标发言人行."""
    placeholders = ",".join("?" for _ in MANUAL_SUBTITLE_SOURCES)
    rows = conn.execute(
        f"""
        SELECT up_name, bvid, page, pub_date, start_sec, end_sec,
               content, scene_type, speaker_name, speaker_conf, is_visible, source
          FROM subtitles
         WHERE bvid = ? AND page = ?
           AND (
               source IN ({placeholders})
               OR (speaker_name != '' AND speaker_conf >= ?)
           )
         ORDER BY start_sec ASC, id ASC
        """,
        (bvid, int(page), *MANUAL_SUBTITLE_SOURCES, MANUAL_SPEAKER_CONF_THRESHOLD),
    ).fetchall()
    return [dict(r) for r in rows]


def restore_part_manual_edits(
    conn: sqlite3.Connection,
    bvid: str,
    page: int,
    manual_rows: Sequence[Dict[str, Any]],
    *,
    effective_scene: Optional[str] = None,
    effective_visible: Optional[int] = None,
) -> int:
    """在整分 P 字幕重插完成后，将此前捕获的人工改字行与人工定标声纹按时间区间自动回填保护."""
    if not manual_rows:
        return 0

    placeholders = ",".join("?" for _ in MANUAL_SUBTITLE_SOURCES)
    restored = 0

    # 先回填人工改字行（含其可能同时带有的手工发言人标签），再回填仅手工改了发言人的行
    text_rows = [m for m in manual_rows if is_manual_subtitle_source(m.get("source"))]
    speaker_only_rows = [
        m
        for m in manual_rows
        if not is_manual_subtitle_source(m.get("source"))
        and is_manual_speaker_lock(m.get("speaker_name"), m.get("speaker_conf"))
    ]

    for m in text_rows:
        m_start = round(float(m["start_sec"]), 2)
        m_end = round(float(m["end_sec"]), 2)
        m_dur = max(0.05, m_end - m_start)
        m_content = str(m["content"] or "").strip()
        if not m_content:
            continue

        # 查找新插入的非手工字幕中，与该人工行时间高度重叠或起止几乎一致的机器行，移除后再回填人工行
        candidates = conn.execute(
            f"""
            SELECT id, start_sec, end_sec, speaker_name, speaker_conf
              FROM subtitles
             WHERE bvid = ? AND page = ?
               AND source NOT IN ({placeholders})
               AND end_sec >= ? AND start_sec <= ?
             ORDER BY start_sec ASC, id ASC
            """,
            (bvid, int(page), *MANUAL_SUBTITLE_SOURCES, m_start - 0.5, m_end + 0.5),
        ).fetchall()

        drop_ids: List[int] = []
        best_spk = str(m.get("speaker_name") or "")
        best_conf = round(float(m.get("speaker_conf") or 0.0), 3)
        best_ov = -1.0
        for c in candidates:
            c_start = float(c["start_sec"])
            c_end = float(c["end_sec"])
            c_dur = max(0.05, c_end - c_start)
            ov = min(c_end, m_end) - max(c_start, m_start)
            near_exact = abs(c_start - m_start) <= 0.35 and abs(c_end - m_end) <= 0.35
            if near_exact or (ov > 0.0 and (ov / m_dur >= 0.5 or ov / c_dur >= 0.5)):
                drop_ids.append(int(c["id"]))
                if not best_spk and str(c["speaker_name"] or "") and ov > best_ov:
                    best_ov = ov
                    best_spk = str(c["speaker_name"] or "")
                    best_conf = round(float(c["speaker_conf"] or 0.0), 3)

        if drop_ids:
            drop_ph = ",".join("?" for _ in drop_ids)
            conn.execute(f"DELETE FROM subtitles WHERE id IN ({drop_ph})", drop_ids)

        scene_val = str(m.get("scene_type") or "unknown")
        if scene_val == "unknown" and effective_scene:
            scene_val = effective_scene
        vis_val = int(effective_visible) if effective_visible is not None else int(m.get("is_visible", 1))
        src_val = str(m.get("source") or "manual_edited")

        conn.execute(
            """
            INSERT OR IGNORE INTO subtitles (
                up_name, bvid, page, pub_date,
                start_sec, end_sec, content, content_fts,
                scene_type, speaker_name, speaker_conf, is_visible, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(m["up_name"]),
                bvid,
                int(page),
                str(m["pub_date"]),
                m_start,
                m_end,
                m_content,
                tokenize_for_fts(m_content),
                scene_val,
                best_spk,
                best_conf,
                vis_val,
                src_val,
            ),
        )
        restored += 1

    for m in speaker_only_rows:
        m_start = round(float(m["start_sec"]), 2)
        m_end = round(float(m["end_sec"]), 2)
        m_dur = max(0.05, m_end - m_start)
        m_spk = str(m.get("speaker_name") or "").strip()
        m_conf = round(float(m.get("speaker_conf") or 1.0), 3)
        if not m_spk:
            continue

        candidates = conn.execute(
            """
            SELECT id, start_sec, end_sec, speaker_name, speaker_conf
              FROM subtitles
             WHERE bvid = ? AND page = ?
               AND NOT (speaker_name != '' AND speaker_conf >= ?)
               AND end_sec >= ? AND start_sec <= ?
             ORDER BY start_sec ASC, id ASC
            """,
            (bvid, int(page), MANUAL_SPEAKER_CONF_THRESHOLD, m_start - 0.5, m_end + 0.5),
        ).fetchall()

        matched_ids: List[int] = []
        for c in candidates:
            c_start = float(c["start_sec"])
            c_end = float(c["end_sec"])
            c_dur = max(0.05, c_end - c_start)
            ov = min(c_end, m_end) - max(c_start, m_start)
            near_exact = abs(c_start - m_start) <= 0.35 and abs(c_end - m_end) <= 0.35
            if near_exact or (ov > 0.0 and (ov / m_dur >= 0.5 or ov / c_dur >= 0.5)):
                matched_ids.append(int(c["id"]))

        if matched_ids:
            conn.executemany(
                "UPDATE subtitles SET speaker_name = ?, speaker_conf = ? WHERE id = ?",
                [(m_spk, m_conf, cid) for cid in matched_ids],
            )
            restored += len(matched_ids)

    return restored


def capture_part_feedback_refs(
    conn: sqlite3.Connection,
    bvid: str,
    page: int,
) -> List[Dict[str, Any]]:
    """在删除/重建分 P 字幕前，捕获所有指向该分 P 的反馈记录（含已关联和同分 P 失联快照）."""
    if not ensure_subtitle_feedback_schema(conn):
        return []
    rows = conn.execute(
        """
        SELECT f.id AS feedback_id,
               f.subtitle_id AS old_subtitle_id,
               COALESCE(NULLIF(s.bvid, ''), f.bvid, '') AS bvid,
               CASE WHEN s.id IS NOT NULL THEN s.page ELSE f.page END AS page,
               COALESCE(NULLIF(s.pub_date, ''), f.pub_date, '') AS pub_date,
               CASE WHEN s.id IS NOT NULL THEN s.start_sec ELSE f.start_sec END AS start_sec,
               CASE WHEN s.id IS NOT NULL THEN s.end_sec ELSE f.end_sec END AS end_sec,
               COALESCE(NULLIF(s.up_name, ''), f.up_name, '') AS up_name,
               COALESCE(NULLIF(s.content, ''), f.subtitle_content, '') AS content
          FROM subtitle_feedback f
          LEFT JOIN subtitles s
                 ON s.id = f.subtitle_id
                AND (f.bvid = '' OR (s.bvid = f.bvid AND s.page = f.page))
         WHERE (s.bvid = ? AND s.page = ?)
            OR (s.id IS NULL AND f.bvid = ? AND f.page = ?)
        """,
        (bvid, int(page), bvid, int(page)),
    ).fetchall()
    return [dict(r) for r in rows]


def preserve_part_feedback_snapshots(
    conn: sqlite3.Connection,
    bvid: str,
    page: int,
) -> int:
    """在整分 P 删除前，把仍指向该分 P 字幕的反馈快照落盘，避免彻底丢失原字幕与 BV 信息."""
    refs = capture_part_feedback_refs(conn, bvid, page)
    if not refs:
        return 0
    for ref in refs:
        conn.execute(
            """
            UPDATE subtitle_feedback
               SET bvid = CASE WHEN bvid = '' THEN ? ELSE bvid END,
                   page = CASE WHEN bvid = '' THEN ? ELSE page END,
                   pub_date = CASE WHEN pub_date = '' THEN ? ELSE pub_date END,
                   start_sec = CASE WHEN bvid = '' THEN ? ELSE start_sec END,
                   end_sec = CASE WHEN bvid = '' THEN ? ELSE end_sec END,
                   up_name = CASE WHEN up_name = '' THEN ? ELSE up_name END,
                   subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END
             WHERE id = ?
            """,
            (
                str(ref.get("bvid") or bvid),
                int(ref.get("page") or page),
                str(ref.get("pub_date") or ""),
                round(float(ref.get("start_sec") or 0.0), 2),
                round(float(ref.get("end_sec") or 0.0), 2),
                str(ref.get("up_name") or ""),
                str(ref.get("content") or ""),
                int(ref["feedback_id"]),
            ),
        )
    return len(refs)


def _pick_remapped_subtitle(
    ref: Dict[str, Any],
    candidates: Sequence[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    if not candidates:
        return None

    old_start = round(float(ref.get("start_sec") or 0.0), 2)
    old_end = round(float(ref.get("end_sec") or old_start), 2)
    old_norm = _normalize_feedback_text(ref.get("content"))

    # 1. 起止时间完全一致（人工修改错别字 / 文本纠错最常见场景）
    exact_span = [
        c
        for c in candidates
        if abs(float(c["start_sec"]) - old_start) <= 0.02
        and abs(float(c["end_sec"]) - old_end) <= 0.02
    ]
    if exact_span:
        if len(exact_span) == 1 or not old_norm:
            return exact_span[0]
        return min(
            exact_span,
            key=lambda c: (
                0 if _normalize_feedback_text(c["content"]) == old_norm else 1,
                int(c["id"]),
            ),
        )

    # 2. 起始或结束秒数一致（微调单侧时间边界）
    edge_match = [
        c
        for c in candidates
        if abs(float(c["start_sec"]) - old_start) <= 0.05
        or (old_end > 0.0 and abs(float(c["end_sec"]) - old_end) <= 0.05)
    ]
    if edge_match:
        return min(
            edge_match,
            key=lambda c: (
                0 if (old_norm and _normalize_feedback_text(c["content"]) == old_norm) else 1,
                abs(float(c["start_sec"]) - old_start) + abs(float(c["end_sec"]) - old_end),
                int(c["id"]),
            ),
        )

    # 3. 文本一致且位置邻近（纯时间轴整体校准场景）
    if old_norm:
        same_text = [
            c
            for c in candidates
            if _normalize_feedback_text(c["content"]) == old_norm
            and abs(float(c["start_sec"]) - old_start) <= 15.0
        ]
        if same_text:
            return min(
                same_text,
                key=lambda c: (abs(float(c["start_sec"]) - old_start), int(c["id"])),
            )

    # 4. 时间区间重叠最大，或起始秒数距离在 5 秒以内（同时修改文本与时间，或重新跑 ASR/官方字幕覆盖）
    overlaps = []
    for c in candidates:
        ov = min(float(c["end_sec"]), old_end) - max(float(c["start_sec"]), old_start)
        if ov > 0.0:
            overlaps.append((ov, abs(float(c["start_sec"]) - old_start), c))
    if overlaps:
        overlaps.sort(key=lambda item: (-item[0], item[1], int(item[2]["id"])))
        return overlaps[0][2]

    nearest = min(
        candidates,
        key=lambda c: (abs(float(c["start_sec"]) - old_start), int(c["id"])),
    )
    if abs(float(nearest["start_sec"]) - old_start) <= 5.0:
        return nearest
    return None


def remap_part_feedback_refs(
    conn: sqlite3.Connection,
    bvid: str,
    page: int,
    refs: Sequence[Dict[str, Any]],
) -> int:
    """在分 P 字幕重建完成后，将原反馈记录自动重映射到新生成的 subtitle_id，并补齐快照."""
    if not refs:
        return 0
    new_rows = [
        dict(r)
        for r in conn.execute(
            """
            SELECT id, bvid, page, pub_date, start_sec, end_sec, up_name, content
              FROM subtitles
             WHERE bvid = ? AND page = ?
             ORDER BY start_sec ASC, id ASC
            """,
            (bvid, int(page)),
        ).fetchall()
    ]
    remapped = 0
    for ref in refs:
        fid = int(ref["feedback_id"])
        matched = _pick_remapped_subtitle(ref, new_rows)
        if matched is not None:
            conn.execute(
                """
                UPDATE subtitle_feedback
                   SET subtitle_id = ?,
                       bvid = ?,
                       page = ?,
                       pub_date = COALESCE(NULLIF(?, ''), pub_date),
                       start_sec = ?,
                       end_sec = ?,
                       up_name = COALESCE(NULLIF(?, ''), up_name),
                       subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END
                 WHERE id = ?
                """,
                (
                    int(matched["id"]),
                    str(matched["bvid"] or bvid),
                    int(matched["page"] or page),
                    str(matched["pub_date"] or ref.get("pub_date") or ""),
                    round(float(matched["start_sec"]), 2),
                    round(float(matched["end_sec"]), 2),
                    str(matched["up_name"] or ref.get("up_name") or ""),
                    str(ref.get("content") or matched["content"] or ""),
                    fid,
                ),
            )
            remapped += 1
        else:
            conn.execute(
                """
                UPDATE subtitle_feedback
                   SET bvid = CASE WHEN bvid = '' THEN ? ELSE bvid END,
                       page = CASE WHEN bvid = '' THEN ? ELSE page END,
                       pub_date = CASE WHEN pub_date = '' THEN ? ELSE pub_date END,
                       start_sec = CASE WHEN bvid = '' THEN ? ELSE start_sec END,
                       end_sec = CASE WHEN bvid = '' THEN ? ELSE end_sec END,
                       up_name = CASE WHEN up_name = '' THEN ? ELSE up_name END,
                       subtitle_content = CASE WHEN subtitle_content = '' THEN ? ELSE subtitle_content END
                 WHERE id = ?
                """,
                (
                    str(ref.get("bvid") or bvid),
                    int(ref.get("page") or page),
                    str(ref.get("pub_date") or ""),
                    round(float(ref.get("start_sec") or 0.0), 2),
                    round(float(ref.get("end_sec") or 0.0), 2),
                    str(ref.get("up_name") or ""),
                    str(ref.get("content") or ""),
                    fid,
                ),
            )
    return remapped


def _extract_single_bvid(raw: str) -> str:
    m = _BVID_TOKEN_RE.search(str(raw or "").strip())
    if not m:
        return ""
    tok = m.group(1)
    return "BV" + tok[2:]


def _parse_extra_meta(raw: Any) -> Dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if not raw:
        return {}
    try:
        parsed = json.loads(str(raw))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


@dataclass
class VideoRecord:
    bvid: str
    page: int
    up_name: str
    pub_date: str
    cid: Optional[int] = None
    up_uid: Optional[int] = None
    raw_up_name: str = ""
    title: str = ""
    part_title: str = ""
    pub_ts: int = 0
    duration_sec: int = 0
    subtitle_lan: str = ""
    subtitle_status: str = "pending"
    line_count: int = 0
    scene_type: str = "unknown"
    scene_confidence: float = 0.0
    scene_reason: str = ""
    scene_locked: int = 0
    voiceprint_status: str = ""
    is_visible: int = 1
    extra_meta: Dict[str, Any] | str = "{}"


@dataclass
class SubtitleRow:
    up_name: str
    bvid: str
    page: int
    pub_date: str
    start_sec: float
    end_sec: float
    content: str
    scene_type: str = "unknown"
    speaker_name: str = ""
    speaker_conf: float = 0.0
    is_visible: int = 1
    source: str = "bilibili_ai"


VALID_SPEAKER_ATOMS = ("嘉然", "贝拉", "乃琳", "向晚", "心宜", "思诺", "珈乐", "其他")


def normalize_speaker_label(raw: str) -> str:
    """校验并规整人工或声纹发言人标签（允许空串清空、单成员、其他、或 A+B 组合）."""
    text = (raw or "").strip()
    if not text:
        return ""
    # 允许用 + / 、 , 空格 分隔多人组合，统一规整为 '+' 连接
    import re

    parts = [p.strip() for p in re.split(r"[+/、,，\s]+", text) if p.strip()]
    if not parts:
        return ""
    dedup: List[str] = []
    for p in parts:
        if p not in VALID_SPEAKER_ATOMS:
            raise ValueError(
                f"无效发言人标签 {p!r}，可选值：{', '.join(VALID_SPEAKER_ATOMS)}（支持 + 组合，如 嘉然+贝拉，留空表示清空）"
            )
        if p not in dedup:
            dedup.append(p)
    if "其他" in dedup and len(dedup) > 1:
        raise ValueError("「其他」不可与成员名同时组合")
    return "+".join(dedup)


class CorpusDB:
    """SQLite 语料库访问层（保持纯标准 SQL，便于后续抽象为 PostgreSQL 适配层）."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=60.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 60000;")
        # 仅在尚未启用 WAL 时切换，避免高并发只读连接每次 connect() 都触发写锁检查
        jm_row = conn.execute("PRAGMA journal_mode;").fetchone()
        if not jm_row or str(jm_row[0]).lower() != "wal":
            conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        conn.execute("PRAGMA cache_size = -16000;")
        conn.execute("PRAGMA wal_autocheckpoint = 1000;")
        return conn

    @contextmanager
    def session(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect()
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def init_db(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.session() as conn:
            conn.executescript(schema_sql)
            # 无损向后兼容迁移：为历史数据库自动补充声纹标注列（SQLite 元数据级 ALTER，毫秒完成）
            v_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(videos)").fetchall()}
            if "voiceprint_status" not in v_cols:
                conn.execute("ALTER TABLE videos ADD COLUMN voiceprint_status TEXT NOT NULL DEFAULT ''")
            s_cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(subtitles)").fetchall()}
            if "speaker_name" not in s_cols:
                conn.execute("ALTER TABLE subtitles ADD COLUMN speaker_name TEXT NOT NULL DEFAULT ''")
            if "speaker_conf" not in s_cols:
                conn.execute("ALTER TABLE subtitles ADD COLUMN speaker_conf REAL NOT NULL DEFAULT 0.0")
            ensure_subtitle_feedback_schema(conn)

    def get_video(self, bvid: str, page: int = 1) -> Optional[Dict[str, Any]]:
        with self.session() as conn:
            row = conn.execute(
                "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                (bvid, page),
            ).fetchone()
            return dict(row) if row else None

    def is_video_ingested(self, bvid: str, page: int = 1) -> bool:
        with self.session() as conn:
            row = conn.execute(
                "SELECT subtitle_status FROM videos WHERE bvid = ? AND page = ?",
                (bvid, page),
            ).fetchone()
            return bool(row and row["subtitle_status"] == "ok")

    def is_bvid_completed(self, bvid: str, *, allow_no_subtitle: bool = True) -> bool:
        """判断某个 BV 号是否已完整入库（避免断点续抓时重复请求 /x/web-interface/view）."""
        done_statuses = ("ok", "no_subtitle", "asr_empty") if allow_no_subtitle else ("ok", "asr_empty")
        placeholders = ",".join("?" for _ in done_statuses)
        with self.session() as conn:
            row = conn.execute(
                f"""
                SELECT COUNT(*) AS total,
                       SUM(CASE WHEN subtitle_status IN ({placeholders}) THEN 1 ELSE 0 END) AS done
                  FROM videos
                 WHERE bvid = ?
                """,
                (*done_statuses, bvid),
            ).fetchone()
            total = int(row["total"] or 0)
            done = int(row["done"] or 0)
            return total > 0 and total == done

    def list_retry_bvids(self, include_no_subtitle: bool = False) -> List[str]:
        """查询需要重试的 BV 号列表（pending / failed，可选包含 no_subtitle）."""
        statuses = ["pending", "failed"]
        if include_no_subtitle:
            statuses.append("no_subtitle")
        placeholders = ",".join("?" for _ in statuses)
        with self.session() as conn:
            rows = conn.execute(
                f"""
                SELECT DISTINCT bvid
                  FROM videos
                 WHERE subtitle_status IN ({placeholders})
                UNION
                SELECT DISTINCT l.bvid
                  FROM ingest_logs l
                 WHERE l.status = 'failed'
                   AND NOT EXISTS (
                       SELECT 1 FROM videos v
                        WHERE v.bvid = l.bvid AND v.subtitle_status = 'ok'
                   )
                """,
                statuses,
            ).fetchall()
            return [str(r[0]) for r in rows if r[0]]

    def optimize_db(self) -> Dict[str, Any]:
        """大批量入库完成后压缩 FTS5 倒排段、更新统计信息并回收 WAL，保持百万级检索毫秒响应."""
        with self.session() as conn:
            conn.execute("INSERT INTO subtitles_fts(subtitles_fts) VALUES('optimize');")
            conn.execute("ANALYZE;")
        # 事务提交后再执行 WAL checkpoint，避免与未提交写事务自锁
        conn = self.connect()
        try:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            conn.close()
        size_mb = (
            round(self.db_path.stat().st_size / (1024 * 1024), 3)
            if self.db_path.exists()
            else 0.0
        )
        return {"status": "ok", "db_path": str(self.db_path), "db_size_mb": size_mb}

    def upsert_video(self, conn: sqlite3.Connection, rec: VideoRecord) -> None:
        extra_str = (
            rec.extra_meta
            if isinstance(rec.extra_meta, str)
            else json.dumps(rec.extra_meta, ensure_ascii=False)
        )
        conn.execute(
            """
            INSERT INTO videos (
                bvid, page, cid, up_uid, up_name, raw_up_name,
                title, part_title, pub_date, pub_ts, duration_sec,
                subtitle_lan, subtitle_status, line_count,
                scene_type, scene_confidence, scene_reason, scene_locked,
                is_visible, extra_meta
            ) VALUES (
                ?, ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?, ?,
                ?, ?, ?, ?,
                ?, ?
            )
            ON CONFLICT(bvid, page) DO UPDATE SET
                cid              = COALESCE(excluded.cid, videos.cid),
                up_uid           = COALESCE(excluded.up_uid, videos.up_uid),
                up_name          = excluded.up_name,
                raw_up_name      = CASE WHEN excluded.raw_up_name != '' THEN excluded.raw_up_name ELSE videos.raw_up_name END,
                title            = CASE WHEN excluded.title != '' THEN excluded.title ELSE videos.title END,
                part_title       = CASE WHEN excluded.part_title != '' THEN excluded.part_title ELSE videos.part_title END,
                pub_date         = excluded.pub_date,
                pub_ts           = CASE WHEN excluded.pub_ts > 0 THEN excluded.pub_ts ELSE videos.pub_ts END,
                duration_sec     = CASE WHEN excluded.duration_sec > 0 THEN excluded.duration_sec ELSE videos.duration_sec END,
                subtitle_lan     = CASE WHEN excluded.subtitle_lan != '' THEN excluded.subtitle_lan ELSE videos.subtitle_lan END,
                subtitle_status  = CASE
                                       WHEN videos.subtitle_status = 'asr_empty' AND excluded.subtitle_status = 'no_subtitle'
                                       THEN 'asr_empty'
                                       ELSE excluded.subtitle_status
                                   END,
                line_count       = excluded.line_count,
                -- 若已有非 unknown 的锁定场景标签，增量入库不破坏它
                scene_type       = CASE
                                       WHEN videos.scene_locked = 1 THEN videos.scene_type
                                       WHEN excluded.scene_type != 'unknown' THEN excluded.scene_type
                                       ELSE videos.scene_type
                                   END,
                extra_meta       = CASE WHEN excluded.extra_meta != '{}' THEN excluded.extra_meta ELSE videos.extra_meta END,
                updated_at       = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
            """,
            (
                rec.bvid,
                rec.page,
                rec.cid,
                rec.up_uid,
                rec.up_name,
                rec.raw_up_name,
                rec.title,
                rec.part_title,
                rec.pub_date,
                rec.pub_ts,
                rec.duration_sec,
                rec.subtitle_lan,
                rec.subtitle_status,
                rec.line_count,
                rec.scene_type,
                rec.scene_confidence,
                rec.scene_reason,
                rec.scene_locked,
                rec.is_visible,
                extra_str,
            ),
        )

    def save_video_and_subtitles(
        self,
        video: VideoRecord,
        subtitles: Sequence[SubtitleRow],
        *,
        replace_existing: bool = False,
        apply_lyric_corrections: bool = True,
        preserve_manual_edits: bool = True,
    ) -> Tuple[int, int]:
        """事务性写入视频分 P 元数据与字幕列表，返回 (新增条数, 忽略重复条数)."""
        effective_subtitles: Sequence[SubtitleRow] = subtitles
        if apply_lyric_corrections and len(subtitles) >= 2:
            try:
                from .lyric_corrector import correct_subtitle_rows

                effective_subtitles, _lyric_edits = correct_subtitle_rows(subtitles)
            except Exception:
                # 歌词库缺失或异常时绝不阻断正常字幕入库
                effective_subtitles = subtitles

        incoming_all_manual = bool(effective_subtitles) and all(
            is_manual_subtitle_source(s.source) for s in effective_subtitles
        )

        with self.session() as conn:
            existing = conn.execute(
                "SELECT scene_type, is_visible FROM videos WHERE bvid = ? AND page = ?",
                (video.bvid, video.page),
            ).fetchone()

            effective_scene = video.scene_type
            effective_visible = video.is_visible
            if existing:
                if existing["scene_type"] != "unknown" and video.scene_type == "unknown":
                    effective_scene = existing["scene_type"]
                effective_visible = existing["is_visible"]

            feedback_refs: List[Dict[str, Any]] = []
            manual_edits: List[Dict[str, Any]] = []
            if replace_existing:
                feedback_refs = capture_part_feedback_refs(conn, video.bvid, video.page)
                if preserve_manual_edits and not incoming_all_manual:
                    manual_edits = capture_part_manual_edits(conn, video.bvid, video.page)
                conn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                )
                if not video.voiceprint_status:
                    conn.execute(
                        "UPDATE videos SET voiceprint_status = '' WHERE bvid = ? AND page = ?",
                        (video.bvid, video.page),
                    )

            before_count = int(
                conn.execute(
                    "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                ).fetchone()[0]
            )
            rows_to_insert = [
                (
                    s.up_name,
                    s.bvid,
                    s.page,
                    s.pub_date,
                    round(float(s.start_sec), 2),
                    round(float(s.end_sec), 2),
                    s.content,
                    tokenize_for_fts(s.content),
                    effective_scene if s.scene_type == "unknown" else s.scene_type,
                    s.speaker_name,
                    round(float(s.speaker_conf or 0.0), 3),
                    effective_visible,
                    s.source,
                )
                for s in effective_subtitles
            ]

            conn.executemany(
                """
                INSERT OR IGNORE INTO subtitles (
                    up_name, bvid, page, pub_date,
                    start_sec, end_sec, content, content_fts,
                    scene_type, speaker_name, speaker_conf, is_visible, source
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )

            if manual_edits:
                restore_part_manual_edits(
                    conn,
                    video.bvid,
                    video.page,
                    manual_edits,
                    effective_scene=effective_scene,
                    effective_visible=effective_visible,
                )

            if feedback_refs:
                remap_part_feedback_refs(conn, video.bvid, video.page, feedback_refs)

            total_in_db = int(
                conn.execute(
                    "SELECT COUNT(*) FROM subtitles WHERE bvid = ? AND page = ?",
                    (video.bvid, video.page),
                ).fetchone()[0]
            )
            inserted = total_in_db - before_count
            skipped = len(rows_to_insert) - inserted
            video.line_count = total_in_db
            self.upsert_video(conn, video)
            return inserted, skipped

    def log_ingest(
        self, run_id: str, bvid: str, page: int, status: str, detail: str = ""
    ) -> None:
        with self.session() as conn:
            conn.execute(
                """
                INSERT INTO ingest_logs (run_id, bvid, page, status, detail)
                VALUES (?, ?, ?, ?, ?)
                """,
                (run_id, bvid, page, status, detail[:1000]),
            )

    def update_scene_type(
        self,
        bvid: str,
        page: Optional[int],
        scene_type: str,
        *,
        confidence: float = 1.0,
        reason: str = "",
        lock: bool = False,
    ) -> int:
        """更新指定视频（或分 P）的 scene_type，并同步到 subtitles 表.

        若场次类型在单人(solo)与多人(duo/group/special)或双人/团播之间发生变更，
        自动清空该分 P 的 voiceprint_status 与过期的 extra_meta.voiceprint_candidates，
        防止旧的多成员声纹标签残留在新场景上。
        """
        if scene_type not in VALID_SCENE_TYPES:
            raise ValueError(
                f"无效 scene_type={scene_type!r}，可选值：{VALID_SCENE_TYPES}"
            )
        with self.session() as conn:
            if page is None:
                prev_rows = conn.execute(
                    "SELECT page, scene_type, voiceprint_status, extra_meta FROM videos WHERE bvid = ?",
                    (bvid,),
                ).fetchall()
            else:
                prev_rows = conn.execute(
                    "SELECT page, scene_type, voiceprint_status, extra_meta FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, page),
                ).fetchall()

            updated = 0
            for prev in prev_rows:
                pg = int(prev["page"])
                old_sc = str(prev["scene_type"] or "unknown")
                old_vp = str(prev["voiceprint_status"] or "")
                vp_pool_changed = (
                    old_sc != "unknown"
                    and old_sc != scene_type
                    and (
                        old_sc == "solo"
                        or scene_type == "solo"
                        or (old_sc == "duo") != (scene_type == "duo")
                    )
                )
                new_vp = "" if vp_pool_changed else old_vp
                new_meta_str = str(prev["extra_meta"] or "{}")
                if vp_pool_changed:
                    try:
                        meta_obj = json.loads(new_meta_str) if new_meta_str else {}
                    except Exception:
                        meta_obj = {}
                    if isinstance(meta_obj, dict) and "voiceprint_candidates" in meta_obj:
                        meta_obj.pop("voiceprint_candidates", None)
                        new_meta_str = json.dumps(meta_obj, ensure_ascii=False)

                cur = conn.execute(
                    """
                    UPDATE videos
                       SET scene_type = ?,
                           scene_confidence = ?,
                           scene_reason = ?,
                           scene_locked = CASE WHEN ? = 1 THEN 1 ELSE scene_locked END,
                           voiceprint_status = ?,
                           extra_meta = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (
                        scene_type,
                        confidence,
                        reason,
                        1 if lock else 0,
                        new_vp,
                        new_meta_str,
                        bvid,
                        pg,
                    ),
                )
                conn.execute(
                    "UPDATE subtitles SET scene_type = ? WHERE bvid = ? AND page = ?",
                    (scene_type, bvid, pg),
                )
                updated += max(0, int(cur.rowcount or 0))
            return updated

    def update_visibility(
        self, bvid: str, page: Optional[int], is_visible: int
    ) -> int:
        val = 1 if is_visible else 0
        with self.session() as conn:
            if page is None:
                cur = conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ?
                    """,
                    (val, bvid),
                )
                conn.execute(
                    "UPDATE subtitles SET is_visible = ? WHERE bvid = ?",
                    (val, bvid),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = ?,
                           updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                     WHERE bvid = ? AND page = ?
                    """,
                    (val, bvid, page),
                )
                conn.execute(
                    "UPDATE subtitles SET is_visible = ? WHERE bvid = ? AND page = ?",
                    (val, bvid, page),
                )
            return cur.rowcount

    def replace_video_source(
        self,
        source_bvid: str,
        target_bvid: str,
        *,
        source_page: Optional[int] = None,
        target_page: Optional[int] = None,
        inherit_meta: bool = True,
        reason: str = "",
    ) -> Dict[str, Any]:
        """隐藏旧场次数据并重定向至已入库的新 BV 数据（可选继承原直播间、直播日期与场景标签）."""
        src_bv = _extract_single_bvid(source_bvid)
        tgt_bv = _extract_single_bvid(target_bvid)
        if not src_bv:
            raise ValueError(f"无效的原 BV 号: {source_bvid!r}")
        if not tgt_bv:
            raise ValueError(f"无效的目标新 BV 号: {target_bvid!r}")
        if src_bv == tgt_bv and (source_page == target_page):
            raise ValueError("不能将场次换源重定向到自身")

        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        clean_reason = (reason or "").strip()

        with self.session() as conn:
            if source_page is None:
                src_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? ORDER BY page ASC",
                    (src_bv,),
                ).fetchall()
            else:
                src_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                    (src_bv, int(source_page)),
                ).fetchall()
            if not src_rows:
                scope = f" P{source_page}" if source_page is not None else ""
                raise ValueError(f"未找到原场次记录: {src_bv}{scope}")

            if target_page is None:
                tgt_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? ORDER BY page ASC",
                    (tgt_bv,),
                ).fetchall()
            else:
                tgt_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                    (tgt_bv, int(target_page)),
                ).fetchall()
            if not tgt_rows:
                scope = f" P{target_page}" if target_page is not None else ""
                raise ValueError(f"未找到目标新场次记录（请先通过指定 BV 号入库）: {tgt_bv}{scope}")

            # 防止循环重定向
            for tr in tgt_rows:
                tmeta = _parse_extra_meta(tr["extra_meta"])
                rep = tmeta.get("replaced_by")
                if isinstance(rep, dict) and str(rep.get("bvid") or "") == src_bv:
                    raise ValueError(f"目标场次 {tgt_bv} 已重定向指向 {src_bv}，不能形成循环重定向")

            # 1) 隐藏旧场次（videos + subtitles）并写入 replaced_by 指向新 BV
            hidden_parts = 0
            hidden_subtitles = 0
            for sr in src_rows:
                sp = int(sr["page"])
                smeta = _parse_extra_meta(sr["extra_meta"])
                smeta["replaced_by"] = {
                    "bvid": tgt_bv,
                    "page": int(target_page) if target_page is not None else None,
                    "reason": clean_reason,
                    "updated_at": now_iso,
                }
                conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = 0,
                           extra_meta = ?,
                           updated_at = ?
                     WHERE bvid = ? AND page = ?
                    """,
                    (json.dumps(smeta, ensure_ascii=False), now_iso, src_bv, sp),
                )
                sc = conn.execute(
                    "UPDATE subtitles SET is_visible = 0 WHERE bvid = ? AND page = ?",
                    (src_bv, sp),
                )
                hidden_parts += 1
                hidden_subtitles += max(0, int(sc.rowcount or 0))

            # 2) 确保新场次可见，按需继承原场次的直播间 / 直播日期 / 场景标签，并记录 replaces 溯源
            primary_src = src_rows[0]
            inh_up = str(primary_src["up_name"] or "")
            inh_date = str(primary_src["pub_date"] or "")
            inh_scene = str(primary_src["scene_type"] or "unknown")
            inh_scene_conf = float(primary_src["scene_confidence"] or 0.0)
            inh_scene_locked = int(primary_src["scene_locked"] or 0)

            updated_target_parts = 0
            updated_target_subtitles = 0
            for tr in tgt_rows:
                tp = int(tr["page"])
                tmeta = _parse_extra_meta(tr["extra_meta"])
                replaces_list = tmeta.get("replaces")
                if not isinstance(replaces_list, list):
                    replaces_list = []
                replaces_list = [
                    x
                    for x in replaces_list
                    if not (
                        isinstance(x, dict)
                        and x.get("bvid") == src_bv
                        and x.get("page") == (int(source_page) if source_page is not None else None)
                    )
                ]
                replaces_list.append(
                    {
                        "bvid": src_bv,
                        "page": int(source_page) if source_page is not None else None,
                        "reason": clean_reason,
                        "updated_at": now_iso,
                    }
                )
                tmeta["replaces"] = replaces_list

                new_up = inh_up if (inherit_meta and inh_up) else str(tr["up_name"] or "")
                new_date = inh_date if (inherit_meta and inh_date) else str(tr["pub_date"] or "")
                use_src_scene = inherit_meta and inh_scene != "unknown"
                new_scene = inh_scene if use_src_scene else str(tr["scene_type"] or "unknown")
                new_scene_conf = (
                    inh_scene_conf if use_src_scene else float(tr["scene_confidence"] or 0.0)
                )
                new_scene_locked = (
                    max(inh_scene_locked, int(tr["scene_locked"] or 0))
                    if use_src_scene
                    else int(tr["scene_locked"] or 0)
                )

                conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = 1,
                           up_name = ?,
                           pub_date = ?,
                           scene_type = ?,
                           scene_confidence = ?,
                           scene_locked = ?,
                           extra_meta = ?,
                           updated_at = ?
                     WHERE bvid = ? AND page = ?
                    """,
                    (
                        new_up,
                        new_date,
                        new_scene,
                        new_scene_conf,
                        new_scene_locked,
                        json.dumps(tmeta, ensure_ascii=False),
                        now_iso,
                        tgt_bv,
                        tp,
                    ),
                )
                tc = conn.execute(
                    """
                    UPDATE subtitles
                       SET is_visible = 1,
                           up_name = ?,
                           pub_date = ?,
                           scene_type = ?
                     WHERE bvid = ? AND page = ?
                    """,
                    (new_up, new_date, new_scene, tgt_bv, tp),
                )
                updated_target_parts += 1
                updated_target_subtitles += max(0, int(tc.rowcount or 0))

        return {
            "status": "ok",
            "source_bvid": src_bv,
            "source_page": int(source_page) if source_page is not None else None,
            "target_bvid": tgt_bv,
            "target_page": int(target_page) if target_page is not None else None,
            "inherit_meta": bool(inherit_meta),
            "reason": clean_reason,
            "hidden_parts": hidden_parts,
            "hidden_subtitles": hidden_subtitles,
            "updated_target_parts": updated_target_parts,
            "updated_target_subtitles": updated_target_subtitles,
        }

    def restore_replaced_video(
        self,
        source_bvid: str,
        *,
        source_page: Optional[int] = None,
        restore_visibility: bool = True,
    ) -> Dict[str, Any]:
        """取消旧场次的换源重定向，并默认恢复旧场次可见性."""
        src_bv = _extract_single_bvid(source_bvid)
        if not src_bv:
            raise ValueError(f"无效的 BV 号: {source_bvid!r}")
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        with self.session() as conn:
            if source_page is None:
                src_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? ORDER BY page ASC",
                    (src_bv,),
                ).fetchall()
            else:
                src_rows = conn.execute(
                    "SELECT * FROM videos WHERE bvid = ? AND page = ?",
                    (src_bv, int(source_page)),
                ).fetchall()
            if not src_rows:
                return {"found": False, "source_bvid": src_bv, "restored_parts": 0}

            restored_parts = 0
            target_bvids: set[str] = set()
            for sr in src_rows:
                sp = int(sr["page"])
                smeta = _parse_extra_meta(sr["extra_meta"])
                rep = smeta.pop("replaced_by", None)
                if isinstance(rep, dict) and rep.get("bvid"):
                    target_bvids.add(str(rep["bvid"]))
                new_vis = 1 if restore_visibility else int(sr["is_visible"] if sr["is_visible"] is not None else 1)
                conn.execute(
                    """
                    UPDATE videos
                       SET is_visible = ?,
                           extra_meta = ?,
                           updated_at = ?
                     WHERE bvid = ? AND page = ?
                    """,
                    (new_vis, json.dumps(smeta, ensure_ascii=False), now_iso, src_bv, sp),
                )
                if restore_visibility:
                    conn.execute(
                        "UPDATE subtitles SET is_visible = 1 WHERE bvid = ? AND page = ?",
                        (src_bv, sp),
                    )
                restored_parts += 1

            # 同步清理目标新场次 extra_meta 中的 replaces 溯源项
            for tbv in target_bvids:
                trows = conn.execute(
                    "SELECT page, extra_meta FROM videos WHERE bvid = ?",
                    (tbv,),
                ).fetchall()
                for tr in trows:
                    tmeta = _parse_extra_meta(tr["extra_meta"])
                    reps = tmeta.get("replaces")
                    if isinstance(reps, list):
                        filtered = [
                            x
                            for x in reps
                            if not (
                                isinstance(x, dict)
                                and x.get("bvid") == src_bv
                                and (source_page is None or x.get("page") in (None, int(source_page)))
                            )
                        ]
                        if filtered:
                            tmeta["replaces"] = filtered
                        else:
                            tmeta.pop("replaces", None)
                        conn.execute(
                            "UPDATE videos SET extra_meta = ?, updated_at = ? WHERE bvid = ? AND page = ?",
                            (json.dumps(tmeta, ensure_ascii=False), now_iso, tbv, int(tr["page"])),
                        )

        return {
            "found": True,
            "source_bvid": src_bv,
            "source_page": int(source_page) if source_page is not None else None,
            "restored_parts": restored_parts,
            "restore_visibility": bool(restore_visibility),
        }

    def resolve_replaced_bvid(
        self,
        bvid: str,
        page: Optional[int] = None,
        *,
        conn: Optional[sqlite3.Connection] = None,
    ) -> Optional[Dict[str, Any]]:
        """若指定 BV（及可选分 P）已被隐藏换源，则递归解析其最终目标新 BV（防循环）."""
        start_bv = _extract_single_bvid(bvid) or str(bvid or "").strip()
        if not start_bv:
            return None

        def _lookup(c: sqlite3.Connection) -> Optional[Dict[str, Any]]:
            cur_bv = start_bv
            cur_page = int(page) if page is not None else None
            visited: set[tuple[str, Optional[int]]] = {(cur_bv, cur_page)}
            last_reason = ""
            hops = 0

            while hops < 5:
                if cur_page is not None:
                    row = c.execute(
                        "SELECT is_visible, extra_meta FROM videos WHERE bvid = ? AND page = ?",
                        (cur_bv, cur_page),
                    ).fetchone()
                    if row is None:
                        row = c.execute(
                            "SELECT is_visible, extra_meta FROM videos WHERE bvid = ? ORDER BY page ASC LIMIT 1",
                            (cur_bv,),
                        ).fetchone()
                else:
                    row = c.execute(
                        "SELECT is_visible, extra_meta FROM videos WHERE bvid = ? AND is_visible = 0 ORDER BY page ASC LIMIT 1",
                        (cur_bv,),
                    ).fetchone()
                    if row is None:
                        row = c.execute(
                            "SELECT is_visible, extra_meta FROM videos WHERE bvid = ? ORDER BY page ASC LIMIT 1",
                            (cur_bv,),
                        ).fetchone()
                if not row:
                    break
                meta = _parse_extra_meta(row["extra_meta"])
                rep = meta.get("replaced_by")
                if not isinstance(rep, dict) or not rep.get("bvid"):
                    break
                next_bv = str(rep["bvid"]).strip()
                next_page = int(rep["page"]) if rep.get("page") is not None else None
                if (next_bv, next_page) in visited:
                    break
                visited.add((next_bv, next_page))
                last_reason = str(rep.get("reason") or last_reason)
                cur_bv = next_bv
                cur_page = next_page
                hops += 1

            if hops == 0:
                return None
            return {
                "source_bvid": start_bv,
                "source_page": int(page) if page is not None else None,
                "target_bvid": cur_bv,
                "target_page": cur_page,
                "reason": last_reason,
                "hops": hops,
            }

        if conn is not None:
            return _lookup(conn)
        with self.session() as local_conn:
            return _lookup(local_conn)

    def list_video_replacements(self) -> List[Dict[str, Any]]:
        """列出所有已配置换源重定向的旧场次及目标新场次信息."""
        with self.session() as conn:
            rows = conn.execute(
                """
                SELECT bvid, page, up_name, title, pub_date, line_count,
                       subtitle_status, is_visible, extra_meta, updated_at
                  FROM videos
                 WHERE extra_meta LIKE '%"replaced_by"%'
                 ORDER BY updated_at DESC, bvid ASC, page ASC
                """
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                meta = _parse_extra_meta(r["extra_meta"])
                rep = meta.get("replaced_by")
                if not isinstance(rep, dict) or not rep.get("bvid"):
                    continue
                tbv = str(rep["bvid"])
                tpage = int(rep["page"]) if rep.get("page") is not None else None
                if tpage is not None:
                    trow = conn.execute(
                        "SELECT bvid, page, up_name, title, pub_date, line_count, subtitle_status, is_visible "
                        "FROM videos WHERE bvid = ? AND page = ?",
                        (tbv, tpage),
                    ).fetchone()
                else:
                    trow = conn.execute(
                        "SELECT bvid, page, up_name, title, pub_date, line_count, subtitle_status, is_visible "
                        "FROM videos WHERE bvid = ? ORDER BY page ASC LIMIT 1",
                        (tbv,),
                    ).fetchone()
                out.append(
                    {
                        "source_bvid": r["bvid"],
                        "source_page": int(r["page"]),
                        "source_up_name": r["up_name"],
                        "source_title": r["title"],
                        "source_pub_date": r["pub_date"],
                        "source_line_count": int(r["line_count"] or 0),
                        "source_is_visible": int(r["is_visible"] if r["is_visible"] is not None else 1),
                        "target_bvid": tbv,
                        "target_page": tpage,
                        "target_exists": trow is not None,
                        "target_up_name": trow["up_name"] if trow else "",
                        "target_title": trow["title"] if trow else "",
                        "target_pub_date": trow["pub_date"] if trow else "",
                        "target_line_count": int(trow["line_count"] or 0) if trow else 0,
                        "target_status": trow["subtitle_status"] if trow else "",
                        "reason": str(rep.get("reason") or ""),
                        "updated_at": str(rep.get("updated_at") or r["updated_at"] or ""),
                    }
                )
            return out

    def delete_video(
        self,
        bvid: str,
        page: Optional[int] = None,
        *,
        clear_logs: bool = True,
    ) -> Dict[str, Any]:
        """彻底删除指定视频分 P（或整个 BV 号全部分 P）及其关联字幕、FTS5 索引与抓取日志.

        典型场景：视频刚投稿尚未生成 B 站 AI 字幕时被提前抓入库（标记为 no_subtitle/pending），
        删除后可等待 AI 字幕生成完毕再重新增量抓取入库。
        """
        clean_bvid = (bvid or "").strip()
        if not clean_bvid:
            raise ValueError("bvid 不能为空")
        with self.session() as conn:
            if page is None:
                # 先删 subtitles（trg_subtitles_ad 自动同步清理 FTS5 索引），再删 videos
                s_cur = conn.execute(
                    "DELETE FROM subtitles WHERE bvid = ?",
                    (clean_bvid,),
                )
                v_cur = conn.execute(
                    "DELETE FROM videos WHERE bvid = ?",
                    (clean_bvid,),
                )
                deleted_logs = 0
                if clear_logs:
                    l_cur = conn.execute(
                        "DELETE FROM ingest_logs WHERE bvid = ?",
                        (clean_bvid,),
                    )
                    deleted_logs = max(0, int(l_cur.rowcount or 0))
            else:
                p = int(page)
                s_cur = conn.execute(
                    "DELETE FROM subtitles WHERE bvid = ? AND page = ?",
                    (clean_bvid, p),
                )
                v_cur = conn.execute(
                    "DELETE FROM videos WHERE bvid = ? AND page = ?",
                    (clean_bvid, p),
                )
                deleted_logs = 0
                if clear_logs:
                    l_cur = conn.execute(
                        "DELETE FROM ingest_logs WHERE bvid = ? AND page = ?",
                        (clean_bvid, p),
                    )
                    deleted_logs = max(0, int(l_cur.rowcount or 0))
                    # 若该 BV 号已无剩余分 P，顺手清理 page=0 的视频级日志
                    rem = conn.execute(
                        "SELECT COUNT(*) FROM videos WHERE bvid = ?",
                        (clean_bvid,),
                    ).fetchone()[0]
                    if int(rem or 0) == 0:
                        l0 = conn.execute(
                            "DELETE FROM ingest_logs WHERE bvid = ? AND page = 0",
                            (clean_bvid,),
                        )
                        deleted_logs += max(0, int(l0.rowcount or 0))

            deleted_videos = max(0, int(v_cur.rowcount or 0))
            deleted_subtitles = max(0, int(s_cur.rowcount or 0))

        return {
            "found": deleted_videos > 0,
            "bvid": clean_bvid,
            "page": int(page) if page is not None else None,
            "deleted_videos": deleted_videos,
            "deleted_subtitles": deleted_subtitles,
            "deleted_logs": deleted_logs,
        }

    def update_subtitle_content(
        self,
        subtitle_id: int,
        content: str,
        *,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """人工修正单条字幕正文（可选修正起止秒数），自动同步 FTS5 索引与分 P 更新时间."""
        raw = str(content or "")
        cleaned = _SUBTITLE_INVISIBLE_RE.sub("", raw)
        cleaned = cleaned.replace("\r", " ").replace("\n", " ")
        cleaned = _SUBTITLE_MULTISPACE_RE.sub(" ", cleaned).strip()
        if not cleaned:
            raise ValueError("字幕内容不能为空")

        with self.session() as conn:
            row = conn.execute(
                """
                SELECT id, bvid, page, start_sec, end_sec, content, source
                  FROM subtitles
                 WHERE id = ?
                """,
                (int(subtitle_id),),
            ).fetchone()
            if not row:
                return None

            old_start = round(float(row["start_sec"]), 2)
            old_end = round(float(row["end_sec"]), 2)
            old_content = str(row["content"] or "")
            old_source = str(row["source"] or "")
            new_start = old_start if start_sec is None else round(float(start_sec), 2)
            new_end = old_end if end_sec is None else round(float(end_sec), 2)
            new_source = old_source if is_manual_subtitle_source(old_source) else "manual_edited"

            if new_start < 0.0 or new_end < 0.0:
                raise ValueError("起止秒数不能为负数")
            if new_end < new_start:
                raise ValueError("结束秒数不能小于起始秒数")

            bvid = str(row["bvid"])
            page = int(row["page"])
            new_fts = tokenize_for_fts(cleaned)
            changed = (
                cleaned != old_content
                or new_start != old_start
                or new_end != old_end
            )

            if changed:
                try:
                    conn.execute(
                        """
                        UPDATE subtitles
                           SET content = ?,
                               content_fts = ?,
                               start_sec = ?,
                               end_sec = ?,
                               source = ?
                         WHERE id = ?
                        """,
                        (cleaned, new_fts, new_start, new_end, new_source, int(subtitle_id)),
                    )
                except sqlite3.IntegrityError as exc:
                    raise ValueError("该分 P 同一时间段已存在完全相同的字幕内容") from exc

                vrow = conn.execute(
                    "SELECT updated_at FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, page),
                ).fetchone()
                now_dt = datetime.now(timezone.utc)
                now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                prev_updated = str(vrow["updated_at"] or "") if vrow else ""
                if prev_updated and now_iso <= prev_updated:
                    try:
                        prev_dt = datetime.strptime(prev_updated, "%Y-%m-%dT%H:%M:%SZ").replace(
                            tzinfo=timezone.utc
                        )
                        now_iso = (prev_dt + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
                    except ValueError:
                        now_iso = (now_dt + timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")

                conn.execute(
                    """
                    UPDATE videos
                       SET updated_at = ?
                     WHERE bvid = ? AND page = ?
                    """,
                    (now_iso, bvid, page),
                )

        return {
            "id": int(subtitle_id),
            "bvid": bvid,
            "page": page,
            "old_content": old_content,
            "content": cleaned,
            "content_fts": new_fts,
            "old_start_sec": old_start,
            "old_end_sec": old_end,
            "start_sec": new_start,
            "end_sec": new_end,
            "source": new_source if changed else old_source,
            "changed": changed,
        }

    def update_subtitle_speaker(
        self,
        subtitle_id: int,
        speaker_name: str,
        *,
        confidence: float = 1.0,
    ) -> Optional[Dict[str, Any]]:
        """人工修正单条字幕的发言人标签，并更新所属分 P 的 updated_at 以便极速热同步上云."""
        cleaned = normalize_speaker_label(speaker_name)
        conf = float(confidence) if cleaned else 0.0
        with self.session() as conn:
            row = conn.execute(
                "SELECT id, bvid, page, speaker_name FROM subtitles WHERE id = ?",
                (int(subtitle_id),),
            ).fetchone()
            if not row:
                return None
            bvid = str(row["bvid"])
            page = int(row["page"])
            conn.execute(
                "UPDATE subtitles SET speaker_name = ?, speaker_conf = ? WHERE id = ?",
                (cleaned, conf, int(subtitle_id)),
            )
            conn.execute(
                """
                UPDATE videos
                   SET voiceprint_status = CASE WHEN ? != '' OR voiceprint_status = 'ok' THEN 'ok' ELSE voiceprint_status END,
                       updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                 WHERE bvid = ? AND page = ?
                """,
                (cleaned, bvid, page),
            )
        return {
            "id": int(subtitle_id),
            "bvid": bvid,
            "page": page,
            "old_speaker": str(row["speaker_name"] or ""),
            "speaker_name": cleaned,
            "speaker_conf": conf,
        }

    def batch_update_video_speakers(
        self,
        bvid: str,
        page: Optional[int],
        speaker_name: str,
        *,
        from_speaker: Optional[str] = None,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        confidence: float = 1.0,
    ) -> Dict[str, Any]:
        """按场次/分P（可选时间段与原发言人条件）批量修正字幕发言人标签."""
        cleaned = normalize_speaker_label(speaker_name)
        conf = float(confidence) if cleaned else 0.0

        where_parts = ["bvid = ?"]
        params: List[Any] = [bvid]
        if page is not None:
            where_parts.append("page = ?")
            params.append(int(page))
        if start_sec is not None:
            where_parts.append("start_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            where_parts.append("start_sec <= ?")
            params.append(float(end_sec))
        if from_speaker is not None and from_speaker != "__ALL__":
            if from_speaker == "__EMPTY__":
                where_parts.append("speaker_name = ''")
            else:
                where_parts.append("speaker_name = ?")
                params.append(normalize_speaker_label(from_speaker))

        where_sql = " AND ".join(where_parts)
        with self.session() as conn:
            if page is None:
                vrows = conn.execute(
                    "SELECT page FROM videos WHERE bvid = ?", (bvid,)
                ).fetchall()
            else:
                vrows = conn.execute(
                    "SELECT page FROM videos WHERE bvid = ? AND page = ?",
                    (bvid, int(page)),
                ).fetchall()
            if not vrows:
                return {"found": False, "affected_rows": 0, "speaker_name": cleaned}

            cur = conn.execute(
                f"UPDATE subtitles SET speaker_name = ?, speaker_conf = ? WHERE {where_sql}",
                [cleaned, conf, *params],
            )
            affected = max(0, int(cur.rowcount or 0))
            if affected > 0:
                if page is None:
                    conn.execute(
                        """
                        UPDATE videos
                           SET voiceprint_status = CASE WHEN ? != '' OR voiceprint_status = 'ok' THEN 'ok' ELSE voiceprint_status END,
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ?
                        """,
                        (cleaned, bvid),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE videos
                           SET voiceprint_status = CASE WHEN ? != '' OR voiceprint_status = 'ok' THEN 'ok' ELSE voiceprint_status END,
                               updated_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now')
                         WHERE bvid = ? AND page = ?
                        """,
                        (cleaned, bvid, int(page)),
                    )
        return {
            "found": True,
            "bvid": bvid,
            "page": page,
            "affected_rows": affected,
            "speaker_name": cleaned,
            "speaker_conf": conf,
        }

    def get_stats(self) -> Dict[str, Any]:
        with self.session() as conn:
            # 全部聚合走轻量 videos 表（仅数千行，<3ms），避免在云端小内存机器上全表扫描 579 万行 subtitles
            summary = conn.execute(
                """
                SELECT COUNT(*) AS video_total,
                       COALESCE(SUM(CASE WHEN subtitle_status = 'ok' THEN 1 ELSE 0 END), 0) AS video_ok,
                       COUNT(DISTINCT CASE WHEN subtitle_status = 'ok' AND is_visible = 1 THEN bvid END) AS video_sessions_ok,
                       COALESCE(SUM(line_count), 0) AS sub_total,
                       COALESCE(SUM(CASE WHEN is_visible = 1 THEN line_count ELSE 0 END), 0) AS sub_visible
                  FROM videos
                """
            ).fetchone()
            video_total = int(summary["video_total"] or 0)
            video_ok = int(summary["video_ok"] or 0)
            video_sessions_ok = int(summary["video_sessions_ok"] or 0)
            sub_total = int(summary["sub_total"] or 0)
            sub_visible = int(summary["sub_visible"] or 0)

            by_up = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT up_name,
                           COUNT(*) AS video_parts,
                           SUM(CASE WHEN subtitle_status = 'ok' THEN 1 ELSE 0 END) AS ok_parts,
                           COALESCE(SUM(line_count), 0) AS subtitle_lines
                      FROM videos
                     GROUP BY up_name
                     ORDER BY subtitle_lines DESC, up_name ASC
                    """
                ).fetchall()
            ]
            by_scene = [
                dict(r)
                for r in conn.execute(
                    """
                    SELECT scene_type,
                           COUNT(*) AS video_parts,
                           COALESCE(SUM(line_count), 0) AS subtitle_lines
                      FROM videos
                     GROUP BY scene_type
                     ORDER BY video_parts DESC
                    """
                ).fetchall()
            ]
            date_range = conn.execute(
                """
                SELECT MIN(pub_date) AS min_date,
                       MAX(pub_date) AS max_date
                  FROM videos
                 WHERE subtitle_status = 'ok'
                   AND is_visible = 1
                   AND pub_date != ''
                """
            ).fetchone()
            if not date_range or not date_range["min_date"]:
                date_range = conn.execute(
                    "SELECT MIN(pub_date) AS min_date, MAX(pub_date) AS max_date "
                    "FROM videos WHERE pub_date != ''"
                ).fetchone()
            latest_updated = conn.execute(
                "SELECT MAX(updated_at) AS latest_updated_at FROM videos"
            ).fetchone()
            latest_video_row = conn.execute(
                """
                SELECT bvid, page, up_name, title, pub_date, pub_ts
                  FROM videos
                 WHERE subtitle_status = 'ok'
                   AND is_visible = 1
                   AND pub_date != ''
                 ORDER BY pub_date DESC, pub_ts DESC, page ASC, updated_at DESC
                 LIMIT 1
                """
            ).fetchone()
            latest_by_up_rows = conn.execute(
                """
                SELECT up_name, bvid, page, title, pub_date, pub_ts
                  FROM (
                    SELECT up_name, bvid, page, title, pub_date, pub_ts,
                           ROW_NUMBER() OVER (
                             PARTITION BY up_name
                             ORDER BY pub_date DESC, pub_ts DESC, page ASC, updated_at DESC
                           ) AS rn
                      FROM videos
                     WHERE subtitle_status = 'ok'
                       AND is_visible = 1
                       AND pub_date != ''
                  )
                 WHERE rn = 1
                """
            ).fetchall()

        latest_by_up: Dict[str, Dict[str, Any]] = {}
        for r in latest_by_up_rows:
            up_key = str(r["up_name"] or "")
            u_bvid = str(r["bvid"] or "")
            u_page = int(r["page"] or 1)
            u_url = (
                f"https://www.bilibili.com/video/{u_bvid}/?p={u_page}"
                if u_page > 1
                else f"https://www.bilibili.com/video/{u_bvid}/"
            )
            latest_by_up[up_key] = {
                "bvid": u_bvid,
                "page": u_page,
                "title": str(r["title"] or ""),
                "pub_date": str(r["pub_date"] or ""),
                "video_url": u_url,
            }
        for row in by_up:
            row["latest_video"] = latest_by_up.get(str(row.get("up_name") or ""))

        latest_video: Optional[Dict[str, Any]] = None
        if latest_video_row:
            lv_bvid = str(latest_video_row["bvid"] or "")
            lv_page = int(latest_video_row["page"] or 1)
            lv_url = (
                f"https://www.bilibili.com/video/{lv_bvid}/?p={lv_page}"
                if lv_page > 1
                else f"https://www.bilibili.com/video/{lv_bvid}/"
            )
            latest_video = {
                "bvid": lv_bvid,
                "page": lv_page,
                "up_name": str(latest_video_row["up_name"] or ""),
                "title": str(latest_video_row["title"] or ""),
                "pub_date": str(latest_video_row["pub_date"] or ""),
                "video_url": lv_url,
            }

        db_size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_mb": round(db_size_bytes / (1024 * 1024), 3),
            "video_parts_total": video_total,
            "video_parts_ok": video_ok,
            "video_sessions_ok": video_sessions_ok,
            "subtitles_total": sub_total,
            "subtitles_visible": sub_visible,
            "date_min": date_range["min_date"] if date_range else None,
            "date_max": date_range["max_date"] if date_range else None,
            "latest_updated_at": (
                latest_updated["latest_updated_at"] if latest_updated else None
            ),
            "latest_video": latest_video,
            "by_up": by_up,
            "by_scene": by_scene,
        }

    def locate_subtitle_in_session(
        self,
        bvid: str,
        *,
        page: int = 1,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        content: str = "",
        subtitle_id: Optional[int] = None,
        limit: int = 20,
        sort: str = "date_desc",
        include_hidden: bool = False,
    ) -> Dict[str, Any]:
        """按 BV、分 P、时间或原文在本地库中精准定位目标字幕，并计算其在本场检索分页中的页码."""
        raw_bv = str(bvid or "").strip()
        eff_bv = raw_bv
        eff_page = max(1, int(page or 1))
        filter_page: Optional[int] = None
        redirected_from: Optional[Dict[str, Any]] = None
        safe_limit = max(1, min(200, int(limit or 20)))
        vis_sql = "" if include_hidden else "AND is_visible = 1"

        with self.session() as conn:
            if not include_hidden and raw_bv:
                resolved = self.resolve_replaced_bvid(raw_bv, conn=conn)
                if resolved and resolved.get("target_bvid"):
                    eff_bv = str(resolved["target_bvid"])
                    if resolved.get("target_page") is not None:
                        eff_page = int(resolved["target_page"])
                        filter_page = eff_page
                    redirected_from = {
                        "source_bvid": resolved["source_bvid"],
                        "target_bvid": eff_bv,
                        "target_page": filter_page,
                        "reason": resolved.get("reason", ""),
                    }

            target: Optional[Dict[str, Any]] = None
            wanted_norm = _normalize_feedback_text(content)

            if subtitle_id is not None and int(subtitle_id) > 0:
                direct = conn.execute(
                    f"""
                    SELECT id, bvid, page, pub_date, start_sec, end_sec, up_name, content
                      FROM subtitles
                     WHERE id = ? {vis_sql}
                    """,
                    (int(subtitle_id),),
                ).fetchone()
                if direct and str(direct["bvid"]) == eff_bv and int(direct["page"]) == eff_page:
                    text_ok = bool(wanted_norm and _normalize_feedback_text(direct["content"]) == wanted_norm)
                    time_ok = bool(
                        start_sec is not None
                        and abs(float(direct["start_sec"]) - float(start_sec)) <= 0.5
                    )
                    if (not wanted_norm and start_sec is None) or text_ok or (not wanted_norm and time_ok):
                        target = dict(direct)

            if target is None and eff_bv:
                ref = {
                    "start_sec": float(start_sec or 0.0),
                    "end_sec": float(end_sec if end_sec is not None else (start_sec or 0.0)),
                    "content": str(content or ""),
                }
                if start_sec is not None:
                    win_rows = [
                        dict(r)
                        for r in conn.execute(
                            f"""
                            SELECT id, bvid, page, pub_date, start_sec, end_sec, up_name, content
                              FROM subtitles
                             WHERE bvid = ? AND page = ? {vis_sql}
                               AND start_sec BETWEEN ? AND ?
                             ORDER BY start_sec ASC, id ASC
                            """,
                            (
                                eff_bv,
                                eff_page,
                                max(0.0, float(start_sec) - 60.0),
                                float(start_sec) + 60.0,
                            ),
                        ).fetchall()
                    ]
                    target = _pick_remapped_subtitle(ref, win_rows)

                if target is None:
                    all_rows = [
                        dict(r)
                        for r in conn.execute(
                            f"""
                            SELECT id, bvid, page, pub_date, start_sec, end_sec, up_name, content
                              FROM subtitles
                             WHERE bvid = ? AND page = ? {vis_sql}
                             ORDER BY start_sec ASC, id ASC
                            """,
                            (eff_bv, eff_page),
                        ).fetchall()
                    ]
                    if start_sec is not None:
                        target = _pick_remapped_subtitle(ref, all_rows)
                    elif wanted_norm:
                        for cand in all_rows:
                            if _normalize_feedback_text(cand["content"]) == wanted_norm:
                                target = cand
                                break

            if target is None:
                return {
                    "found": False,
                    "bvid": eff_bv,
                    "page": eff_page,
                    "redirected_from": redirected_from,
                }

            t_id = int(target["id"])
            t_page = int(target["page"])
            t_pub = str(target["pub_date"] or "")
            t_start = float(target["start_sec"])
            page_clause = "AND page = ?" if filter_page is not None else ""
            base_params: List[Any] = [eff_bv]
            if filter_page is not None:
                base_params.append(int(filter_page))

            pub_cmp = "<" if sort == "date_asc" else ">"
            index_in_session = int(
                conn.execute(
                    f"""
                    SELECT COUNT(*)
                      FROM subtitles
                     WHERE bvid = ? {page_clause} {vis_sql}
                       AND (
                            pub_date {pub_cmp} ?
                            OR (
                                pub_date = ?
                                AND (
                                    page < ?
                                    OR (
                                        page = ?
                                        AND (
                                            start_sec < ?
                                            OR (start_sec = ? AND id < ?)
                                        )
                                    )
                                )
                            )
                       )
                    """,
                    (*base_params, t_pub, t_pub, t_page, t_page, t_start, t_start, t_id),
                ).fetchone()[0]
            )
            total_in_session = int(
                conn.execute(
                    f"SELECT COUNT(*) FROM subtitles WHERE bvid = ? {page_clause} {vis_sql}",
                    base_params,
                ).fetchone()[0]
            )

        return {
            "found": True,
            "subtitle_id": t_id,
            "bvid": eff_bv,
            "page": t_page,
            "pub_date": t_pub,
            "up_name": str(target["up_name"] or ""),
            "start_sec": t_start,
            "end_sec": float(target["end_sec"]),
            "content": str(target["content"] or ""),
            "index_in_session": index_in_session,
            "total_in_session": total_in_session,
            "target_page": (index_in_session // safe_limit) + 1,
            "limit": safe_limit,
            "redirected_from": redirected_from,
        }

    def rebuild_fts(self) -> None:
        """如手动修改过字幕或迁移导入数据，可一键重建 FTS5 索引."""
        with self.session() as conn:
            conn.execute("INSERT INTO subtitles_fts(subtitles_fts) VALUES('rebuild');")
