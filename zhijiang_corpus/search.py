"""关键词检索与上下文浏览服务（基于 SQLite FTS5 + 复合过滤索引）."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import json
import threading
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .db import CorpusDB
from .normalizer import build_fuzzy_fts_query
from .session_outline import build_part_segments

# 第三方归档中无法区分具体所属直播间来源的场次标识：
# 无论用户在「直播间」筛选器中选中哪位成员，这些记录都会一并纳入检索结果
UNATTRIBUTED_UP_NAMES: tuple[str, ...] = ("A-SOUL", "未知", "", "unknown")


@dataclass
class SearchQuery:
    q: str = ""
    up_names: Optional[Sequence[str]] = None
    speakers: Optional[Sequence[str]] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    scene_types: Optional[Sequence[str]] = None
    bvid: Optional[str] = None
    page: Optional[int] = None
    start_sec: Optional[float] = None
    end_sec: Optional[float] = None
    include_hidden: bool = False
    fuzzy: bool = True
    speaker_filter: bool = False
    context_lines: int = 0
    clip_pad_before: float = 1.5
    clip_pad_after: float = 1.5
    sort: str = "date_desc"  # date_desc | date_asc | relevance
    limit: int = 20
    offset: int = 0


def build_bilibili_video_url(bvid: str, page: int = 1) -> str:
    """生成规范的 B 站视频播放页链接（带尾部斜杠避免 301 重定向）."""
    if page and int(page) > 1:
        return f"https://www.bilibili.com/video/{bvid}/?p={int(page)}"
    return f"https://www.bilibili.com/video/{bvid}/"


def build_bilibili_jump_url(bvid: str, page: int, start_sec: float) -> str:
    """生成带时间戳的 B 站空降链接.

    细节修正：
      - 带尾部斜杠 /video/{bvid}/ 避免触发 B 站 301 跳转丢失参数；
      - 单 P（page == 1）省略冗余 p=1，降低播放器忽略 t= 参数的概率；
      - t 参数严格取非负整数秒。
    """
    sec = max(0, int(start_sec))
    if page and int(page) > 1:
        return f"https://www.bilibili.com/video/{bvid}/?p={int(page)}&t={sec}"
    return f"https://www.bilibili.com/video/{bvid}/?t={sec}"


def format_sec_hms(sec: float) -> str:
    total = max(0.0, float(sec))
    h = int(total // 3600)
    m = int((total % 3600) // 60)
    s = total % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:05.2f}"
    return f"{m:02d}:{s:05.2f}"


def classify_subtitle_asr(source: str, subtitle_lan: str) -> Dict[str, Any]:
    """判定字幕数据来源（融合精修 / B站官方AI字幕 / Qwen3 v2 精修ASR / 修复前旧版Qwen3 ASR / 旧Whisper ASR）及对应展示文案."""
    src = str(source or "").strip().lower()
    lan = str(subtitle_lan or "").strip().lower()

    if lan.startswith("fused-") or src == "fused_qwen3_official":
        return {
            "is_asr": False,
            "asr_tier": "fused",
            "asr_label": "Qwen3 + 官方融合",
            "asr_engine": "Qwen3-ASR v2 + ai-zh",
            "asr_notice": "",
            "source_label": "源：Qwen3 + 官方融合",
            "source_tip": "本场次由 Qwen3-ASR v2（口语主轨）与 B 站官方 AI 字幕（补漏与中文演唱）互补融合精修而成",
        }
    if lan.startswith("asr-qwen3-v2-"):
        notice = "本场次暂缺 B 站官方字幕，当前由本地 ASR（自动语音识别 · Qwen3 v2 精修版）补录，后续 B 站生成官方字幕后将自动融合升级；如发现少量口语误差，欢迎结合原片核对或点击反馈"
        return {
            "is_asr": True,
            "asr_tier": "new",
            "asr_label": "本地 ASR（Qwen3 v2）",
            "asr_engine": "Qwen3-ASR v2",
            "asr_notice": notice,
            "source_label": "源：本地ASR语音识别（Qwen3 v2）",
            "source_tip": notice,
        }
    if lan.startswith("asr-qwen3") or src == "asr_qwen3":
        notice = "本场次暂缺 B 站官方字幕，由修复前的旧版 Qwen3-ASR 补录（存在漏句、吞尾字与识别偏差缺陷），正在排队用 Qwen3 v2 重录升级，请务必结合原片核对"
        return {
            "is_asr": True,
            "asr_tier": "legacy_qwen3",
            "asr_label": "旧版 ASR（Qwen3 待重录）",
            "asr_engine": "Qwen3-ASR (v1)",
            "asr_notice": notice,
            "source_label": "源：旧版ASR（Qwen3待重录）",
            "source_tip": notice,
        }
    if lan.startswith("asr") or src.startswith("asr"):
        notice = "本场次暂缺 B 站官方字幕，当前由旧版 ASR（自动语音识别）技术补录，识别误差较大，建议结合原片核对"
        return {
            "is_asr": True,
            "asr_tier": "legacy",
            "asr_label": "旧 ASR（Whisper）",
            "asr_engine": "Whisper",
            "asr_notice": notice,
            "source_label": "源：旧ASR语音识别",
            "source_tip": notice,
        }
    return {
        "is_asr": False,
        "asr_tier": "",
        "asr_label": "",
        "asr_engine": "",
        "asr_notice": "",
        "source_label": "源：B站官方AI字幕",
        "source_tip": "本场次字幕来源于 B 站官方自带 AI 字幕",
    }


class SearchService:
    """语料检索核心类，同时被 CLI 和 FastAPI 接口复用."""

    def __init__(self, db: CorpusDB):
        self.db = db
        self._outline_cache_lock = threading.Lock()
        self._outline_cache: OrderedDict[Tuple[Any, ...], Dict[str, Any]] = OrderedDict()
        self._outline_cache_max = 128

    def has_any_hit(self, q: str, *, fuzzy: bool = True, conn: Optional[Any] = None) -> bool:
        """极速探活：判断关键词在可见字幕中是否存在至少 1 条命中（FTS5 LIMIT 1，零全表 COUNT）."""
        fts_expr, _ = build_fuzzy_fts_query(q, fuzzy=fuzzy)
        if not fts_expr:
            return False
        sql = """
            SELECT 1
              FROM subtitles_fts f
              CROSS JOIN subtitles s ON s.id = f.rowid
             WHERE subtitles_fts MATCH ? AND s.is_visible = 1
             LIMIT 1
        """
        if conn is not None:
            return conn.execute(sql, (fts_expr,)).fetchone() is not None
        with self.db.session() as local_conn:
            return local_conn.execute(sql, (fts_expr,)).fetchone() is not None

    def search(self, req: SearchQuery) -> Dict[str, Any]:
        limit = max(1, min(200, int(req.limit)))
        offset = max(0, int(req.offset))
        ctx_n = max(0, min(10, int(req.context_lines)))

        fts_expr, fuzzy_expanded = build_fuzzy_fts_query(req.q, fuzzy=req.fuzzy)
        has_q = bool(req.q and req.q.strip())

        where_clauses: List[str] = []
        params: List[Any] = []

        if not req.include_hidden:
            where_clauses.append("s.is_visible = 1")

        cleaned_ups = (
            [u.strip() for u in req.up_names if u and u.strip()]
            if req.up_names
            else []
        )
        cleaned_speakers = (
            [sp.strip() for sp in req.speakers if sp and sp.strip()]
            if req.speakers
            else []
        )

        # 向后兼容旧版 speaker_filter=True 且未传 speakers 的调用
        legacy_speaker_mode = bool(req.speaker_filter and not cleaned_speakers)
        if legacy_speaker_mode and cleaned_ups:
            cleaned_speakers = list(cleaned_ups)
            cleaned_ups = []

        # 1) 直播间（录播所属频道）过滤：可与「发言人」独立 AND 组合；
        #    无法区分直播间来源的第三方归档（如 A-SOUL）不管选谁都能搜到
        if cleaned_ups:
            effective_ups = list(dict.fromkeys([*cleaned_ups, *UNATTRIBUTED_UP_NAMES]))
            placeholders = ",".join("?" for _ in effective_ups)
            where_clauses.append(f"s.up_name IN ({placeholders})")
            params.extend(effective_ups)

        # 2) 发言人（声纹识别 + 单播默认本人）过滤
        if cleaned_speakers:
            sp_placeholders = ",".join("?" for _ in cleaned_speakers)
            sp_checks = []
            for sp in cleaned_speakers:
                sp_checks.append(
                    "(s.speaker_name = ? OR s.speaker_name LIKE ? OR s.speaker_name LIKE ? OR s.speaker_name LIKE ?)"
                )
                params.extend([sp, f"{sp}+%", f"%+{sp}", f"%+{sp}+%"])
            where_clauses.append(
                f"(({' OR '.join(sp_checks)}) OR (s.speaker_name = '' AND s.scene_type = 'solo' AND s.up_name IN ({sp_placeholders})))"
            )
            params.extend(cleaned_speakers)
        elif req.speaker_filter:
            where_clauses.append("s.speaker_name != '其他/原声'")

        if req.date_from:
            where_clauses.append("s.pub_date >= ?")
            params.append(req.date_from.strip())

        if req.date_to:
            where_clauses.append("s.pub_date <= ?")
            params.append(req.date_to.strip())

        if req.scene_types:
            cleaned_scenes = [sc.strip() for sc in req.scene_types if sc and sc.strip()]
            if cleaned_scenes:
                placeholders = ",".join("?" for _ in cleaned_scenes)
                where_clauses.append(f"s.scene_type IN ({placeholders})")
                params.extend(cleaned_scenes)

        redirected_from: Optional[Dict[str, Any]] = None
        if req.bvid:
            req_bv = req.bvid.strip()
            eff_bv = req_bv
            eff_page: Optional[int] = None
            if not req.include_hidden:
                resolved = self.db.resolve_replaced_bvid(req_bv)
                if resolved and resolved.get("target_bvid"):
                    eff_bv = str(resolved["target_bvid"])
                    eff_page = resolved.get("target_page")
                    redirected_from = {
                        "source_bvid": resolved["source_bvid"],
                        "target_bvid": eff_bv,
                        "target_page": eff_page,
                        "reason": resolved.get("reason", ""),
                    }
            where_clauses.append("s.bvid = ?")
            params.append(eff_bv)
            target_page = eff_page if eff_page is not None else req.page
            if target_page is not None:
                where_clauses.append("s.page = ?")
                params.append(int(target_page))
            if req.start_sec is not None:
                where_clauses.append("s.start_sec >= ?")
                params.append(float(req.start_sec))
            if req.end_sec is not None:
                where_clauses.append("s.start_sec <= ?")
                params.append(float(req.end_sec))

        # 用户输入了纯标点等无法转为 FTS token 的字符串时，回退 LIKE 匹配
        use_fts = bool(fts_expr)
        if has_q and not use_fts:
            where_clauses.append("s.content LIKE ?")
            params.append(f"%{req.q.strip()}%")

        if use_fts:
            # 使用 CROSS JOIN 强制 SQLite 先走 FTS5 倒排索引再按主键回表，
            # 避免过滤 up_name / pub_date 时错误退化为全表扫描 + 循环探查 FTS（实测提速 100 倍以上）
            from_sql = """
                FROM subtitles_fts f
                CROSS JOIN subtitles s ON s.id = f.rowid
                LEFT JOIN videos v ON v.bvid = s.bvid AND v.page = s.page
            """
            where_clauses.insert(0, "subtitles_fts MATCH ?")
            params.insert(0, fts_expr)
            if req.sort == "relevance":
                order_sql = "ORDER BY bm25(subtitles_fts) ASC, s.pub_date DESC, s.start_sec ASC, s.id ASC"
            elif req.sort == "date_asc":
                order_sql = "ORDER BY s.pub_date ASC, s.bvid ASC, s.page ASC, s.start_sec ASC, s.id ASC"
            else:
                order_sql = "ORDER BY s.pub_date DESC, s.bvid DESC, s.page ASC, s.start_sec ASC, s.id ASC"
        else:
            from_sql = """
                FROM subtitles s
                LEFT JOIN videos v ON v.bvid = s.bvid AND v.page = s.page
            """
            if req.sort == "date_asc":
                order_sql = "ORDER BY s.pub_date ASC, s.bvid ASC, s.page ASC, s.start_sec ASC, s.id ASC"
            else:
                order_sql = "ORDER BY s.pub_date DESC, s.bvid DESC, s.page ASC, s.start_sec ASC, s.id ASC"

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

        count_sql = f"SELECT COUNT(*) {from_sql} {where_sql}"
        data_sql = f"""
            SELECT
                s.id,
                s.up_name,
                s.bvid,
                s.page,
                s.pub_date,
                s.start_sec,
                s.end_sec,
                s.content,
                s.scene_type,
                s.speaker_name,
                s.speaker_conf,
                s.is_visible,
                s.source,
                COALESCE(v.subtitle_lan, '') AS subtitle_lan,
                COALESCE(v.title, '') AS title,
                COALESCE(v.part_title, '') AS part_title,
                COALESCE(v.duration_sec, 0) AS video_duration_sec
            {from_sql}
            {where_sql}
            {order_sql}
            LIMIT ? OFFSET ?
        """

        with self.db.session() as conn:
            total = int(conn.execute(count_sql, params).fetchone()[0])
            rows = conn.execute(data_sql, [*params, limit, offset]).fetchall()

            items: List[Dict[str, Any]] = []
            for r in rows:
                start_sec = float(r["start_sec"])
                end_sec = float(r["end_sec"])
                vid_dur = int(r["video_duration_sec"] or 0)
                clip_start = round(max(0.0, start_sec - req.clip_pad_before), 2)
                clip_end = round(end_sec + req.clip_pad_after, 2)
                if vid_dur > 0:
                    clip_end = min(float(vid_dur), clip_end)

                source_str = str(r["source"] or "")
                sub_lan_str = str(r["subtitle_lan"] or "")
                asr_info = classify_subtitle_asr(source_str, sub_lan_str)

                item: Dict[str, Any] = {
                    "id": int(r["id"]),
                    "up_name": r["up_name"],
                    "bvid": r["bvid"],
                    "page": int(r["page"]),
                    "pub_date": r["pub_date"],
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "start_hms": format_sec_hms(start_sec),
                    "end_hms": format_sec_hms(end_sec),
                    "content": r["content"],
                    "scene_type": r["scene_type"],
                    "speaker_name": str(r["speaker_name"] or ""),
                    "speaker_conf": round(float(r["speaker_conf"] or 0.0), 3),
                    "is_visible": int(r["is_visible"]),
                    "source": source_str,
                    "subtitle_lan": sub_lan_str,
                    "is_asr": asr_info["is_asr"],
                    "asr_tier": asr_info["asr_tier"],
                    "asr_label": asr_info["asr_label"],
                    "asr_engine": asr_info["asr_engine"],
                    "asr_notice": asr_info["asr_notice"],
                    "source_label": asr_info["source_label"],
                    "source_tip": asr_info["source_tip"],
                    "title": r["title"],
                    "part_title": r["part_title"],
                    "video_url": build_bilibili_video_url(r["bvid"], int(r["page"])),
                    "jump_url": build_bilibili_jump_url(r["bvid"], int(r["page"]), start_sec),
                    "jump_sec": max(0, int(start_sec)),
                    "clip_hint": {
                        "clip_start_sec": clip_start,
                        "clip_end_sec": clip_end,
                    },
                }

                if ctx_n > 0:
                    before = conn.execute(
                        """
                        SELECT id, start_sec, end_sec, content
                          FROM subtitles
                         WHERE bvid = ? AND page = ? AND start_sec <= ? AND id != ?
                         ORDER BY start_sec DESC, id DESC
                         LIMIT ?
                        """,
                        (r["bvid"], r["page"], start_sec, r["id"], ctx_n),
                    ).fetchall()
                    after = conn.execute(
                        """
                        SELECT id, start_sec, end_sec, content
                          FROM subtitles
                         WHERE bvid = ? AND page = ? AND start_sec >= ? AND id != ?
                         ORDER BY start_sec ASC, id ASC
                         LIMIT ?
                        """,
                        (r["bvid"], r["page"], start_sec, r["id"], ctx_n),
                    ).fetchall()
                    item["context_before"] = [dict(x) for x in reversed(before)]
                    item["context_after"] = [dict(x) for x in after]

                items.append(item)

        return {
            "query": req.q,
            "fts_expr": fts_expr,
            "fuzzy": req.fuzzy,
            "fuzzy_expanded": fuzzy_expanded,
            "filters": {
                "up_names": list(req.up_names) if req.up_names else None,
                "speakers": list(req.speakers) if req.speakers else None,
                "date_from": req.date_from,
                "date_to": req.date_to,
                "scene_types": list(req.scene_types) if req.scene_types else None,
                "bvid": req.bvid,
                "include_hidden": req.include_hidden,
            },
            "pagination": {
                "total": total,
                "limit": limit,
                "offset": offset,
                "page": (offset // limit) + 1 if limit > 0 else 1,
                "total_pages": ((total + limit - 1) // limit) if (total > 0 and limit > 0) else 0,
                "has_more": (offset + len(items)) < total,
            },
            "redirected_from": redirected_from,
            "items": items,
        }

    def list_videos(
        self,
        *,
        up_name: Optional[str] = None,
        scene_type: Optional[str] = None,
        status: Optional[str] = None,
        q: Optional[str] = None,
        include_hidden: bool = False,
        sort: str = "pub_time_desc",
        limit: int = 50,
        offset: int = 0,
    ) -> Dict[str, Any]:
        clauses: List[str] = []
        params: List[Any] = []
        if not include_hidden:
            clauses.append("is_visible = 1")
        if up_name:
            effective_ups = list(dict.fromkeys([up_name.strip(), *UNATTRIBUTED_UP_NAMES]))
            placeholders = ",".join("?" for _ in effective_ups)
            clauses.append(f"up_name IN ({placeholders})")
            params.extend(effective_ups)
        if scene_type:
            clauses.append("scene_type = ?")
            params.append(scene_type.strip())
        if status:
            clauses.append("subtitle_status = ?")
            params.append(status.strip())
        if q and q.strip():
            kw = f"%{q.strip()}%"
            clauses.append("(bvid LIKE ? OR title LIKE ? OR part_title LIKE ?)")
            params.extend([kw, kw, kw])
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        eff_sort = (sort or "pub_time_desc").strip().lower()
        if eff_sort == "created_desc":
            order_sql = "ORDER BY MAX(created_at) OVER (PARTITION BY bvid) DESC, bvid DESC, page ASC"
        elif eff_sort == "updated_desc":
            order_sql = "ORDER BY updated_at DESC, bvid DESC, page ASC"
        else:
            eff_sort = "pub_time_desc"
            order_sql = "ORDER BY pub_date DESC, pub_ts DESC, bvid DESC, page ASC"

        with self.db.session() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) FROM videos {where_sql}", params).fetchone()[0]
            )
            rows = conn.execute(
                f"""
                SELECT bvid, page, up_name, title, part_title, pub_date, pub_ts,
                       duration_sec, subtitle_lan, subtitle_status, line_count,
                       scene_type, scene_confidence, scene_locked, is_visible,
                       voiceprint_status, created_at, updated_at, extra_meta
                  FROM videos
                {where_sql}
                 {order_sql}
                 LIMIT ? OFFSET ?
                """,
                [*params, max(1, min(200, limit)), max(0, offset)],
            ).fetchall()
        out_items: List[Dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            raw_meta = d.pop("extra_meta", None)
            meta: Dict[str, Any] = {}
            if raw_meta:
                try:
                    parsed_m = json.loads(str(raw_meta))
                    if isinstance(parsed_m, dict):
                        meta = parsed_m
                except Exception:
                    meta = {}
            rep_by = meta.get("replaced_by")
            d["replaced_by"] = rep_by if isinstance(rep_by, dict) and rep_by.get("bvid") else None
            replaces = meta.get("replaces")
            d["replaces"] = replaces if isinstance(replaces, list) and replaces else []
            vp_cands = meta.get("voiceprint_candidates")
            d["voiceprint_candidates"] = (
                [str(x) for x in vp_cands if str(x).strip()]
                if isinstance(vp_cands, list) and vp_cands
                else []
            )
            out_items.append(d)
        return {
            "total": total,
            "limit": limit,
            "offset": offset,
            "items": out_items,
        }

    def get_subtitle_window(
        self,
        bvid: str,
        page: int = 1,
        *,
        start_sec: Optional[float] = None,
        end_sec: Optional[float] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """读取指定视频时间窗口内的连续字幕（若原场次已隐藏换源则自动重定向至新场次）."""
        eff_bvid = bvid
        eff_page = int(page)
        redirected_from: Optional[Dict[str, Any]] = None
        resolved = self.db.resolve_replaced_bvid(bvid, eff_page)
        if resolved and resolved.get("target_bvid"):
            eff_bvid = str(resolved["target_bvid"])
            if resolved.get("target_page") is not None:
                eff_page = int(resolved["target_page"])
            redirected_from = {
                "source_bvid": resolved["source_bvid"],
                "source_page": resolved.get("source_page"),
                "target_bvid": eff_bvid,
                "target_page": eff_page,
                "reason": resolved.get("reason", ""),
            }

        clauses = ["bvid = ?", "page = ?"]
        params: List[Any] = [eff_bvid, eff_page]
        if start_sec is not None:
            clauses.append("end_sec >= ?")
            params.append(float(start_sec))
        if end_sec is not None:
            clauses.append("start_sec <= ?")
            params.append(float(end_sec))

        with self.db.session() as conn:
            vid = conn.execute(
                "SELECT bvid, page, up_name, title, part_title, pub_date, duration_sec, scene_type, subtitle_lan "
                "FROM videos WHERE bvid = ? AND page = ?",
                (eff_bvid, eff_page),
            ).fetchone()
            rows = conn.execute(
                f"""
                SELECT id, start_sec, end_sec, content, scene_type, speaker_name, speaker_conf, is_visible
                  FROM subtitles
                 WHERE {' AND '.join(clauses)}
                 ORDER BY start_sec ASC, id ASC
                 LIMIT ?
                """,
                [*params, max(1, min(1000, limit))],
            ).fetchall()

        return {
            "video": dict(vid) if vid else {"bvid": eff_bvid, "page": eff_page},
            "redirected_from": redirected_from,
            "count": len(rows),
            "items": [dict(r) for r in rows],
        }

    def get_session_outline(
        self,
        bvid: str,
        *,
        bucket_sec: int = 600,
        include_hidden: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """生成单场直播的分 P 导航、时间段锚点与分时段话题关键词（不返回原始字幕全文）."""
        req_bv = str(bvid or "").strip()
        if not req_bv:
            return None
        eff_bucket = max(180, min(1800, int(bucket_sec)))
        eff_bv = req_bv
        eff_page: Optional[int] = None
        redirected_from: Optional[Dict[str, Any]] = None

        if not include_hidden:
            resolved = self.db.resolve_replaced_bvid(req_bv)
            if resolved and resolved.get("target_bvid"):
                eff_bv = str(resolved["target_bvid"])
                eff_page = resolved.get("target_page")
                redirected_from = {
                    "source_bvid": resolved["source_bvid"],
                    "target_bvid": eff_bv,
                    "target_page": eff_page,
                    "reason": resolved.get("reason", ""),
                }

        vis_clause = "" if include_hidden else "AND is_visible = 1"
        page_clause = "AND page = ?" if eff_page is not None else ""
        vid_params: List[Any] = [eff_bv]
        if eff_page is not None:
            vid_params.append(int(eff_page))

        with self.db.session() as conn:
            vids = conn.execute(
                f"""
                SELECT bvid, page, up_name, title, part_title, pub_date,
                       duration_sec, subtitle_lan, line_count, scene_type, updated_at
                  FROM videos
                 WHERE bvid = ? {vis_clause} {page_clause}
                 ORDER BY page ASC
                """,
                vid_params,
            ).fetchall()

            if not vids:
                # 兼容仅写入 subtitles 表而无 videos 记录的极端场景
                sub_probe = conn.execute(
                    f"""
                    SELECT DISTINCT page, up_name, pub_date, scene_type
                      FROM subtitles
                     WHERE bvid = ? {vis_clause} {page_clause}
                     ORDER BY page ASC
                    """,
                    vid_params,
                ).fetchall()
                if not sub_probe:
                    return None
                vids_meta = [
                    {
                        "bvid": eff_bv,
                        "page": int(r["page"]),
                        "up_name": r["up_name"],
                        "title": "",
                        "part_title": "",
                        "pub_date": r["pub_date"],
                        "duration_sec": 0,
                        "subtitle_lan": "",
                        "line_count": 0,
                        "scene_type": r["scene_type"],
                        "updated_at": "",
                    }
                    for r in sub_probe
                ]
            else:
                vids_meta = [dict(r) for r in vids]

            updated_marker = "|".join(
                f"{m['page']}:{m['line_count']}:{m.get('updated_at', '')}" for m in vids_meta
            )
            cache_key = (eff_bv, eff_page, eff_bucket, include_hidden, updated_marker)
            with self._outline_cache_lock:
                cached = self._outline_cache.get(cache_key)
                if cached is not None:
                    self._outline_cache.move_to_end(cache_key)
                    if redirected_from is not None:
                        return {**cached, "redirected_from": redirected_from}
                    return dict(cached)

            sub_rows = conn.execute(
                f"""
                SELECT page, start_sec, end_sec, content, speaker_name, source
                  FROM subtitles
                 WHERE bvid = ? {vis_clause} {page_clause}
                 ORDER BY page ASC, start_sec ASC, id ASC
                """,
                vid_params,
            ).fetchall()

        if not sub_rows:
            return None

        rows_by_page: Dict[int, List[Dict[str, Any]]] = {}
        first_source = ""
        for r in sub_rows:
            p_num = int(r["page"])
            if not first_source and r["source"]:
                first_source = str(r["source"])
            rows_by_page.setdefault(p_num, []).append(
                {
                    "start_sec": float(r["start_sec"]),
                    "end_sec": float(r["end_sec"]),
                    "content": str(r["content"] or ""),
                    "speaker_name": str(r["speaker_name"] or ""),
                }
            )

        primary = vids_meta[0]
        asr_info = classify_subtitle_asr(first_source, str(primary.get("subtitle_lan") or ""))

        parts_out: List[Dict[str, Any]] = []
        total_lines = 0
        total_duration = 0
        for m in vids_meta:
            p_num = int(m["page"])
            p_rows = rows_by_page.get(p_num, [])
            if not p_rows:
                continue
            p_dur = int(m.get("duration_sec") or 0)
            max_end = int(max(r["end_sec"] for r in p_rows))
            eff_dur = max(p_dur, max_end)
            segs = build_part_segments(
                p_rows,
                duration_sec=eff_dur,
                bucket_sec=eff_bucket,
                top_k=4,
                host_name=str(m.get("up_name") or ""),
            )
            parts_out.append(
                {
                    "page": p_num,
                    "part_title": str(m.get("part_title") or ""),
                    "duration_sec": eff_dur,
                    "line_count": len(p_rows),
                    "video_url": build_bilibili_video_url(eff_bv, p_num),
                    "segments": segs,
                }
            )
            total_lines += len(p_rows)
            total_duration += eff_dur

        payload: Dict[str, Any] = {
            "bvid": eff_bv,
            "up_name": str(primary.get("up_name") or ""),
            "title": str(primary.get("title") or ""),
            "pub_date": str(primary.get("pub_date") or ""),
            "scene_type": str(primary.get("scene_type") or "unknown"),
            "is_asr": asr_info["is_asr"],
            "asr_tier": asr_info["asr_tier"],
            "source_label": asr_info["source_label"],
            "source_tip": asr_info["source_tip"],
            "bucket_sec": eff_bucket,
            "total_lines": total_lines,
            "total_duration_sec": total_duration,
            "redirected_from": redirected_from,
            "parts": parts_out,
        }

        with self._outline_cache_lock:
            self._outline_cache[cache_key] = payload
            self._outline_cache.move_to_end(cache_key)
            while len(self._outline_cache) > self._outline_cache_max:
                self._outline_cache.popitem(last=False)

        return dict(payload)
