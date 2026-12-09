"""站点轻量访问统计与热搜榜模块（独立 SQLite 文件 site_metrics.db，零锁竞争，隐私友好）.

设计原则：
  - 独立存放于 data/site_metrics.db（与 2GB 主语料库完全隔离，不影响检索与增量热同步）。
  - 仅保存单向截断哈希，绝不存储访客原始 IP。
  - 按北京时间（UTC+8）切分「今日访客 / 今日访问 / 今日热搜」，自动过滤常见爬虫与探活脚本。
  - 热搜榜仅收录「命中字幕 > 0」的有效词，且按「访客哈希 + 日期 + 词条」每日去重，天然防刷屏与乱码注入。
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import parse_qs, urlsplit

from .config import PROJECT_ROOT

_CST = timezone(timedelta(hours=8))
_BOT_UA_RE = re.compile(
    r"(?:bot|spider|crawl|slurp|curl/|wget/|python-httpx|python-requests|"
    r"headless|lighthouse|pingdom|uptimerobot|statuscake|monitor|scrapy|go-http-client|"
    r"censys|zgrab|masscan|nmap|nikto|expanse|paloalto|netcraft|ahrefs|semrush|mj12bot)",
    re.IGNORECASE,
)
# 标准 Nginx combined 日志格式：
# 1.2.3.4 - - [26/Nov/2026:12:34:56 +0000] "GET / HTTP/2.0" 200 1234 "ref" "UA"
_NGINX_LINE_RE = re.compile(
    r'^(?P<ip>\S+)\s+\S+\s+\S+\s+\[(?P<ts>[^\]]+)\]\s+'
    r'"(?P<method>[A-Z]+)\s+(?P<path>\S+)\s+HTTP/[^"]+"\s+'
    r'(?P<status>\d{3})\s+\S+\s+"[^"]*"\s+"(?P<ua>[^"]*)"'
)
_HOT_TERM_MAX_LEN = 16
_HOT_URL_RE = re.compile(r"(?:https?://|www\.|\.(?:com|cn|net|org|top|io|tv)\b)", re.IGNORECASE)
_HOT_BVID_RE = re.compile(r"^(?:bv1[0-9a-z]{9,12}|av\d+)$", re.IGNORECASE)
_HOT_VALID_CHAR_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")
_HOT_ONLY_DIGITS_PUNCT_RE = re.compile(r"^[\d\s\W_]+$")
_HOT_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

_BLOCKLIST_CACHE: Tuple[Optional[str], float, List[str]] = (None, -1.0, [])


def _today_cst() -> str:
    return datetime.now(_CST).strftime("%Y-%m-%d")


def _cst_date_offset(days: int) -> str:
    return (datetime.now(_CST) + timedelta(days=days)).strftime("%Y-%m-%d")


def _now_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _load_hot_blocklist(blocklist_path: Optional[str | Path] = None) -> List[str]:
    """按文件 mtime 轻量缓存热搜屏蔽词表（config/hot_search_blocklist.json），修改后无需重启."""
    global _BLOCKLIST_CACHE
    if blocklist_path is not None:
        path = Path(blocklist_path)
    else:
        env_p = os.getenv("ZJ_HOT_BLOCKLIST_PATH", "").strip()
        path = Path(env_p) if env_p else (PROJECT_ROOT / "config" / "hot_search_blocklist.json")
    path_str = str(path)
    if not path.exists():
        return []
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return []
    if _BLOCKLIST_CACHE[0] == path_str and _BLOCKLIST_CACHE[1] == mtime:
        return _BLOCKLIST_CACHE[2]
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    raw_items = raw.get("blocked", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    cleaned = [str(x).strip().lower() for x in raw_items if str(x).strip()]
    _BLOCKLIST_CACHE = (path_str, mtime, cleaned)
    return cleaned


def normalize_hot_search_term(
    raw_query: str,
    *,
    blocklist: Optional[Iterable[str]] = None,
) -> Optional[Tuple[str, str]]:
    """清洗并校验候选热搜词，返回 (term_key, display_term)；不合规或命中屏蔽词时返回 None."""
    if not raw_query:
        return None
    text = _HOT_CTRL_RE.sub("", str(raw_query))
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) > _HOT_TERM_MAX_LEN:
        return None
    if not _HOT_VALID_CHAR_RE.search(text):
        return None
    if _HOT_ONLY_DIGITS_PUNCT_RE.match(text):
        return None
    if _HOT_URL_RE.search(text):
        return None
    if _HOT_BVID_RE.match(text):
        return None
    # 排除单个纯英文字母（如 "a" / "x"），保留单个汉字（如 "笑" / "晕"）或 >=2 位英文词（如 "AS"）
    if len(text) == 1 and text.isascii():
        return None

    term_key = text.lower()
    blocked_terms = (
        [str(x).strip().lower() for x in blocklist if str(x).strip()]
        if blocklist is not None
        else _load_hot_blocklist()
    )
    for bad in blocked_terms:
        if bad and bad in term_key:
            return None
    return term_key, text


class SiteMetricsDB:
    """轻量独立访客（UV）与访问量（PV）计数器."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000;")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS daily_pv (
                    visit_date TEXT PRIMARY KEY,
                    pv INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS daily_searches (
                    search_date TEXT PRIMARY KEY,
                    searches INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS daily_visitors (
                    visit_date TEXT NOT NULL,
                    visitor_hash TEXT NOT NULL,
                    PRIMARY KEY (visit_date, visitor_hash)
                );
                CREATE TABLE IF NOT EXISTS all_visitors (
                    visitor_hash TEXT PRIMARY KEY,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS daily_search_terms (
                    search_date TEXT NOT NULL,
                    term_key TEXT NOT NULL,
                    display_term TEXT NOT NULL,
                    count INTEGER NOT NULL DEFAULT 0,
                    last_hit_count INTEGER NOT NULL DEFAULT 0,
                    last_searched_at TEXT NOT NULL,
                    PRIMARY KEY (search_date, term_key)
                );
                CREATE INDEX IF NOT EXISTS idx_daily_search_date_count
                    ON daily_search_terms(search_date, count DESC);
                CREATE TABLE IF NOT EXISTS daily_search_dedup (
                    search_date TEXT NOT NULL,
                    term_key TEXT NOT NULL,
                    visitor_hash TEXT NOT NULL,
                    PRIMARY KEY (search_date, term_key, visitor_hash)
                );
                """
            )
            conn.commit()
        finally:
            conn.close()

    @staticmethod
    def _hash_visitor(client_ip: str, user_agent: str) -> str:
        ip = (client_ip or "unknown").strip()
        ua = (user_agent or "").strip()[:120]
        raw = f"zjdb-v1|{ip}|{ua}".encode("utf-8", errors="ignore")
        return hashlib.sha256(raw).hexdigest()[:20]

    @staticmethod
    def is_bot(user_agent: str) -> bool:
        ua = (user_agent or "").strip()
        if not ua:
            return False
        return bool(_BOT_UA_RE.search(ua))

    def _query_summary(self, conn: sqlite3.Connection, today: str) -> Dict[str, int]:
        total_uv = int(conn.execute("SELECT COUNT(*) FROM all_visitors").fetchone()[0] or 0)
        total_pv = int(conn.execute("SELECT COALESCE(SUM(pv), 0) FROM daily_pv").fetchone()[0] or 0)
        today_uv = int(
            conn.execute(
                "SELECT COUNT(*) FROM daily_visitors WHERE visit_date = ?",
                (today,),
            ).fetchone()[0]
            or 0
        )
        row_pv = conn.execute(
            "SELECT pv FROM daily_pv WHERE visit_date = ?",
            (today,),
        ).fetchone()
        today_pv = int(row_pv[0] or 0) if row_pv else 0
        total_searches = int(
            conn.execute("SELECT COALESCE(SUM(searches), 0) FROM daily_searches").fetchone()[0] or 0
        )
        row_s = conn.execute(
            "SELECT searches FROM daily_searches WHERE search_date = ?",
            (today,),
        ).fetchone()
        today_searches = int(row_s[0] or 0) if row_s else 0
        return {
            "total_uv": total_uv,
            "total_pv": total_pv,
            "today_uv": today_uv,
            "today_pv": today_pv,
            "total_searches": total_searches,
            "today_searches": today_searches,
        }

    def get_summary(self) -> Dict[str, int]:
        today = _today_cst()
        conn = self._connect()
        try:
            return self._query_summary(conn, today)
        finally:
            conn.close()

    def record_visit(self, client_ip: str, user_agent: str) -> Dict[str, int]:
        today = _today_cst()
        conn = self._connect()
        try:
            if not self.is_bot(user_agent):
                vhash = self._hash_visitor(client_ip, user_agent)
                now = _now_utc()
                conn.execute(
                    """
                    INSERT INTO daily_pv (visit_date, pv) VALUES (?, 1)
                    ON CONFLICT(visit_date) DO UPDATE SET pv = pv + 1
                    """,
                    (today,),
                )
                conn.execute(
                    "INSERT OR IGNORE INTO daily_visitors (visit_date, visitor_hash) VALUES (?, ?)",
                    (today, vhash),
                )
                conn.execute(
                    """
                    INSERT INTO all_visitors (visitor_hash, first_seen, last_seen)
                    VALUES (?, ?, ?)
                    ON CONFLICT(visitor_hash) DO UPDATE SET last_seen = excluded.last_seen
                    """,
                    (vhash, now, now),
                )
                conn.commit()
            return self._query_summary(conn, today)
        finally:
            conn.close()

    def record_search(
        self,
        raw_query: str,
        client_ip: str,
        user_agent: str,
        *,
        hit_count: int = 0,
        search_date: Optional[str] = None,
        blocklist: Optional[Iterable[str]] = None,
        count_total: bool = True,
    ) -> bool:
        """记录一次真实检索（累加总检索次数，并对命中字幕>0的合规词按访客每日去重计入热搜榜）."""
        if self.is_bot(user_agent):
            return False
        day = search_date or _today_cst()
        norm = normalize_hot_search_term(raw_query, blocklist=blocklist) if int(hit_count or 0) > 0 else None

        if not count_total and norm is None:
            return False

        vhash = self._hash_visitor(client_ip, user_agent)
        now = _now_utc()

        conn = self._connect()
        try:
            if count_total:
                conn.execute(
                    """
                    INSERT INTO daily_searches (search_date, searches) VALUES (?, 1)
                    ON CONFLICT(search_date) DO UPDATE SET searches = searches + 1
                    """,
                    (day,),
                )
            hot_recorded = False
            if norm is not None:
                term_key, display_term = norm
                cur = conn.execute(
                    """
                    INSERT OR IGNORE INTO daily_search_dedup (search_date, term_key, visitor_hash)
                    VALUES (?, ?, ?)
                    """,
                    (day, term_key, vhash),
                )
                if cur.rowcount > 0:
                    conn.execute(
                        """
                        INSERT INTO daily_search_terms (
                            search_date, term_key, display_term, count, last_hit_count, last_searched_at
                        ) VALUES (?, ?, ?, 1, ?, ?)
                        ON CONFLICT(search_date, term_key) DO UPDATE SET
                            count = count + 1,
                            display_term = excluded.display_term,
                            last_hit_count = excluded.last_hit_count,
                            last_searched_at = excluded.last_searched_at
                        """,
                        (day, term_key, display_term, int(hit_count), now),
                    )
                    hot_recorded = True
            conn.commit()
            return hot_recorded
        finally:
            conn.close()

    def get_hot_searches(
        self,
        *,
        period: str = "7d",
        limit: int = 10,
        blocklist: Optional[Iterable[str]] = None,
    ) -> Dict[str, Any]:
        """按周期（today / 7d / all）查询真实热搜排行榜（limit=0 表示返回全部）."""
        eff_period = str(period or "7d").strip().lower()
        if eff_period not in ("today", "7d", "all"):
            eff_period = "7d"
        raw_limit = 10 if limit is None else int(limit)
        unlimited = raw_limit <= 0
        eff_limit = 0 if unlimited else max(1, min(5000, raw_limit))

        today = _today_cst()
        yesterday = _cst_date_offset(-1)
        seven_days_ago = _cst_date_offset(-6)

        where_sql = ""
        params: List[Any] = []
        if eff_period == "today":
            where_sql = "WHERE search_date = ?"
            params.append(today)
        elif eff_period == "7d":
            where_sql = "WHERE search_date >= ?"
            params.append(seven_days_ago)

        blocked_terms = (
            [str(x).strip().lower() for x in blocklist if str(x).strip()]
            if blocklist is not None
            else _load_hot_blocklist()
        )
        limit_sql = ""
        query_params: List[Any] = list(params)
        if not unlimited:
            fetch_cap = eff_limit + max(20, len(blocked_terms) * 2)
            limit_sql = "LIMIT ?"
            query_params.append(fetch_cap)

        conn = self._connect()
        try:
            total_distinct = int(
                conn.execute(
                    f"SELECT COUNT(DISTINCT term_key) FROM daily_search_terms {where_sql}",
                    params,
                ).fetchone()[0]
                or 0
            )
            rows = conn.execute(
                f"""
                SELECT
                    t.term_key,
                    (
                        SELECT d2.display_term
                          FROM daily_search_terms d2
                         WHERE d2.term_key = t.term_key
                         ORDER BY d2.search_date DESC, d2.last_searched_at DESC
                         LIMIT 1
                    ) AS display_term,
                    SUM(t.count) AS total_count,
                    MAX(t.last_hit_count) AS hit_count,
                    MAX(t.last_searched_at) AS last_searched_at,
                    (
                        SELECT MIN(d3.search_date)
                          FROM daily_search_terms d3
                         WHERE d3.term_key = t.term_key
                    ) AS first_date
                  FROM daily_search_terms t
                  {where_sql}
                 GROUP BY t.term_key
                 ORDER BY total_count DESC, last_searched_at DESC
                 {limit_sql}
                """,
                query_params,
            ).fetchall()
        finally:
            conn.close()

        items: List[Dict[str, Any]] = []
        for row in rows:
            term_key = str(row["term_key"] or "")
            display_term = str(row["display_term"] or term_key).strip()
            if not display_term:
                continue
            if any(bad and bad in term_key for bad in blocked_terms):
                continue
            rank = len(items) + 1
            cnt = int(row["total_count"] or 0)
            first_date = str(row["first_date"] or "")
            badge = ""
            if rank <= 3 and cnt >= 2:
                badge = "热"
            elif first_date and first_date >= yesterday:
                badge = "新"
            items.append(
                {
                    "rank": rank,
                    "keyword": display_term,
                    "count": cnt,
                    "hit_count": int(row["hit_count"] or 0),
                    "badge": badge,
                    "last_searched_at": str(row["last_searched_at"] or ""),
                }
            )
            if not unlimited and len(items) >= eff_limit:
                break

        return {
            "period": eff_period,
            "limit": eff_limit,
            "total_terms": len(items) if unlimited else max(total_distinct, len(items)),
            "updated_at": _now_utc(),
            "items": items,
        }

    def import_nginx_access_logs(
        self,
        log_dir: str | Path = "/var/log/nginx",
        log_files: Optional[Iterable[str | Path]] = None,
        *,
        search_hit_checker: Optional[Callable[[str], int]] = None,
        blocklist: Optional[Iterable[str]] = None,
        rebuild_visitors: bool = False,
    ) -> Dict[str, Any]:
        """幂等解析 Nginx access.log* 中的真实首页访问记录与热搜检索记录，补回上线以来的历史 UV/PV 与热搜榜.

        防扫描器净化：仅将实际执行过前端 JS（调用过任意 /api/v1/* 接口）的访客计入 UV/PV，
        自动剔除伪装成 Chrome/Safari UA 仅裸扫 GET / 的公网扫描器。
        """
        files: List[Path] = []
        if log_files is not None:
            files = [Path(p) for p in log_files if Path(p).exists()]
        else:
            base = Path(log_dir)
            if base.exists():
                files = sorted(
                    p
                    for p in base.iterdir()
                    if p.is_file() and p.name.startswith("access.log")
                )

        # 记录所有请求过 /api/v1/* 的真实浏览器访客哈希，用来甄别裸扫 GET / 的伪装浏览器扫描器
        js_verified_visitors: set[str] = set()
        root_events: List[Tuple[str, str, str]] = []  # (day, ts_utc, vhash)
        track_events: List[Tuple[str, str, str]] = []  # (day, ts_utc, vhash)
        # 热搜回灌聚合：(day, term_key) -> set(visitor_hash)，以及 display_term / last_ts
        daily_search_totals: Dict[str, int] = {}
        daily_search_visitors: Dict[Tuple[str, str], set[str]] = {}
        search_meta: Dict[Tuple[str, str], Tuple[str, str]] = {}
        term_display_latest: Dict[str, str] = {}
        lines_scanned = 0
        search_hits_matched = 0

        for fp in files:
            try:
                if fp.suffix == ".gz":
                    fh = gzip.open(fp, "rt", encoding="utf-8", errors="replace")
                else:
                    fh = fp.open("r", encoding="utf-8", errors="replace")
            except OSError:
                continue
            with fh:
                for line in fh:
                    lines_scanned += 1
                    m = _NGINX_LINE_RE.match(line)
                    if not m:
                        continue
                    if m.group("method") != "GET":
                        continue
                    status = int(m.group("status"))
                    if status not in (200, 304):
                        continue
                    raw_path = m.group("path")
                    split_url = urlsplit(raw_path)
                    path_only = split_url.path
                    is_api = path_only.startswith("/api/v1/")
                    if path_only != "/" and not is_api:
                        continue
                    ua = m.group("ua")
                    if not ua or ua == "-" or self.is_bot(ua):
                        continue
                    try:
                        dt = datetime.strptime(m.group("ts"), "%d/%b/%Y:%H:%M:%S %z")
                    except ValueError:
                        continue
                    dt_cst = dt.astimezone(_CST)
                    day = dt_cst.strftime("%Y-%m-%d")
                    ts_utc = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    vhash = self._hash_visitor(m.group("ip"), ua)

                    if is_api:
                        js_verified_visitors.add(vhash)

                    if path_only == "/":
                        root_events.append((day, ts_utc, vhash))
                    elif path_only == "/api/v1/stats" and split_url.query:
                        qs = parse_qs(split_url.query, keep_blank_values=False)
                        if (qs.get("track") or [""])[0].strip().lower() in ("1", "true", "yes"):
                            track_events.append((day, ts_utc, vhash))
                    elif path_only == "/api/v1/search" and status == 200 and split_url.query:
                        qs = parse_qs(split_url.query, keep_blank_values=False)
                        off_vals = qs.get("offset")
                        if off_vals and str(off_vals[0]).strip() not in ("", "0"):
                            continue
                        q_vals = qs.get("q")
                        bvid_vals = qs.get("bvid")
                        has_query_param = bool(
                            (q_vals and str(q_vals[0]).strip())
                            or (bvid_vals and str(bvid_vals[0]).strip())
                        )
                        if not has_query_param:
                            continue
                        daily_search_totals[day] = daily_search_totals.get(day, 0) + 1
                        if not q_vals:
                            continue
                        norm = normalize_hot_search_term(q_vals[0], blocklist=blocklist)
                        if norm is None:
                            continue
                        term_key, display_term = norm
                        key = (day, term_key)
                        vset = daily_search_visitors.setdefault(key, set())
                        if vhash not in vset:
                            vset.add(vhash)
                            search_hits_matched += 1
                        prev_meta = search_meta.get(key)
                        if prev_meta is None or ts_utc >= prev_meta[1]:
                            search_meta[key] = (display_term, ts_utc)
                        term_display_latest[term_key] = display_term

        # 仅保留真正执行过 JS（调用过 /api/v1/*）的真实访客事件，彻底排除裸扫 GET / 的伪装扫描器
        daily_root_pv: Dict[str, int] = {}
        daily_track_pv: Dict[str, int] = {}
        daily_uv_sets: Dict[str, set[str]] = {}
        visitor_seen: Dict[str, Tuple[str, str]] = {}
        scanners_filtered = 0

        for day, ts_utc, vhash in root_events:
            if vhash not in js_verified_visitors:
                scanners_filtered += 1
                continue
            daily_root_pv[day] = daily_root_pv.get(day, 0) + 1
            daily_uv_sets.setdefault(day, set()).add(vhash)
            prev = visitor_seen.get(vhash)
            visitor_seen[vhash] = (ts_utc, ts_utc) if prev is None else (min(prev[0], ts_utc), max(prev[1], ts_utc))

        for day, ts_utc, vhash in track_events:
            daily_track_pv[day] = daily_track_pv.get(day, 0) + 1
            daily_uv_sets.setdefault(day, set()).add(vhash)
            prev = visitor_seen.get(vhash)
            visitor_seen[vhash] = (ts_utc, ts_utc) if prev is None else (min(prev[0], ts_utc), max(prev[1], ts_utc))

        all_days = set(daily_root_pv.keys()) | set(daily_track_pv.keys())
        daily_pv_counts: Dict[str, int] = {
            day: max(daily_root_pv.get(day, 0), daily_track_pv.get(day, 0))
            for day in all_days
        }
        hits_matched = sum(daily_pv_counts.values())

        # 如提供字幕库命中校验回调，按唯一词条缓存校验，仅回灌实际命中字幕 > 0 的有效热词
        valid_term_hits: Dict[str, int] = {}
        if search_hit_checker is not None:
            for tk, disp in term_display_latest.items():
                try:
                    hc = int(search_hit_checker(disp) or 0)
                except Exception:
                    hc = 0
                if hc > 0:
                    valid_term_hits[tk] = hc
        else:
            for tk in term_display_latest:
                valid_term_hits[tk] = 1

        today = _today_cst()
        hot_terms_imported = 0
        conn = self._connect()
        try:
            if rebuild_visitors:
                conn.execute("DELETE FROM daily_pv")
                conn.execute("DELETE FROM daily_visitors")
                conn.execute("DELETE FROM all_visitors")
            for day, pv in daily_pv_counts.items():
                # 幂等写入：保留已有计数与 Nginx 日志计数中的较大值，重复回灌绝不虚增
                conn.execute(
                    """
                    INSERT INTO daily_pv (visit_date, pv) VALUES (?, ?)
                    ON CONFLICT(visit_date) DO UPDATE SET pv = MAX(pv, excluded.pv)
                    """,
                    (day, pv),
                )
            for day, scnt in daily_search_totals.items():
                conn.execute(
                    """
                    INSERT INTO daily_searches (search_date, searches) VALUES (?, ?)
                    ON CONFLICT(search_date) DO UPDATE SET searches = MAX(searches, excluded.searches)
                    """,
                    (day, scnt),
                )
            for day, hashes in daily_uv_sets.items():
                conn.executemany(
                    "INSERT OR IGNORE INTO daily_visitors (visit_date, visitor_hash) VALUES (?, ?)",
                    [(day, h) for h in hashes],
                )
            conn.executemany(
                """
                INSERT INTO all_visitors (visitor_hash, first_seen, last_seen)
                VALUES (?, ?, ?)
                ON CONFLICT(visitor_hash) DO UPDATE SET
                    first_seen = MIN(first_seen, excluded.first_seen),
                    last_seen = MAX(last_seen, excluded.last_seen)
                """,
                [(h, fs, ls) for h, (fs, ls) in visitor_seen.items()],
            )

            valid_terms_seen: set[str] = set()
            for (day, term_key), vhashes in daily_search_visitors.items():
                hit_cnt = valid_term_hits.get(term_key, 0)
                if hit_cnt <= 0:
                    continue
                valid_terms_seen.add(term_key)
                disp, last_ts = search_meta[(day, term_key)]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO daily_search_dedup (search_date, term_key, visitor_hash)
                    VALUES (?, ?, ?)
                    """,
                    [(day, term_key, vh) for vh in vhashes],
                )
                # 幂等同步当日实际去重人数，重复回灌不会翻倍
                actual_cnt = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM daily_search_dedup WHERE search_date = ? AND term_key = ?",
                        (day, term_key),
                    ).fetchone()[0]
                    or len(vhashes)
                )
                conn.execute(
                    """
                    INSERT INTO daily_search_terms (
                        search_date, term_key, display_term, count, last_hit_count, last_searched_at
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(search_date, term_key) DO UPDATE SET
                        count = MAX(count, excluded.count),
                        display_term = excluded.display_term,
                        last_hit_count = MAX(last_hit_count, excluded.last_hit_count),
                        last_searched_at = MAX(last_searched_at, excluded.last_searched_at)
                    """,
                    (day, term_key, disp, actual_cnt, hit_cnt, last_ts),
                )
            hot_terms_imported = len(valid_terms_seen)
            conn.commit()
            summary = self._query_summary(conn, today)
        finally:
            conn.close()

        return {
            "files_scanned": [str(f) for f in files],
            "lines_scanned": lines_scanned,
            "hits_matched": hits_matched,
            "scanners_filtered": scanners_filtered,
            "search_hits_matched": search_hits_matched,
            "hot_terms_imported": hot_terms_imported,
            "days_found": sorted(daily_pv_counts.keys()),
            "visitors": summary,
        }
