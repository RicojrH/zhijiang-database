"""公网反爬虫与防刷防护模块（零外部依赖，纯标准库 + Starlette/FastAPI）.

防护层级：
  1. 分接口双窗口滑动限流（每分钟突发限制 + 每小时总量配额），防止高并发压垮 SQLite 与慢速挂机扒库；
  2. 连续违规自动升级冷却（Strike -> 临时封禁），提高脚本硬撞成本；
  3. 数据接口（/api/v1/search、/api/v1/videos*）自动化抓取/爬虫 UA 与空 UA 拦截；
  4. 公网接口参数边界收紧配置（检索深分页上限、禁止全库无条件空遍历、字幕上下文时间窗口限制）；
  5. 自动附加 X-Robots-Tag / X-Content-Type-Options 安全头与 robots.txt。
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import math
import os
import re
import secrets
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Deque, Dict, Iterable, Optional, Tuple
from urllib.parse import parse_qs

from fastapi import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# 数据接口拒绝的明显自动化抓取 / 爬虫 / 扫描器 UA（不误伤正常浏览器、微信/QQ内置浏览器与 TestClient）
_SCRAPER_UA_RE = re.compile(
    r"(?:"
    r"scrapy|python-requests|python-urllib|python-httpx|aiohttp|pycurl|"
    r"curl/|wget/|go-http-client|java/|okhttp|apache-httpclient|httpclient|"
    r"powershell|windowspowershell|"
    r"node-fetch|axios/|undici|got/|superagent|libwww-perl|lwp-trivial|guzzle|php/|"
    r"headlesschrome|phantomjs|selenium|playwright|puppeteer|webdriver|"
    r"gptbot|claudebot|claude-web|anthropic-ai|ccbot|bytespider|amazonbot|petalbot|"
    r"google-extended|applebot-extended|diffbot|omgili|facebookexternalhit|"
    r"semrush|ahrefs|mj12bot|dotbot|barkrowler|blexbot|dataforseobot|"
    r"zgrab|masscan|nmap|nikto|sqlmap|censys|expanse|nuclei|ffuf|gobuster|dirbuster"
    r")",
    re.IGNORECASE,
)

# 极简伪造浏览器 UA（如孤零零一个 "Mozilla/5.0"，真实浏览器必带平台/内核信息）
_BARE_MOZILLA_UA_RE = re.compile(r"^Mozilla/[45]\.0$", re.IGNORECASE)

_LOCALHOST_IPS = frozenset({"127.0.0.1", "::1", "localhost"})

ROBOTS_TXT_CONTENT = (
    "User-agent: *\n"
    "Allow: /\n"
    "Disallow: /api/\n"
    "Disallow: /debug\n"
    "Disallow: /ui\n"
    "Disallow: /docs\n"
    "Disallow: /redoc\n"
    "Disallow: /openapi.json\n"
    "Sitemap: https://zjdb.mprlzy.top/sitemap.xml\n"
    "\n"
    "User-agent: GPTBot\n"
    "Disallow: /\n"
    "\n"
    "User-agent: ClaudeBot\n"
    "Disallow: /\n"
    "\n"
    "User-agent: CCBot\n"
    "Disallow: /\n"
    "\n"
    "User-agent: Bytespider\n"
    "Disallow: /\n"
    "\n"
    "User-agent: Google-Extended\n"
    "Disallow: /\n"
    "\n"
    "User-agent: Amazonbot\n"
    "Disallow: /\n"
    "\n"
    "User-agent: Applebot-Extended\n"
    "Disallow: /\n"
)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, int(raw.strip()))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 1.0) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(minimum, float(raw.strip()))
    except ValueError:
        return default


@dataclass(frozen=True)
class RateQuota:
    per_minute: int
    per_hour: int
    per_day: int = 0  # 0 表示不额外限制 24 小时总量


def _parse_ip(raw: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    text = str(raw or "").strip()
    if text.startswith("[") and "]" in text:
        text = text[1 : text.index("]")]
    elif text.count(":") == 1 and "." in text:
        text = text.rsplit(":", 1)[0]
    try:
        ip = ipaddress.ip_address(text)
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped
    return ip


def _parse_trusted_proxies(raw: str) -> Tuple[ipaddress._BaseNetwork, ...]:
    nets = []
    for token in str(raw or "").split(","):
        token = token.strip()
        if not token:
            continue
        try:
            nets.append(ipaddress.ip_network(token, strict=False))
        except ValueError:
            continue
    return tuple(nets)


_DEFAULT_TRUSTED_PROXIES = _parse_trusted_proxies("127.0.0.1/32,::1/128")


@dataclass(frozen=True)
class AntiScrapeConfig:
    enabled: bool = True
    allow_localhost: bool = True
    block_scraper_ua: bool = True
    disable_public_videos: bool = True
    require_session_token: bool = True
    session_token_ttl_seconds: int = 43200
    trust_cf_header: bool = False
    trusted_proxy_cidrs: Tuple[ipaddress._BaseNetwork, ...] = field(
        default_factory=lambda: _DEFAULT_TRUSTED_PROXIES
    )
    require_search_filter: bool = True
    max_search_limit: int = 100
    max_search_offset: int = 0  # 0 表示关键词检索不截断早期年份，改由深分页配额与日拉取行数限流防扒库
    max_session_offset: int = 0  # 0 表示查本场不截断
    max_date_only_offset: int = 1000  # 无关键词、无 BV 号的纯日期浏览最多翻前 1000 条，堵死 date_from=2000-01-01 拖全库
    max_search_context_lines: int = 0  # 公网 /search 关闭附带 context_lines（前端按需调 /subtitles），防止 21 倍数据放大
    deep_offset_threshold: int = 1000
    max_items_per_day: int = 25000  # 单 IP 24 小时最多拉取 2.5 万条字幕（约占全库 0.4%，正常重度用户绰绰有余）
    max_videos_limit: int = 50
    max_videos_offset: int = 200
    require_subtitle_window: bool = True
    max_subtitle_window_limit: int = 60
    max_subtitle_window_sec: float = 180.0
    search_quota: RateQuota = RateQuota(per_minute=40, per_hour=400, per_day=1200)
    deep_search_quota: RateQuota = RateQuota(per_minute=15, per_hour=120, per_day=300)
    subtitles_quota: RateQuota = RateQuota(per_minute=40, per_hour=300, per_day=800)
    videos_quota: RateQuota = RateQuota(per_minute=10, per_hour=60, per_day=150)
    general_quota: RateQuota = RateQuota(per_minute=180, per_hour=3000, per_day=10000)
    strike_threshold: int = 5
    strike_window_seconds: int = 600
    ban_seconds: int = 300  # 首次封禁 5 分钟，24 小时内重复违规阶梯升级（5m -> 15m -> 30m -> 2h）
    max_ban_seconds: int = 86400
    max_tracked_keys: int = 20000

    @classmethod
    def from_env(
        cls,
        *,
        default_enabled: bool,
        enabled_override: Optional[bool] = None,
    ) -> "AntiScrapeConfig":
        enabled = (
            bool(enabled_override)
            if enabled_override is not None
            else _env_bool("ZJ_ANTI_SCRAPE", default_enabled)
        )
        raw_proxies = os.getenv(
            "ZJ_TRUSTED_PROXY_CIDRS",
            os.getenv("ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS", "127.0.0.1/32,::1/128"),
        )
        trusted_proxies = _parse_trusted_proxies(raw_proxies) or _DEFAULT_TRUSTED_PROXIES
        return cls(
            enabled=enabled,
            allow_localhost=_env_bool("ZJ_ANTI_SCRAPE_ALLOW_LOCALHOST", True),
            block_scraper_ua=_env_bool("ZJ_BLOCK_SCRAPER_UA", True),
            disable_public_videos=_env_bool("ZJ_DISABLE_PUBLIC_VIDEOS", True),
            require_session_token=_env_bool("ZJ_REQUIRE_SESSION_TOKEN", True),
            session_token_ttl_seconds=_env_int("ZJ_SESSION_TOKEN_TTL", 43200, minimum=300),
            trust_cf_header=_env_bool("ZJ_TRUST_CF_HEADER", False),
            trusted_proxy_cidrs=trusted_proxies,
            require_search_filter=_env_bool("ZJ_REQUIRE_SEARCH_FILTER", True),
            max_search_limit=_env_int("ZJ_MAX_SEARCH_LIMIT", 100, minimum=1),
            max_search_offset=_env_int("ZJ_MAX_SEARCH_OFFSET", 0, minimum=0),
            max_session_offset=_env_int("ZJ_MAX_SESSION_OFFSET", 0, minimum=0),
            max_date_only_offset=_env_int("ZJ_MAX_DATE_ONLY_OFFSET", 1000, minimum=0),
            max_search_context_lines=_env_int("ZJ_MAX_SEARCH_CONTEXT_LINES", 0, minimum=0),
            deep_offset_threshold=_env_int("ZJ_DEEP_OFFSET_THRESHOLD", 1000, minimum=100),
            max_items_per_day=_env_int("ZJ_MAX_ITEMS_PER_DAY", 25000, minimum=0),
            max_videos_limit=_env_int("ZJ_MAX_VIDEOS_LIMIT", 50, minimum=1),
            max_videos_offset=_env_int("ZJ_MAX_VIDEOS_OFFSET", 200, minimum=0),
            require_subtitle_window=_env_bool("ZJ_REQUIRE_SUBTITLE_WINDOW", True),
            max_subtitle_window_limit=_env_int("ZJ_MAX_SUBTITLE_WINDOW_LIMIT", 60, minimum=1),
            max_subtitle_window_sec=_env_float("ZJ_MAX_SUBTITLE_WINDOW_SEC", 180.0, minimum=10.0),
            search_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_SEARCH_PER_MIN", 40, minimum=1),
                per_hour=_env_int("ZJ_RL_SEARCH_PER_HOUR", 400, minimum=1),
                per_day=_env_int("ZJ_RL_SEARCH_PER_DAY", 1200, minimum=0),
            ),
            deep_search_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_DEEP_SEARCH_PER_MIN", 15, minimum=1),
                per_hour=_env_int("ZJ_RL_DEEP_SEARCH_PER_HOUR", 120, minimum=1),
                per_day=_env_int("ZJ_RL_DEEP_SEARCH_PER_DAY", 300, minimum=0),
            ),
            subtitles_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_SUBTITLES_PER_MIN", 40, minimum=1),
                per_hour=_env_int("ZJ_RL_SUBTITLES_PER_HOUR", 300, minimum=1),
                per_day=_env_int("ZJ_RL_SUBTITLES_PER_DAY", 800, minimum=0),
            ),
            videos_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_VIDEOS_PER_MIN", 10, minimum=1),
                per_hour=_env_int("ZJ_RL_VIDEOS_PER_HOUR", 60, minimum=1),
                per_day=_env_int("ZJ_RL_VIDEOS_PER_DAY", 150, minimum=0),
            ),
            general_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_GENERAL_PER_MIN", 180, minimum=1),
                per_hour=_env_int("ZJ_RL_GENERAL_PER_HOUR", 3000, minimum=1),
                per_day=_env_int("ZJ_RL_GENERAL_PER_DAY", 10000, minimum=0),
            ),
            strike_threshold=_env_int("ZJ_RL_STRIKE_THRESHOLD", 5, minimum=1),
            strike_window_seconds=_env_int("ZJ_RL_STRIKE_WINDOW_SEC", 600, minimum=60),
            ban_seconds=_env_int("ZJ_RL_BAN_SECONDS", 300, minimum=10),
            max_ban_seconds=_env_int("ZJ_RL_MAX_BAN_SECONDS", 86400, minimum=60),
        )

    def quota_for_bucket(self, bucket: str) -> RateQuota:
        if bucket == "search":
            return self.search_quota
        if bucket == "deep_search":
            return self.deep_search_quota
        if bucket == "subtitles":
            return self.subtitles_quota
        if bucket == "videos":
            return self.videos_quota
        return self.general_quota


def _is_trusted_proxy_ip(
    ip: ipaddress.IPv4Address | ipaddress.IPv6Address,
    trusted_proxies: Iterable[ipaddress._BaseNetwork],
) -> bool:
    return any(ip in net for net in trusted_proxies)


def extract_ip_from_headers(
    headers: Dict[str, str],
    client_host: Optional[str] = None,
    *,
    trusted_proxies: Optional[Iterable[ipaddress._BaseNetwork]] = None,
    trust_cf_header: bool = False,
) -> str:
    """防伪造的客户端 IP 提取：仅在连接来自可信反代时解析转发头，且 XFF 从右向左取真实访客 IP."""
    networks = tuple(trusted_proxies) if trusted_proxies is not None else _DEFAULT_TRUSTED_PROXIES
    raw_peer = (client_host or "").strip()

    # 仅允许可信代理（如本机 Caddy/Nginx，或单测环境 testclient）透传转发头；
    # 直连公网时恶意伪造 X-Forwarded-For / CF-Connecting-IP 一律忽略。
    is_test_peer = raw_peer == "testclient"
    peer_ip = _parse_ip(raw_peer) if raw_peer and not is_test_peer else None
    peer_trusted = is_test_peer or (
        peer_ip is not None and _is_trusted_proxy_ip(peer_ip, networks)
    )

    if peer_trusted:
        if trust_cf_header:
            cf_ip = _parse_ip(headers.get("cf-connecting-ip", ""))
            if cf_ip is not None:
                return str(cf_ip)

        xff = headers.get("x-forwarded-for", "").strip()
        if xff:
            parsed_chain = [
                ip for part in xff.split(",") if (ip := _parse_ip(part)) is not None
            ]
            if parsed_chain:
                # 从右向左寻找第一个非可信代理 IP（即反代追加的真实对端，不受最左侧伪造头影响）
                for candidate in reversed(parsed_chain):
                    if not _is_trusted_proxy_ip(candidate, networks):
                        return str(candidate)
                return str(parsed_chain[-1])

        xri = _parse_ip(headers.get("x-real-ip", ""))
        if xri is not None:
            return str(xri)

    if peer_ip is not None:
        return str(peer_ip)
    if raw_peer:
        return raw_peer
    return "unknown"


def extract_client_ip(
    request: Request,
    *,
    config: Optional[AntiScrapeConfig] = None,
) -> str:
    headers = {k.lower(): v for k, v in request.headers.items()}
    host = request.client.host if request.client else None
    if config is not None:
        return extract_ip_from_headers(
            headers,
            host,
            trusted_proxies=config.trusted_proxy_cidrs,
            trust_cf_header=config.trust_cf_header,
        )
    return extract_ip_from_headers(headers, host)


def is_scraper_user_agent(user_agent: str) -> bool:
    """判断是否为数据接口需要拦截的自动化抓取工具 / 爬虫 / 极简假 UA / 空 UA."""
    ua = (user_agent or "").strip()
    if not ua:
        return True
    if _BARE_MOZILLA_UA_RE.match(ua):
        return True
    return bool(_SCRAPER_UA_RE.search(ua))


def classify_api_bucket(path: str) -> Optional[str]:
    """将 /api/v1/* 请求映射到限流分组；放行健康检查与非公开接口."""
    if not path.startswith("/api/v1/"):
        return None
    if path.startswith("/api/v1/admin/"):
        return None
    if path == "/api/v1/health":
        return None
    if path == "/api/v1/search":
        return "search"
    if path.startswith("/api/v1/videos/") and (
        path.endswith("/subtitles") or path.endswith("/outline")
    ):
        return "subtitles"
    if path == "/api/v1/videos" or path.startswith("/api/v1/videos/"):
        return "videos"
    return "general"


@dataclass(frozen=True)
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after: int
    banned: bool = False


class SlidingWindowLimiter:
    """线程安全的三窗口滑动限流器（分钟突发 + 小时总量 + 24小时总量 + 日拉取行数预算 + 阶梯惩罚封禁）."""

    def __init__(
        self,
        config: AntiScrapeConfig,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._clock = clock
        self._lock = threading.Lock()
        self._hits: Dict[Tuple[str, str], Deque[float]] = {}
        self._strikes: Dict[str, Deque[float]] = {}
        self._bans: Dict[str, float] = {}
        self._ban_offenses: Dict[str, Deque[float]] = {}
        self._item_rows: Dict[str, Deque[Tuple[float, int]]] = {}
        self._item_totals: Dict[str, int] = {}
        self._last_gc: float = clock()

    def _gc_locked(self, now: float) -> None:
        if now - self._last_gc < 120.0 and len(self._hits) <= self.config.max_tracked_keys:
            return
        self._last_gc = now
        day_cutoff = now - 86400.0
        for key in list(self._hits.keys()):
            dq = self._hits[key]
            while dq and dq[0] <= day_cutoff:
                dq.popleft()
            if not dq:
                del self._hits[key]

        strike_cutoff = now - float(self.config.strike_window_seconds)
        for ip in list(self._strikes.keys()):
            dq = self._strikes[ip]
            while dq and dq[0] <= strike_cutoff:
                dq.popleft()
            if not dq:
                del self._strikes[ip]

        for ip in list(self._bans.keys()):
            if self._bans[ip] <= now:
                del self._bans[ip]

        for ip in list(self._ban_offenses.keys()):
            dq = self._ban_offenses[ip]
            while dq and dq[0] <= day_cutoff:
                dq.popleft()
            if not dq:
                del self._ban_offenses[ip]

        for ip in list(self._item_rows.keys()):
            dq = self._item_rows[ip]
            removed = 0
            while dq and dq[0][0] <= day_cutoff:
                _, cnt = dq.popleft()
                removed += cnt
            if removed:
                self._item_totals[ip] = max(0, self._item_totals.get(ip, 0) - removed)
            if not dq:
                del self._item_rows[ip]
                self._item_totals.pop(ip, None)

        # 极端随机 IP 泛洪时的兜底保护，避免内存无限增长
        overflow = len(self._hits) - self.config.max_tracked_keys
        if overflow > 0:
            for key in list(self._hits.keys())[: overflow + 512]:
                self._hits.pop(key, None)

    def _record_strike_locked(self, ip: str, now: float) -> Tuple[bool, int]:
        dq = self._strikes.setdefault(ip, deque())
        cutoff = now - float(self.config.strike_window_seconds)
        while dq and dq[0] <= cutoff:
            dq.popleft()
        dq.append(now)
        if len(dq) >= self.config.strike_threshold:
            off = self._ban_offenses.setdefault(ip, deque())
            day_cutoff = now - 86400.0
            while off and off[0] <= day_cutoff:
                off.popleft()
            off.append(now)
            # 阶梯升级封禁时长：第 1 次 1x，第 2 次 3x，第 3 次 6x，第 4 次+ 12x（上限 max_ban_seconds）
            multipliers = (1, 3, 6, 12)
            mult = multipliers[min(len(off) - 1, len(multipliers) - 1)]
            duration = min(self.config.max_ban_seconds, self.config.ban_seconds * mult)
            self._bans[ip] = now + float(duration)
            dq.clear()
            return True, duration
        return False, 0

    def record_items(self, ip: str, count: int) -> None:
        """记录单 IP 在数据接口中已拉取的字幕条数（用于 24 小时行数预算防拖库）."""
        if count <= 0 or self.config.max_items_per_day <= 0:
            return
        if self.config.allow_localhost and ip in _LOCALHOST_IPS:
            return
        now = self._clock()
        with self._lock:
            self._gc_locked(now)
            dq = self._item_rows.setdefault(ip, deque())
            day_cutoff = now - 86400.0
            removed = 0
            while dq and dq[0][0] <= day_cutoff:
                _, old_cnt = dq.popleft()
                removed += old_cnt
            dq.append((now, count))
            self._item_totals[ip] = max(0, self._item_totals.get(ip, 0) - removed) + count

    def check_item_budget(self, ip: str) -> Optional[int]:
        """若该 IP 在 24 小时内已达拉取字幕行数上限，返回需等待的秒数；否则返回 None."""
        limit = self.config.max_items_per_day
        if limit <= 0:
            return None
        now = self._clock()
        with self._lock:
            dq = self._item_rows.get(ip)
            if not dq:
                return None
            day_cutoff = now - 86400.0
            removed = 0
            while dq and dq[0][0] <= day_cutoff:
                _, old_cnt = dq.popleft()
                removed += old_cnt
            if removed:
                self._item_totals[ip] = max(0, self._item_totals.get(ip, 0) - removed)
            total = self._item_totals.get(ip, 0)
            if total >= limit and dq:
                return max(60, int(math.ceil(86400.0 - (now - dq[0][0]))))
            return None

    def check(self, ip: str, bucket: str) -> RateLimitDecision:
        quota = self.config.quota_for_bucket(bucket)
        now = self._clock()
        with self._lock:
            self._gc_locked(now)

            ban_until = self._bans.get(ip, 0.0)
            if ban_until > now:
                retry_after = max(1, int(math.ceil(ban_until - now)))
                return RateLimitDecision(
                    allowed=False,
                    limit=quota.per_minute,
                    remaining=0,
                    retry_after=retry_after,
                    banned=True,
                )
            if ban_until:
                self._bans.pop(ip, None)

            key = (ip, bucket)
            dq = self._hits.setdefault(key, deque())
            window_cutoff = now - (86400.0 if quota.per_day > 0 else 3600.0)
            while dq and dq[0] <= window_cutoff:
                dq.popleft()

            min_cutoff = now - 60.0
            hour_cutoff = now - 3600.0
            hits_in_day = len(dq)
            hits_in_hour = 0
            oldest_in_hour = now
            hits_in_min = 0
            oldest_in_min = now
            for ts in reversed(dq):
                if ts > hour_cutoff:
                    hits_in_hour += 1
                    oldest_in_hour = ts
                    if ts > min_cutoff:
                        hits_in_min += 1
                        oldest_in_min = ts
                else:
                    break

            if hits_in_min >= quota.per_minute:
                banned, ban_dur = self._record_strike_locked(ip, now)
                retry_after = (
                    ban_dur
                    if banned
                    else max(1, int(math.ceil(60.0 - (now - oldest_in_min))))
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=quota.per_minute,
                    remaining=0,
                    retry_after=retry_after,
                    banned=banned,
                )

            if hits_in_hour >= quota.per_hour:
                banned, ban_dur = self._record_strike_locked(ip, now)
                retry_after = (
                    ban_dur
                    if banned
                    else max(1, int(math.ceil(3600.0 - (now - oldest_in_hour))))
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=quota.per_hour,
                    remaining=0,
                    retry_after=retry_after,
                    banned=banned,
                )

            if quota.per_day > 0 and hits_in_day >= quota.per_day:
                banned, ban_dur = self._record_strike_locked(ip, now)
                retry_after = (
                    ban_dur
                    if banned
                    else max(60, int(math.ceil(86400.0 - (now - dq[0]))))
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=quota.per_day,
                    remaining=0,
                    retry_after=retry_after,
                    banned=banned,
                )

            dq.append(now)
            remaining = min(
                max(0, quota.per_minute - (hits_in_min + 1)),
                max(0, quota.per_hour - (hits_in_hour + 1)),
            )
            if quota.per_day > 0:
                remaining = min(remaining, max(0, quota.per_day - (hits_in_day + 1)))
            return RateLimitDecision(
                allowed=True,
                limit=quota.per_minute,
                remaining=remaining,
                retry_after=0,
                banned=False,
            )


_SESSION_COOKIE_NAME = "zj_sid"
_SESSION_HEADER_NAME = "x-zj-token"
_SESSION_ISSUE_PATHS = frozenset({"/", "/index.html", "/api/v1/config", "/api/v1/members", "/api/v1/stats"})


def load_or_create_session_secret(secret_file: Optional[Path] = None) -> bytes:
    """加载多 worker 共享的 HMAC 会话签名密钥（优先读环境变量，否则原子落盘共享密钥文件）."""
    env_secret = os.getenv("ZJ_SESSION_SECRET", "").strip()
    if env_secret:
        return env_secret.encode("utf-8")
    if secret_file is not None:
        try:
            secret_file.parent.mkdir(parents=True, exist_ok=True)
            if not secret_file.exists():
                token_hex = secrets.token_hex(32)
                try:
                    fd = os.open(
                        str(secret_file),
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                        0o600,
                    )
                    with os.fdopen(fd, "w", encoding="utf-8") as fh:
                        fh.write(token_hex)
                except FileExistsError:
                    pass
            raw = secret_file.read_text(encoding="utf-8").strip()
            if raw:
                return raw.encode("utf-8")
        except OSError:
            pass
    return secrets.token_bytes(32)


class SessionTokenManager:
    """轻量无感会话签名器：用 HttpOnly Cookie + Header 双轨校验，抬高直连脚本门槛，对真实浏览器零打扰."""

    def __init__(
        self,
        secret: bytes,
        *,
        ttl_seconds: int = 43200,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._secret = secret
        self.ttl_seconds = max(300, int(ttl_seconds))
        self._clock = clock

    def issue(self) -> str:
        ts = str(int(self._clock()))
        nonce = secrets.token_hex(4)
        payload = f"{ts}.{nonce}"
        sig = hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return f"{payload}.{sig}"

    def verify(self, token: str) -> bool:
        raw = (token or "").strip()
        if not raw or len(raw) > 80:
            return False
        parts = raw.split(".")
        if len(parts) != 3:
            return False
        ts_str, nonce, sig = parts
        if not ts_str.isdigit() or not nonce or len(sig) != 24:
            return False
        try:
            issued = int(ts_str)
        except ValueError:
            return False
        now = int(self._clock())
        if issued > now + 120:
            return False
        if (now - issued) > self.ttl_seconds:
            return False
        payload = f"{ts_str}.{nonce}"
        expected = hmac.new(self._secret, payload.encode("ascii"), hashlib.sha256).hexdigest()[:24]
        return hmac.compare_digest(sig, expected)


def _extract_cookie_value(cookie_header: str, name: str) -> str:
    if not cookie_header:
        return ""
    prefix = f"{name}="
    for part in cookie_header.split(";"):
        chunk = part.strip()
        if chunk.startswith(prefix):
            return chunk[len(prefix) :].strip()
    return ""


class AntiScrapeMiddleware:
    """纯 ASGI 反爬虫与限流中间件（挂在 CORSMiddleware 内侧，确保错误响应同样携带 CORS 头）."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        config: AntiScrapeConfig,
        limiter: Optional[SlidingWindowLimiter] = None,
        session_manager: Optional[SessionTokenManager] = None,
    ) -> None:
        self.app = app
        self.config = config
        self.limiter = limiter or SlidingWindowLimiter(config)
        self.session_manager = session_manager or SessionTokenManager(
            load_or_create_session_secret(),
            ttl_seconds=config.session_token_ttl_seconds,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = str(scope.get("method", "GET")).upper()
        is_api = path.startswith("/api/v1/")

        raw_headers: Dict[str, str] = {}
        for k, v in scope.get("headers", []):
            raw_headers[k.decode("latin-1").lower()] = v.decode("latin-1")

        extra_headers: list[Tuple[bytes, bytes]] = []
        if is_api:
            extra_headers.append((b"x-robots-tag", b"noindex, nofollow"))
            extra_headers.append((b"x-content-type-options", b"nosniff"))

        if self.config.enabled and method != "OPTIONS":
            ua = raw_headers.get("user-agent", "")
            cookie_token = _extract_cookie_value(raw_headers.get("cookie", ""), _SESSION_COOKIE_NAME)
            header_token = raw_headers.get(_SESSION_HEADER_NAME, "").strip()
            has_valid_cookie = self.session_manager.verify(cookie_token)
            has_valid_session = has_valid_cookie or self.session_manager.verify(header_token)

            # 真实浏览器访问首页或公开元信息接口时，自动下发无感 HttpOnly 签名 Cookie + X-ZJ-Token 响应头
            if (
                self.config.require_session_token
                and method == "GET"
                and path in _SESSION_ISSUE_PATHS
                and not is_scraper_user_agent(ua)
            ):
                active_tok = cookie_token if has_valid_cookie else self.session_manager.issue()
                if not has_valid_cookie:
                    is_https = (
                        raw_headers.get("x-forwarded-proto", "").lower() == "https"
                        or scope.get("scheme") == "https"
                    )
                    cookie_attrs = (
                        f"{_SESSION_COOKIE_NAME}={active_tok}; Path=/; HttpOnly; SameSite=Lax; "
                        f"Max-Age={self.session_manager.ttl_seconds}"
                    )
                    if is_https:
                        cookie_attrs += "; Secure"
                    extra_headers.append((b"set-cookie", cookie_attrs.encode("ascii")))
                if is_api:
                    extra_headers.append((b"x-zj-token", active_tok.encode("ascii")))

            bucket = classify_api_bucket(path)
            if bucket is not None:
                client = scope.get("client")
                client_host = client[0] if client else None
                client_ip = extract_ip_from_headers(
                    raw_headers,
                    client_host,
                    trusted_proxies=self.config.trusted_proxy_cidrs,
                    trust_cf_header=self.config.trust_cf_header,
                )

                bypass = self.config.allow_localhost and (client_ip in _LOCALHOST_IPS)
                if not bypass:
                    # 1. 核心数据接口拦截明显爬虫 / 抓取库 / 空 UA
                    if (
                        self.config.block_scraper_ua
                        and bucket in ("search", "subtitles", "videos")
                        and is_scraper_user_agent(ua)
                    ):
                        resp = JSONResponse(
                            status_code=403,
                            content={
                                "detail": "检测到自动化抓取请求，已被拒绝。请通过正常浏览器访问本站。",
                                "code": "scraper_blocked",
                            },
                            headers={
                                "X-Robots-Tag": "noindex, nofollow",
                                "X-Content-Type-Options": "nosniff",
                            },
                        )
                        await resp(scope, receive, send)
                        return

                    # 1b. 核心数据接口要求携带无感会话签名（Cookie 或 X-ZJ-Token），阻断直连裸脚本
                    if (
                        self.config.require_session_token
                        and bucket in ("search", "subtitles", "videos")
                        and not has_valid_session
                    ):
                        resp = JSONResponse(
                            status_code=403,
                            content={
                                "detail": "页面停留时间较长，浏览会话已过期，请刷新页面后重试。",
                                "code": "session_expired",
                            },
                            headers={
                                "X-Robots-Tag": "noindex, nofollow",
                                "X-Content-Type-Options": "nosniff",
                            },
                        )
                        await resp(scope, receive, send)
                        return

                    # 2. 数据接口 24 小时拉取总行数预算拦截（阻断慢速挂机拖全库）
                    if bucket in ("search", "subtitles"):
                        budget_wait = self.limiter.check_item_budget(client_ip)
                        if budget_wait is not None:
                            resp = JSONResponse(
                                status_code=429,
                                content={
                                    "detail": "今日浏览数据量已达保护上限，请明日再试；如需学术/二创分析数据请联系站长获取。",
                                    "code": "daily_budget",
                                    "retry_after": budget_wait,
                                },
                                headers={
                                    "Retry-After": str(budget_wait),
                                    "X-Robots-Tag": "noindex, nofollow",
                                    "X-Content-Type-Options": "nosniff",
                                },
                            )
                            await resp(scope, receive, send)
                            return

                    # 3. 分接口滑动窗口限流 + 连续超限阶梯冷却
                    decision = self.limiter.check(client_ip, bucket)
                    if not decision.allowed:
                        msg = (
                            f"操作触发频率保护，请稍等 {decision.retry_after} 秒后再试。"
                            if decision.banned
                            else f"查询或翻页太快啦，请稍等 {decision.retry_after} 秒后再试。"
                        )
                        resp = JSONResponse(
                            status_code=429,
                            content={
                                "detail": msg,
                                "code": "rate_limited",
                                "retry_after": decision.retry_after,
                            },
                            headers={
                                "Retry-After": str(decision.retry_after),
                                "X-RateLimit-Limit": str(decision.limit),
                                "X-RateLimit-Remaining": "0",
                                "X-Robots-Tag": "noindex, nofollow",
                                "X-Content-Type-Options": "nosniff",
                            },
                        )
                        await resp(scope, receive, send)
                        return

                    # 4. 深分页额外限流（offset >= deep_offset_threshold 时单独消耗深分页配额，防脚本顺序扫库）
                    #    注：指定 bvid 查单场回放时免除深分页额外限制，避免长直播翻到一半被限速
                    if bucket == "search" and self.config.deep_offset_threshold > 0:
                        qs_raw = (scope.get("query_string") or b"").decode("latin-1")
                        if qs_raw:
                            qs = parse_qs(qs_raw, keep_blank_values=False)
                            has_bvid = bool((qs.get("bvid") or [""])[0].strip())
                            try:
                                req_offset = int((qs.get("offset") or ["0"])[0])
                            except ValueError:
                                req_offset = 0
                            if not has_bvid and req_offset >= self.config.deep_offset_threshold:
                                deep_dec = self.limiter.check(client_ip, "deep_search")
                                if not deep_dec.allowed:
                                    resp = JSONResponse(
                                        status_code=429,
                                        content={
                                            "detail": f"深度翻页有点太快啦，请稍等 {deep_dec.retry_after} 秒后再试，或补充关键词/日期缩小范围。",
                                            "code": "deep_paging",
                                            "retry_after": deep_dec.retry_after,
                                        },
                                        headers={
                                            "Retry-After": str(deep_dec.retry_after),
                                            "X-RateLimit-Limit": str(deep_dec.limit),
                                            "X-RateLimit-Remaining": "0",
                                            "X-Robots-Tag": "noindex, nofollow",
                                            "X-Content-Type-Options": "nosniff",
                                        },
                                    )
                                    await resp(scope, receive, send)
                                    return

                    extra_headers.append((b"x-ratelimit-limit", str(decision.limit).encode("ascii")))
                    extra_headers.append(
                        (b"x-ratelimit-remaining", str(decision.remaining).encode("ascii"))
                    )

        if not extra_headers:
            await self.app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message.get("type") == "http.response.start":
                headers = list(message.get("headers", []))
                existing_keys = {k.lower() for k, _ in headers}
                for k, v in extra_headers:
                    if k == b"set-cookie" or k not in existing_keys:
                        headers.append((k, v))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
