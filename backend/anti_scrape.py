"""公网反爬虫与防刷防护模块（零外部依赖，纯标准库 + Starlette/FastAPI）.

防护层级：
  1. 分接口双窗口滑动限流（每分钟突发限制 + 每小时总量配额），防止高并发压垮 SQLite 与慢速挂机扒库；
  2. 连续违规自动升级冷却（Strike -> 临时封禁），提高脚本硬撞成本；
  3. 数据接口（/api/v1/search、/api/v1/videos*）自动化抓取/爬虫 UA 与空 UA 拦截；
  4. 公网接口参数边界收紧配置（检索深分页上限、禁止全库无条件空遍历、字幕上下文时间窗口限制）；
  5. 自动附加 X-Robots-Tag / X-Content-Type-Options 安全头与 robots.txt。
"""

from __future__ import annotations

import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Dict, Optional, Tuple

from fastapi import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

# 数据接口拒绝的明显自动化抓取 / 爬虫 / 扫描器 UA（不误伤正常浏览器、微信/QQ内置浏览器与 TestClient）
_SCRAPER_UA_RE = re.compile(
    r"(?:"
    r"scrapy|python-requests|python-urllib|python-httpx|aiohttp|pycurl|"
    r"curl/|wget/|go-http-client|java/|okhttp|apache-httpclient|httpclient|"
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


@dataclass(frozen=True)
class AntiScrapeConfig:
    enabled: bool = True
    allow_localhost: bool = True
    block_scraper_ua: bool = True
    require_search_filter: bool = True
    max_search_limit: int = 100
    max_search_offset: int = 0  # 0 表示不限制搜索翻页深度，避免截断早期记录
    max_session_offset: int = 0  # 0 表示不限制查本场翻页深度
    max_videos_limit: int = 50
    max_videos_offset: int = 200
    require_subtitle_window: bool = True
    max_subtitle_window_limit: int = 60
    max_subtitle_window_sec: float = 180.0
    search_quota: RateQuota = RateQuota(per_minute=120, per_hour=2000)
    subtitles_quota: RateQuota = RateQuota(per_minute=90, per_hour=1200)
    videos_quota: RateQuota = RateQuota(per_minute=15, per_hour=100)
    general_quota: RateQuota = RateQuota(per_minute=240, per_hour=5000)
    strike_threshold: int = 6
    strike_window_seconds: int = 600
    ban_seconds: int = 60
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
        return cls(
            enabled=enabled,
            allow_localhost=_env_bool("ZJ_ANTI_SCRAPE_ALLOW_LOCALHOST", True),
            block_scraper_ua=_env_bool("ZJ_BLOCK_SCRAPER_UA", True),
            require_search_filter=_env_bool("ZJ_REQUIRE_SEARCH_FILTER", True),
            max_search_limit=_env_int("ZJ_MAX_SEARCH_LIMIT", 100, minimum=1),
            max_search_offset=_env_int("ZJ_MAX_SEARCH_OFFSET", 0, minimum=0),
            max_session_offset=_env_int("ZJ_MAX_SESSION_OFFSET", 0, minimum=0),
            max_videos_limit=_env_int("ZJ_MAX_VIDEOS_LIMIT", 50, minimum=1),
            max_videos_offset=_env_int("ZJ_MAX_VIDEOS_OFFSET", 200, minimum=0),
            require_subtitle_window=_env_bool("ZJ_REQUIRE_SUBTITLE_WINDOW", True),
            max_subtitle_window_limit=_env_int("ZJ_MAX_SUBTITLE_WINDOW_LIMIT", 60, minimum=1),
            max_subtitle_window_sec=_env_float("ZJ_MAX_SUBTITLE_WINDOW_SEC", 180.0, minimum=10.0),
            search_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_SEARCH_PER_MIN", 120, minimum=1),
                per_hour=_env_int("ZJ_RL_SEARCH_PER_HOUR", 2000, minimum=1),
            ),
            subtitles_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_SUBTITLES_PER_MIN", 90, minimum=1),
                per_hour=_env_int("ZJ_RL_SUBTITLES_PER_HOUR", 1200, minimum=1),
            ),
            videos_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_VIDEOS_PER_MIN", 15, minimum=1),
                per_hour=_env_int("ZJ_RL_VIDEOS_PER_HOUR", 100, minimum=1),
            ),
            general_quota=RateQuota(
                per_minute=_env_int("ZJ_RL_GENERAL_PER_MIN", 240, minimum=1),
                per_hour=_env_int("ZJ_RL_GENERAL_PER_HOUR", 5000, minimum=1),
            ),
            strike_threshold=_env_int("ZJ_RL_STRIKE_THRESHOLD", 6, minimum=1),
            strike_window_seconds=_env_int("ZJ_RL_STRIKE_WINDOW_SEC", 600, minimum=60),
            ban_seconds=_env_int("ZJ_RL_BAN_SECONDS", 60, minimum=10),
        )

    def quota_for_bucket(self, bucket: str) -> RateQuota:
        if bucket == "search":
            return self.search_quota
        if bucket == "subtitles":
            return self.subtitles_quota
        if bucket == "videos":
            return self.videos_quota
        return self.general_quota


def extract_ip_from_headers(
    headers: Dict[str, str],
    client_host: Optional[str] = None,
) -> str:
    """兼容 Cloudflare / Nginx / 直连的客户端 IP 提取."""
    cf_ip = headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    xff = headers.get("x-forwarded-for", "").strip()
    if xff:
        first = xff.split(",")[0].strip()
        if first:
            return first
    xri = headers.get("x-real-ip", "").strip()
    if xri:
        return xri
    if client_host:
        return str(client_host)
    return "unknown"


def extract_client_ip(request: Request) -> str:
    headers = {k.lower(): v for k, v in request.headers.items()}
    host = request.client.host if request.client else None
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
    if path.startswith("/api/v1/videos/") and path.endswith("/subtitles"):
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
    """线程安全的双窗口滑动限流器（分钟突发 + 小时总量 + 连续超限惩罚冷却）."""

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
        self._last_gc: float = clock()

    def _gc_locked(self, now: float) -> None:
        if now - self._last_gc < 120.0 and len(self._hits) <= self.config.max_tracked_keys:
            return
        self._last_gc = now
        hour_cutoff = now - 3600.0
        for key in list(self._hits.keys()):
            dq = self._hits[key]
            while dq and dq[0] <= hour_cutoff:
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

        # 极端随机 IP 泛洪时的兜底保护，避免内存无限增长
        overflow = len(self._hits) - self.config.max_tracked_keys
        if overflow > 0:
            for key in list(self._hits.keys())[: overflow + 512]:
                self._hits.pop(key, None)

    def _record_strike_locked(self, ip: str, now: float) -> bool:
        dq = self._strikes.setdefault(ip, deque())
        cutoff = now - float(self.config.strike_window_seconds)
        while dq and dq[0] <= cutoff:
            dq.popleft()
        dq.append(now)
        if len(dq) >= self.config.strike_threshold:
            self._bans[ip] = now + float(self.config.ban_seconds)
            dq.clear()
            return True
        return False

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
            hour_cutoff = now - 3600.0
            while dq and dq[0] <= hour_cutoff:
                dq.popleft()

            min_cutoff = now - 60.0
            hits_in_hour = len(dq)
            # 从尾部统计最近 60 秒命中数，时间复杂度与单分钟配额成正比
            hits_in_min = 0
            oldest_in_min = now
            for ts in reversed(dq):
                if ts > min_cutoff:
                    hits_in_min += 1
                    oldest_in_min = ts
                else:
                    break

            if hits_in_min >= quota.per_minute:
                banned = self._record_strike_locked(ip, now)
                retry_after = (
                    self.config.ban_seconds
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
                banned = self._record_strike_locked(ip, now)
                retry_after = (
                    self.config.ban_seconds
                    if banned
                    else max(1, int(math.ceil(3600.0 - (now - dq[0]))))
                )
                return RateLimitDecision(
                    allowed=False,
                    limit=quota.per_hour,
                    remaining=0,
                    retry_after=retry_after,
                    banned=banned,
                )

            dq.append(now)
            remaining = min(
                max(0, quota.per_minute - (hits_in_min + 1)),
                max(0, quota.per_hour - (hits_in_hour + 1)),
            )
            return RateLimitDecision(
                allowed=True,
                limit=quota.per_minute,
                remaining=remaining,
                retry_after=0,
                banned=False,
            )


class AntiScrapeMiddleware:
    """纯 ASGI 反爬虫与限流中间件（挂在 CORSMiddleware 内侧，确保错误响应同样携带 CORS 头）."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        config: AntiScrapeConfig,
        limiter: Optional[SlidingWindowLimiter] = None,
    ) -> None:
        self.app = app
        self.config = config
        self.limiter = limiter or SlidingWindowLimiter(config)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = str(scope.get("method", "GET")).upper()
        is_api = path.startswith("/api/v1/")

        extra_headers: list[Tuple[bytes, bytes]] = []
        if is_api:
            extra_headers.append((b"x-robots-tag", b"noindex, nofollow"))
            extra_headers.append((b"x-content-type-options", b"nosniff"))

        if self.config.enabled and method != "OPTIONS":
            bucket = classify_api_bucket(path)
            if bucket is not None:
                raw_headers: Dict[str, str] = {}
                for k, v in scope.get("headers", []):
                    raw_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
                client = scope.get("client")
                client_host = client[0] if client else None
                client_ip = extract_ip_from_headers(raw_headers, client_host)

                bypass = self.config.allow_localhost and (client_ip in _LOCALHOST_IPS)
                if not bypass:
                    # 1. 核心数据接口拦截明显爬虫 / 抓取库 / 空 UA
                    if (
                        self.config.block_scraper_ua
                        and bucket in ("search", "subtitles", "videos")
                        and is_scraper_user_agent(raw_headers.get("user-agent", ""))
                    ):
                        resp = JSONResponse(
                            status_code=403,
                            content={"detail": "检测到自动化抓取请求，已被拒绝。请通过正常浏览器访问。"},
                            headers={
                                "X-Robots-Tag": "noindex, nofollow",
                                "X-Content-Type-Options": "nosniff",
                            },
                        )
                        await resp(scope, receive, send)
                        return

                    # 2. 分接口滑动窗口限流 + 连续超限冷却
                    decision = self.limiter.check(client_ip, bucket)
                    if not decision.allowed:
                        msg = (
                            f"请求触发频率保护，请等待 {decision.retry_after} 秒后再试。"
                            if decision.banned
                            else f"请求过于频繁，请等待 {decision.retry_after} 秒后再试。"
                        )
                        resp = JSONResponse(
                            status_code=429,
                            content={
                                "detail": msg,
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
                    if k not in existing_keys:
                        headers.append((k, v))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
