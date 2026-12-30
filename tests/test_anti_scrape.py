"""公网反爬虫与防刷防护单元测试与 FastAPI 集成测试."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.anti_scrape import (
    AntiScrapeConfig,
    RateQuota,
    SlidingWindowLimiter,
    extract_ip_from_headers,
)
from backend.app import create_app
from zhijiang_corpus.db import CorpusDB
from zhijiang_corpus.ingest import seed_demo_data

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    "X-Forwarded-For": "198.51.100.42",
}


def _seed_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "anti_scrape.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)
    return db_file


def test_public_docs_hidden_and_robots_txt(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)

    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert pub_client.get("/docs").status_code == 404
    assert pub_client.get("/redoc").status_code == 404
    assert pub_client.get("/openapi.json").status_code == 404

    rb = pub_client.get("/robots.txt")
    assert rb.status_code == 200
    assert "Disallow: /api/" in rb.text
    assert "User-agent: GPTBot" in rb.text

    # API 响应携带安全头与 X-Robots-Tag
    h = pub_client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.headers.get("x-robots-tag") == "noindex, nofollow"
    assert h.headers.get("x-content-type-options") == "nosniff"

    # 本地模式仍保留 Swagger 文档方便调试
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    assert loc_client.get("/docs").status_code == 200
    assert loc_client.get("/openapi.json").status_code == 200


def test_scraper_ua_blocking_on_data_endpoints(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    client = TestClient(create_app(db_path=db_file, enable_admin=False))

    # 明显脚本/爬虫 UA、极简伪造 UA 或空 UA 访问数据接口 -> 403
    for bad_ua in (
        "python-requests/2.31.0",
        "curl/8.5.0",
        "Scrapy/2.11",
        "GPTBot/1.0",
        "Mozilla/5.0 (Windows NT 10.0) PowerShell/7.4.0",
        "Mozilla/5.0",
        "",
    ):
        headers = {"User-Agent": bad_ua, "X-Forwarded-For": "203.0.113.55"}
        assert client.get("/api/v1/search", params={"q": "小作文"}, headers=headers).status_code == 403
        assert client.get("/api/v1/videos", headers=headers).status_code == 403
        assert (
            client.get(
                "/api/v1/videos/BV1DEMO000001/subtitles",
                params={"page": 1, "start_sec": 0, "end_sec": 30},
                headers=headers,
            ).status_code
            == 403
        )

    # /api/v1/health 与 /api/v1/stats 放行部署脚本与搜索引擎爬虫
    assert (
        client.get(
            "/api/v1/health",
            headers={"User-Agent": "curl/8.5.0", "X-Forwarded-For": "203.0.113.55"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/v1/stats",
            headers={"User-Agent": "Googlebot/2.1", "X-Forwarded-For": "203.0.113.55"},
        ).status_code
        == 200
    )

    # 本机回环放行（服务器本地探活不误伤）
    assert (
        client.get(
            "/api/v1/search",
            params={"q": "小作文"},
            headers={"User-Agent": "curl/8.5.0", "X-Forwarded-For": "127.0.0.1"},
        ).status_code
        == 200
    )

    # 正常浏览器先访问首页获得无感会话 Cookie 后，数据接口正常放行
    assert client.get("/", headers=_BROWSER_HEADERS).status_code == 200
    r_ok = client.get("/api/v1/search", params={"q": "小作文"}, headers=_BROWSER_HEADERS)
    assert r_ok.status_code == 200
    assert r_ok.json()["pagination"]["total"] == 5


def test_public_parameter_guards_vs_local_mode(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    cfg = AntiScrapeConfig(
        enabled=True,
        disable_public_videos=False,
        require_session_token=False,
        max_search_limit=2,
        max_search_offset=2,
        max_session_offset=10,
        max_videos_limit=2,
        max_videos_offset=2,
        max_subtitle_window_limit=3,
        max_subtitle_window_sec=60.0,
    )
    pub_client = TestClient(
        create_app(db_path=db_file, enable_admin=False, anti_scrape_config=cfg)
    )

    # 1. 公网禁止无任何过滤条件的全库空遍历
    r_empty = pub_client.get("/api/v1/search", headers=_BROWSER_HEADERS)
    assert r_empty.status_code == 400

    # 2. 检索深分页超出 max_search_offset 被拦截，且 limit 自动裁剪 + 返回 capped 标记
    r_cap = pub_client.get(
        "/api/v1/search",
        params={"q": "小作文", "limit": 50, "offset": 0},
        headers=_BROWSER_HEADERS,
    )
    assert r_cap.status_code == 200
    body = r_cap.json()
    assert len(body["items"]) == 2
    assert body["pagination"]["max_offset"] == 2
    assert body["pagination"]["max_page"] == 2
    assert body["pagination"]["capped"] is True

    assert (
        pub_client.get(
            "/api/v1/search",
            params={"q": "小作文", "offset": 4},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 400
    )

    # 带 bvid 查本场使用更宽的 max_session_offset
    assert (
        pub_client.get(
            "/api/v1/search",
            params={"bvid": "BV1DEMO000001", "offset": 4},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 200
    )

    # 3. /videos 深分页拦截与 limit 裁剪
    r_vids = pub_client.get("/api/v1/videos", params={"limit": 50}, headers=_BROWSER_HEADERS)
    assert r_vids.status_code == 200
    assert len(r_vids.json()["items"]) == 2
    assert (
        pub_client.get("/api/v1/videos", params={"offset": 4}, headers=_BROWSER_HEADERS).status_code
        == 400
    )

    # 4. /videos/{bvid}/subtitles 公网强制时间窗口且跨度受限
    assert (
        pub_client.get(
            "/api/v1/videos/BV1DEMO000001/subtitles",
            params={"page": 1},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 400
    )
    assert (
        pub_client.get(
            "/api/v1/videos/BV1DEMO000001/subtitles",
            params={"page": 1, "start_sec": 0, "end_sec": 120},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 400
    )
    assert (
        pub_client.get(
            "/api/v1/videos/BV1DEMO000001/subtitles",
            params={"page": 1, "start_sec": 50, "end_sec": 20},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 400
    )
    r_win = pub_client.get(
        "/api/v1/videos/BV1DEMO000001/subtitles",
        params={"page": 1, "start_sec": 0, "end_sec": 50, "limit": 500},
        headers=_BROWSER_HEADERS,
    )
    assert r_win.status_code == 200
    assert len(r_win.json()["items"]) <= 3

    # 5. 默认公网配置：关闭 /api/v1/videos 列表，不限制关键词搜索翻页深度
    default_pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert default_pub_client.get("/", headers=_BROWSER_HEADERS).status_code == 200
    assert default_pub_client.get("/api/v1/videos", headers=_BROWSER_HEADERS).status_code == 404
    r_deep = default_pub_client.get(
        "/api/v1/search",
        params={"q": "小作文", "offset": 20000},
        headers=_BROWSER_HEADERS,
    )
    assert r_deep.status_code == 200
    assert "capped" not in r_deep.json()["pagination"]

    # 6. 本地运维模式不受以上限制（含 /api/v1/videos 与无窗口字幕）
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    assert loc_client.get("/api/v1/search").status_code == 200
    assert loc_client.get("/api/v1/videos").status_code == 200
    assert (
        loc_client.get("/api/v1/videos/BV1DEMO000001/subtitles", params={"page": 1}).status_code
        == 200
    )


def test_rate_limiting_and_cors_on_429(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    cfg = AntiScrapeConfig(
        enabled=True,
        require_session_token=False,
        search_quota=RateQuota(per_minute=2, per_hour=10),
        strike_threshold=2,
        ban_seconds=120,
    )
    client = TestClient(create_app(db_path=db_file, enable_admin=False, anti_scrape_config=cfg))

    ip1_headers = {**_BROWSER_HEADERS, "X-Forwarded-For": "198.51.100.77", "Origin": "https://zjdb.mprlzy.top"}
    ip2_headers = {**_BROWSER_HEADERS, "X-Forwarded-For": "198.51.100.88"}

    r1 = client.get("/api/v1/search", params={"q": "小作文"}, headers=ip1_headers)
    r2 = client.get("/api/v1/search", params={"q": "小作文"}, headers=ip1_headers)
    r3 = client.get("/api/v1/search", params={"q": "小作文"}, headers=ip1_headers)
    assert r1.status_code == 200
    assert r1.headers.get("x-ratelimit-remaining") == "1"
    assert r2.status_code == 200
    assert r2.headers.get("x-ratelimit-remaining") == "0"
    assert r3.status_code == 429
    assert int(r3.headers.get("retry-after", "0")) >= 1
    # 确认 429 响应依然携带 CORS 头，浏览器前端能正常读取 JSON detail
    assert r3.headers.get("access-control-allow-origin") == "*"
    assert "retry_after" in r3.json()

    # 不同 IP 互不影响
    assert client.get("/api/v1/search", params={"q": "小作文"}, headers=ip2_headers).status_code == 200


def test_sliding_window_limiter_strike_ban_and_recovery() -> None:
    now = [1000.0]
    cfg = AntiScrapeConfig(
        enabled=True,
        search_quota=RateQuota(per_minute=2, per_hour=5),
        strike_threshold=2,
        strike_window_seconds=600,
        ban_seconds=180,
    )
    limiter = SlidingWindowLimiter(cfg, clock=lambda: now[0])

    # 放行 2 次
    assert limiter.check("1.2.3.4", "search").allowed is True
    assert limiter.check("1.2.3.4", "search").allowed is True

    # 第 1 次超限（未到封禁阈值）
    d1 = limiter.check("1.2.3.4", "search")
    assert d1.allowed is False
    assert d1.banned is False

    # 第 2 次超限触发惩罚封禁
    d2 = limiter.check("1.2.3.4", "search")
    assert d2.allowed is False
    assert d2.banned is True
    assert d2.retry_after == 180

    # 过了 70 秒（分钟窗口已过），但仍在 180 秒封禁期内，依旧拦截（连其他接口桶也一并拦截）
    now[0] += 70.0
    d3 = limiter.check("1.2.3.4", "general")
    assert d3.allowed is False
    assert d3.banned is True

    # 封禁到期后恢复正常
    now[0] += 120.0
    assert limiter.check("1.2.3.4", "search").allowed is True


def test_ip_spoofing_protection_and_right_to_left_xff() -> None:
    # 1. 非可信直连对端伪造 X-Forwarded-For / CF-Connecting-IP=127.0.0.1 一律忽略
    spoof_headers = {
        "x-forwarded-for": "127.0.0.1",
        "cf-connecting-ip": "127.0.0.1",
        "x-real-ip": "127.0.0.1",
    }
    assert extract_ip_from_headers(spoof_headers, "203.0.113.88") == "203.0.113.88"

    # 2. 经过本机反代 (127.0.0.1) 时，攻击者前置伪造 "127.0.0.1, 198.51.100.99" -> 从右向左取真实攻击者 IP
    proxied_spoof = {
        "x-forwarded-for": "127.0.0.1, 198.51.100.99",
        "cf-connecting-ip": "127.0.0.1",
    }
    assert extract_ip_from_headers(proxied_spoof, "127.0.0.1") == "198.51.100.99"

    # 3. 只有显式开启 trust_cf_header 且经过可信反代时才信任 CF-Connecting-IP
    assert (
        extract_ip_from_headers(
            {"cf-connecting-ip": "198.51.100.66"},
            "127.0.0.1",
            trust_cf_header=True,
        )
        == "198.51.100.66"
    )
    assert (
        extract_ip_from_headers(
            {"cf-connecting-ip": "198.51.100.66"},
            "203.0.113.88",
            trust_cf_header=True,
        )
        == "203.0.113.88"
    )


def test_public_blocks_context_amplification_and_date_only_dump(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    cfg = AntiScrapeConfig(
        enabled=True,
        require_session_token=False,
        max_search_context_lines=0,
        max_date_only_offset=2,
    )
    pub_client = TestClient(
        create_app(db_path=db_file, enable_admin=False, anti_scrape_config=cfg)
    )

    # 1. 公网 /search 传 context_lines=10 被归零，无法靠上下文放大 21 倍拖库
    r_ctx = pub_client.get(
        "/api/v1/search",
        params={"q": "小作文", "context_lines": 10},
        headers=_BROWSER_HEADERS,
    )
    assert r_ctx.status_code == 200
    items = r_ctx.json()["items"]
    assert items
    for it in items:
        assert not it.get("context")

    # 2. 纯日期范围（无关键词、无 BV 号）超过 max_date_only_offset 被拦截
    assert (
        pub_client.get(
            "/api/v1/search",
            params={"date_from": "2020-01-01", "offset": 0},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 200
    )
    assert (
        pub_client.get(
            "/api/v1/search",
            params={"date_from": "2020-01-01", "offset": 3},
            headers=_BROWSER_HEADERS,
        ).status_code
        == 400
    )


def test_daily_item_budget_deep_search_quota_and_escalating_ban(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)

    # 1. 单 IP 24 小时拉取行数预算防慢速拖库
    cfg_budget = AntiScrapeConfig(
        enabled=True,
        require_session_token=False,
        max_items_per_day=4,
        search_quota=RateQuota(per_minute=100, per_hour=500, per_day=1000),
    )
    client_budget = TestClient(
        create_app(db_path=db_file, enable_admin=False, anti_scrape_config=cfg_budget)
    )
    h1 = {**_BROWSER_HEADERS, "X-Forwarded-For": "198.51.100.101"}
    r1 = client_budget.get("/api/v1/search", params={"q": "小作文", "limit": 5}, headers=h1)
    assert r1.status_code == 200
    assert len(r1.json()["items"]) >= 4
    # 已超 24 小时行数预算 -> 下一次数据请求直接 429
    r2 = client_budget.get("/api/v1/search", params={"q": "小作文", "limit": 1}, headers=h1)
    assert r2.status_code == 429
    assert "今日浏览数据量已达保护上限" in r2.json()["detail"]

    # 2. 深分页单独限流（不影响正常浅页检索）
    cfg_deep = AntiScrapeConfig(
        enabled=True,
        require_session_token=False,
        deep_offset_threshold=100,
        search_quota=RateQuota(per_minute=20, per_hour=200),
        deep_search_quota=RateQuota(per_minute=1, per_hour=5),
    )
    client_deep = TestClient(
        create_app(db_path=db_file, enable_admin=False, anti_scrape_config=cfg_deep)
    )
    h2 = {**_BROWSER_HEADERS, "X-Forwarded-For": "198.51.100.102"}
    assert client_deep.get("/api/v1/search", params={"q": "小作文", "offset": 200}, headers=h2).status_code == 200
    r_deep_block = client_deep.get("/api/v1/search", params={"q": "小作文", "offset": 300}, headers=h2)
    assert r_deep_block.status_code == 429
    assert "深度翻页" in r_deep_block.json()["detail"]

    # 带 bvid 查单场回放时免除深分页额外限流，避免长直播翻到一半被卡
    h2_bv = {**_BROWSER_HEADERS, "X-Forwarded-For": "198.51.100.103"}
    assert client_deep.get("/api/v1/search", params={"bvid": "BV1DEMO000001", "offset": 200}, headers=h2_bv).status_code == 200
    assert client_deep.get("/api/v1/search", params={"bvid": "BV1DEMO000001", "offset": 300}, headers=h2_bv).status_code == 200

    # 3. 阶梯封禁升级（1x -> 3x）
    now = [1000.0]
    limiter = SlidingWindowLimiter(
        AntiScrapeConfig(
            enabled=True,
            search_quota=RateQuota(per_minute=1, per_hour=10),
            strike_threshold=1,
            ban_seconds=100,
        ),
        clock=lambda: now[0],
    )
    assert limiter.check("9.9.9.9", "search").allowed is True
    b1 = limiter.check("9.9.9.9", "search")
    assert b1.banned is True and b1.retry_after == 100
    now[0] += 105.0
    assert limiter.check("9.9.9.9", "search").allowed is True
    b2 = limiter.check("9.9.9.9", "search")
    assert b2.banned is True and b2.retry_after == 300


def test_session_token_blocks_bare_api_scripts_and_allows_browser_flow(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    pub_app = create_app(db_path=db_file, enable_admin=False)
    bare_client = TestClient(pub_app)

    # 1. 未访问页面直接裸调 /search（即便伪造浏览器 UA）-> 403 session_expired
    r_bare = bare_client.get("/api/v1/search", params={"q": "小作文"}, headers=_BROWSER_HEADERS)
    assert r_bare.status_code == 403
    assert r_bare.json().get("code") == "session_expired"

    # 2. 伪造假签名 Cookie / Header -> 仍被 403 拦截
    r_fake = bare_client.get(
        "/api/v1/search",
        params={"q": "小作文"},
        headers={**_BROWSER_HEADERS, "X-ZJ-Token": "9999999999.abcd1234.000000000000000000000000"},
    )
    assert r_fake.status_code == 403

    # 3. 爬虫 UA 访问 /api/v1/config 不下发 X-ZJ-Token 与 zj_sid Cookie
    r_bot_cfg = bare_client.get(
        "/api/v1/config",
        headers={"User-Agent": "python-requests/2.31.0", "X-Forwarded-For": "198.51.100.44"},
    )
    assert r_bot_cfg.status_code == 200
    assert not r_bot_cfg.headers.get("x-zj-token")
    assert "zj_sid=" not in (r_bot_cfg.headers.get("set-cookie") or "")

    # 4. 正常浏览器访问 /api/v1/config 拿 X-ZJ-Token 响应头（即使禁用 Cookie 也能通过 Header 放行，且不污染 JSON 结构）
    r_cfg = bare_client.get("/api/v1/config", headers=_BROWSER_HEADERS)
    assert r_cfg.status_code == 200
    assert "sessionToken" not in r_cfg.json()
    tok = r_cfg.headers.get("x-zj-token", "")
    assert tok and tok.count(".") == 2

    no_cookie_client = TestClient(pub_app)
    r_hdr = no_cookie_client.get(
        "/api/v1/search",
        params={"q": "小作文"},
        headers={**_BROWSER_HEADERS, "X-ZJ-Token": tok},
    )
    assert r_hdr.status_code == 200
    assert r_hdr.json()["pagination"]["total"] == 5

    # 5. 正常浏览器访问首页获取 HttpOnly Cookie 后，无需手传 Header 即可直接检索
    cookie_client = TestClient(pub_app)
    r_home = cookie_client.get("/", headers=_BROWSER_HEADERS)
    assert r_home.status_code == 200
    assert "zj_sid=" in (r_home.headers.get("set-cookie") or "")
    r_cookie = cookie_client.get("/api/v1/search", params={"q": "小作文"}, headers=_BROWSER_HEADERS)
    assert r_cookie.status_code == 200
    assert r_cookie.json()["pagination"]["total"] == 5
