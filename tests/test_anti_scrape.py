"""公网反爬虫与防刷防护单元测试与 FastAPI 集成测试."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.anti_scrape import AntiScrapeConfig, RateQuota, SlidingWindowLimiter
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
    for bad_ua in ("python-requests/2.31.0", "curl/8.5.0", "Scrapy/2.11", "GPTBot/1.0", "Mozilla/5.0", ""):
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

    # 正常浏览器访问数据接口正常放行
    r_ok = client.get("/api/v1/search", params={"q": "小作文"}, headers=_BROWSER_HEADERS)
    assert r_ok.status_code == 200
    assert r_ok.json()["pagination"]["total"] == 5


def test_public_parameter_guards_vs_local_mode(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    cfg = AntiScrapeConfig(
        enabled=True,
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

    # 5. 默认公网配置不限制搜索翻页深度（用户可以正常翻到第 1000+ 页看早期记录）
    default_pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    r_deep = default_pub_client.get(
        "/api/v1/search",
        params={"q": "小作文", "offset": 20000},
        headers=_BROWSER_HEADERS,
    )
    assert r_deep.status_code == 200
    assert "capped" not in r_deep.json()["pagination"]

    # 6. 本地运维模式不受以上限制
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    assert loc_client.get("/api/v1/search").status_code == 200
    assert (
        loc_client.get("/api/v1/videos/BV1DEMO000001/subtitles", params={"page": 1}).status_code
        == 200
    )


def test_rate_limiting_and_cors_on_429(tmp_path: Path) -> None:
    db_file = _seed_db(tmp_path)
    cfg = AntiScrapeConfig(
        enabled=True,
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
