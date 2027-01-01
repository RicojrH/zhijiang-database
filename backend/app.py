"""FastAPI 后端主入口：严格区分「公网受限 API 模式」与「本地运维调试模式」.

启动方式：
  - 本地开发与抓取运维（挂载 /api/v1/* + /api/v1/admin/* + /debug）：
      python run.py serve
      或 uvicorn backend.app:local_app --host 127.0.0.1 --port 8000

  - 云端公网受限部署（仅挂载检索/反馈 /api/v1/*，无管理接口、无调试页面）：
      uvicorn backend.app:public_app --host 0.0.0.0 --port 8000
      或设置环境变量 ZJ_ENABLE_ADMIN=0 后启动 uvicorn backend.app:app
"""

from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from zhijiang_corpus.config import PROJECT_ROOT, load_config
from zhijiang_corpus.db import CorpusDB

from .anti_scrape import (
    ROBOTS_TXT_CONTENT,
    AntiScrapeConfig,
    AntiScrapeMiddleware,
    SessionTokenManager,
    SlidingWindowLimiter,
    load_or_create_session_secret,
)
from .routers.public import build_public_router

DEBUG_CONSOLE_PATH = Path(__file__).resolve().parent / "debug_console.html"
FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("ZJ_CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [o.strip() for o in raw.split(",") if o.strip()]


def create_app(
    db_path: Optional[str | Path] = None,
    *,
    enable_admin: Optional[bool] = None,
    anti_scrape: Optional[bool] = None,
    anti_scrape_config: Optional[AntiScrapeConfig] = None,
) -> FastAPI:
    if enable_admin is None:
        enable_admin = os.getenv("ZJ_ENABLE_ADMIN", "1").strip().lower() not in (
            "0",
            "false",
            "no",
        )

    enable_docs_env = os.getenv("ZJ_ENABLE_DOCS", "").strip().lower()
    if enable_docs_env:
        enable_docs = enable_docs_env not in ("0", "false", "no", "off")
    else:
        enable_docs = bool(enable_admin)

    anti_scrape_cfg = anti_scrape_config or AntiScrapeConfig.from_env(
        default_enabled=not enable_admin,
        enabled_override=anti_scrape,
    )

    cfg = load_config(db_path=db_path)
    db = CorpusDB(cfg.db_path)
    db.init_db()

    app = FastAPI(
        title="枝江直播回放 AI 字幕语料库 - Backend API",
        version="0.3.0",
        description=(
            "前后端分离架构后端服务。"
            "公网部署时请使用 public_app（暴露 /api/v1/* 检索接口与受限点击反馈）；"
            "本地数据入库运维时启用 admin 路由（/api/v1/admin/*）与 /debug 调试台。"
        ),
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
    )

    # 先挂反爬虫/限流中间件，再挂 CORSMiddleware（后挂的在最外层，保证 429/403 响应同样带有 CORS 头）
    anti_scrape_limiter = SlidingWindowLimiter(anti_scrape_cfg)
    session_manager = SessionTokenManager(
        load_or_create_session_secret(cfg.db_path.parent / ".session_secret"),
        ttl_seconds=anti_scrape_cfg.session_token_ttl_seconds,
    )
    app.add_middleware(
        AntiScrapeMiddleware,
        config=anti_scrape_cfg,
        limiter=anti_scrape_limiter,
        session_manager=session_manager,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_parse_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"] if enable_admin else ["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-ZJ-Token"],
    )

    @app.get("/robots.txt", include_in_schema=False)
    def robots_txt() -> PlainTextResponse:
        return PlainTextResponse(ROBOTS_TXT_CONTENT, media_type="text/plain; charset=utf-8")

    # 1. 公网检索 API 与唯一受限点击反馈入口（始终挂载）
    app.include_router(
        build_public_router(
            db,
            cfg,
            anti_scrape_cfg=anti_scrape_cfg,
            anti_scrape_limiter=anti_scrape_limiter,
        )
    )

    # 2. 本地私有管理 API 与运维调试台（仅本地模式挂载，云端部署默认彻底关闭且不加载 admin 依赖）
    if enable_admin:
        from .routers.admin import build_admin_router

        app.include_router(build_admin_router(db))

        @app.get("/debug", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/ui", response_class=HTMLResponse, include_in_schema=False)
        def debug_console() -> str:
            return DEBUG_CONSOLE_PATH.read_text(encoding="utf-8")

        _mount_local_ledger_app(app, corpus_db_path=cfg.db_path)

    # 3. 公开前端静态站点挂载（单机部署时 / 直接提供面向公众的前端；若前后端分域部署，可设 ZJ_SERVE_FRONTEND=0）
    serve_frontend = os.getenv("ZJ_SERVE_FRONTEND", "1").strip().lower() not in (
        "0",
        "false",
        "no",
    )
    index_html = FRONTEND_DIR / "index.html"
    annual_html = FRONTEND_DIR / "annual-2026.html"
    month1_html = FRONTEND_DIR / "month-1.html"
    if serve_frontend and index_html.exists():
        @app.get("/", include_in_schema=False)
        def public_frontend() -> FileResponse:
            return FileResponse(
                str(index_html),
                headers={"Cache-Control": "no-cache, must-revalidate"},
            )

        if annual_html.exists():
            @app.get("/annual-2026", include_in_schema=False)
            @app.get("/annual-2026/", include_in_schema=False)
            @app.get("/annual-2026.html", include_in_schema=False)
            def annual_report_2026() -> FileResponse:
                return FileResponse(
                    str(annual_html),
                    headers={"Cache-Control": "no-cache, must-revalidate"},
                )

        if month1_html.exists():
            @app.get("/month-1", include_in_schema=False)
            @app.get("/month-1/", include_in_schema=False)
            @app.get("/month-1.html", include_in_schema=False)
            @app.get("/reports/month-1", include_in_schema=False)
            def monthly_report_1() -> FileResponse:
                return FileResponse(
                    str(month1_html),
                    headers={"Cache-Control": "no-cache, must-revalidate"},
                )

        for asset_name in (
            "styles.css",
            "session-overview.css",
            "tour.css",
            "app.js",
            "qrcode-lite.js",
            "share-card.js",
            "session-overview.js",
            "tour.js",
            "config.js",
            "favicon.svg",
            "favicon.ico",
            "favicon-48x48.png",
            "favicon-192x192.png",
            "apple-touch-icon.png",
            "site.webmanifest",
            "sitemap.xml",
            "beian-mps.png",
        ):
            asset_file = FRONTEND_DIR / asset_name
            if asset_file.exists():
                def _make_asset_handler(path_str: str):
                    def _serve_asset() -> FileResponse:
                        return FileResponse(
                            path_str,
                            headers={"Cache-Control": "public, max-age=604800"},
                        )
                    return _serve_asset

                app.add_api_route(
                    f"/{asset_name}",
                    _make_asset_handler(str(asset_file)),
                    methods=["GET"],
                    include_in_schema=False,
                )

        app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend_assets")
    else:
        @app.get("/", include_in_schema=False)
        def public_root() -> dict[str, str]:
            return {
                "service": "zhijiang-subtitle-backend",
                "mode": "public_api" if not enable_admin else "local_admin",
                "docs": "/docs" if enable_docs else "",
                "health": "/api/v1/health",
            }

    return app


def _mount_local_ledger_app(parent_app: FastAPI, *, corpus_db_path: Path) -> None:
    """本地运维模式下，将相邻《枝江记账本》完整后台隔离挂载到 /ledger 子路径（一个服务管两边）."""
    if os.getenv("ZJ_MOUNT_LEDGER", "1").strip().lower() in ("0", "false", "no", "off"):
        return
    env_dir = os.getenv("ZJ_LEDGER_PROJECT_DIR", "").strip()
    if env_dir:
        ledger_root = Path(env_dir)
    else:
        ledger_root = PROJECT_ROOT.parent / "枝江记账本"
        if not (ledger_root / "zhijiang_ledger").is_dir():
            ledger_root = PROJECT_ROOT.parent / "枝江欠账本"
    if not (ledger_root / "zhijiang_ledger").is_dir() or not (ledger_root / "backend" / "app.py").is_file():
        return

    try:
        ledger_root_str = str(ledger_root)
        if ledger_root_str not in sys.path:
            sys.path.insert(0, ledger_root_str)

        os.environ.setdefault("LEDGER_PROJECT_ROOT", ledger_root_str)
        os.environ.setdefault("LEDGER_CORPUS_DB_PATH", str(corpus_db_path))

        # 使用独立虚拟父包加载 枝江记账本/backend，避免与主站的 backend 包名冲突
        pkg_name = "_zj_ledger_backend"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(ledger_root / "backend")]
            pkg.__package__ = pkg_name
            sys.modules[pkg_name] = pkg

        sub_pkg_name = f"{pkg_name}.routers"
        if sub_pkg_name not in sys.modules:
            sub_pkg = types.ModuleType(sub_pkg_name)
            sub_pkg.__path__ = [str(ledger_root / "backend" / "routers")]
            sub_pkg.__package__ = sub_pkg_name
            sys.modules[sub_pkg_name] = sub_pkg

        app_mod_name = f"{pkg_name}.app"
        if app_mod_name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                app_mod_name,
                str(ledger_root / "backend" / "app.py"),
                submodule_search_locations=[],
            )
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = pkg_name
            sys.modules[app_mod_name] = mod
            spec.loader.exec_module(mod)
        else:
            mod = sys.modules[app_mod_name]

        from zhijiang_ledger.config import load_config as load_ledger_config

        ledger_cfg = load_ledger_config()
        ledger_cfg.corpus_db_path = corpus_db_path
        ledger_cfg.enable_admin = True
        ledger_app = mod.create_app(enable_admin=True, cfg=ledger_cfg)
        parent_app.mount("/ledger", ledger_app)
    except Exception as exc:
        print(f"[WARN] 挂载本地《枝江记账本》(/ledger) 失败（不影响字幕库主服务）: {exc}")


# 供 Uvicorn 按需懒加载的三种明确实例（避免云端加载 public_app 时触发 local_app/admin 依赖）：
# - backend.app:public_app -> 云端生产只读后端（推荐上云使用）
# - backend.app:local_app  -> 本地含运维与调试台的完整实例
# - backend.app:app        -> 按环境变量 ZJ_ENABLE_ADMIN 自动切换
def __getattr__(name: str) -> FastAPI:
    if name == "public_app":
        inst = create_app(enable_admin=False)
        globals()[name] = inst
        return inst
    if name == "local_app":
        inst = create_app(enable_admin=True)
        globals()[name] = inst
        return inst
    if name == "app":
        inst = create_app()
        globals()[name] = inst
        return inst
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
