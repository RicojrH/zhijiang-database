"""公网 API：只读检索 + 一个严格受限的字幕点击反馈入口."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, Response
from pydantic import BaseModel, Field, field_validator, model_validator

from zhijiang_corpus.config import AppConfig, PROJECT_ROOT, VALID_SCENE_TYPES
from zhijiang_corpus.db import CorpusDB
from zhijiang_corpus.feedback import (
    FEEDBACK_REASON_SET,
    SUBTITLE_FEEDBACK_REASON_SET,
    FeedbackRateLimiter,
    FeedbackSecurityConfig,
    FeedbackService,
    SubtitleNotFoundError,
    clean_feedback_text,
    load_feedback_settings,
    resolve_feedback_client_ip,
)
from zhijiang_corpus.metrics import SiteMetricsDB
from zhijiang_corpus.search import SearchQuery, SearchService

from ..anti_scrape import AntiScrapeConfig, SlidingWindowLimiter, extract_client_ip


class SubtitleFeedbackRequest(BaseModel):
    subtitle_id: int = Field(..., ge=1, description="关联字幕条目 ID")
    search_query: str = Field(default="", max_length=128, description="用户当时的搜索词（纯文本）")
    is_accurate: int = Field(..., description="1=准确，0=不准确")
    reason: Optional[str] = Field(default=None, description="不准确原因枚举")

    @field_validator("subtitle_id", mode="before")
    @classmethod
    def validate_subtitle_id(cls, value: Any) -> int:
        if isinstance(value, bool):
            raise ValueError("subtitle_id 必须是正整数")
        text = str(value).strip()
        if not text.isascii() or not text.isdigit() or len(text) > 19:
            raise ValueError("subtitle_id 必须是正整数")
        parsed = int(text)
        if parsed < 1 or parsed > 9_223_372_036_854_775_807:
            raise ValueError("subtitle_id 超出 SQLite 整数范围")
        return parsed

    @field_validator("search_query", mode="before")
    @classmethod
    def validate_search_query(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, (str, int, float)):
            raise ValueError("search_query 必须是纯文本")
        return clean_feedback_text(value, max_length=128)

    @field_validator("is_accurate", mode="before")
    @classmethod
    def validate_is_accurate(cls, value: Any) -> int:
        if isinstance(value, bool) or value not in (0, 1, "0", "1"):
            raise ValueError("is_accurate 只能是 0 或 1")
        return int(value)

    @field_validator("reason", mode="before")
    @classmethod
    def validate_reason(cls, value: Any) -> Optional[str]:
        if value is None:
            return None
        text = str(value).strip().lower()
        return text or None

    @model_validator(mode="after")
    def validate_reason_for_verdict(self) -> "SubtitleFeedbackRequest":
        if self.is_accurate == 1:
            if self.reason is not None and self.reason not in SUBTITLE_FEEDBACK_REASON_SET:
                raise ValueError("reason 不在预设白名单内")
            self.reason = None
        elif self.reason not in SUBTITLE_FEEDBACK_REASON_SET:
            raise ValueError("不准确时必须选择预设原因")
        return self


class NoResultFeedbackRequest(BaseModel):
    search_query: str = Field(..., min_length=1, max_length=128, description="未命中结果的搜索关键词")
    up_name: str = Field(default="", max_length=64, description="可选：当时筛选的直播间")
    speaker: str = Field(default="", max_length=64, description="可选：当时筛选的发言人")
    scene_type: str = Field(default="", max_length=32, description="可选：当时筛选的场景标签")
    date_from: str = Field(default="", max_length=16, description="可选：起始日期")
    date_to: str = Field(default="", max_length=16, description="可选：截止日期")
    bvid: str = Field(default="", max_length=24, description="可选：限定 BV 号")
    fuzzy: bool = Field(default=True, description="当时是否开启同音模糊扩展")

    @field_validator("search_query", mode="before")
    @classmethod
    def validate_search_query(cls, value: Any) -> str:
        if value is None or not isinstance(value, (str, int, float)):
            raise ValueError("search_query 必须是纯文本")
        cleaned = clean_feedback_text(value, max_length=128)
        if not cleaned:
            raise ValueError("search_query 不能为空")
        return cleaned

    @field_validator("up_name", "speaker", mode="before")
    @classmethod
    def validate_filter_names(cls, value: Any) -> str:
        if value is None:
            return ""
        if not isinstance(value, (str, int, float)):
            raise ValueError("筛选字段必须是纯文本")
        return clean_feedback_text(value, max_length=64)

    @field_validator("scene_type", mode="before")
    @classmethod
    def validate_scene_type(cls, value: Any) -> str:
        if value is None:
            return ""
        return clean_feedback_text(value, max_length=32)

    @field_validator("date_from", "date_to", mode="before")
    @classmethod
    def validate_dates(cls, value: Any) -> str:
        if value is None:
            return ""
        return clean_feedback_text(value, max_length=16)

    @field_validator("bvid", mode="before")
    @classmethod
    def validate_bvid(cls, value: Any) -> str:
        if value is None:
            return ""
        return clean_feedback_text(value, max_length=24)


def _load_announcements() -> List[Dict[str, Any]]:
    """实时读取 config/announcements.json 中的有效公告，改文件即刻生效无需重启服务."""
    env_path = os.getenv("ZJ_ANNOUNCEMENTS_PATH", "").strip()
    path = Path(env_path) if env_path else (PROJECT_ROOT / "config" / "announcements.json")
    if not path.exists():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    items = raw.get("items", []) if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    active_items: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        if item.get("active", True) is False:
            continue
        content = str(item.get("content", "")).strip()
        if not content:
            continue
        level = str(item.get("level", "info")).strip().lower()
        if level not in ("info", "change", "warn", "danger", "purple", "pink", "teal", "gray"):
            level = "info"
        active_items.append(
            {
                "id": str(item.get("id", "")).strip(),
                "tag": str(item.get("tag", "公告")).strip() or "公告",
                "level": level,
                "date": str(item.get("date", "")).strip(),
                "pinned": bool(item.get("pinned", False)),
                "content": content,
            }
        )
    # 置顶优先，同级按日期倒序
    pinned = sorted([x for x in active_items if x["pinned"]], key=lambda x: x["date"], reverse=True)
    normal = sorted([x for x in active_items if not x["pinned"]], key=lambda x: x["date"], reverse=True)
    return pinned + normal


def _extract_client_ip(request: Request) -> str:
    return extract_client_ip(request)


def build_public_router(
    db: CorpusDB,
    cfg: AppConfig,
    *,
    anti_scrape_cfg: Optional[AntiScrapeConfig] = None,
    anti_scrape_limiter: Optional[SlidingWindowLimiter] = None,
) -> APIRouter:
    router = APIRouter(prefix="/api/v1", tags=["Public API"])
    search_svc = SearchService(db)
    metrics_db = SiteMetricsDB(db.db_path.parent / "site_metrics.db")
    guard = anti_scrape_cfg or AntiScrapeConfig(enabled=False)
    feedback_service = FeedbackService(db)
    feedback_security = FeedbackSecurityConfig.from_env()
    feedback_limiter = FeedbackRateLimiter(limit=feedback_security.per_minute_limit)

    @router.get("/health", summary="服务健康检查")
    def health() -> Dict[str, Any]:
        return {"status": "ok", "mode": "public_api"}

    @router.get("/config", summary="读取可即时热更新的一键反馈开关与 B 站 UID")
    def public_config(response: Response) -> Dict[str, Any]:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return load_feedback_settings(PROJECT_ROOT)

    @router.post("/feedback/subtitle", summary="提交字幕识别结果准确度反馈（仅预设点击）")
    def submit_subtitle_feedback(
        body: SubtitleFeedbackRequest,
        request: Request,
        response: Response,
    ) -> Dict[str, Any]:
        settings = load_feedback_settings(PROJECT_ROOT)
        if not settings["enableFeedback"]:
            raise HTTPException(status_code=403, detail="字幕反馈入口已暂时关闭")

        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        client_ip = resolve_feedback_client_ip(request, feedback_security.trusted_proxy_cidrs)
        decision = feedback_limiter.check(client_ip)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=f"反馈过于频繁，请等待 {decision.retry_after} 秒后再试。",
                headers={
                    "Retry-After": str(decision.retry_after),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        try:
            result = feedback_service.submit(
                subtitle_id=body.subtitle_id,
                search_query=body.search_query,
                is_accurate=body.is_accurate,
                reason=body.reason,
                client_ip=client_ip,
                dedup_hours=feedback_security.dedup_hours,
            )
        except SubtitleNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **result}

    @router.post("/feedback/no-result", summary="提交搜索无匹配结果的疑似漏词/识别偏差反馈")
    def submit_no_result_feedback(
        body: NoResultFeedbackRequest,
        request: Request,
        response: Response,
    ) -> Dict[str, Any]:
        settings = load_feedback_settings(PROJECT_ROOT)
        if not settings["enableFeedback"]:
            raise HTTPException(status_code=403, detail="字幕反馈入口已暂时关闭")

        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        client_ip = resolve_feedback_client_ip(request, feedback_security.trusted_proxy_cidrs)
        decision = feedback_limiter.check(client_ip)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        if not decision.allowed:
            raise HTTPException(
                status_code=429,
                detail=f"反馈过于频繁，请等待 {decision.retry_after} 秒后再试。",
                headers={
                    "Retry-After": str(decision.retry_after),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        try:
            result = feedback_service.submit_no_result(
                search_query=body.search_query,
                client_ip=client_ip,
                up_name=body.up_name,
                speaker=body.speaker,
                scene_type=body.scene_type,
                date_from=body.date_from,
                date_to=body.date_to,
                bvid=body.bvid,
                fuzzy=body.fuzzy,
                dedup_hours=feedback_security.dedup_hours,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"ok": True, **result}

    @router.get("/members", summary="获取成员应援色、粉丝名与场景枚举元数据（供前端渲染）")
    def list_members() -> Dict[str, Any]:
        return {
            "members": [
                {
                    "up_name": m.up_name,
                    "uid": m.uid,
                    "official_name": m.official_name,
                    "group": m.group,
                    "fan_name": m.fan_name,
                    "color": m.color,
                }
                for m in cfg.members
            ],
            "scene_types": list(VALID_SCENE_TYPES),
            "site": {
                "author_name": os.getenv("ZJ_AUTHOR_NAME", "没品人类之一"),
                "author_bilibili_url": os.getenv(
                    "ZJ_AUTHOR_BILI_URL", "https://space.bilibili.com/396896138"
                ),
                "author_email": os.getenv("ZJ_AUTHOR_EMAIL", "ricohejr@gmail.com"),
                "github_url": os.getenv("ZJ_GITHUB_URL", ""),
            },
        }

    @router.get("/announcements", summary="站点公告与更新动态（实时读取 config/announcements.json）")
    def announcements(response: Response) -> Dict[str, Any]:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        return {"items": _load_announcements()}

    @router.get("/stats", summary="语料库公开统计信息（实时读取数据库，禁止缓存）")
    def stats(
        request: Request,
        response: Response,
        track: bool = Query(default=False, description="为 true 时记录一次页面访问（UV/PV）"),
    ) -> Dict[str, Any]:
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        raw = db.get_stats()
        try:
            if track:
                visitors = metrics_db.record_visit(
                    _extract_client_ip(request),
                    request.headers.get("user-agent", ""),
                )
            else:
                visitors = metrics_db.get_summary()
        except Exception:
            visitors = {
                "total_uv": 0,
                "total_pv": 0,
                "today_uv": 0,
                "today_pv": 0,
                "total_searches": 0,
                "today_searches": 0,
            }
        # 公网统计不暴露服务器本地磁盘绝对路径，也不公开热搜词条（热搜仅限本地后台查看）
        return {
            "db_size_mb": raw["db_size_mb"],
            "video_parts_total": raw["video_parts_total"],
            "video_parts_ok": raw["video_parts_ok"],
            "video_sessions_ok": raw.get("video_sessions_ok", 0),
            "subtitles_total": raw["subtitles_total"],
            "subtitles_visible": raw["subtitles_visible"],
            "date_min": raw["date_min"],
            "date_max": raw["date_max"],
            "latest_updated_at": raw.get("latest_updated_at"),
            "latest_video": raw.get("latest_video"),
            "announcements": _load_announcements(),
            "visitors": visitors,
            "by_up": raw["by_up"],
            "by_scene": raw["by_scene"],
        }

    @router.get("/search", summary="关键词检索 AI 字幕语料")
    def search(
        request: Request,
        q: str = Query(default="", description="检索关键词（空格分隔多词 AND）"),
        up_name: Optional[str] = Query(
            default=None, description="直播间（所属频道）过滤，支持逗号分隔多个，如 嘉然,向晚"
        ),
        speaker: Optional[str] = Query(
            default=None,
            description="发言人过滤（由声纹识别实现，单播默认本人），支持逗号分隔多个，如 嘉然,乃琳；可与 up_name 直播间组合使用",
        ),
        date_from: Optional[str] = Query(default=None, description="起始日期 YYYY-MM-DD"),
        date_to: Optional[str] = Query(default=None, description="截止日期 YYYY-MM-DD"),
        scene_type: Optional[str] = Query(
            default=None, description="场景过滤，支持逗号分隔，如 solo,duo,group"
        ),
        bvid: Optional[str] = Query(default=None, description="限定单个 BV 号"),
        page: Optional[int] = Query(default=None, ge=1, description="限定单场内具体分 P（需配合 bvid 使用）"),
        start_sec: Optional[float] = Query(default=None, ge=0.0, description="限定单场内起始秒数（需配合 bvid 使用）"),
        end_sec: Optional[float] = Query(default=None, ge=0.0, description="限定单场内截止秒数（需配合 bvid 使用）"),
        context_lines: int = Query(default=0, ge=0, le=10, description="附带前后上下文字幕条数"),
        fuzzy: bool = Query(
            default=True,
            description="开启同音/别称/Tier 3 歧义词模糊扩展（如搜 心宜 同时命中 心仪，搜 小海诺 同时命中 小海螺）",
        ),
        speaker_filter: bool = Query(
            default=False,
            description="向后兼容旧参数；推荐使用独立的 speaker 参数与 up_name 直播间组合筛选",
        ),
        sort: str = Query(default="date_desc", pattern="^(date_desc|date_asc|relevance)$"),
        limit: int = Query(default=20, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        effective_limit = limit
        effective_context_lines = context_lines
        effective_max_offset: Optional[int] = None
        if guard.enabled:
            has_q = bool(q and q.strip())
            has_bvid = bool(bvid and bvid.strip())
            has_date = bool((date_from and date_from.strip()) or (date_to and date_to.strip()))
            if guard.require_search_filter and not (has_q or has_bvid or has_date):
                raise HTTPException(
                    status_code=400,
                    detail="请至少输入关键词、BV号或日期范围后再进行检索。",
                )
            effective_limit = min(limit, guard.max_search_limit)
            effective_context_lines = min(context_lines, guard.max_search_context_lines)
            if has_bvid:
                raw_max_offset = guard.max_session_offset
            elif has_q:
                raw_max_offset = guard.max_search_offset
            else:
                raw_max_offset = guard.max_date_only_offset
            if raw_max_offset > 0:
                effective_max_offset = raw_max_offset
                if offset > effective_max_offset:
                    raise HTTPException(
                        status_code=400,
                        detail=(
                            f"单次检索最多支持翻阅前 {effective_max_offset} 条结果，"
                            "请通过关键词、直播间、发言人或日期缩小筛选范围。"
                        ),
                    )

        has_bvid_param = bool(bvid and bvid.strip())
        if (page is not None or start_sec is not None or end_sec is not None) and not has_bvid_param:
            raise HTTPException(
                status_code=400,
                detail="page / start_sec / end_sec 参数仅支持在指定 bvid 查本场时使用。",
            )
        if start_sec is not None and end_sec is not None and end_sec < start_sec:
            raise HTTPException(
                status_code=400,
                detail="end_sec 不能小于 start_sec。",
            )

        up_list = [x.strip() for x in up_name.split(",") if x.strip()] if up_name else None
        speaker_list = [x.strip() for x in speaker.split(",") if x.strip()] if speaker else None
        scene_list = (
            [x.strip() for x in scene_type.split(",") if x.strip()] if scene_type else None
        )
        req = SearchQuery(
            q=q,
            up_names=up_list,
            speakers=speaker_list,
            date_from=date_from,
            date_to=date_to,
            scene_types=scene_list,
            bvid=bvid,
            page=page,
            start_sec=start_sec,
            end_sec=end_sec,
            include_hidden=False,  # 公网接口始终只返回 is_visible=1
            fuzzy=fuzzy,
            speaker_filter=speaker_filter,
            context_lines=effective_context_lines,
            sort=sort,
            limit=effective_limit,
            offset=offset,
        )
        result = search_svc.search(req)
        if guard.enabled and anti_scrape_limiter is not None:
            returned_items = result.get("items") or []
            if returned_items:
                anti_scrape_limiter.record_items(
                    extract_client_ip(request, config=guard),
                    len(returned_items),
                )
        if effective_max_offset is not None:
            pg = result.get("pagination")
            if isinstance(pg, dict):
                max_page = (effective_max_offset // max(1, effective_limit)) + 1
                total_pages = int(pg.get("total_pages") or 0)
                pg["max_offset"] = effective_max_offset
                pg["max_page"] = max_page
                pg["capped"] = total_pages > max_page
        if offset == 0 and (q.strip() or (bvid and bvid.strip())):
            total_hits = int((result.get("pagination") or {}).get("total") or 0)
            try:
                metrics_db.record_search(
                    q,
                    _extract_client_ip(request),
                    request.headers.get("user-agent", ""),
                    hit_count=total_hits,
                    count_total=True,
                )
            except Exception:
                pass
        return result

    @router.get("/videos", summary="浏览已收录直播回放分 P 列表")
    def list_videos(
        up_name: Optional[str] = None,
        scene_type: Optional[str] = None,
        status: Optional[str] = Query(default="ok", description="默认仅展示已入库字幕的分 P"),
        q: Optional[str] = Query(default=None, description="按 BV 号或标题关键词筛选"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        effective_limit = limit
        if guard.enabled:
            if guard.disable_public_videos:
                raise HTTPException(
                    status_code=404,
                    detail="公网接口已关闭视频列表遍历。",
                )
            effective_limit = min(limit, guard.max_videos_limit)
            if offset > guard.max_videos_offset:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"公网列表最多支持翻阅前 {guard.max_videos_offset} 条记录，"
                        "请通过关键词或直播间条件筛选。"
                    ),
                )
        return search_svc.list_videos(
            up_name=up_name,
            scene_type=scene_type,
            status=status or None,
            q=q,
            include_hidden=False,
            limit=effective_limit,
            offset=offset,
        )

    @router.get("/videos/{bvid}/outline", summary="获取单场直播分 P 结构、时间段导航与分时段话题关键词")
    def video_outline(
        bvid: str,
        bucket_sec: int = Query(default=600, ge=180, le=1800, description="时间段切片宽度（秒），默认 600 秒（10 分钟）"),
    ) -> Dict[str, Any]:
        result = search_svc.get_session_outline(
            bvid=bvid,
            bucket_sec=bucket_sec,
            include_hidden=False,
        )
        if result is None:
            raise HTTPException(status_code=404, detail="未找到该场次的可见字幕大纲。")
        return result

    @router.get("/videos/{bvid}/subtitles", summary="按时间窗口读取某场直播的连续上下文字幕")
    def video_subtitles(
        request: Request,
        bvid: str,
        page: int = Query(default=1, ge=1),
        start_sec: Optional[float] = Query(default=None, ge=0.0),
        end_sec: Optional[float] = Query(default=None, ge=0.0),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> Dict[str, Any]:
        effective_limit = limit
        if guard.enabled:
            if guard.require_subtitle_window and (start_sec is None or end_sec is None):
                raise HTTPException(
                    status_code=400,
                    detail="公网接口仅支持按时间窗口读取前后上下文，请同时指定 start_sec 与 end_sec。",
                )
            if start_sec is not None and end_sec is not None:
                if end_sec < start_sec:
                    raise HTTPException(
                        status_code=400,
                        detail="end_sec 不能小于 start_sec。",
                    )
                if (end_sec - start_sec) > guard.max_subtitle_window_sec:
                    raise HTTPException(
                        status_code=400,
                        detail=f"单次上下文时间窗口不能超过 {int(guard.max_subtitle_window_sec)} 秒。",
                    )
            effective_limit = min(limit, guard.max_subtitle_window_limit)
        result = search_svc.get_subtitle_window(
            bvid=bvid,
            page=page,
            start_sec=start_sec,
            end_sec=end_sec,
            limit=effective_limit,
        )
        if guard.enabled and anti_scrape_limiter is not None:
            returned_items = result.get("items") or []
            if returned_items:
                anti_scrape_limiter.record_items(
                    extract_client_ip(request, config=guard),
                    len(returned_items),
                )
        return result

    return router
