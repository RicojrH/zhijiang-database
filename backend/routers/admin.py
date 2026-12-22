"""本地私有运维管理 API（登录态配置、合集抓取任务、场景修正、数据库优化）.

重要：仅在本地管理模式（ZJ_ENABLE_ADMIN=1）下挂载，云端对外服务默认完全关闭此路由。
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import qrcode
import qrcode.image.svg
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from zhijiang_corpus.bilibili_client import BilibiliClient
from zhijiang_corpus.clip_planner import plan_clip_job
from zhijiang_corpus.cloud_ops import (
    backfill_cloud_metrics,
    deploy_code_and_announcements,
    fetch_cloud_feedback_hotspots,
    fetch_cloud_feedback_list,
    fetch_cloud_hot_searches,
    get_asr_progress,
    get_scene_edit_summary,
    load_announcements_file,
    load_cloud_config,
    patch_cloud_feedback_status,
    save_announcements_file,
    save_cloud_feedback_enabled,
    save_cloud_config,
    setup_ssh_key,
    sync_database_to_cloud,
    sync_scene_tags_to_cloud,
    sync_speakers_to_cloud,
)
from zhijiang_corpus.config import PROJECT_ROOT, VALID_SCENE_TYPES, load_config, save_cookie_to_env
from zhijiang_corpus.db import CorpusDB
from zhijiang_corpus.feedback import (
    FEEDBACK_REASON_OPTIONS,
    FEEDBACK_REASON_SET,
    FeedbackNotFoundError,
    FeedbackService,
    load_feedback_settings,
    save_feedback_settings,
)
from zhijiang_corpus.ingest import (
    VALID_OFFICIAL_SUB_SCOPES,
    get_official_subtitle_upgrade_stats,
    ingest_bvids,
    ingest_from_up,
    parse_bvid_inputs,
    preview_bvid_info,
    upgrade_asr_with_official_subtitles,
)
from zhijiang_corpus.metrics import SiteMetricsDB
from zhijiang_corpus.scene_tagger import run_scene_tagging
from zhijiang_corpus.search import SearchService, build_bilibili_jump_url, format_sec_hms


class ScenePatchRequest(BaseModel):
    page: Optional[int] = Field(default=None, description="为空则更新该 BV 号全部分 P")
    scene_type: Optional[str] = Field(
        default=None,
        description=f"可选值: {', '.join(VALID_SCENE_TYPES)}",
    )
    lock: bool = Field(default=True, description="是否锁定标签避免自动初筛覆盖")
    reason: str = Field(default="manual_admin", description="备注说明")
    is_visible: Optional[int] = Field(default=None, description="1=可见，0=隐藏")


class FeedbackStatusPatchRequest(BaseModel):
    status: Literal[0, 1, 2] = Field(..., description="0=待核实，1=已处理，2=已忽略")


class FeedbackConfigPatchRequest(BaseModel):
    enableFeedback: bool = Field(..., description="是否启用全站反馈入口")


class SubtitlePatchRequest(BaseModel):
    content: str = Field(
        ...,
        min_length=1,
        description="修改后的字幕正文（自动清洗换行与不可见字符，并同步 FTS5 索引）",
    )
    start_sec: Optional[float] = Field(default=None, ge=0.0, description="可选：修改起始秒数")
    end_sec: Optional[float] = Field(default=None, ge=0.0, description="可选：修改结束秒数")


class SubtitleSpeakerPatchRequest(BaseModel):
    speaker_name: str = Field(
        default="",
        description="新发言人标签（嘉然/贝拉/乃琳/向晚/心宜/思诺/其他，支持 + 组合如 嘉然+贝拉，空串表示清空/默认）",
    )


class VideoSpeakersBatchPatchRequest(BaseModel):
    page: Optional[int] = Field(default=None, description="为空则更新该 BV 号全部分 P")
    speaker_name: str = Field(
        default="",
        description="目标发言人标签（嘉然/贝拉/乃琳/向晚/心宜/思诺/其他，支持 + 组合，空串表示清空）",
    )
    from_speaker: Optional[str] = Field(
        default="__ALL__",
        description="可选过滤：__ALL__=全部行，__EMPTY__=仅未标注行，或指定要替换的原发言人标签",
    )
    start_sec: Optional[float] = Field(default=None, ge=0.0, description="可选起始秒数（含）")
    end_sec: Optional[float] = Field(default=None, ge=0.0, description="可选结束秒数（含）")


class VideoReplaceSourceRequest(BaseModel):
    target_bvid: str = Field(min_length=4, description="替换后的新 BV 号（或 B 站链接，须已入库）")
    source_page: Optional[int] = Field(default=None, ge=1, description="为空则隐藏并重定向原 BV 全部分 P")
    target_page: Optional[int] = Field(default=None, ge=1, description="可选：限定重定向至新 BV 的指定分 P")
    inherit_meta: bool = Field(default=True, description="是否将原场次的直播间、直播日期与场景标签继承给新场次")
    reason: str = Field(default="原回放已隐藏，已换源至新数据", description="换源备注")


class CookieSaveRequest(BaseModel):
    cookie: str = Field(min_length=1, description="B 站 Cookie 字符串或单独的 SESSDATA 值")


class IngestStartRequest(BaseModel):
    target: str = Field(default="all", description="UP 简称（如 嘉然）、UID 或 all")
    limit: int = Field(default=5, ge=0, le=5000, description="每位 UP 抓取条数，0 表示抓取该合集全部")
    since_date: Optional[str] = Field(default=None, description="起始日期 YYYY-MM-DD")
    until_date: Optional[str] = Field(default=None, description="截止日期 YYYY-MM-DD")
    bvids: List[str] = Field(default_factory=list, description="可选：直接指定若干 BV 号或 B 站视频链接抓取")
    up_name_override: Optional[str] = Field(default=None, description="按 BV 抓取时手动指定归属直播间（如 嘉然 / A-SOUL）")
    pages: Optional[List[int]] = Field(default=None, description="按 BV 抓取时仅抓取指定分 P 列表")
    pub_date_override: Optional[str] = Field(default=None, description="按 BV 抓取时覆盖直播日期 YYYY-MM-DD")
    scene_type_override: Optional[str] = Field(default=None, description="按 BV 抓取时直接指定并锁定场景标签")
    auto_tag_scenes: bool = Field(default=True, description="抓取结束后自动执行轻量场景初筛")
    force: bool = Field(default=False, description="是否覆盖已入库分 P")
    retry_no_sub: bool = Field(default=False, description="是否重试此前无字幕分 P")


class ClipPlanRequest(BaseModel):
    subtitle_ids: List[int] = Field(default_factory=list)
    custom_segments: List[Dict[str, Any]] = Field(default_factory=list)
    pad_before_sec: float = Field(default=1.5, ge=0.0, le=30.0)
    pad_after_sec: float = Field(default=1.5, ge=0.0, le=30.0)
    merge_gap_sec: float = Field(default=3.0, ge=0.0, le=60.0)
    output_name: str = Field(default="zhijiang_compilation.mp4")


class CloudConfigRequest(BaseModel):
    cloud_host: str = Field(min_length=1, description="例如 root@47.xx.xx.xx")
    cloud_app_dir: str = Field(default="/opt/zhijiang")
    public_url: str = Field(default="https://zjdb.mprlzy.top")
    ingest_limit: int = Field(default=10, ge=1, le=500)


class SshKeySetupRequest(BaseModel):
    cloud_host: Optional[str] = None
    ssh_password: str = Field(min_length=1, description="仅本次请求内存使用，绝不落盘")


class CloudJobRequest(BaseModel):
    mode: str = Field(
        default="db_sync_only",
        pattern="^(full_sync|db_sync_only|scene_tags_only|speakers_only|code_and_announcements|backfill_metrics)$",
    )
    ssh_password: Optional[str] = Field(default=None, description="未配置免密密钥时临时传入，绝不落盘")
    ingest_limit: int = Field(default=10, ge=1, le=500)
    run_asr: bool = Field(default=False, description="full_sync 时是否自动执行 GPU 补录")
    also_publish_announcements: bool = Field(default=True, description="同步时一并发布本地公告")
    only_locked_tags: bool = Field(default=True, description="scene_tags_only 时是否仅同步人工锁定标签")


class AnnouncementItemModel(BaseModel):
    id: str = ""
    tag: str = "公告"
    level: str = "info"
    date: str = ""
    pinned: bool = False
    active: bool = True
    content: str = ""


class AnnouncementsSaveRequest(BaseModel):
    items: List[AnnouncementItemModel] = Field(default_factory=list)


class AsrStartRequest(BaseModel):
    mode: str = Field(
        default="new_only",
        pattern="^(new_only|retranscribe_asr|retranscribe_whisper|retranscribe_legacy|official_fuse|retranscribe_all)$",
    )
    engine: str = Field(default="qwen3", pattern="^(qwen3|whisper|auto)$")
    model: Optional[str] = None
    processes: int = Field(default=1, ge=1, le=4)
    batch_size: Optional[int] = Field(default=None, ge=1, le=32)
    beam_size: int = Field(default=2, ge=1, le=5)
    bvid: Optional[str] = None
    up_name: Optional[str] = None
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    days: Optional[int] = Field(default=None, ge=0, le=3650)
    source_lan: Optional[str] = None
    include_asr_empty: bool = False
    shortest_first: bool = False
    auto_voiceprint: bool = False
    force: bool = False
    hf_mirror: bool = False
    limit: int = Field(default=0, ge=0, le=5000)


class VoiceprintStartRequest(BaseModel):
    scope: str = Field(default="multi_and_watch", pattern="^(multi_and_watch|multi_only|all)$")
    device: str = Field(default="auto", pattern="^(auto|cuda|cpu)$")
    batch_size: int = Field(default=128, ge=8, le=256)
    processes: int = Field(default=1, ge=1, le=4)
    threads: int = Field(default=4, ge=1, le=8)
    bvid: Optional[str] = None
    page: Optional[int] = Field(default=None, ge=1, le=500)
    candidates: Optional[str | List[str]] = None
    force: bool = False
    limit: int = Field(default=0, ge=0, le=5000)


class ArchiveSyncStartRequest(BaseModel):
    mode: str = Field(
        default="erchuang_all",
        pattern="^(erchuang_all|erchuang_tags_only|feishu_early|all|dry_run)$",
        description="erchuang_all=二创计画补漏+校准标签, erchuang_tags_only=仅校准标签, feishu_early=飞书早期补录, all=全部, dry_run=仅预览",
    )
    refresh_erchuang: bool = Field(default=True, description="是否实时从 B 站刷新二创计画 10 个合集最新清单")
    cutoff_date: str = Field(default="2021-08-19", description="飞书早期录播截止日期 YYYY-MM-DD")
    delay: float = Field(default=0.55, ge=0.2, le=5.0, description="B 站请求间隔秒数")


class OfficialSubtitleCheckRequest(BaseModel):
    scope: str = Field(
        default="all",
        pattern="^(all|asr_only|no_sub_only)$",
        description="检测范围：all=全部过往无官方字幕分P（ASR+无字幕+空语音）, asr_only=仅ASR分P, no_sub_only=仅无字幕与空语音",
    )
    bvid: Optional[str] = Field(default=None, description="可选：限定检测指定 BV 号（支持逗号分隔）")
    page: Optional[int] = Field(default=None, ge=1, description="可选：限定指定分 P")
    up_name: Optional[str] = Field(default=None, description="可选：限定主播简称")
    date_from: Optional[str] = Field(default=None, description="可选：起始日期 YYYY-MM-DD")
    date_to: Optional[str] = Field(default=None, description="可选：截止日期 YYYY-MM-DD")
    days: int = Field(default=0, ge=0, le=3650, description="快捷限定最近 N 天内（0=全量历史）")
    limit: int = Field(default=0, ge=0, le=5000, description="最多检测分 P 数（0=全部）")
    delay: Optional[float] = Field(default=None, ge=0.0, le=10.0, description="可选：覆盖请求间隔秒数")
    dry_run: bool = Field(default=False, description="仅检测预览哪些分 P 有新官方字幕，不覆盖数据库")
    include_hidden: bool = Field(default=False, description="是否包含已软隐藏的分 P")
    auto_tag_scenes: bool = Field(default=True, description="覆盖后对 unknown 场次自动场景初筛")


def _normalize_cookie_input(raw: str) -> str:
    text = (raw or "").strip()
    if "=" not in text and text:
        return f"SESSDATA={text}"
    return text


def _make_qr_svg_data_uri(url: str) -> str:
    qr = qrcode.QRCode(box_size=8, border=2)
    qr.add_data(url)
    qr.make(fit=True)
    img = qr.make_image(image_factory=qrcode.image.svg.SvgPathImage)
    buf = io.BytesIO()
    img.save(buf)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _parse_utc_iso_ts(raw: Any) -> Optional[float]:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None


def _format_eta_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 45:
        return "不到 1 分钟"
    if sec < 600:
        mins, rem = divmod(sec, 60)
        return f"约 {mins} 分 {rem} 秒" if rem > 0 else f"约 {mins} 分钟"
    if sec < 3600:
        mins = int(round(sec / 60.0))
        return f"约 {mins} 分钟"
    if sec < 86400:
        hours = sec // 3600
        mins = (sec % 3600) // 60
        return f"约 {hours} 小时 {mins} 分钟" if mins > 0 else f"约 {hours} 小时"
    days = sec // 86400
    hours = (sec % 86400) // 3600
    return f"约 {days} 天 {hours} 小时" if hours > 0 else f"约 {days} 天"


def _format_eta_clock(finish_ts: float, now_ts: Optional[float] = None) -> str:
    now_dt = datetime.fromtimestamp(now_ts if now_ts is not None else time.time()).astimezone()
    fin_dt = datetime.fromtimestamp(finish_ts).astimezone()
    day_diff = (fin_dt.date() - now_dt.date()).days
    hm = fin_dt.strftime("%H:%M")
    if day_diff == 0:
        return f"今天 {hm}"
    if day_diff == 1:
        return f"明天 {hm}"
    if day_diff == 2:
        return f"后天 {hm}"
    return fin_dt.strftime("%m-%d %H:%M")


def _normalize_eta_samples(
    samples: Sequence[Tuple[Any, ...]],
    *,
    now: float,
) -> List[Tuple[float, int, str]]:
    out: List[Tuple[float, int, str]] = []
    for item in samples:
        if not item or len(item) < 2:
            continue
        ts_val = item[0]
        if not ts_val:
            continue
        ts = float(ts_val)
        if ts > now + 30.0:
            continue
        dur = max(15, int(item[1] or 0))
        run_id = str(item[2] or "").strip() if len(item) >= 3 else ""
        out.append((ts, dur, run_id))
    out.sort(key=lambda x: x[0])
    return out


def _split_contiguous_runs(
    ordered: Sequence[Tuple[float, int, str]],
    *,
    max_gap_sec: float = 600.0,
) -> List[List[Tuple[float, int, str]]]:
    """按相邻间隔与 run_id 边界将升序样本切分为多段连续跑批，避免跨暂停或跨任务间隔稀释速率."""
    if not ordered:
        return []
    runs: List[List[Tuple[float, int, str]]] = [[ordered[0]]]
    for cur in ordered[1:]:
        prev = runs[-1][-1]
        same_run = (not prev[2]) or (not cur[2]) or (prev[2] == cur[2])
        if same_run and (cur[0] - prev[0]) <= max_gap_sec:
            runs[-1].append(cur)
        else:
            runs.append([cur])
    return runs


def _extract_contiguous_run(
    samples: Sequence[Tuple[Any, ...]],
    *,
    max_gap_sec: float = 600.0,
    max_items: int = 24,
) -> List[Tuple[float, int, str]]:
    """从按时间升序排列的样本末尾截取最近一段连续运行的批次，避免跨暂停或跨任务间隔稀释速率."""
    if not samples:
        return []
    norm: List[Tuple[float, int, str]] = [
        (
            float(s[0]),
            max(15, int(s[1] or 0)),
            str(s[2] or "").strip() if len(s) >= 3 else "",
        )
        for s in samples
    ]
    out: List[Tuple[float, int, str]] = [norm[-1]]
    for idx in range(len(norm) - 2, -1, -1):
        if len(out) >= max_items:
            break
        cur = norm[idx]
        nxt = out[-1]
        if cur[2] and nxt[2] and cur[2] != nxt[2]:
            break
        if (nxt[0] - cur[0]) > max_gap_sec:
            break
        out.append(cur)
    out.reverse()
    return out


def _extract_latest_valid_run(
    ordered: Sequence[Tuple[float, int, str]],
    *,
    max_gap_sec: float = 600.0,
    min_items: int = 3,
    min_span_sec: float = 10.0,
    max_items: int = 24,
) -> List[Tuple[float, int, str]]:
    """空闲参考模式下，从新到旧寻找最近一段有效连续跑批，避免单场零星补录盖掉批量参考速率."""
    for run in reversed(_split_contiguous_runs(ordered, max_gap_sec=max_gap_sec)):
        tail = run[-max_items:]
        if len(tail) >= min_items and (tail[-1][0] - tail[0][0]) >= min_span_sec:
            return tail
    return []


def _collect_pooled_run_totals(
    runs: Sequence[Sequence[Tuple[float, int, str]]],
    *,
    max_intervals: int = 36,
    min_run_items: int = 3,
    min_run_span_sec: float = 10.0,
) -> Tuple[float, float, int]:
    """从新到旧汇总若干有效连续跑批的内部 (audio_sec, wall_sec, interval_count)，严格剔除批次间空闲间隔."""
    need = max(0, int(max_intervals))
    tot_audio = 0.0
    tot_wall = 0.0
    tot_intervals = 0
    for run in reversed(runs):
        if need <= 0:
            break
        if len(run) < min_run_items or (run[-1][0] - run[0][0]) < min_run_span_sec:
            continue
        take_intervals = min(len(run) - 1, need)
        if take_intervals <= 0:
            continue
        sub = run[-(take_intervals + 1) :]
        wall = sub[-1][0] - sub[0][0]
        if wall <= 0.0:
            continue
        tot_audio += float(sum(d for _, d, _ in sub[1:]))
        tot_wall += wall
        tot_intervals += take_intervals
        need -= take_intervals
    return tot_audio, tot_wall, tot_intervals


def compute_eta_from_samples(
    samples: Sequence[Tuple[Any, ...]],
    *,
    remaining_parts: int,
    remaining_audio_sec: float,
    running: bool,
    started_at: Optional[float] = None,
    now_ts: Optional[float] = None,
    label: str = "",
    window_parts: int = 36,
) -> Dict[str, Any]:
    """按近期最多 window_parts 场的端到端均值（audio_sec / wall_sec）估算剩余耗时与预计完成时刻.

    运行初期样本数不足 window_parts 时，自动与最近 72 小时同类有效跑批的均值平滑融合，
    彻底消除单场静音/密话差异（如安静游戏回 250x vs 密集团播 110x）引发的剧烈 ETA 跳动。
    """
    now = float(now_ts if now_ts is not None else time.time())
    rem_parts = max(0, int(remaining_parts))
    rem_audio = max(0.0, float(remaining_audio_sec))
    rem_hours = round(rem_audio / 3600.0, 1)
    eff_window = max(6, int(window_parts))

    if rem_parts <= 0:
        return {
            "available": False,
            "status": "done",
            "label": label,
            "remaining_parts": 0,
            "remaining_hours": 0.0,
            "summary_text": "已全部完成",
        }

    ordered = _normalize_eta_samples(samples, now=now)

    if running:
        cutoff = (float(started_at) - 2.0) if started_at else (now - 1800.0)
        session_samples = [s for s in ordered if s[0] >= cutoff]
        recent = _extract_contiguous_run(session_samples, max_gap_sec=600.0, max_items=eff_window + 1)

        sess_wall = 0.0
        sess_audio = 0.0
        sess_intervals = 0
        if len(recent) >= 2 and (recent[-1][0] - recent[0][0]) >= 8.0:
            sess_wall = recent[-1][0] - recent[0][0]
            sess_audio = float(sum(d for _, d, _ in recent[1:]))
            sess_intervals = len(recent) - 1
            avg_gap = sess_wall / max(1, sess_intervals)
            since_last = max(0.0, now - recent[-1][0])
            if since_last > max(120.0, 2.5 * avg_gap):
                sess_wall = max(sess_wall, now - recent[0][0])
        elif len(recent) >= 1 and started_at is not None and (recent[-1][0] - float(started_at)) >= 4.0:
            sess_wall = max(4.0, recent[-1][0] - float(started_at))
            since_last = max(0.0, now - recent[-1][0])
            if since_last > max(120.0, 2.5 * (sess_wall / len(recent))):
                sess_wall = max(sess_wall, now - float(started_at))
            sess_audio = float(sum(d for _, d, _ in recent))
            sess_intervals = len(recent)
        elif len(recent) >= 2 and (recent[-1][0] - recent[0][0]) >= 4.0:
            sess_wall = recent[-1][0] - recent[0][0]
            sess_audio = float(sum(d for _, d, _ in recent[1:]))
            sess_intervals = len(recent) - 1
        else:
            return {
                "available": False,
                "status": "warming_up",
                "label": label,
                "remaining_parts": rem_parts,
                "remaining_hours": rem_hours,
                "summary_text": "测速中（首个分P完成后显示）",
            }

        # 当本轮已完成场次不足 eff_window 时，用近 72h 历史有效跑批平滑补足至 eff_window 场均值
        hist_audio = 0.0
        hist_wall = 0.0
        hist_intervals = 0
        need_hist = max(0, eff_window - sess_intervals)
        if need_hist > 0:
            prior_cut_hi = recent[0][0] - 0.001
            prior_samples = [
                s for s in ordered
                if (now - 72.0 * 3600.0) <= s[0] < prior_cut_hi
                and (not recent[0][2] or s[2] != recent[0][2])
            ]
            prior_runs = _split_contiguous_runs(prior_samples, max_gap_sec=600.0)
            hist_audio, hist_wall, hist_intervals = _collect_pooled_run_totals(
                prior_runs,
                max_intervals=need_hist,
                min_run_items=3,
                min_run_span_sec=10.0,
            )
            # 若硬件/引擎发生显著切换（本轮已跑 >=8 场且均值与历史相差 >=2.5 倍），放弃旧基线以紧跟新速率
            if sess_intervals >= 8 and hist_wall > 0.0 and sess_wall > 0.0:
                s_spd = sess_audio / sess_wall
                h_spd = hist_audio / hist_wall
                if s_spd > 0.0 and h_spd > 0.0:
                    ratio = max(s_spd, h_spd) / min(s_spd, h_spd)
                    if ratio >= 2.5:
                        hist_audio = hist_wall = 0.0
                        hist_intervals = 0

        tot_wall = max(1.0, sess_wall + hist_wall)
        tot_audio = sess_audio + hist_audio
        tot_intervals = sess_intervals + hist_intervals
        speed_x = tot_audio / tot_wall
        parts_per_sec = tot_intervals / tot_wall
        sample_count = tot_intervals

        if rem_audio > 0.0 and speed_x > 0.0:
            eta_sec = rem_audio / speed_x
        elif parts_per_sec > 0.0:
            eta_sec = rem_parts / parts_per_sec
        else:
            return {
                "available": False,
                "status": "warming_up",
                "label": label,
                "remaining_parts": rem_parts,
                "remaining_hours": rem_hours,
                "summary_text": "测速中（首个分P完成后显示）",
            }

        eta_sec = max(1.0, min(eta_sec, 30.0 * 86400.0))
        finish_ts = now + eta_sec
        rem_text = _format_eta_duration(eta_sec)
        finish_text = _format_eta_clock(finish_ts, now_ts=now)
        return {
            "available": True,
            "status": "running",
            "label": label,
            "remaining_sec": int(round(eta_sec)),
            "remaining_text": rem_text,
            "finish_time_text": finish_text,
            "finish_ts": int(round(finish_ts)),
            "speed_x": round(speed_x, 1),
            "parts_per_hour": round(parts_per_sec * 3600.0, 1),
            "sample_parts": sample_count,
            "remaining_parts": rem_parts,
            "remaining_hours": rem_hours,
            "summary_text": f"预计完成：{finish_text}（剩余{rem_text} · 近 {sample_count} 场均速 {speed_x:.0f}x）",
        }

    # 空闲状态：汇总最近 72 小时内有效连续跑批的最近 eff_window 场均值（与启动后首场无缝衔接）
    hist_runs = _split_contiguous_runs(
        [s for s in ordered if s[0] >= now - 72.0 * 3600.0],
        max_gap_sec=600.0,
    )
    hist_audio, hist_wall, hist_intervals = _collect_pooled_run_totals(
        hist_runs,
        max_intervals=eff_window,
        min_run_items=3,
        min_run_span_sec=10.0,
    )
    if hist_intervals >= 2 and hist_wall >= 10.0:
        speed_x = hist_audio / max(1.0, hist_wall)
        parts_per_sec = hist_intervals / max(1.0, hist_wall)
        eta_sec = (rem_audio / speed_x) if (rem_audio > 0.0 and speed_x > 0.0) else (rem_parts / max(1e-6, parts_per_sec))
        eta_sec = max(1.0, min(eta_sec, 30.0 * 86400.0))
        rem_text = _format_eta_duration(eta_sec)
        return {
            "available": True,
            "status": "idle_ref",
            "label": label,
            "remaining_sec": int(round(eta_sec)),
            "remaining_text": rem_text,
            "finish_time_text": "",
            "finish_ts": None,
            "speed_x": round(speed_x, 1),
            "parts_per_hour": round(parts_per_sec * 3600.0, 1),
            "sample_parts": hist_intervals,
            "remaining_parts": rem_parts,
            "remaining_hours": rem_hours,
            "summary_text": f"参考耗时：{rem_text}（按近 {hist_intervals} 场均速 {speed_x:.0f}x 估算，启动后实时更新）",
        }

    return {
        "available": False,
        "status": "idle",
        "label": label,
        "remaining_parts": rem_parts,
        "remaining_hours": rem_hours,
        "summary_text": "空闲（启动任务后自动估算完成时间）",
    }


def build_admin_router(db: CorpusDB) -> APIRouter:
    router = APIRouter(prefix="/api/v1/admin", tags=["Local Admin API (Private)"])
    feedback_service = FeedbackService(db)

    ingest_lock = threading.Lock()
    ingest_state: Dict[str, Any] = {
        "running": False,
        "current_target": "",
        "logs": [],
        "last_summary": "",
        "last_finished_at": None,
        "last_bvids": [],
        "last_no_subtitle_bvids": [],
    }

    def _append_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with ingest_lock:
            ingest_state["logs"].append(f"[{ts}] {msg}")
            if len(ingest_state["logs"]) > 500:
                ingest_state["logs"] = ingest_state["logs"][-500:]

    @router.get("/auth/status", summary="检查本地 B 站 Cookie 登录态")
    def auth_status() -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        if not cfg.bilibili_cookie:
            return {"is_login": False, "uname": "", "mid": 0, "has_sessdata": False}
        try:
            with BilibiliClient(cookie=cfg.bilibili_cookie, delay=0.0, jitter=0.0) as bili:
                return bili.verify_login()
        except Exception as exc:
            return {
                "is_login": False,
                "uname": "",
                "mid": 0,
                "has_sessdata": bool("SESSDATA=" in cfg.bilibili_cookie),
                "error": str(exc),
            }

    @router.post("/auth/cookie", summary="保存手动粘贴的 B 站 Cookie 至 .env")
    def auth_save_cookie(body: CookieSaveRequest) -> Dict[str, Any]:
        cookie_str = _normalize_cookie_input(body.cookie)
        save_cookie_to_env(cookie_str)
        with BilibiliClient(cookie=cookie_str, delay=0.0, jitter=0.0) as bili:
            info = bili.verify_login()
        return {"saved": True, **info}

    @router.post("/auth/qrcode", summary="生成 B 站官方扫码登录二维码")
    def auth_generate_qrcode() -> Dict[str, Any]:
        try:
            qr = BilibiliClient.generate_login_qrcode()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"生成 B 站登录二维码失败: {exc}")
        return {
            "qrcode_key": qr["qrcode_key"],
            "url": qr["url"],
            "qr_svg_data_uri": _make_qr_svg_data_uri(qr["url"]),
        }

    @router.get("/auth/qrcode/poll", summary="轮询 B 站扫码登录状态")
    def auth_poll_qrcode(qrcode_key: str = Query(..., min_length=4)) -> Dict[str, Any]:
        res = BilibiliClient.poll_login_qrcode(qrcode_key)
        code = int(res.get("code", -1))
        status_map = {
            0: "登录成功！Cookie 已自动保存到本地 .env",
            86101: "等待手机 B 站 App 扫码...",
            86090: "已扫码，请在手机上点击确认登录...",
            86038: "二维码已失效，请重新生成",
        }
        if code == 0 and res.get("cookie"):
            save_cookie_to_env(res["cookie"])
        return {
            "code": code,
            "message": res.get("message", ""),
            "status_text": status_map.get(code, res.get("message", "")),
        }

    @router.get("/ingest/preview-bvid", summary="预检指定 BV 号或 B 站链接的视频详情、分 P 与入库状态")
    def preview_bvid(bvid: str = Query(..., min_length=4, description="BV 号或 B 站视频链接")) -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        try:
            return preview_bvid_info(db, cfg, bvid)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"获取 B 站视频信息失败: {exc}")

    @router.post("/ingest/start", summary="启动后台增量抓取任务")
    def start_ingest(body: IngestStartRequest) -> Dict[str, Any]:
        parsed_bvids: List[str] = []
        if body.bvids:
            parsed_bvids = parse_bvid_inputs(body.bvids)
            if not parsed_bvids:
                raise HTTPException(
                    status_code=400,
                    detail="未从输入中识别出有效 BV 号，请检查格式（如 BV1xx411c7mD 或完整 B 站视频链接）",
                )
        if body.scene_type_override and body.scene_type_override.strip():
            if body.scene_type_override.strip() not in VALID_SCENE_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"无效 scene_type_override，可选值: {VALID_SCENE_TYPES}",
                )
        if body.pub_date_override and body.pub_date_override.strip():
            import re as _re
            if not _re.match(r"^\d{4}-\d{2}-\d{2}$", body.pub_date_override.strip()):
                raise HTTPException(
                    status_code=400,
                    detail="pub_date_override 格式无效，请使用 YYYY-MM-DD",
                )
        clean_pages: Optional[List[int]] = None
        if body.pages:
            clean_pages = sorted({int(p) for p in body.pages if int(p) >= 1})
            if not clean_pages:
                clean_pages = None

        with ingest_lock:
            if ingest_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有抓取任务正在运行")
            ingest_state["running"] = True
            ingest_state["logs"] = []
            ingest_state["current_target"] = (
                f"指定 BV ({', '.join(parsed_bvids[:3])}{'...' if len(parsed_bvids) > 3 else ''})"
                if parsed_bvids
                else body.target
            )
            ingest_state["last_summary"] = ""
            ingest_state["last_bvids"] = list(parsed_bvids)
            ingest_state["last_no_subtitle_bvids"] = []

        def _worker() -> None:
            try:
                cfg = load_config(db_path=db.db_path)
                total_ok = 0
                total_lines = 0
                total_skip = 0
                total_no_sub = 0
                total_pending_login = 0
                total_fail = 0
                no_sub_bvids: List[str] = []

                if parsed_bvids:
                    meta_hints = []
                    if body.up_name_override:
                        meta_hints.append(f"直播间={body.up_name_override}")
                    if clean_pages:
                        meta_hints.append(f"分P={','.join(map(str, clean_pages))}")
                    if body.pub_date_override:
                        meta_hints.append(f"日期={body.pub_date_override}")
                    if body.scene_type_override:
                        meta_hints.append(f"场景={body.scene_type_override}")
                    if body.force:
                        meta_hints.append("强制覆盖")
                    if body.retry_no_sub:
                        meta_hints.append("重试无字幕")
                    hint_str = f"（{'，'.join(meta_hints)}）" if meta_hints else ""
                    _append_log(f"开始按指定 BV 号抓取 ({len(parsed_bvids)} 个){hint_str}...")
                    s = ingest_bvids(
                        db,
                        cfg,
                        parsed_bvids,
                        up_name_override=body.up_name_override,
                        pages_filter=clean_pages,
                        pub_date_override=body.pub_date_override,
                        scene_type_override=body.scene_type_override,
                        auto_tag_scenes=body.auto_tag_scenes,
                        force=body.force,
                        retry_no_sub=body.retry_no_sub,
                        progress_cb=_append_log,
                    )
                    total_ok += s.parts_ok
                    total_lines += s.lines_inserted
                    total_skip += s.parts_skipped
                    total_no_sub += s.parts_no_subtitle
                    total_pending_login += s.parts_pending_login
                    total_fail += s.parts_failed
                    no_sub_bvids.extend(s.no_subtitle_bvids)
                else:
                    targets = (
                        [m.up_name for m in cfg.members]
                        if body.target.lower() == "all"
                        else [body.target]
                    )
                    eff_limit = None if body.limit == 0 else body.limit
                    for t in targets:
                        with ingest_lock:
                            ingest_state["current_target"] = t
                        s = ingest_from_up(
                            db,
                            cfg,
                            t,
                            limit=eff_limit,
                            source="auto",
                            since_date=body.since_date,
                            until_date=body.until_date,
                            force=body.force,
                            retry_no_sub=body.retry_no_sub,
                            progress_cb=_append_log,
                        )
                        total_ok += s.parts_ok
                        total_lines += s.lines_inserted
                        total_skip += s.parts_skipped
                        total_no_sub += s.parts_no_subtitle
                        total_pending_login += s.parts_pending_login
                        total_fail += s.parts_failed
                        no_sub_bvids.extend(s.no_subtitle_bvids)

                    if body.auto_tag_scenes and total_ok > 0:
                        _append_log("正在执行轻量场景初筛...")
                        tagged = run_scene_tagging(db, cfg, only_unknown=True, dry_run=False)
                        _append_log(f"场景初筛完成，更新 {len(tagged)} 个分 P。")

                summary_str = (
                    f"成功分P {total_ok}，新增字幕 {total_lines} 条，"
                    f"无字幕(待ASR) {total_no_sub}，跳过 {total_skip}，"
                    f"待登录 {total_pending_login}，失败 {total_fail}"
                )
                _append_log(f"任务结束：{summary_str}")
                with ingest_lock:
                    ingest_state["last_summary"] = summary_str
                    ingest_state["last_no_subtitle_bvids"] = list(dict.fromkeys(no_sub_bvids))
            except Exception as exc:
                _append_log(f"抓取任务异常中止：{exc}")
                with ingest_lock:
                    ingest_state["last_summary"] = f"异常: {exc}"
            finally:
                with ingest_lock:
                    ingest_state["running"] = False
                    ingest_state["current_target"] = ""
                    ingest_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_worker, daemon=True).start()
        return {
            "started": True,
            "target": body.target,
            "limit": body.limit,
            "bvids": parsed_bvids,
        }

    @router.get("/ingest/status", summary="查询后台抓取实时进度与日志")
    def ingest_status() -> Dict[str, Any]:
        with ingest_lock:
            return dict(ingest_state)

    @router.post("/scenes/tag", summary="触发轻量规则场景初筛")
    def api_tag_scenes(only_unknown: bool = False) -> Dict[str, Any]:
        cfg = load_config(db_path=db.db_path)
        res = run_scene_tagging(db, cfg, only_unknown=only_unknown, dry_run=False)
        skipped = sum(1 for r in res if r.skipped_locked)
        return {"processed": len(res), "skipped_locked": skipped}

    @router.patch("/videos/{bvid}/scene", summary="人工修正并锁定场景标签或可见性")
    def patch_video_scene(bvid: str, body: ScenePatchRequest) -> Dict[str, Any]:
        updated = 0
        if body.scene_type is not None:
            if body.scene_type not in VALID_SCENE_TYPES:
                raise HTTPException(
                    status_code=400,
                    detail=f"无效 scene_type，可选值: {VALID_SCENE_TYPES}",
                )
            updated += db.update_scene_type(
                bvid,
                body.page,
                body.scene_type,
                confidence=1.0,
                reason=body.reason,
                lock=body.lock,
            )
        if body.is_visible is not None:
            updated += db.update_visibility(bvid, body.page, body.is_visible)
        if updated == 0:
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}")
        return {"status": "ok", "bvid": bvid, "page": body.page, "affected_rows": updated}

    @router.get("/subtitles/locate", summary="按 BV、分P、时间或原文精准定位字幕在本场分页中的位置")
    def locate_subtitle_in_session(
        bvid: str = Query(..., min_length=2),
        page: int = Query(default=1, ge=1),
        start_sec: Optional[float] = Query(default=None, ge=0.0),
        end_sec: Optional[float] = Query(default=None, ge=0.0),
        content: str = Query(default=""),
        subtitle_id: Optional[int] = Query(default=None, ge=1),
        limit: int = Query(default=20, ge=1, le=200),
        sort: str = Query(default="date_desc", pattern="^(date_desc|date_asc)$"),
    ) -> Dict[str, Any]:
        res = db.locate_subtitle_in_session(
            bvid,
            page=page,
            start_sec=start_sec,
            end_sec=end_sec,
            content=content,
            subtitle_id=subtitle_id,
            limit=limit,
            sort=sort,
        )
        if not res.get("found"):
            raise HTTPException(
                status_code=404,
                detail="本地语料库未定位到该条字幕（可能尚未增量同步或该场次字幕已改写）",
            )
        return {
            **res,
            "start_hms": format_sec_hms(res["start_sec"]),
            "end_hms": format_sec_hms(res["end_sec"]),
            "jump_url": build_bilibili_jump_url(res["bvid"], res["page"], res["start_sec"]),
        }

    @router.patch("/subtitles/{subtitle_id}", summary="人工修改单条字幕正文与起止时间")
    def patch_subtitle_content(subtitle_id: int, body: SubtitlePatchRequest) -> Dict[str, Any]:
        if (
            body.start_sec is not None
            and body.end_sec is not None
            and body.end_sec < body.start_sec
        ):
            raise HTTPException(status_code=400, detail="结束秒数不能小于起始秒数")
        try:
            res = db.update_subtitle_content(
                subtitle_id,
                body.content,
                start_sec=body.start_sec,
                end_sec=body.end_sec,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if res is None:
            raise HTTPException(status_code=404, detail=f"未找到字幕记录: {subtitle_id}")
        return {
            "status": "ok",
            **res,
            "start_hms": format_sec_hms(res["start_sec"]),
            "end_hms": format_sec_hms(res["end_sec"]),
            "jump_url": build_bilibili_jump_url(res["bvid"], res["page"], res["start_sec"]),
        }

    @router.patch("/subtitles/{subtitle_id}/speaker", summary="人工修正单条字幕的发言人标签")
    def patch_subtitle_speaker(subtitle_id: int, body: SubtitleSpeakerPatchRequest) -> Dict[str, Any]:
        try:
            res = db.update_subtitle_speaker(subtitle_id, body.speaker_name, confidence=1.0)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if res is None:
            raise HTTPException(status_code=404, detail=f"未找到字幕记录: {subtitle_id}")
        return {"status": "ok", **res}

    @router.patch("/videos/{bvid}/speakers", summary="按场次/分P/时间段批量修正发言人标签")
    def patch_video_speakers(bvid: str, body: VideoSpeakersBatchPatchRequest) -> Dict[str, Any]:
        if (
            body.start_sec is not None
            and body.end_sec is not None
            and body.start_sec > body.end_sec
        ):
            raise HTTPException(status_code=400, detail="起始秒数不能大于结束秒数")
        try:
            res = db.batch_update_video_speakers(
                bvid,
                body.page,
                body.speaker_name,
                from_speaker=body.from_speaker,
                start_sec=body.start_sec,
                end_sec=body.end_sec,
                confidence=1.0,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not res.get("found"):
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}")
        return {"status": "ok", **res}

    @router.delete("/videos/{bvid}", summary="彻底删除已入库的指定场次分 P（或整个 BV 号全部分 P）")
    def delete_video(
        bvid: str,
        page: Optional[int] = Query(
            default=None,
            ge=1,
            description="指定分 P；留空则删除该 BV 号的全部分 P",
        ),
    ) -> Dict[str, Any]:
        try:
            res = db.delete_video(bvid, page=page)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not res.get("found"):
            scope = f" P{page}" if page is not None else ""
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}{scope}")
        return {"status": "ok", **res}

    @router.get("/videos", summary="管理后台浏览场次列表（支持查看已隐藏/已换源旧场次）")
    def admin_list_videos(
        up_name: Optional[str] = None,
        scene_type: Optional[str] = None,
        status: Optional[str] = Query(default=None),
        q: Optional[str] = Query(default=None),
        include_hidden: bool = Query(default=False, description="是否包含已隐藏/已换源场次"),
        sort: str = Query(
            default="created_desc",
            pattern="^(created_desc|pub_time_desc|updated_desc)$",
            description="排序方式：created_desc（入库时间倒序）| pub_time_desc（发布时间倒序）| updated_desc（最近更新倒序）",
        ),
        limit: int = Query(default=100, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        return SearchService(db).list_videos(
            up_name=up_name or None,
            scene_type=scene_type or None,
            status=status or None,
            q=q,
            include_hidden=include_hidden,
            sort=sort,
            limit=limit,
            offset=offset,
        )

    @router.get("/replacements", summary="列出所有已隐藏并换源重定向的旧场次映射")
    def api_list_replacements() -> Dict[str, Any]:
        return {"items": db.list_video_replacements()}

    @router.post("/videos/{bvid}/replace", summary="隐藏旧场次数据并重定向至新 BV 数据")
    def api_replace_video_source(bvid: str, body: VideoReplaceSourceRequest) -> Dict[str, Any]:
        try:
            return db.replace_video_source(
                source_bvid=bvid,
                target_bvid=body.target_bvid,
                source_page=body.source_page,
                target_page=body.target_page,
                inherit_meta=body.inherit_meta,
                reason=body.reason,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.delete("/videos/{bvid}/replace", summary="取消旧场次的换源重定向并恢复可见性")
    def api_restore_replaced_video(
        bvid: str,
        source_page: Optional[int] = Query(default=None, ge=1, description="为空则恢复该 BV 全部分 P"),
        restore_visibility: bool = Query(default=True, description="是否同步恢复旧场次 is_visible=1"),
    ) -> Dict[str, Any]:
        try:
            res = db.restore_replaced_video(
                source_bvid=bvid,
                source_page=source_page,
                restore_visibility=restore_visibility,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        if not res.get("found"):
            scope = f" P{source_page}" if source_page is not None else ""
            raise HTTPException(status_code=404, detail=f"未找到视频记录: {bvid}{scope}")
        return {"status": "ok", **res}

    @router.post("/db/optimize", summary="大批量抓取后优化 FTS5 索引与回收 WAL")
    def optimize_db() -> Dict[str, Any]:
        return db.optimize_db()

    @router.post("/clips/plan", summary="预留：二阶段 FFmpeg 切片清单规划")
    def create_clip_plan(body: ClipPlanRequest) -> Dict[str, Any]:
        if not body.subtitle_ids and not body.custom_segments:
            raise HTTPException(status_code=400, detail="请至少提供 subtitle_ids 或 custom_segments")
        return plan_clip_job(
            db,
            subtitle_ids=body.subtitle_ids,
            custom_segments=body.custom_segments,
            pad_before_sec=body.pad_before_sec,
            pad_after_sec=body.pad_after_sec,
            merge_gap_sec=body.merge_gap_sec,
            output_name=body.output_name,
        )

    # ── 云端运维、公告管理、纯标签同步与本地 GPU ASR 控制中心 ──
    cloud_lock = threading.Lock()
    cloud_state: Dict[str, Any] = {
        "running": False,
        "mode": "",
        "logs": [],
        "last_summary": "",
        "last_error": "",
        "last_finished_at": None,
        "live_stats": None,
    }

    def _cloud_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with cloud_lock:
            cloud_state["logs"].append(f"[{ts}] {msg}")
            if len(cloud_state["logs"]) > 500:
                cloud_state["logs"] = cloud_state["logs"][-500:]

    @router.get("/cloud/config", summary="读取本地云端同步配置与免密密钥状态")
    def api_get_cloud_config() -> Dict[str, Any]:
        return load_cloud_config()

    @router.post("/cloud/config", summary="保存云端服务器地址配置至本地 .cloud_sync.env（不保存密码）")
    def api_save_cloud_config(body: CloudConfigRequest) -> Dict[str, Any]:
        return save_cloud_config(
            cloud_host=body.cloud_host,
            cloud_app_dir=body.cloud_app_dir,
            public_url=body.public_url,
            ingest_limit=body.ingest_limit,
        )

    @router.post("/cloud/setup-ssh-key", summary="一键配置本机 SSH 免密密钥到云端（密码仅内存使用一次）")
    def api_setup_ssh_key(body: SshKeySetupRequest) -> Dict[str, Any]:
        conf = load_cloud_config()
        target_host = (body.cloud_host or conf.get("cloud_host") or "").strip()
        if not target_host:
            raise HTTPException(status_code=400, detail="请先填写云端服务器地址")
        logs: List[str] = []
        try:
            res = setup_ssh_key(target_host, body.ssh_password, logs.append)
            return {**res, "logs": logs, "config": load_cloud_config()}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/cloud/run", summary="在后台执行云端同步 / 纯标签同步 / 仅发布代码与公告")
    def api_run_cloud_job(body: CloudJobRequest) -> Dict[str, Any]:
        conf = load_cloud_config()
        if not conf.get("cloud_host"):
            raise HTTPException(status_code=400, detail="请先在上方配置并保存云端服务器地址")
        with cloud_lock:
            if cloud_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有云端同步任务正在运行，请稍候")
            cloud_state["running"] = True
            cloud_state["mode"] = body.mode
            cloud_state["logs"] = []
            cloud_state["last_summary"] = ""
            cloud_state["last_error"] = ""

        # 密码仅留在局部变量供本线程一次使用，完成后立刻丢弃
        mem_pwd = body.ssh_password

        def _worker() -> None:
            try:
                if body.mode == "code_and_announcements":
                    res = deploy_code_and_announcements(conf, mem_pwd, _cloud_log)
                    summary = "线上代码与公告发布完成"
                elif body.mode == "backfill_metrics":
                    res = backfill_cloud_metrics(conf, mem_pwd, _cloud_log)
                    v = (res.get("backfill") or {}).get("visitors") or {}
                    summary = f"历史访客补回完成：累计 {v.get('total_uv', 0)} 人 / {v.get('total_pv', 0)} 次"
                elif body.mode == "speakers_only":
                    res = sync_speakers_to_cloud(
                        db,
                        conf,
                        mem_pwd,
                        also_publish_announcements=body.also_publish_announcements,
                        log_cb=_cloud_log,
                    )
                    ap = res.get("applied") or {}
                    summary = (
                        f"声纹标注同步完成：更新 {ap.get('parts_applied', 0)} 个分P / "
                        f"{ap.get('lines_updated', 0):,} 条发言人标签"
                    )
                elif body.mode == "scene_tags_only":
                    res = sync_scene_tags_to_cloud(
                        db,
                        conf,
                        mem_pwd,
                        only_locked=body.only_locked_tags,
                        also_publish_announcements=body.also_publish_announcements,
                        log_cb=_cloud_log,
                    )
                    ap = res.get("applied") or {}
                    summary = (
                        f"纯标签同步完成：更新 {ap.get('parts_updated', 0)} 个分P / "
                        f"{ap.get('bvids_updated', 0)} 场直播"
                    )
                else:
                    res = sync_database_to_cloud(
                        db,
                        conf,
                        mem_pwd,
                        run_ingest=(body.mode == "full_sync"),
                        run_asr=(body.mode == "full_sync" and body.run_asr),
                        ingest_limit=body.ingest_limit,
                        also_publish_announcements=body.also_publish_announcements,
                        log_cb=_cloud_log,
                    )
                    ap = res.get("applied") or {}
                    del_part = f"，删除 {ap.get('parts_deleted', 0)} 个分P" if ap.get("parts_deleted") else ""
                    summary = (
                        f"数据库增量同步完成：写入 {ap.get('parts_applied', 0)} 个分P / "
                        f"{ap.get('subtitles_inserted', 0):,} 条字幕{del_part}"
                    )
                with cloud_lock:
                    cloud_state["last_summary"] = summary
                    cloud_state["live_stats"] = res.get("live_stats")
            except Exception as exc:
                err_msg = str(exc).strip() or repr(exc)
                _cloud_log(f"❌ 任务失败：{err_msg}")
                with cloud_lock:
                    cloud_state["last_error"] = err_msg
                    cloud_state["last_summary"] = f"失败：{err_msg}"
            finally:
                with cloud_lock:
                    cloud_state["running"] = False
                    cloud_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "mode": body.mode}

    @router.get("/cloud/status", summary="查询云端运维任务实时日志与状态")
    def api_cloud_status() -> Dict[str, Any]:
        with cloud_lock:
            return dict(cloud_state)

    @router.get("/cloud/hot-searches", summary="查看线上云端或本地的检索热词统计（仅本地后台可见）")
    def api_admin_hot_searches(
        source: str = Query(default="cloud", pattern="^(cloud|local)$"),
        period: str = Query(default="7d", pattern="^(today|7d|all)$"),
        limit: int = Query(default=30, ge=0, le=5000, description="返回条数，0 表示展示全部"),
    ) -> Dict[str, Any]:
        if source == "local":
            mdb = SiteMetricsDB(db.db_path.parent / "site_metrics.db")
            data = mdb.get_hot_searches(period=period, limit=limit)
            data["visitors"] = mdb.get_summary()
            data["source"] = "local"
            return data
        conf = load_cloud_config()
        try:
            return fetch_cloud_hot_searches(conf, period=period, limit=limit)
        except Exception as exc:
            err_msg = str(exc).strip() or repr(exc)
            raise HTTPException(status_code=502, detail=err_msg)

    @router.get("/announcements", summary="读取本地 config/announcements.json 全部公告（含未生效）")
    def api_get_announcements() -> Dict[str, Any]:
        return {"items": load_announcements_file()}

    @router.put("/announcements", summary="保存公告列表至本地 config/announcements.json")
    def api_save_announcements(body: AnnouncementsSaveRequest) -> Dict[str, Any]:
        saved = save_announcements_file([it.model_dump() for it in body.items])
        return {"saved": True, "items": saved}

    @router.get("/scenes/summary", summary="统计人工锁定场景标签数量（今日与累计）")
    def api_scenes_summary() -> Dict[str, Any]:
        return get_scene_edit_summary(db)

    # ── 本地 GPU ASR 补录/重录托管控制 ──
    asr_lock = threading.Lock()
    asr_procs: List[subprocess.Popen] = []
    asr_state: Dict[str, Any] = {
        "running": False,
        "mode": "",
        "logs": [],
        "started_at": None,
        "last_finished_at": None,
    }

    def _asr_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with asr_lock:
            asr_state["logs"].append(f"[{ts}] {msg}")
            if len(asr_state["logs"]) > 400:
                asr_state["logs"] = asr_state["logs"][-400:]

    ext_proc_cache: Dict[str, Tuple[float, int]] = {}
    ext_proc_cache_lock = threading.Lock()

    def _find_external_python_pids(needle: str) -> List[int]:
        """零子进程查找外部独立运行的 Python 任务顶层 PID（已去重 Windows .venv 父子成对进程）."""
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return []
        try:
            import psutil

            cur_pid = os.getpid()
            matched_pids: set[int] = set()
            matched_ppids: Dict[int, int] = {}
            for proc in psutil.process_iter(attrs=["pid", "ppid", "name", "cmdline"]):
                info = proc.info
                pid = int(info.get("pid") or 0)
                if pid == cur_pid or pid <= 0:
                    continue
                name = str(info.get("name") or "").lower()
                if not name.startswith("python"):
                    continue
                cmdline = info.get("cmdline") or []
                joined = " ".join(str(x) for x in cmdline)
                if needle in joined:
                    matched_pids.add(pid)
                    matched_ppids[pid] = int(info.get("ppid") or 0)
            # Windows .venv 启动器会派生同名 python 子进程，去重父子成对进程使计数与查杀精准
            return [pid for pid, ppid in matched_ppids.items() if ppid not in matched_pids]
        except Exception:
            return []

    def _count_external_python_procs(needle: str) -> int:
        """零子进程检测外部独立运行的 Python 任务（取代每 5s 拉起 powershell.exe 造成的 ~200MB 提交尖峰）."""
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return 0
        now = time.monotonic()
        with ext_proc_cache_lock:
            cached = ext_proc_cache.get(needle)
            if cached is not None and (now - cached[0]) < 3.0:
                return cached[1]

        count = len(_find_external_python_pids(needle))
        with ext_proc_cache_lock:
            ext_proc_cache[needle] = (now, count)
        return count

    def _stop_external_python_procs(
        needle: str,
        *,
        exclude_pids: Optional[set[int]] = None,
    ) -> int:
        """终止外部托管或后端重启后遗留的独立 Python 任务进程树，并刷新进程缓存."""
        excluded = exclude_pids or set()
        pids = [pid for pid in _find_external_python_pids(needle) if pid not in excluded]
        stopped = 0
        for pid in pids:
            try:
                if sys.platform == "win32":
                    res = subprocess.run(
                        ["taskkill", "/F", "/T", "/PID", str(pid)],
                        capture_output=True,
                        check=False,
                    )
                    if res.returncode == 0:
                        stopped += 1
                else:
                    os.kill(pid, signal.SIGTERM)
                    stopped += 1
            except OSError:
                pass
        with ext_proc_cache_lock:
            ext_proc_cache.pop(needle, None)
        return stopped

    def _recent_db_activity_logs(kind: str, limit: int = 15) -> List[str]:
        with db.session() as conn:
            if kind == "vp":
                rows = conn.execute(
                    """
                    SELECT updated_at, up_name, bvid, page, scene_type, line_count, title
                      FROM videos
                     WHERE voiceprint_status = 'ok'
                     ORDER BY updated_at DESC
                     LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
                return [
                    f"[{str(r['updated_at'])[11:19]} UTC] ✅ 完成声纹 {r['up_name']} {r['bvid']} P{r['page']} "
                    f"({r['scene_type']}, {r['line_count']}行) | {str(r['title'] or '')[:38]}"
                    for r in reversed(rows)
                ]
            log_rows = conn.execute(
                """
                SELECT l.created_at, v.up_name, l.bvid, l.page, v.subtitle_lan, v.line_count, v.title, l.detail
                  FROM ingest_logs l
                  JOIN videos v ON v.bvid = l.bvid AND v.page = l.page
                 WHERE l.status = 'ok'
                   AND l.detail LIKE 'engine=% lan=%'
                 ORDER BY l.id DESC
                 LIMIT ?
                """,
                (limit,),
            ).fetchall()
            if log_rows:
                return [
                    f"[{str(r['created_at'])[11:19]} UTC] ✅ 完成{'融合' if 'lan=fused-' in str(r['detail'] or '') else 'ASR'} {r['up_name']} {r['bvid']} P{r['page']} "
                    f"({r['subtitle_lan']}, {r['line_count']}行) | {str(r['title'] or '')[:38]}"
                    for r in reversed(log_rows)
                ]
            rows = conn.execute(
                """
                SELECT updated_at, up_name, bvid, page, subtitle_lan, line_count, title
                  FROM videos
                 WHERE (subtitle_lan LIKE 'asr-%' OR subtitle_lan LIKE 'fused-%') AND subtitle_status = 'ok'
                 ORDER BY updated_at DESC
                 LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [
                f"[{str(r['updated_at'])[11:19]} UTC] ✅ 完成{'融合' if str(r['subtitle_lan'] or '').startswith('fused-') else 'ASR'} {r['up_name']} {r['bvid']} P{r['page']} "
                f"({r['subtitle_lan']}, {r['line_count']}行) | {str(r['title'] or '')[:38]}"
                for r in reversed(rows)
            ]

    def _query_recent_completion_samples(
        kind: str,
        *,
        lan_like: Optional[str] = None,
        limit: int = 120,
    ) -> List[Tuple[float, int, str]]:
        """从本地 DB 读取最近完成的分P (completed_at_ts, duration_sec, run_id) 样本用于速率与 ETA 估算.

        重要：ASR/融合优先读取专用 ingest_logs（status='ok' 且 detail 含 engine=... lan=...），
        彻底避免 videos.updated_at 被声纹标注/场景修正/人工改字幕刷新后污染 ASR 速率；
        声纹标注则排除由 ASR 融合继承声纹（voiceprint_preserved=true 且 updated_at≈fused_at）造成的交叉污染。
        """
        import json as _json

        def _extract_fused_ts(raw_meta: Any) -> Tuple[Optional[float], bool]:
            if not raw_meta:
                return None, False
            try:
                meta = _json.loads(raw_meta) if isinstance(raw_meta, str) else raw_meta
                if not isinstance(meta, dict):
                    return None, False
                sf = meta.get("subtitle_fusion")
                if not isinstance(sf, dict):
                    return None, False
                return _parse_utc_iso_ts(sf.get("fused_at")), bool(sf.get("voiceprint_preserved"))
            except Exception:
                return None, False

        with db.session() as conn:
            if kind == "vp":
                rows = conn.execute(
                    """
                    SELECT updated_at, duration_sec, extra_meta
                      FROM videos
                     WHERE voiceprint_status = 'ok' AND duration_sec >= 15
                     ORDER BY updated_at DESC
                     LIMIT ?
                    """,
                    (limit * 2,),
                ).fetchall()
                vp_out: List[Tuple[float, int, str]] = []
                for r in reversed(rows):
                    ts = _parse_utc_iso_ts(r["updated_at"])
                    if ts is None:
                        continue
                    fused_ts, vp_preserved = _extract_fused_ts(r["extra_meta"])
                    if vp_preserved and fused_ts is not None and abs(ts - fused_ts) <= 5.0:
                        continue
                    vp_out.append((ts, int(r["duration_sec"] or 0), ""))
                return vp_out[-limit:]

            # ASR / 官方字幕融合：优先读 ingest_logs 专属完成记录，避免被声纹等其他写库操作刷新 updated_at 污染
            detail_like = f"engine=% lan={lan_like}%" if lan_like else "engine=% lan=%"
            log_rows = conn.execute(
                """
                SELECT l.created_at, v.duration_sec, l.run_id
                  FROM ingest_logs l
                  JOIN videos v ON v.bvid = l.bvid AND v.page = l.page
                 WHERE l.status = 'ok'
                   AND l.detail LIKE ?
                   AND v.duration_sec >= 15
                 ORDER BY l.id DESC
                 LIMIT ?
                """,
                (detail_like, limit),
            ).fetchall()
            if log_rows:
                asr_out: List[Tuple[float, int, str]] = []
                for r in reversed(log_rows):
                    ts = _parse_utc_iso_ts(r["created_at"])
                    if ts is not None:
                        asr_out.append((ts, int(r["duration_sec"] or 0), str(r["run_id"] or "")))
                return asr_out

            # 兼容兜底：无 ingest_logs 记录（如极早期库或单测直接写 videos 表）时退回 videos 表
            if lan_like:
                rows = conn.execute(
                    """
                    SELECT updated_at, duration_sec, extra_meta
                      FROM videos
                     WHERE subtitle_status = 'ok' AND subtitle_lan LIKE ? AND duration_sec >= 15
                     ORDER BY updated_at DESC
                     LIMIT ?
                    """,
                    (lan_like, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT updated_at, duration_sec, extra_meta
                      FROM videos
                     WHERE subtitle_status = 'ok'
                       AND (subtitle_lan LIKE 'asr-%' OR subtitle_lan LIKE 'fused-%')
                       AND duration_sec >= 15
                     ORDER BY updated_at DESC
                     LIMIT ?
                    """,
                    (limit,),
                ).fetchall()
        out: List[Tuple[float, int, str]] = []
        for r in reversed(rows):
            fused_ts, _ = _extract_fused_ts(r["extra_meta"])
            ts = fused_ts if (lan_like == "fused-%" and fused_ts is not None) else _parse_utc_iso_ts(r["updated_at"])
            if ts is not None:
                out.append((ts, int(r["duration_sec"] or 0), ""))
        return out

    def _estimate_asr_eta(progress: Dict[str, Any], state_copy: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        running = bool(state_copy.get("running"))
        started_at = state_copy.get("started_at") if (running and not state_copy.get("external")) else None
        mode = str(state_copy.get("mode") or "")

        # 外部命令行启动时，优先根据 ingest_logs 最近一条 ASR 完成记录推断当前跑的是融合还是纯 ASR
        eff_mode = mode
        if running and state_copy.get("external"):
            last_lan = ""
            with db.session() as conn:
                log_last = conn.execute(
                    """
                    SELECT detail FROM ingest_logs
                     WHERE status = 'ok' AND detail LIKE 'engine=% lan=%'
                     ORDER BY id DESC LIMIT 1
                    """
                ).fetchone()
                if log_last:
                    det = str(log_last["detail"] or "")
                    for tok in det.split():
                        if tok.startswith("lan="):
                            last_lan = tok[4:]
                            break
                if not last_lan:
                    last_row = conn.execute(
                        """
                        SELECT subtitle_lan FROM videos
                         WHERE subtitle_status = 'ok'
                           AND (subtitle_lan LIKE 'asr-%' OR subtitle_lan LIKE 'fused-%')
                         ORDER BY updated_at DESC LIMIT 1
                        """
                    ).fetchone()
                    last_lan = str(last_row["subtitle_lan"] or "") if last_row else ""
            if last_lan.startswith("fused-"):
                eff_mode = "official_fuse"
            elif last_lan.startswith("asr-"):
                eff_mode = "retranscribe_asr" if int(progress.get("qwen3_v1_remaining") or 0) > 0 else "new_only"

        fused_samples = _query_recent_completion_samples("asr", lan_like="fused-%")
        asr_v2_samples = _query_recent_completion_samples("asr", lan_like="asr-qwen3-v2-%")
        all_asr_samples = _query_recent_completion_samples("asr", lan_like=None)

        fuse_rem_p = int(progress.get("official_unfused_parts") or 0)
        fuse_rem_s = float(progress.get("official_unfused_hours") or 0.0) * 3600.0
        v1_rem_p = int(progress.get("qwen3_v1_remaining") or 0)
        v1_rem_s = float(progress.get("qwen3_v1_hours_remaining") or 0.0) * 3600.0
        nosub_rem_p = int(progress.get("no_subtitle_parts") or 0)
        nosub_rem_s = float(progress.get("no_subtitle_hours") or 0.0) * 3600.0

        fuse_eta = compute_eta_from_samples(
            fused_samples or all_asr_samples,
            remaining_parts=fuse_rem_p,
            remaining_audio_sec=fuse_rem_s,
            running=(running and eff_mode == "official_fuse"),
            started_at=started_at if eff_mode == "official_fuse" else None,
            label="官方字幕融合",
        )
        v1_eta = compute_eta_from_samples(
            asr_v2_samples or all_asr_samples,
            remaining_parts=v1_rem_p,
            remaining_audio_sec=v1_rem_s,
            running=(running and eff_mode == "retranscribe_asr"),
            started_at=started_at if eff_mode == "retranscribe_asr" else None,
            label="无官方字幕修复",
        )

        if running:
            if eff_mode == "official_fuse":
                primary = fuse_eta
            elif eff_mode == "retranscribe_asr":
                primary = v1_eta
            elif eff_mode == "new_only":
                primary = compute_eta_from_samples(
                    asr_v2_samples or all_asr_samples,
                    remaining_parts=nosub_rem_p,
                    remaining_audio_sec=nosub_rem_s,
                    running=True,
                    started_at=started_at,
                    label="补录无字幕新分P",
                )
            elif eff_mode == "retranscribe_whisper":
                primary = compute_eta_from_samples(
                    asr_v2_samples or all_asr_samples,
                    remaining_parts=int(progress.get("whisper_asr_remaining") or 0),
                    remaining_audio_sec=float(progress.get("whisper_hours_remaining") or 0.0) * 3600.0,
                    running=True,
                    started_at=started_at,
                    label="升级旧版 Whisper",
                )
            elif eff_mode == "retranscribe_legacy":
                primary = compute_eta_from_samples(
                    asr_v2_samples or all_asr_samples,
                    remaining_parts=int(progress.get("legacy_asr_remaining") or 0),
                    remaining_audio_sec=float(progress.get("legacy_hours_remaining") or 0.0) * 3600.0,
                    running=True,
                    started_at=started_at,
                    label="重录旧 ASR",
                )
            else:
                tot_rem_p = fuse_rem_p + v1_rem_p + nosub_rem_p
                tot_rem_s = fuse_rem_s + v1_rem_s + nosub_rem_s
                primary = compute_eta_from_samples(
                    all_asr_samples,
                    remaining_parts=tot_rem_p,
                    remaining_audio_sec=tot_rem_s,
                    running=True,
                    started_at=started_at,
                    label="GPU ASR 任务",
                )
        else:
            if fuse_rem_p > 0:
                primary = fuse_eta
            elif v1_rem_p > 0:
                primary = v1_eta
            elif nosub_rem_p > 0:
                primary = compute_eta_from_samples(
                    asr_v2_samples or all_asr_samples,
                    remaining_parts=nosub_rem_p,
                    remaining_audio_sec=nosub_rem_s,
                    running=False,
                    label="补录无字幕新分P",
                )
            else:
                primary = fuse_eta

        return primary, {"official_fuse": fuse_eta, "qwen3_v1": v1_eta}

    def _estimate_vp_eta(progress: Dict[str, Any], state_copy: Dict[str, Any]) -> Dict[str, Any]:
        running = bool(state_copy.get("running"))
        started_at = state_copy.get("started_at") if (running and not state_copy.get("external")) else None
        scope = str(state_copy.get("scope") or "multi_and_watch")

        use_all = (
            scope == "all"
            or (int(progress.get("remaining_parts") or 0) == 0 and int(progress.get("all_remaining_parts") or 0) > 0)
        )
        if use_all:
            rem_parts = int(progress.get("all_remaining_parts") or 0)
            rem_audio = float(progress.get("all_remaining_hours") or 0.0) * 3600.0
            label = "全量分P"
        else:
            rem_parts = int(progress.get("remaining_parts") or 0)
            rem_audio = float(progress.get("remaining_hours") or 0.0) * 3600.0
            label = "多人/观影回"

        samples = _query_recent_completion_samples("vp")
        return compute_eta_from_samples(
            samples,
            remaining_parts=rem_parts,
            remaining_audio_sec=rem_audio,
            running=running,
            started_at=started_at,
            label=label,
        )

    @router.get("/fusion/candidates", summary="预览待用 Qwen3 重录并与官方字幕融合的过往场次清单")
    def api_fusion_candidates(
        bvid: Optional[str] = Query(default=None),
        up_name: Optional[str] = Query(default=None),
        date_from: Optional[str] = Query(default=None),
        date_to: Optional[str] = Query(default=None),
        days: Optional[int] = Query(default=None, ge=0, le=3650),
        shortest_first: bool = Query(default=False),
        force: bool = Query(default=False),
        limit: int = Query(default=0, ge=0, le=5000),
        preview_limit: int = Query(default=30, ge=1, le=200),
    ) -> Dict[str, Any]:
        from zhijiang_corpus.asr_backfill import list_asr_targets

        all_targets = list_asr_targets(
            db,
            bvid=bvid.strip() if bvid and bvid.strip() else None,
            up_name=up_name.strip() if up_name and up_name.strip() else None,
            date_from=date_from.strip() if date_from and date_from.strip() else None,
            date_to=date_to.strip() if date_to and date_to.strip() else None,
            days=days if (days and days > 0) else None,
            shortest_first=shortest_first,
            include_ok_force=force,
            retranscribe_mode="official_fuse",
            limit=limit if limit > 0 else None,
        )
        total_sec = sum(int(t.get("duration_sec") or 0) for t in all_targets)
        items = [
            {
                "bvid": str(t["bvid"]),
                "page": int(t["page"]),
                "up_name": str(t["up_name"]),
                "pub_date": str(t["pub_date"]),
                "duration_sec": int(t.get("duration_sec") or 0),
                "subtitle_lan": str(t.get("subtitle_lan") or ""),
                "line_count": int(t.get("line_count") or 0),
                "title": str(t.get("title") or ""),
            }
            for t in all_targets[:preview_limit]
        ]
        return {
            "total_parts": len(all_targets),
            "total_hours": round(total_sec / 3600.0, 1),
            "preview_count": len(items),
            "items": items,
        }

    @router.get("/asr/status", summary="查看本地 GPU ASR 补录/重录实时进度与托管状态")
    def api_asr_status() -> Dict[str, Any]:
        from zhijiang_corpus.asr_backfill import DEFAULT_QWEN3_VLLM_URL, _probe_qwen3_vllm_server

        progress = get_asr_progress(db)
        with asr_lock:
            alive = [p for p in asr_procs if p.poll() is None]
            asr_state["running"] = len(alive) > 0
            state_copy = dict(asr_state)
        if not state_copy["running"]:
            ext_n = _count_external_python_procs("backfill-asr")
            if ext_n > 0:
                state_copy["running"] = True
                state_copy["external"] = True
                state_copy["mode"] = f"外部运行中 ({ext_n} 进程)"
                state_copy["logs"] = [
                    f"[外部托管] 检测到 {ext_n} 个 GPU ASR 进程正在后台运行，以下为最近完成入库的分P（每 5 秒自动刷新）：",
                    *_recent_db_activity_logs("asr", limit=15),
                ]
        vllm_url = os.environ.get("ZHIJIANG_QWEN3_VLLM_URL", "").strip() or DEFAULT_QWEN3_VLLM_URL
        vllm_health = (
            _probe_qwen3_vllm_server(vllm_url, timeout=0.45)
            if (not os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("ZHIJIANG_QWEN3_VLLM_URL"))
            else None
        )
        vllm_info: Dict[str, Any] = {
            "url": vllm_url,
            "online": bool(vllm_health),
            "model_name": (vllm_health or {}).get("model_name", ""),
            "mode": (vllm_health or {}).get("mode", ""),
            "word_timestamps": bool((vllm_health or {}).get("word_timestamps")),
            "vram_used_mb": (vllm_health or {}).get("vram_used_mb"),
            "vram_free_mb": (vllm_health or {}).get("vram_free_mb"),
            "wsl_ram_avail_mb": (vllm_health or {}).get("wsl_ram_avail_mb"),
            "wsl_swap_used_mb": (vllm_health or {}).get("wsl_swap_used_mb"),
            "requests_completed": (vllm_health or {}).get("requests_completed", 0),
            "uptime_sec": (vllm_health or {}).get("uptime_sec", 0.0),
        }
        eta, eta_tracks = _estimate_asr_eta(progress, state_copy)
        return {"progress": progress, "job": state_copy, "vllm": vllm_info, "eta": eta, "eta_tracks": eta_tracks}

    @router.post("/asr/start", summary="从本地后台启动 GPU 语音补录或旧 ASR 高精度重录")
    def api_asr_start(body: AsrStartRequest) -> Dict[str, Any]:
        with asr_lock:
            alive = [p for p in asr_procs if p.poll() is None]
            if alive:
                raise HTTPException(status_code=409, detail="当前已有本地后台托管的 ASR 任务正在运行")
            asr_procs.clear()
            asr_state["running"] = True
            asr_state["mode"] = body.mode
            asr_state["logs"] = []
            asr_state["started_at"] = time.time()

        env = os.environ.copy()
        hf_dir = PROJECT_ROOT / "data" / "cache" / "huggingface"
        ms_dir = PROJECT_ROOT / "data" / "cache" / "modelscope"
        tmp_dir = PROJECT_ROOT / "data" / "tmp_asr"
        hf_dir.mkdir(parents=True, exist_ok=True)
        ms_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env["HF_HOME"] = str(hf_dir)
        env["HUGGINGFACE_HUB_CACHE"] = str(hf_dir / "hub")
        env["MODELSCOPE_CACHE"] = str(ms_dir)
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            "max_split_size_mb:128,garbage_collection_threshold:0.8",
        )

        py = sys.executable
        n_procs = max(1, min(4, int(body.processes)))
        beam_sz = max(1, min(5, int(body.beam_size)))
        mode_to_retrans = {
            "new_only": "none",
            "retranscribe_legacy": "legacy",
            "retranscribe_whisper": "whisper",
            "retranscribe_asr": "asr_all",
            "official_fuse": "official_fuse",
            "retranscribe_all": "all",
        }
        retrans_arg = mode_to_retrans.get(body.mode, "none")

        def _spawn_and_watch() -> None:
            try:
                _asr_log(
                    f"启动 GPU ASR 任务：engine={body.engine}，model={body.model or 'auto'}，"
                    f"mode={body.mode}（retranscribe={retrans_arg}），进程数={n_procs}，"
                    f"batch_size={body.batch_size or 'auto'}，days={body.days or 0}，force={body.force}"
                )
                local_procs: List[subprocess.Popen] = []
                for idx in range(n_procs):
                    cmd = [
                        py,
                        "-u",
                        "run.py",
                        "backfill-asr",
                        "--engine",
                        body.engine,
                        "--retranscribe",
                        retrans_arg,
                        "--limit",
                        str(body.limit),
                        "--beam-size",
                        str(beam_sz),
                        "--workers",
                        "1",
                        "--prefetch",
                        str(3 if n_procs == 1 else 2),
                    ]
                    if body.model and body.model.strip():
                        cmd.extend(["--model", body.model.strip()])
                    if body.batch_size is not None:
                        cmd.extend(["--batch-size", str(body.batch_size)])
                    if body.bvid and body.bvid.strip():
                        cmd.extend(["--bvid", body.bvid.strip()])
                    if body.up_name and body.up_name.strip():
                        cmd.extend(["--up", body.up_name.strip()])
                    if body.date_from and body.date_from.strip():
                        cmd.extend(["--date-from", body.date_from.strip()])
                    if body.date_to and body.date_to.strip():
                        cmd.extend(["--date-to", body.date_to.strip()])
                    if body.days and int(body.days) > 0:
                        cmd.extend(["--days", str(int(body.days))])
                    if body.source_lan and body.source_lan.strip():
                        cmd.extend(["--source-lan", body.source_lan.strip()])
                    if body.include_asr_empty:
                        cmd.append("--include-asr-empty")
                    if body.shortest_first:
                        cmd.append("--shortest-first")
                    if body.force:
                        cmd.append("--force")
                    if body.hf_mirror:
                        cmd.append("--hf-mirror")
                    if n_procs > 1:
                        cmd.extend(["--shard-index", str(idx), "--shard-total", str(n_procs)])
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(PROJECT_ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    local_procs.append(proc)
                    with asr_lock:
                        asr_procs.append(proc)

                _NOISY_LOG_SUBSTRINGS = (
                    "HTTP Request: GET ",
                    "HTTP Request: POST ",
                    "HTTP Request: HEAD ",
                    "Setting `pad_token_id` to `eos_token_id`",
                    "The following generation flags are not valid",
                    "Loading checkpoint shards:",
                    "Fetching ",
                )

                def _pump(p: subprocess.Popen, shard: int) -> None:
                    if not p.stdout:
                        return
                    for line in p.stdout:
                        txt = line.rstrip()
                        if not txt:
                            continue
                        if any(noise in txt for noise in _NOISY_LOG_SUBSTRINGS):
                            continue
                        prefix = f"[GPU#{shard + 1}] " if n_procs > 1 else ""
                        _asr_log(f"{prefix}{txt}")

                threads = [
                    threading.Thread(target=_pump, args=(p, i), daemon=True)
                    for i, p in enumerate(local_procs)
                ]
                for t in threads:
                    t.start()
                exit_codes = [p.wait() for p in local_procs]
                for t in threads:
                    t.join(timeout=2)

                if body.auto_voiceprint and all(rc == 0 for rc in exit_codes):
                    _asr_log("==> 正在为本次重录/融合的新分P自动补跑声纹发言人标注...")
                    vp_cmd = [py, "-u", "run.py", "run-voiceprint", "--scope", "all", "--limit", "0", "--device", "auto"]
                    if body.bvid and body.bvid.strip():
                        vp_cmd = [py, "-u", "run.py", "run-voiceprint", "--bvid", body.bvid.strip(), "--device", "auto"]
                    vp_proc = subprocess.Popen(
                        vp_cmd,
                        cwd=str(PROJECT_ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    with asr_lock:
                        asr_procs.append(vp_proc)
                    _pump(vp_proc, 0)
                    vp_proc.wait()
                _asr_log("GPU ASR 任务已结束。")
            except Exception as exc:
                _asr_log(f"❌ GPU ASR 任务异常：{exc}")
            finally:
                # 仅在无外部 backfill-asr 进程运行时清理残留临时目录，避免误删外部命令行任务的临时 WAV
                if _count_external_python_procs("backfill-asr") == 0:
                    tmp_base = PROJECT_ROOT / "data" / "tmp_asr"
                    for d in tmp_base.glob("zj_asr_*"):
                        shutil.rmtree(d, ignore_errors=True)
                with asr_lock:
                    asr_procs.clear()
                    asr_state["running"] = False
                    asr_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_spawn_and_watch, daemon=True).start()
        return {"started": True, "mode": body.mode, "processes": n_procs}

    @router.post("/asr/stop", summary="安全停止由本地后台启动或外部遗留的 GPU ASR 子进程")
    def api_asr_stop() -> Dict[str, Any]:
        stopped = 0
        managed_pids: set[int] = set()
        with asr_lock:
            for p in asr_procs:
                managed_pids.add(int(p.pid))
                if p.poll() is None:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        p.terminate()
                    stopped += 1
        ext_stopped = _stop_external_python_procs("backfill-asr", exclude_pids=managed_pids)
        total_stopped = stopped + ext_stopped
        if ext_stopped and _count_external_python_procs("backfill-asr") == 0:
            tmp_base = PROJECT_ROOT / "data" / "tmp_asr"
            for d in tmp_base.glob("zj_asr_*"):
                shutil.rmtree(d, ignore_errors=True)
        if total_stopped:
            ext_note = f"（含外部托管 {ext_stopped} 个）" if ext_stopped else ""
            _asr_log(f"已发送停止信号给 {total_stopped} 个 GPU ASR 进程树{ext_note}（已写入数据库的分P全部保留）。")
        return {"stopped": total_stopped, "external_stopped": ext_stopped}

    # ── 本地声纹发言人标注控制台（支持断点续跑与多进程并行）──
    vp_lock = threading.Lock()
    vp_procs: List[subprocess.Popen] = []
    vp_state: Dict[str, Any] = {
        "running": False,
        "scope": "",
        "logs": [],
        "started_at": None,
        "last_finished_at": None,
    }

    def _vp_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with vp_lock:
            vp_state["logs"].append(f"[{ts}] {msg}")
            if len(vp_state["logs"]) > 400:
                vp_state["logs"] = vp_state["logs"][-400:]

    @router.get("/voiceprint/status", summary="查看声纹发言人标注实时进度与日志")
    def api_voiceprint_status() -> Dict[str, Any]:
        from zhijiang_corpus.voiceprint import get_voiceprint_progress

        progress = get_voiceprint_progress(db)
        with vp_lock:
            alive = [p for p in vp_procs if p.poll() is None]
            vp_state["running"] = len(alive) > 0
            st_copy = dict(vp_state)
        if not st_copy["running"]:
            ext_n = _count_external_python_procs("run-voiceprint")
            if ext_n > 0:
                st_copy["running"] = True
                st_copy["external"] = True
                st_copy["scope"] = f"外部运行中 ({ext_n} 进程)"
                if not st_copy["logs"]:
                    st_copy["logs"] = [
                        f"[外部托管] 检测到 {ext_n} 个声纹标注进程正在后台运行，以下为最近完成标注的分P（每 5 秒自动刷新）：",
                        *_recent_db_activity_logs("vp", limit=15),
                    ]
        eta = _estimate_vp_eta(progress, st_copy)
        return {"progress": progress, "job": st_copy, "eta": eta}

    @router.post("/voiceprint/start", summary="启动本地批量声纹发言人标注（支持断点续跑）")
    def api_voiceprint_start(body: VoiceprintStartRequest) -> Dict[str, Any]:
        parsed_cands: List[str] = []
        raw_cands = body.candidates
        has_cands = bool(raw_cands) if isinstance(raw_cands, list) else bool((raw_cands or "").strip())
        cand_str = ""
        if has_cands:
            from zhijiang_corpus.voiceprint import parse_voiceprint_candidates

            try:
                parsed_cands = parse_voiceprint_candidates(raw_cands, strict=True)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if parsed_cands and not (body.bvid and body.bvid.strip()):
                raise HTTPException(status_code=400, detail="手动指定候选成员时必须同时指定 bvid")
            cand_str = ",".join(parsed_cands)

        scope_label = body.scope
        if body.bvid and body.bvid.strip():
            bvid_disp = body.bvid.strip()
            if body.page is not None:
                bvid_disp = f"{bvid_disp} P{body.page}"
            scope_label = f"{bvid_disp} · {'+'.join(parsed_cands)}" if parsed_cands else bvid_disp

        with vp_lock:
            alive = [p for p in vp_procs if p.poll() is None]
            if alive:
                raise HTTPException(status_code=409, detail="当前已有声纹标注任务正在运行")
            vp_procs.clear()
            vp_state["running"] = True
            vp_state["scope"] = scope_label
            vp_state["logs"] = []
            vp_state["started_at"] = time.time()

        env = os.environ.copy()
        tmp_dir = PROJECT_ROOT / "data" / "tmp_asr"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        env["TMP"] = str(tmp_dir)
        env["TEMP"] = str(tmp_dir)
        env["PYTHONIOENCODING"] = "utf-8"
        env.setdefault("OPENBLAS_NUM_THREADS", "2")
        env.setdefault("MKL_NUM_THREADS", "2")
        env.setdefault("OMP_NUM_THREADS", "4")
        env.setdefault(
            "PYTORCH_CUDA_ALLOC_CONF",
            "max_split_size_mb:128,garbage_collection_threshold:0.8",
        )
        env["CUDA_CACHE_MAXSIZE"] = "2147483648"

        py = sys.executable
        n_procs = max(1, min(4, int(body.processes)))
        prefetch_per_proc = 6 if n_procs == 1 else (3 if n_procs == 2 else 2)

        def _spawn_vp() -> None:
            try:
                _vp_log(
                    f"启动声纹发言人标注：scope={body.scope}，device={body.device}，"
                    f"batch_size={body.batch_size}，并行进程={n_procs}，每进程并发拉流={prefetch_per_proc}，"
                    f"bvid={body.bvid or '全部'}，page={body.page or '全部'}，"
                    f"候选成员={','.join(parsed_cands) if parsed_cands else '自动推断'}，force={body.force}"
                )
                local_procs: List[subprocess.Popen] = []
                for idx in range(n_procs):
                    cmd = [
                        py,
                        "-u",
                        "run.py",
                        "run-voiceprint",
                        "--scope",
                        body.scope,
                        "--device",
                        body.device,
                        "--batch-size",
                        str(body.batch_size),
                        "--limit",
                        str(body.limit),
                        "--threads",
                        str(body.threads),
                        "--prefetch",
                        str(prefetch_per_proc),
                    ]
                    if body.bvid and body.bvid.strip():
                        cmd.extend(["--bvid", body.bvid.strip()])
                    if body.page is not None:
                        cmd.extend(["--page", str(body.page)])
                    if cand_str:
                        cmd.extend(["--candidates", cand_str])
                    if body.force:
                        cmd.append("--force")
                    if n_procs > 1:
                        cmd.extend(["--shard-index", str(idx), "--shard-total", str(n_procs)])
                    proc = subprocess.Popen(
                        cmd,
                        cwd=str(PROJECT_ROOT),
                        env=env,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                    )
                    local_procs.append(proc)
                    with vp_lock:
                        vp_procs.append(proc)

                def _pump(p: subprocess.Popen, shard: int) -> None:
                    if not p.stdout:
                        return
                    for line in p.stdout:
                        txt = line.rstrip()
                        if txt:
                            prefix = f"[VP#{shard + 1}] " if n_procs > 1 else ""
                            _vp_log(f"{prefix}{txt}")

                threads_p = [
                    threading.Thread(target=_pump, args=(p, i), daemon=True)
                    for i, p in enumerate(local_procs)
                ]
                for t in threads_p:
                    t.start()
                for p in local_procs:
                    p.wait()
                for t in threads_p:
                    t.join(timeout=2)
                _vp_log("声纹发言人标注任务已结束。")
            except Exception as exc:
                _vp_log(f"❌ 声纹任务异常：{exc}")
            finally:
                # 清理已结束/被强杀的声纹预取临时音频，防止残留堆积数 GB WAV
                vp_tmp = PROJECT_ROOT / "data" / "tmp_asr" / "zhijiang_vp"
                if vp_tmp.exists():
                    for f in list(vp_tmp.glob("*")):
                        try:
                            if f.is_dir():
                                shutil.rmtree(f, ignore_errors=True)
                            else:
                                f.unlink(missing_ok=True)
                        except OSError:
                            pass
                with vp_lock:
                    vp_procs.clear()
                    vp_state["running"] = False
                    vp_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_spawn_vp, daemon=True).start()
        return {
            "started": True,
            "scope": scope_label,
            "processes": n_procs,
            "candidates": parsed_cands,
        }

    @router.post("/voiceprint/stop", summary="安全停止声纹发言人标注进程树")
    def api_voiceprint_stop() -> Dict[str, Any]:
        stopped = 0
        managed_pids: set[int] = set()
        with vp_lock:
            for p in vp_procs:
                managed_pids.add(int(p.pid))
                if p.poll() is None:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        p.terminate()
                    stopped += 1
        ext_stopped = _stop_external_python_procs("run-voiceprint", exclude_pids=managed_pids)
        total_stopped = stopped + ext_stopped
        if ext_stopped and _count_external_python_procs("run-voiceprint") == 0:
            vp_tmp = PROJECT_ROOT / "data" / "tmp_asr" / "zhijiang_vp"
            if vp_tmp.exists():
                for f in list(vp_tmp.glob("*")):
                    try:
                        if f.is_dir():
                            shutil.rmtree(f, ignore_errors=True)
                        else:
                            f.unlink(missing_ok=True)
                    except OSError:
                        pass
        if total_stopped:
            ext_note = f"（含外部托管 {ext_stopped} 个）" if ext_stopped else ""
            _vp_log(f"已安全停止 {total_stopped} 个声纹标注进程{ext_note}（已写库的分P全部保留，随时可续跑）。")
        return {"stopped": total_stopped, "external_stopped": ext_stopped}

    # ── 第三方归档补录（飞书早期录播 + 二创计画 10 合集补漏与标签校准）──
    archive_lock = threading.Lock()
    archive_proc_box: List[subprocess.Popen] = []
    archive_state: Dict[str, Any] = {
        "running": False,
        "mode": "",
        "logs": [],
        "last_summary": "",
        "last_finished_at": None,
    }

    def _archive_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with archive_lock:
            archive_state["logs"].append(f"[{ts}] {msg}")
            if len(archive_state["logs"]) > 500:
                archive_state["logs"] = archive_state["logs"][-500:]

    def _get_archive_db_summary() -> Dict[str, Any]:
        with db.session() as conn:
            rows = conn.execute(
                """
                SELECT COALESCE(json_extract(extra_meta, '$.archive_source'), 'official') AS src,
                       COUNT(DISTINCT bvid) AS videos,
                       COUNT(*) AS parts,
                       SUM(CASE WHEN subtitle_status = 'ok' THEN 1 ELSE 0 END) AS ok_parts,
                       SUM(CASE WHEN subtitle_status = 'no_subtitle' THEN 1 ELSE 0 END) AS no_sub_parts,
                       COALESCE(SUM(line_count), 0) AS lines
                  FROM videos
                 GROUP BY src
                """
            ).fetchall()
        by_src = {str(r["src"]): dict(r) for r in rows}
        return {
            "feishu_early": by_src.get(
                "feishu_early",
                {"videos": 0, "parts": 0, "ok_parts": 0, "no_sub_parts": 0, "lines": 0},
            ),
            "erchuang_missing": by_src.get(
                "erchuang_missing",
                {"videos": 0, "parts": 0, "ok_parts": 0, "no_sub_parts": 0, "lines": 0},
            ),
            "official": by_src.get(
                "official",
                {"videos": 0, "parts": 0, "ok_parts": 0, "no_sub_parts": 0, "lines": 0},
            ),
        }

    @router.get("/archives/status", summary="查看飞书早期录播与二创计画补录/标签校准状态与日志")
    def api_archives_status() -> Dict[str, Any]:
        summary = _get_archive_db_summary()
        with archive_lock:
            alive = [p for p in archive_proc_box if p.poll() is None]
            archive_state["running"] = len(alive) > 0
            job_copy = dict(archive_state)
        return {"summary": summary, "job": job_copy}

    @router.post("/archives/start", summary="在后台执行飞书早期录播补录或二创计画合集补漏与标签校准")
    def api_archives_start(body: ArchiveSyncStartRequest) -> Dict[str, Any]:
        with archive_lock:
            alive = [p for p in archive_proc_box if p.poll() is None]
            if alive:
                raise HTTPException(status_code=409, detail="当前已有归档补录/校准任务正在运行，请稍候")
            archive_proc_box.clear()
            archive_state["running"] = True
            archive_state["mode"] = body.mode
            archive_state["logs"] = []
            archive_state["last_summary"] = ""

        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"

        cmd = [
            sys.executable,
            "-u",
            str(PROJECT_ROOT / "scripts" / "sync_archives.py"),
            "--db",
            str(db.db_path),
            "--cutoff-date",
            body.cutoff_date,
            "--delay",
            str(body.delay),
        ]
        if body.refresh_erchuang and body.mode != "feishu_early":
            cmd.append("--refresh-erchuang")
        if body.mode == "dry_run":
            cmd.append("--dry-run")
        elif body.mode == "erchuang_all":
            cmd.append("--only-erchuang")
        elif body.mode == "erchuang_tags_only":
            cmd.append("--only-tags")
        elif body.mode == "feishu_early":
            cmd.append("--only-feishu")

        def _spawn_archive() -> None:
            try:
                _archive_log(
                    f"启动归档同步任务：mode={body.mode}，refresh_erchuang={body.refresh_erchuang}，"
                    f"cutoff_date={body.cutoff_date}"
                )
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(PROJECT_ROOT),
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                with archive_lock:
                    archive_proc_box.append(proc)

                last_important = ""
                if proc.stdout:
                    for line in proc.stdout:
                        txt = line.rstrip()
                        if txt:
                            _archive_log(txt)
                            if any(
                                k in txt
                                for k in ("补录完成", "标签修正完成", "优化完成", "二创计画对齐规划")
                            ):
                                last_important = txt
                rc = proc.wait()
                summary = (
                    last_important or f"任务完成 (exit={rc})"
                    if rc == 0
                    else f"任务异常退出 (exit={rc})"
                )
                _archive_log(f"归档同步任务结束：{summary}")
                with archive_lock:
                    archive_state["last_summary"] = summary
            except Exception as exc:
                _archive_log(f"❌ 归档同步任务异常：{exc}")
                with archive_lock:
                    archive_state["last_summary"] = f"异常：{exc}"
            finally:
                with archive_lock:
                    archive_proc_box.clear()
                    archive_state["running"] = False
                    archive_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_spawn_archive, daemon=True).start()
        return {"started": True, "mode": body.mode}

    @router.post("/archives/stop", summary="安全停止运行中的归档补录/标签校准子进程")
    def api_archives_stop() -> Dict[str, Any]:
        stopped = 0
        with archive_lock:
            for p in archive_proc_box:
                if p.poll() is None:
                    if sys.platform == "win32":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(p.pid)],
                            capture_output=True,
                            check=False,
                        )
                    else:
                        p.terminate()
                    stopped += 1
        if stopped:
            _archive_log(f"已安全停止归档同步任务（已入库场次与已修改标签全部保留，随时可续跑）。")
        return {"stopped": stopped}

    # ── 检测过往无字幕 / ASR 分 P 是否已有 B 站官方字幕并覆盖 ──
    official_sub_lock = threading.Lock()
    official_sub_stop_box: List[threading.Event] = []
    official_sub_state: Dict[str, Any] = {
        "running": False,
        "dry_run": False,
        "scope": "all",
        "logs": [],
        "last_summary": "",
        "last_error": "",
        "last_finished_at": None,
        "last_upgraded_items": [],
        "last_upgraded_bvids": [],
    }

    def _official_sub_log(msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        with official_sub_lock:
            official_sub_state["logs"].append(f"[{ts}] {msg}")
            if len(official_sub_state["logs"]) > 500:
                official_sub_state["logs"] = official_sub_state["logs"][-500:]

    @router.get(
        "/official-subtitles/status",
        summary="查看过往无字幕 / ASR 分 P 候选统计与官方字幕覆盖任务实时进度",
    )
    def api_official_subtitles_status(
        include_hidden: bool = Query(default=False, description="是否统计已软隐藏分 P"),
    ) -> Dict[str, Any]:
        stats = get_official_subtitle_upgrade_stats(db, include_hidden=include_hidden)
        with official_sub_lock:
            job_copy = dict(official_sub_state)
        return {"stats": stats, "job": job_copy}

    @router.post(
        "/official-subtitles/start",
        summary="后台检测过往无字幕 / ASR 分 P 是否有新生成的 B 站官方字幕，有则用官方字幕覆盖 ASR",
    )
    def api_official_subtitles_start(body: OfficialSubtitleCheckRequest) -> Dict[str, Any]:
        if body.scope not in VALID_OFFICIAL_SUB_SCOPES:
            raise HTTPException(
                status_code=400,
                detail=f"无效 scope={body.scope!r}，可选值: {VALID_OFFICIAL_SUB_SCOPES}",
            )
        if body.bvid and body.bvid.strip():
            if not parse_bvid_inputs(body.bvid):
                raise HTTPException(
                    status_code=400,
                    detail="未从限定 BV 输入中识别出有效 BV 号，请检查格式",
                )
        for field_name, val in (("date_from", body.date_from), ("date_to", body.date_to)):
            if val and val.strip():
                import re as _re
                if not _re.match(r"^\d{4}-\d{2}-\d{2}$", val.strip()):
                    raise HTTPException(
                        status_code=400,
                        detail=f"{field_name} 格式无效，请使用 YYYY-MM-DD",
                    )

        stop_ev = threading.Event()
        with official_sub_lock:
            if official_sub_state["running"]:
                raise HTTPException(status_code=409, detail="当前已有官方字幕检测任务正在运行，请稍候")
            official_sub_stop_box.clear()
            official_sub_stop_box.append(stop_ev)
            official_sub_state["running"] = True
            official_sub_state["dry_run"] = bool(body.dry_run)
            official_sub_state["scope"] = body.scope
            official_sub_state["logs"] = []
            official_sub_state["last_summary"] = ""
            official_sub_state["last_error"] = ""
            official_sub_state["last_upgraded_items"] = []
            official_sub_state["last_upgraded_bvids"] = []

        def _worker() -> None:
            try:
                cfg = load_config(db_path=db.db_path)
                eff_limit = None if body.limit == 0 else body.limit
                eff_days = body.days if body.days > 0 else None
                res = upgrade_asr_with_official_subtitles(
                    db,
                    cfg,
                    scope=body.scope,
                    bvid=body.bvid,
                    page=body.page,
                    up_name=body.up_name,
                    date_from=body.date_from,
                    date_to=body.date_to,
                    days=eff_days,
                    limit=eff_limit,
                    include_hidden=body.include_hidden,
                    dry_run=body.dry_run,
                    auto_tag_scenes=body.auto_tag_scenes,
                    delay=body.delay,
                    progress_cb=_official_sub_log,
                    stop_event=stop_ev,
                )
                if body.dry_run:
                    summary_txt = (
                        f"预览完成：检测 {res.checked}/{res.candidates} 个分P，"
                        f"发现 {res.found_official} 个已有 B 站官方字幕，"
                        f"仍无字幕 {res.still_no_subtitle}，失败 {res.failed}"
                    )
                else:
                    vp_part = (
                        f"，重置声纹待重标 {res.voiceprint_reset_parts} 个"
                        if res.voiceprint_reset_parts > 0
                        else ""
                    )
                    summary_txt = (
                        f"检测 {res.checked}/{res.candidates} 个分P："
                        f"覆盖 ASR {res.upgraded_from_asr} 个，补齐无字幕 {res.filled_from_empty} 个，"
                        f"写入 {res.new_lines_inserted:,} 条官方字幕{vp_part}，"
                        f"仍无字幕 {res.still_no_subtitle}，失败 {res.failed}"
                    )
                if res.stopped_early:
                    summary_txt = "[已提前停止] " + summary_txt
                with official_sub_lock:
                    official_sub_state["last_summary"] = summary_txt
                    official_sub_state["last_upgraded_items"] = res.upgraded_items[:200]
                    official_sub_state["last_upgraded_bvids"] = list(res.upgraded_bvids)
            except Exception as exc:
                err_msg = str(exc).strip() or repr(exc)
                _official_sub_log(f"❌ 官方字幕检测失败：{err_msg}")
                with official_sub_lock:
                    official_sub_state["last_error"] = err_msg
                    official_sub_state["last_summary"] = f"失败：{err_msg}"
            finally:
                with official_sub_lock:
                    official_sub_stop_box.clear()
                    official_sub_state["running"] = False
                    official_sub_state["last_finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

        threading.Thread(target=_worker, daemon=True).start()
        return {"started": True, "scope": body.scope, "dry_run": body.dry_run}

    @router.post(
        "/official-subtitles/stop",
        summary="安全停止运行中的官方字幕检测/覆盖任务",
    )
    def api_official_subtitles_stop() -> Dict[str, Any]:
        stopped = 0
        with official_sub_lock:
            for ev in official_sub_stop_box:
                if not ev.is_set():
                    ev.set()
                    stopped += 1
        if stopped:
            _official_sub_log("已发送停止信号，将在当前分 P 处理完成后安全停止（已覆盖分 P 全部保留）。")
        return {"stopped": stopped}

    @router.get("/feedback", summary="查询字幕点击反馈列表与处理统计")
    def api_admin_feedback_list(
        source: str = Query(default="local", pattern="^(cloud|local)$"),
        status: Optional[int] = Query(default=None, ge=0, le=2),
        is_accurate: Optional[int] = Query(default=None, ge=0, le=1),
        reason: Optional[str] = Query(default=None, description="可选：按不准确原因筛选"),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Dict[str, Any]:
        cleaned_reason: Optional[str] = None
        if reason is not None:
            candidate = str(reason).strip().lower()
            if candidate:
                if candidate not in FEEDBACK_REASON_SET:
                    raise HTTPException(status_code=400, detail="reason 不在预设白名单内")
                cleaned_reason = candidate
        if source == "cloud":
            try:
                result = fetch_cloud_feedback_list(
                    load_cloud_config(),
                    status=status,
                    is_accurate=is_accurate,
                    reason=cleaned_reason,
                    limit=limit,
                    offset=offset,
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc).strip() or repr(exc)) from exc
        else:
            result = feedback_service.list_feedback(
                status=status,
                is_accurate=is_accurate,
                reason=cleaned_reason,
                limit=limit,
                offset=offset,
            )
            result["settings"] = load_feedback_settings(PROJECT_ROOT)
            result["settings"]["envOverride"] = bool(
                os.getenv("ZJ_ENABLE_FEEDBACK", "").strip()
            )
            result["source"] = "local"
        result["reasons"] = [
            {"value": key, "label": label}
            for key, label in FEEDBACK_REASON_OPTIONS
            if key in FEEDBACK_REASON_SET
        ]
        return result

    @router.get("/feedback/hotspots", summary="按字幕聚合不准确反馈热点")
    def api_admin_feedback_hotspots(
        source: str = Query(default="local", pattern="^(cloud|local)$"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Dict[str, Any]:
        if source == "cloud":
            try:
                return fetch_cloud_feedback_hotspots(load_cloud_config(), limit=limit)
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc).strip() or repr(exc)) from exc
        return {**feedback_service.get_hotspots(limit=limit), "source": "local"}

    @router.put("/feedback/config", summary="一键开关全站字幕反馈入口")
    def api_admin_feedback_config(
        body: FeedbackConfigPatchRequest,
        source: str = Query(default="local", pattern="^(cloud|local)$"),
    ) -> Dict[str, Any]:
        if source == "cloud":
            try:
                settings = save_cloud_feedback_enabled(
                    load_cloud_config(),
                    body.enableFeedback,
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc).strip() or repr(exc)) from exc
            return {"ok": True, "settings": settings, "source": "cloud"}
        try:
            settings = save_feedback_settings(enable_feedback=body.enableFeedback)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"保存反馈开关失败: {exc}") from exc
        settings["envOverride"] = bool(os.getenv("ZJ_ENABLE_FEEDBACK", "").strip())
        return {"ok": True, "settings": settings, "source": "local"}

    @router.patch("/feedback/{feedback_id}", summary="更新单条反馈处理状态")
    def api_admin_feedback_patch(
        feedback_id: int,
        body: FeedbackStatusPatchRequest,
        source: str = Query(default="local", pattern="^(cloud|local)$"),
    ) -> Dict[str, Any]:
        if source == "cloud":
            try:
                item = patch_cloud_feedback_status(
                    load_cloud_config(),
                    feedback_id,
                    body.status,
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=str(exc).strip() or repr(exc)) from exc
            return {"ok": True, "item": item, "source": "cloud"}
        try:
            item = feedback_service.update_status(feedback_id, body.status)
        except FeedbackNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "item": item}

    return router
