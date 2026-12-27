"""抓取、清洗、标准化与增量入库编排模块（支持直接抓取「直播回放」合集/系列）."""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from .bilibili_client import BilibiliAPIError, BilibiliClient, DEFAULT_LAN_PRIORITY
from .cleaner import clean_bcc_payload, clean_srt_text
from .config import VALID_SCENE_TYPES, AppConfig
from .db import CorpusDB, SubtitleRow, VideoRecord, _parse_extra_meta
from .scene_tagger import run_scene_tagging

ProgressCallback = Callable[[str], None]

_BVID_EXTRACT_RE = re.compile(r"(?<![0-9A-Za-z])(BV[0-9A-Za-z]{8,14})(?![0-9A-Za-z])", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TITLE_DATE_RE = re.compile(
    r"(20[12]\d)\s*[年./\-]\s*(\d{1,2})\s*[月./\-]\s*(\d{1,2})日?"
    r"|(?<!\d)(20[12]\d)(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?!\d)"
)


def parse_bvid_inputs(raw_inputs: Sequence[str] | str) -> List[str]:
    """从 BV 号、B 站视频链接或混合文本中提取去重后的标准 BV 号列表.

    支持直接传入单个字符串（逗号/空格/换行分隔）或字符串序列，自动将前缀统一为大写 BV，
    同时保留后续 Base58 字符的原始大小写。
    """
    if isinstance(raw_inputs, str):
        items: Sequence[str] = [raw_inputs]
    else:
        items = raw_inputs

    result: List[str] = []
    seen: set[str] = set()
    for raw in items:
        text = str(raw or "").strip()
        if not text:
            continue
        matches = _BVID_EXTRACT_RE.findall(text)
        for m in matches:
            normalized = "BV" + m[2:]
            if normalized not in seen:
                seen.add(normalized)
                result.append(normalized)
    return result


def _validate_iso_date(date_str: Optional[str]) -> Optional[str]:
    if date_str is None:
        return None
    text = str(date_str).strip()
    if not text:
        return None
    if not _ISO_DATE_RE.match(text):
        raise ValueError(f"日期格式无效: {date_str!r}，请使用 YYYY-MM-DD（如 2025-03-09）")
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"日期不合法: {date_str!r}") from exc
    return text


def _infer_date_from_title(title: str) -> Optional[str]:
    m = _TITLE_DATE_RE.search(title or "")
    if not m:
        return None
    if m.group(1):
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    else:
        y, mo, d = int(m.group(4)), int(m.group(5)), int(m.group(6))
    try:
        return datetime(y, mo, d).strftime("%Y-%m-%d")
    except ValueError:
        return None


def _normalize_up_override(config: AppConfig, up_name_override: Optional[str]) -> Optional[str]:
    if up_name_override is None:
        return None
    text = str(up_name_override).strip()
    if not text:
        return None
    if text in ("未区分直播间", "A-SOUL", "a-soul", "asoul", "未知", "unknown"):
        return "A-SOUL"
    return config.resolve_up_name(raw_name=text)


def preview_bvid_info(
    db: CorpusDB,
    config: AppConfig,
    raw_bvid: str,
    *,
    client: Optional[BilibiliClient] = None,
) -> Dict[str, Any]:
    """查询单个 BV 号的 B 站视频详情与本地入库状态，供人工确认分 P、归属直播间与日期."""
    bvids = parse_bvid_inputs(raw_bvid)
    if not bvids:
        raise ValueError("未能识别有效的 BV 号，请检查输入（如 BV1xx411c7mD 或完整 B 站视频链接）")
    bvid = bvids[0]

    own_client = client is None
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=0.0,
        jitter=0.0,
        max_retries=config.max_retries,
    )
    try:
        vinfo = bili.get_video_info(bvid)
    finally:
        if own_client:
            bili.close()

    db.init_db()
    member = config.members_by_uid.get(vinfo.up_uid)
    if member is None:
        member = config.resolve_member(vinfo.raw_up_name)
    is_official_member = member is not None
    resolved_up = member.up_name if member is not None else config.resolve_up_name(
        uid=vinfo.up_uid, raw_name=vinfo.raw_up_name
    )

    if is_official_member:
        suggested_up = member.up_name
    else:
        # 第三方录播号：若标题只提到 1 位成员则作为参考，否则默认建议「A-SOUL（未区分直播间）」
        title_hits = [m.up_name for m in config.members if m.up_name in (vinfo.title or "")]
        suggested_up = title_hits[0] if len(title_hits) == 1 else "A-SOUL"

    inferred_date = _infer_date_from_title(vinfo.title)
    pages_out: List[Dict[str, Any]] = []
    existing_parts = 0
    for p in vinfo.pages:
        ex = db.get_video(vinfo.bvid, p.page)
        if ex:
            existing_parts += 1
        pages_out.append(
            {
                "page": p.page,
                "cid": p.cid,
                "part_title": p.part_title,
                "duration_sec": p.duration_sec,
                "in_db": ex is not None,
                "existing_status": ex.get("subtitle_status", "") if ex else "",
                "existing_line_count": int(ex.get("line_count") or 0) if ex else 0,
                "existing_up_name": ex.get("up_name", "") if ex else "",
                "existing_scene_type": ex.get("scene_type", "") if ex else "",
            }
        )

    return {
        "bvid": vinfo.bvid,
        "aid": vinfo.aid,
        "title": vinfo.title,
        "up_uid": vinfo.up_uid,
        "raw_up_name": vinfo.raw_up_name,
        "resolved_up_name": resolved_up,
        "is_official_member": is_official_member,
        "suggested_up_name": suggested_up,
        "pub_date": vinfo.pub_date,
        "inferred_stream_date": inferred_date,
        "duration_sec": vinfo.duration_sec,
        "page_count": len(pages_out),
        "existing_parts": existing_parts,
        "pages": pages_out,
    }


@dataclass
class IngestSummary:
    run_id: str
    videos_seen: int = 0
    parts_processed: int = 0
    parts_ok: int = 0
    parts_skipped: int = 0
    parts_no_subtitle: int = 0
    parts_pending_login: int = 0
    parts_failed: int = 0
    lines_inserted: int = 0
    lines_duplicate: int = 0
    ingested_bvids: List[str] = field(default_factory=list)
    no_subtitle_bvids: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def ingest_bvids(
    db: CorpusDB,
    config: AppConfig,
    bvids: Sequence[str] | str,
    *,
    up_name_override: Optional[str] = None,
    pages_filter: Optional[Sequence[int]] = None,
    pub_date_override: Optional[str] = None,
    scene_type_override: Optional[str] = None,
    auto_tag_scenes: bool = False,
    prefer_lans: Sequence[str] = DEFAULT_LAN_PRIORITY,
    force: bool = False,
    retry_no_sub: bool = False,
    cooldown_every: int = 30,
    cooldown_sec: float = 8.0,
    client: Optional[BilibiliClient] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> IngestSummary:
    """对给定 BV 号列表执行分 P 抓取、AI 字幕清洗与增量入库（支持秒级断点跳过与礼貌冷却）."""
    db.init_db()
    run_id = uuid.uuid4().hex[:12]
    summary = IngestSummary(run_id=run_id)
    page_allow = set(int(p) for p in pages_filter) if pages_filter else None

    eff_up_override = _normalize_up_override(config, up_name_override)
    eff_pub_date_override = _validate_iso_date(pub_date_override)
    eff_scene_override: Optional[str] = None
    if scene_type_override is not None and str(scene_type_override).strip():
        sc = str(scene_type_override).strip()
        if sc not in VALID_SCENE_TYPES:
            raise ValueError(f"无效场景类型 {sc!r}，可选值: {', '.join(VALID_SCENE_TYPES)}")
        eff_scene_override = sc

    normalized_bvids = parse_bvid_inputs(bvids)

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    own_client = client is None
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=config.request_delay,
        jitter=config.request_jitter,
        max_retries=config.max_retries,
    )

    fetched_network_videos = 0
    try:
        total_bvids = len(normalized_bvids)
        for idx, bvid in enumerate(normalized_bvids, start=1):
            summary.videos_seen += 1

            # 断点续抓秒级预判：整部视频全部分 P 均已入库（且无强制/指定分 P）时直接跳过，不发任何 HTTP 请求
            if (
                not force
                and page_allow is None
                and db.is_bvid_completed(bvid, allow_no_subtitle=not retry_no_sub)
            ):
                summary.parts_skipped += 1
                emit(f"[{idx}/{total_bvids}] 已完整入库，跳过网络请求: {bvid}")
                continue

            if cooldown_every > 0 and fetched_network_videos > 0 and fetched_network_videos % cooldown_every == 0:
                emit(f"[限速冷却] 已连续抓取 {fetched_network_videos} 场，休息 {cooldown_sec:.0f} 秒降低风控风险...")
                time.sleep(cooldown_sec)
            fetched_network_videos += 1

            try:
                vinfo = bili.get_video_info(bvid)
            except Exception as exc:
                summary.parts_failed += 1
                msg = f"[{idx}/{total_bvids}] {bvid} 获取视频详情失败: {exc}"
                summary.errors.append(msg)
                emit(msg)
                db.log_ingest(run_id, bvid, 0, "failed", msg)
                continue

            up_name = eff_up_override or config.resolve_up_name(
                uid=vinfo.up_uid, raw_name=vinfo.raw_up_name
            )
            eff_pub_date = eff_pub_date_override or vinfo.pub_date
            rec_scene = eff_scene_override or "unknown"
            rec_scene_conf = 1.0 if eff_scene_override and eff_scene_override != "unknown" else 0.0
            rec_scene_reason = "manual_bvid_ingest" if eff_scene_override and eff_scene_override != "unknown" else ""
            rec_scene_locked = 1 if eff_scene_override and eff_scene_override != "unknown" else 0

            extra_meta: Dict[str, Any] = {
                "aid": vinfo.aid,
                "desc_snippet": (vinfo.desc or "")[:500],
            }
            if eff_pub_date_override:
                extra_meta["upload_pub_date"] = vinfo.pub_date

            bvid_saved_ok = False
            bvid_has_no_sub = False
            for p in vinfo.pages:
                if page_allow is not None and p.page not in page_allow:
                    continue
                summary.parts_processed += 1

                existing = db.get_video(vinfo.bvid, p.page)
                if existing and not force:
                    st = existing.get("subtitle_status")
                    if st == "ok":
                        summary.parts_skipped += 1
                        emit(
                            f"[{idx}/{total_bvids}] 跳过已入库: {up_name} {vinfo.bvid} P{p.page} ({eff_pub_date})"
                        )
                        db.log_ingest(run_id, vinfo.bvid, p.page, "skipped", "already ok")
                        continue
                    if st in ("no_subtitle", "asr_empty") and not retry_no_sub:
                        summary.parts_skipped += 1
                        db.log_ingest(
                            run_id, vinfo.bvid, p.page, "skipped", f"previously {st}"
                        )
                        continue

                try:
                    tracks = bili.list_subtitle_tracks(vinfo.bvid, p.cid)
                    chosen = bili.pick_subtitle_track(tracks, prefer_lans=prefer_lans)
                    if chosen is None:
                        if not bili.has_sessdata:
                            # 未配置 SESSDATA 时不误判为 no_subtitle，保持 pending 便于登录后直接增量补抓
                            vid_rec = VideoRecord(
                                bvid=vinfo.bvid,
                                page=p.page,
                                cid=p.cid,
                                up_uid=vinfo.up_uid,
                                up_name=up_name,
                                raw_up_name=vinfo.raw_up_name,
                                title=vinfo.title,
                                part_title=p.part_title,
                                pub_date=eff_pub_date,
                                pub_ts=vinfo.pub_ts,
                                duration_sec=p.duration_sec or vinfo.duration_sec,
                                subtitle_lan="",
                                subtitle_status="pending",
                                line_count=0,
                                scene_type=rec_scene,
                                scene_confidence=rec_scene_conf,
                                scene_reason=rec_scene_reason,
                                scene_locked=rec_scene_locked,
                                extra_meta=extra_meta,
                            )
                            db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
                            if eff_scene_override:
                                db.update_scene_type(
                                    vinfo.bvid,
                                    p.page,
                                    eff_scene_override,
                                    confidence=rec_scene_conf,
                                    reason=rec_scene_reason,
                                    lock=bool(rec_scene_locked),
                                )
                            summary.parts_pending_login += 1
                            msg = (
                                f"[{idx}/{total_bvids}] {up_name} {vinfo.bvid} P{p.page} "
                                "未获取到字幕轨（未配置 B 站登录 Cookie SESSDATA，已暂存为 pending）"
                            )
                            emit(msg)
                            db.log_ingest(run_id, vinfo.bvid, p.page, "pending_login", msg)
                            continue

                        vid_rec = VideoRecord(
                            bvid=vinfo.bvid,
                            page=p.page,
                            cid=p.cid,
                            up_uid=vinfo.up_uid,
                            up_name=up_name,
                            raw_up_name=vinfo.raw_up_name,
                            title=vinfo.title,
                            part_title=p.part_title,
                            pub_date=eff_pub_date,
                            pub_ts=vinfo.pub_ts,
                            duration_sec=p.duration_sec or vinfo.duration_sec,
                            subtitle_lan="",
                            subtitle_status="no_subtitle",
                            line_count=0,
                            scene_type=rec_scene,
                            scene_confidence=rec_scene_conf,
                            scene_reason=rec_scene_reason,
                            scene_locked=rec_scene_locked,
                            extra_meta=extra_meta,
                        )
                        db.save_video_and_subtitles(vid_rec, [], replace_existing=False)
                        if eff_scene_override:
                            db.update_scene_type(
                                vinfo.bvid,
                                p.page,
                                eff_scene_override,
                                confidence=rec_scene_conf,
                                reason=rec_scene_reason,
                                lock=bool(rec_scene_locked),
                            )
                        summary.parts_no_subtitle += 1
                        bvid_has_no_sub = True
                        emit(
                            f"[{idx}/{total_bvids}] 无字幕轨: {up_name} {vinfo.bvid} P{p.page} {vinfo.title[:30]}"
                        )
                        db.log_ingest(
                            run_id, vinfo.bvid, p.page, "no_subtitle", "该分 P 暂无 B 站字幕轨"
                        )
                        continue

                    raw_sub = bili.fetch_subtitle_json(chosen.subtitle_url)
                    cleaned_items = clean_bcc_payload(
                        raw_sub, up_name=up_name, pub_date=eff_pub_date
                    )
                    source_tag = (
                        "bilibili_ai"
                        if chosen.lan.startswith("ai-") or chosen.ai_type > 0
                        else "bilibili_cc"
                    )
                    existing_lan = str((existing or {}).get("subtitle_lan") or "").strip().lower()
                    existing_status = str((existing or {}).get("subtitle_status") or "").strip().lower()
                    if existing and existing_status == "ok" and existing_lan.startswith("fused-"):
                        # 已融合 Qwen3 + 官方字幕的分 P 严禁被纯官方 ai-zh 降级覆盖
                        summary.parts_skipped += 1
                        emit(
                            f"[{idx}/{total_bvids}] 保护已融合轨，跳过官方降级覆盖: "
                            f"{up_name} {vinfo.bvid} P{p.page} ({eff_pub_date}) [{existing_lan}]"
                        )
                        db.log_ingest(
                            run_id, vinfo.bvid, p.page, "skipped", f"preserve_{existing_lan}"
                        )
                        continue

                    eff_subtitle_lan = chosen.lan
                    eff_meta = dict(extra_meta)
                    if (
                        existing
                        and existing_status == "ok"
                        and existing_lan.startswith("asr-qwen3-v2-")
                        and cleaned_items
                    ):
                        # 已有 Qwen3-ASR v2 字幕时，即便 force=True 也自动与官方字幕互补融合，绝不直接降级覆盖
                        from .subtitle_fusion import (
                            FUSED_SUBTITLE_LAN,
                            FUSED_SUBTITLE_SOURCE,
                            fuse_qwen3_and_official_subtitles,
                        )

                        with db.session() as conn:
                            existing_qwen = [
                                dict(r)
                                for r in conn.execute(
                                    """
                                    SELECT start_sec, end_sec, content, speaker_name, speaker_conf, source
                                      FROM subtitles
                                     WHERE bvid = ? AND page = ?
                                     ORDER BY start_sec ASC, end_sec ASC
                                    """,
                                    (vinfo.bvid, p.page),
                                ).fetchall()
                            ]
                        official_dicts = [
                            {
                                "start_sec": item.start_sec,
                                "end_sec": item.end_sec,
                                "content": item.content,
                                "speaker_name": "",
                                "speaker_conf": 0.0,
                                "source": source_tag,
                            }
                            for item in cleaned_items
                        ]
                        eff_scene_for_fuse = str(
                            existing.get("scene_type") or rec_scene or "unknown"
                        )
                        fused_dicts, fstats = fuse_qwen3_and_official_subtitles(
                            existing_qwen,
                            official_dicts,
                            up_name=up_name,
                            pub_date=eff_pub_date,
                            scene_type=eff_scene_for_fuse,
                        )
                        rows = [
                            SubtitleRow(
                                up_name=up_name,
                                bvid=vinfo.bvid,
                                page=p.page,
                                pub_date=eff_pub_date,
                                start_sec=r["start_sec"],
                                end_sec=r["end_sec"],
                                content=r["content"],
                                scene_type=eff_scene_for_fuse,
                                speaker_name=str(r.get("speaker_name") or ""),
                                speaker_conf=float(r.get("speaker_conf") or 0.0),
                                is_visible=1,
                                source=str(r.get("source") or FUSED_SUBTITLE_SOURCE),
                            )
                            for r in fused_dicts
                        ]
                        eff_subtitle_lan = FUSED_SUBTITLE_LAN
                        eff_meta["subtitle_fusion"] = {
                            "qwen_lan": str(existing.get("subtitle_lan") or ""),
                            "official_lan": chosen.lan,
                            "qwen_kept": fstats.qwen_kept,
                            "official_gap_filled": fstats.official_gap_filled,
                            "official_singing_kept": fstats.official_singing_kept,
                            "official_music_dropped": fstats.official_music_dropped,
                            "official_profanity_dropped": fstats.official_profanity_dropped,
                            "singing_regions": fstats.singing_regions,
                            "qwen_hotword_protected": fstats.qwen_hotword_protected,
                            "official_homophone_deduped": fstats.official_homophone_deduped,
                            "fused_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    else:
                        rows = [
                            SubtitleRow(
                                up_name=up_name,
                                bvid=vinfo.bvid,
                                page=p.page,
                                pub_date=eff_pub_date,
                                start_sec=item.start_sec,
                                end_sec=item.end_sec,
                                content=item.content,
                                scene_type=rec_scene,
                                is_visible=1,
                                source=source_tag,
                            )
                            for item in cleaned_items
                        ]
                    vid_rec = VideoRecord(
                        bvid=vinfo.bvid,
                        page=p.page,
                        cid=p.cid,
                        up_uid=vinfo.up_uid,
                        up_name=up_name,
                        raw_up_name=vinfo.raw_up_name,
                        title=vinfo.title,
                        part_title=p.part_title,
                        pub_date=eff_pub_date,
                        pub_ts=vinfo.pub_ts,
                        duration_sec=p.duration_sec or vinfo.duration_sec,
                        subtitle_lan=eff_subtitle_lan,
                        subtitle_status="ok" if rows else "no_subtitle",
                        line_count=len(rows),
                        scene_type=rec_scene,
                        scene_confidence=rec_scene_conf,
                        scene_reason=rec_scene_reason,
                        scene_locked=rec_scene_locked,
                        extra_meta=eff_meta,
                    )
                    inserted, dup = db.save_video_and_subtitles(
                        vid_rec, rows, replace_existing=force
                    )
                    if eff_scene_override:
                        db.update_scene_type(
                            vinfo.bvid,
                            p.page,
                            eff_scene_override,
                            confidence=rec_scene_conf,
                            reason=rec_scene_reason,
                            lock=bool(rec_scene_locked),
                        )
                    summary.lines_inserted += inserted
                    summary.lines_duplicate += dup
                    if rows:
                        summary.parts_ok += 1
                        bvid_saved_ok = True
                        emit(
                            f"[{idx}/{total_bvids}] 入库成功: {up_name} {vinfo.bvid} P{p.page} "
                            f"({eff_pub_date}) [{chosen.lan}] +{inserted}条 | {vinfo.title[:28]}"
                        )
                        db.log_ingest(
                            run_id,
                            vinfo.bvid,
                            p.page,
                            "ok",
                            f"lan={chosen.lan} inserted={inserted} dup={dup}",
                        )
                    else:
                        summary.parts_no_subtitle += 1
                        bvid_has_no_sub = True
                        db.log_ingest(
                            run_id, vinfo.bvid, p.page, "no_subtitle", "cleaned lines=0"
                        )
                except (BilibiliAPIError, Exception) as exc:
                    summary.parts_failed += 1
                    msg = f"[{idx}/{total_bvids}] {vinfo.bvid} P{p.page} 抓取字幕失败: {exc}"
                    summary.errors.append(msg)
                    emit(msg)
                    db.log_ingest(run_id, vinfo.bvid, p.page, "failed", msg)

            if bvid_saved_ok and vinfo.bvid not in summary.ingested_bvids:
                summary.ingested_bvids.append(vinfo.bvid)
            if bvid_has_no_sub and vinfo.bvid not in summary.no_subtitle_bvids:
                summary.no_subtitle_bvids.append(vinfo.bvid)
            if auto_tag_scenes and not eff_scene_override and (bvid_saved_ok or bvid_has_no_sub):
                tagged = run_scene_tagging(
                    db, config, bvid=vinfo.bvid, only_unknown=True, dry_run=False
                )
                if tagged:
                    labels = ", ".join(f"P{r.page}={r.new_scene_type}" for r in tagged)
                    emit(f"[{idx}/{total_bvids}] 场景初筛完成: {vinfo.bvid} ({labels})")
    finally:
        if own_client:
            bili.close()

    return summary


def ingest_from_up(
    db: CorpusDB,
    config: AppConfig,
    up_or_uid: str,
    *,
    limit: Optional[int] = 5,
    source: str = "auto",  # auto | series | season | space
    series_id: Optional[int] = None,
    season_id: Optional[int] = None,
    keyword: str = "回放",
    title_contains: Optional[str] = None,
    since_date: Optional[str] = None,
    until_date: Optional[str] = None,
    force: bool = False,
    retry_no_sub: bool = False,
    progress_cb: Optional[ProgressCallback] = None,
) -> IngestSummary:
    """按 UP 主简称或 UID 拉取「直播回放」合集/系列并增量入库.

    默认 source='auto'：优先使用 config/up_list.json 中已核实的「直播回放」series_id，
    直接精准拉取该成员全部回放，不混入切片/Vlog/MV！
    """
    member = config.resolve_member(up_or_uid)
    if member is not None:
        mid = member.uid
        up_name = member.up_name
        eff_series_id = series_id if series_id is not None else member.replay_series_id
        eff_season_id = season_id if season_id is not None else member.replay_season_id
    elif str(up_or_uid).strip().isdigit():
        mid = int(str(up_or_uid).strip())
        up_name = config.resolve_up_name(uid=mid)
        eff_series_id = series_id
        eff_season_id = season_id
    else:
        raise ValueError(f"无法识别 UP 主或 UID: {up_or_uid!r}")

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    with BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=config.request_delay,
        jitter=config.request_jitter,
        max_retries=config.max_retries,
    ) as bili:
        if source == "series" or (source == "auto" and eff_series_id is not None):
            if eff_series_id is None:
                raise ValueError(f"{up_name} 未配置 replay_series_id，请通过 --series-id 指定")
            emit(
                f"正在从 [{up_name}] 的「直播回放」合集/列表 (series_id={eff_series_id}) 拉取视频清单..."
            )
            briefs = bili.list_series_videos(
                mid=mid,
                series_id=eff_series_id,
                limit=limit,
                since_date=since_date,
                until_date=until_date,
            )
        elif source == "season" or (source == "auto" and eff_season_id is not None):
            if eff_season_id is None:
                raise ValueError(f"{up_name} 未配置 replay_season_id，请通过 --season-id 指定")
            emit(f"正在从 [{up_name}] 的合集 (season_id={eff_season_id}) 拉取视频清单...")
            briefs = bili.list_season_videos(
                mid=mid,
                season_id=eff_season_id,
                limit=limit,
                since_date=since_date,
                until_date=until_date,
            )
        else:
            emit(f"正在从 [{up_name}] 投稿空间按关键词 {keyword!r} 拉取视频清单...")
            briefs = bili.list_up_videos(
                mid=mid,
                limit=limit,
                keyword=keyword,
                since_date=since_date,
                until_date=until_date,
            )

        if title_contains:
            briefs = [b for b in briefs if title_contains in b.title]
        bvids = [b.bvid for b in briefs if b.bvid]
        emit(f"[{up_name}] 获取到 {len(bvids)} 个回放视频，开始逐分 P 抓取 AI 字幕...")
        return ingest_bvids(
            db,
            config,
            bvids,
            up_name_override=up_name,
            force=force,
            retry_no_sub=retry_no_sub,
            client=bili,
            progress_cb=progress_cb,
        )


def ingest_local_file(
    db: CorpusDB,
    file_path: str | Path,
    *,
    up_name: str,
    bvid: str,
    page: int = 1,
    pub_date: str = "1970-01-01",
    title: str = "",
    part_title: str = "",
    scene_type: str = "unknown",
    force: bool = False,
) -> tuple[int, int]:
    """导入本地 BCC JSON 或 SRT 字幕文件（用于离线验证、历史归档或 Whisper 补全）."""
    db.init_db()
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"字幕文件不存在: {path}")

    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        cleaned = clean_bcc_payload(payload, up_name=up_name, pub_date=pub_date)
        lan = "local-bcc"
    elif suffix == ".srt":
        cleaned = clean_srt_text(
            path.read_text(encoding="utf-8"), up_name=up_name, pub_date=pub_date
        )
        lan = "local-srt"
    else:
        raise ValueError(f"暂不支持的文件扩展名 {suffix}，请提供 .json (BCC) 或 .srt")

    rows = [
        SubtitleRow(
            up_name=up_name,
            bvid=bvid,
            page=page,
            pub_date=pub_date,
            start_sec=item.start_sec,
            end_sec=item.end_sec,
            content=item.content,
            scene_type=scene_type,
            is_visible=1,
            source="local_import",
        )
        for item in cleaned
    ]
    duration = int(cleaned[-1].end_sec) if cleaned else 0
    vid = VideoRecord(
        bvid=bvid,
        page=page,
        up_name=up_name,
        title=title or path.stem,
        part_title=part_title,
        pub_date=pub_date,
        duration_sec=duration,
        subtitle_lan=lan,
        subtitle_status="ok" if rows else "no_subtitle",
        line_count=len(rows),
        scene_type=scene_type,
    )
    return db.save_video_and_subtitles(vid, rows, replace_existing=force)


def seed_demo_data(db: CorpusDB) -> Dict[str, Any]:
    """写入覆盖 6 位成员、单播/双播/团播/生日会的演示语料（仅用于单元测试或无网验证）."""
    db.init_db()
    samples: List[Dict[str, Any]] = [
        {
            "video": VideoRecord(
                bvid="BV1DEMO000001",
                page=1,
                cid=100001,
                up_uid=672328094,
                up_name="嘉然",
                raw_up_name="嘉然今天吃什么",
                title="【直播回放】晚上好嘉心糖们！今天杂谈唱歌吃夜宵 2024年05月12日",
                part_title="P1 杂谈与点歌",
                pub_date="2024-05-12",
                duration_sec=7200,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (12.40, 15.80, "哈喽大家好，我是嘉然，欢迎来到今天的晚间杂谈直播！"),
                (16.10, 19.50, "嘉心糖们晚上好呀，今天你们晚饭吃什么了？"),
                (185.00, 189.20, "刚才看到弹幕问我为什么笑这么开心，因为我学会了一首新歌！"),
                (620.50, 625.10, "等一下我调一下麦，这首猫中毒准备好了吗？"),
                (1420.00, 1424.30, "哈哈哈哈你们怎么都在刷小作文，我都看不过来啦。"),
                (2600.20, 2604.90, "今天一个人直播感觉时间过得好快，再唱最后两首歌就下播啦。"),
            ],
        },
        {
            "video": VideoRecord(
                bvid="BV1DEMO000002",
                page=1,
                cid=100002,
                up_uid=672353429,
                up_name="贝拉",
                raw_up_name="贝拉kira",
                title="【直播回放】周末练舞房日常 2024年06月18日",
                part_title="P1 练舞与聊天",
                pub_date="2024-06-18",
                duration_sec=6800,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (35.00, 38.40, "大家好，今天我们两个一起在练舞房排练，晚晚你快过来打个招呼！"),
                (39.10, 41.80, "来啦来啦，向晚大魔王上线！拉姐你今天这个动作好难啊。"),
                (640.00, 643.50, "晚晚你刚才那一拍抢早了，来我们对着镜子再跳一遍。"),
                (644.00, 647.20, "哈哈哈哈贝拉救命，我腿已经软了，咱们先歇两分钟喝口水吧。"),
                (1320.50, 1324.00, "拉姐你看弹幕都在说我们俩像相声演员，谁先笑谁请吃夜宵！"),
                (1980.00, 1984.40, "向晚别跑，轮到你了，刚才抽签抽到你来读这段小作文！"),
                (2750.30, 2754.10, "贝拉你别光笑呀，下一首双人合唱你起个头！"),
            ],
        },
        {
            "video": VideoRecord(
                bvid="BV1DEMO000003",
                page=1,
                cid=100003,
                up_uid=672342685,
                up_name="乃琳",
                raw_up_name="乃琳Queen",
                title="【A-SOUL团播回放】枝江游戏夜大乱斗！谁是卧底终极对决 2024年08月20日",
                part_title="P1 谁是卧底",
                pub_date="2024-08-20",
                duration_sec=7600,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (10.00, 14.50, "大家好我们是 A-SOUL，欢迎来到今晚的枝江游戏夜团播！"),
                (15.20, 18.80, "今天嘉然、贝拉、向晚还有乃琳全员到齐，我们先抽签分组。"),
                (720.00, 723.60, "然然你刚才眼神躲闪，我严重怀疑你就是这轮的卧底！"),
                (724.10, 727.90, "冤枉啊乃宝！明明是晚晚和拉姐一直在偷偷交换眼神！"),
                (1510.20, 1514.00, "贝拉快投票，向晚这一波发言直接破防了哈哈哈哈。"),
                (2240.00, 2244.50, "恭喜裁判宣布本轮平局，全员一起唱一首传说的世界庆祝一下！"),
            ],
        },
        {
            "video": VideoRecord(
                bvid="BV1DEMO000004",
                page=1,
                cid=100004,
                up_uid=672346917,
                up_name="向晚",
                raw_up_name="向晚大魔王",
                title="【直播回放】向晚的深夜电台与游戏实况 2024年09月05日",
                part_title="P1 深夜电台",
                pub_date="2024-09-05",
                duration_sec=5900,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (22.00, 26.20, "晚上好顶碗人们，欢迎收听今天的深夜电台。"),
                (310.50, 315.00, "这关怎么又掉下去了，我真的要破防了，弹幕别笑！"),
                (940.00, 944.80, "给大家念一段粉丝写的小作文，写得太感人了谢谢你们一直陪伴。"),
                (1805.10, 1809.60, "今天状态超好，最后清唱一段晚安曲送给还没睡的大家。"),
            ],
        },
        {
            "video": VideoRecord(
                bvid="BV1DEMO000005",
                page=1,
                cid=100005,
                up_uid=3537115310721181,
                up_name="心宜",
                raw_up_name="心宜不是心仪",
                title="【直播回放】心宜思诺小心思联动茶话会 2025年01月15日",
                part_title="P1 双人茶话会",
                pub_date="2025-01-15",
                duration_sec=6400,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (18.00, 22.00, "哈喽大家晚上好！今天是心宜和思诺的冬季茶话会连麦！"),
                (680.00, 684.50, "思诺你快看这个热可可棉花糖，看起来超好吃！"),
                (1350.00, 1354.20, "心宜别光顾着吃，轮到你回答观众提问啦，今年最想唱什么歌？"),
                (2100.00, 2104.80, "我们俩一起合唱一首吧，谢谢大家送的小作文和祝福！"),
            ],
        },
        {
            "video": VideoRecord(
                bvid="BV1DEMO000006",
                page=1,
                cid=100006,
                up_uid=3537115310721781,
                up_name="思诺",
                raw_up_name="思诺snow",
                title="【直播回放】思诺生日会特别纪念晚会 2025年03月09日",
                part_title="P1 生日会主舞台",
                pub_date="2025-03-09",
                duration_sec=7100,
                subtitle_lan="ai-zh",
                subtitle_status="ok",
                extra_meta={"demo": True},
            ),
            "lines": [
                (40.00, 45.00, "欢迎大家来到思诺的生日会特别舞台，今晚准备了超多惊喜！"),
                (520.00, 524.80, "谢谢大家在弹幕里刷生日快乐，看到你们的小作文我眼眶都湿了。"),
                (1480.00, 1485.00, "下一首是专为今年生日会准备的原创歌，希望能一直陪在枝江大家身边。"),
            ],
        },
    ]

    total_inserted = 0
    total_dup = 0
    for item in samples:
        vid: VideoRecord = item["video"]
        rows = [
            SubtitleRow(
                up_name=vid.up_name,
                bvid=vid.bvid,
                page=vid.page,
                pub_date=vid.pub_date,
                start_sec=s,
                end_sec=e,
                content=c,
                scene_type="unknown",
                is_visible=1,
                source="demo_seed",
            )
            for s, e, c in item["lines"]
        ]
        ins, dup = db.save_video_and_subtitles(vid, rows, replace_existing=False)
        total_inserted += ins
        total_dup += dup

    return {
        "videos": len(samples),
        "lines_inserted": total_inserted,
        "lines_duplicate": total_dup,
    }


VALID_OFFICIAL_SUB_SCOPES = ("all", "asr_only", "no_sub_only")


def get_official_subtitle_upgrade_stats(
    db: CorpusDB,
    *,
    include_hidden: bool = False,
) -> Dict[str, Any]:
    """统计库中所有历史无官方字幕分 P（已 ASR 补录 / 无字幕 / 空语音）的数量分布."""
    db.init_db()
    vis_clause = "" if include_hidden else "AND is_visible = 1"
    recent_30d = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")

    with db.session() as conn:
        row = conn.execute(
            f"""
            SELECT COUNT(*) AS total_candidates,
                   COALESCE(SUM(CASE WHEN subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%' THEN 1 ELSE 0 END), 0) AS asr_ok_parts,
                   COALESCE(SUM(CASE WHEN subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%' THEN line_count ELSE 0 END), 0) AS asr_ok_lines,
                   COALESCE(SUM(CASE WHEN subtitle_status = 'no_subtitle' THEN 1 ELSE 0 END), 0) AS no_subtitle_parts,
                   COALESCE(SUM(CASE WHEN subtitle_status = 'asr_empty' THEN 1 ELSE 0 END), 0) AS asr_empty_parts,
                   COALESCE(SUM(CASE WHEN pub_date >= ? THEN 1 ELSE 0 END), 0) AS recent_30d_candidates
              FROM videos
             WHERE (subtitle_status IN ('no_subtitle', 'asr_empty') OR subtitle_lan LIKE 'asr%')
               {vis_clause}
            """,
            (recent_30d,),
        ).fetchone()
        by_lan_rows = conn.execute(
            f"""
            SELECT subtitle_status,
                   subtitle_lan,
                   COUNT(*) AS parts,
                   COALESCE(SUM(line_count), 0) AS lines
              FROM videos
             WHERE (subtitle_status IN ('no_subtitle', 'asr_empty') OR subtitle_lan LIKE 'asr%')
               {vis_clause}
             GROUP BY subtitle_status, subtitle_lan
             ORDER BY parts DESC
            """
        ).fetchall()

    return {
        "total_candidates": int(row["total_candidates"] or 0),
        "asr_ok_parts": int(row["asr_ok_parts"] or 0),
        "asr_ok_lines": int(row["asr_ok_lines"] or 0),
        "no_subtitle_parts": int(row["no_subtitle_parts"] or 0),
        "asr_empty_parts": int(row["asr_empty_parts"] or 0),
        "recent_30d_candidates": int(row["recent_30d_candidates"] or 0),
        "by_lan": [
            {
                "subtitle_status": str(r["subtitle_status"] or ""),
                "subtitle_lan": str(r["subtitle_lan"] or ""),
                "parts": int(r["parts"] or 0),
                "lines": int(r["lines"] or 0),
            }
            for r in by_lan_rows
        ],
    }


def list_official_subtitle_upgrade_targets(
    db: CorpusDB,
    *,
    scope: str = "all",
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_hidden: bool = False,
) -> List[Dict[str, Any]]:
    """查询过往无官方字幕分 P 候选清单（按发布日期倒序，优先检测近期回放）."""
    db.init_db()
    eff_scope = str(scope or "all").strip().lower()
    if eff_scope not in VALID_OFFICIAL_SUB_SCOPES:
        raise ValueError(
            f"无效检测范围 scope={scope!r}，可选值: {', '.join(VALID_OFFICIAL_SUB_SCOPES)}"
        )

    eff_date_from = _validate_iso_date(date_from)
    eff_date_to = _validate_iso_date(date_to)
    if eff_date_from is None and days is not None and int(days) > 0:
        eff_date_from = (datetime.now() - timedelta(days=int(days))).strftime("%Y-%m-%d")

    clauses: List[str] = []
    params: List[Any] = []

    if eff_scope == "asr_only":
        clauses.append("(subtitle_status = 'ok' AND subtitle_lan LIKE 'asr%')")
    elif eff_scope == "no_sub_only":
        clauses.append("subtitle_status IN ('no_subtitle', 'asr_empty')")
    else:
        clauses.append("(subtitle_status IN ('no_subtitle', 'asr_empty') OR subtitle_lan LIKE 'asr%')")

    if not include_hidden:
        clauses.append("is_visible = 1")

    if bvid and str(bvid).strip():
        parsed_bvids = parse_bvid_inputs(str(bvid))
        if not parsed_bvids:
            raise ValueError(f"未能识别有效的 BV 号: {bvid!r}")
        ph = ",".join("?" for _ in parsed_bvids)
        clauses.append(f"bvid IN ({ph})")
        params.extend(parsed_bvids)

    if page is not None:
        clauses.append("page = ?")
        params.append(int(page))

    if up_name and str(up_name).strip():
        clauses.append("up_name = ?")
        params.append(str(up_name).strip())

    if eff_date_from:
        clauses.append("pub_date >= ?")
        params.append(eff_date_from)

    if eff_date_to:
        clauses.append("pub_date <= ?")
        params.append(eff_date_to)

    where_sql = " AND ".join(clauses)
    sql = f"""
        SELECT bvid, page, cid, up_uid, up_name, raw_up_name,
               title, part_title, pub_date, pub_ts, duration_sec,
               subtitle_lan, subtitle_status, line_count,
               scene_type, scene_confidence, scene_reason, scene_locked,
               voiceprint_status, is_visible, extra_meta
          FROM videos
         WHERE {where_sql}
         ORDER BY pub_date DESC, bvid DESC, page ASC
    """
    if limit is not None and int(limit) > 0:
        sql += " LIMIT ?"
        params.append(int(limit))

    with db.session() as conn:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]


@dataclass
class OfficialSubtitleUpgradeSummary:
    run_id: str
    scope: str = "all"
    dry_run: bool = False
    candidates: int = 0
    checked: int = 0
    found_official: int = 0
    upgraded_from_asr: int = 0
    fused_with_qwen3: int = 0
    filled_from_empty: int = 0
    still_no_subtitle: int = 0
    empty_cleaned: int = 0
    failed: int = 0
    stopped_early: bool = False
    old_lines_replaced: int = 0
    new_lines_inserted: int = 0
    voiceprint_reset_parts: int = 0
    upgraded_items: List[Dict[str, Any]] = field(default_factory=list)
    upgraded_bvids: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    elapsed_sec: float = 0.0


def _sleep_interruptible(seconds: float, stop_event: Optional[threading.Event]) -> bool:
    """可响应 stop_event 中断的睡眠，返回 True 表示收到停止信号."""
    if seconds <= 0:
        return bool(stop_event and stop_event.is_set())
    if stop_event is None:
        time.sleep(seconds)
        return False
    return stop_event.wait(timeout=seconds)


def upgrade_asr_with_official_subtitles(
    db: CorpusDB,
    config: AppConfig,
    *,
    scope: str = "all",
    bvid: Optional[str] = None,
    page: Optional[int] = None,
    up_name: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    days: Optional[int] = None,
    limit: Optional[int] = None,
    include_hidden: bool = False,
    dry_run: bool = False,
    auto_tag_scenes: bool = True,
    fuse_qwen3_v2: bool = True,
    prefer_lans: Sequence[str] = DEFAULT_LAN_PRIORITY,
    delay: Optional[float] = None,
    jitter: Optional[float] = None,
    cooldown_every: int = 40,
    cooldown_sec: float = 6.0,
    verify_login: bool = True,
    client: Optional[BilibiliClient] = None,
    progress_cb: Optional[ProgressCallback] = None,
    stop_event: Optional[threading.Event] = None,
) -> OfficialSubtitleUpgradeSummary:
    """检测过往无字幕分 P（含已 ASR 补录 / no_subtitle / asr_empty）是否已生成 B 站官方字幕，
    若有则用官方字幕（ai-zh / zh-CN 等）完整覆盖原有 ASR 字幕，并保留人工标注与归档元数据.
    """
    db.init_db()
    run_id = uuid.uuid4().hex[:12]
    t0 = time.perf_counter()

    eff_up = _normalize_up_override(config, up_name) if up_name else None
    targets = list_official_subtitle_upgrade_targets(
        db,
        scope=scope,
        bvid=bvid,
        page=page,
        up_name=eff_up,
        date_from=date_from,
        date_to=date_to,
        days=days,
        limit=limit,
        include_hidden=include_hidden,
    )
    summary = OfficialSubtitleUpgradeSummary(
        run_id=run_id,
        scope=str(scope or "all").strip().lower(),
        dry_run=bool(dry_run),
        candidates=len(targets),
    )

    def emit(msg: str) -> None:
        if progress_cb:
            progress_cb(msg)

    if not targets:
        emit("当前没有符合条件的过往无字幕 / ASR 分 P 需要检测。")
        summary.elapsed_sec = round(time.perf_counter() - t0, 2)
        return summary

    own_client = client is None
    eff_delay = config.request_delay if delay is None else max(0.0, float(delay))
    eff_jitter = config.request_jitter if jitter is None else max(0.0, float(jitter))
    bili = client or BilibiliClient(
        cookie=config.bilibili_cookie,
        delay=eff_delay,
        jitter=eff_jitter,
        max_retries=config.max_retries,
    )

    try:
        if not bili.has_sessdata:
            raise RuntimeError(
                "未配置 B 站登录 Cookie (SESSDATA)，无法检测 B 站 AI 字幕 (ai-zh)。"
                "请先运行 `python run.py login` 或在本地后台「抓取入库」页扫码登录。"
            )
        if verify_login and own_client:
            login_info = bili.verify_login()
            if not login_info.get("is_login"):
                raise RuntimeError(
                    "当前 B 站登录 Cookie 已失效，无法拉取 AI 字幕 (ai-zh)。"
                    "请先重新扫码登录（`python run.py login` 或后台登录管理）。"
                )
            emit(
                f"B 站登录态有效：{login_info.get('uname') or '已登录'} (UID: {login_info.get('mid')})"
            )

        mode_label = "仅预览检测 (dry-run)" if dry_run else "检测并覆盖写入"
        emit(
            f"开始{mode_label}：共 {len(targets)} 个候选分 P（scope={summary.scope}，"
            f"按直播日期从新到旧扫描）..."
        )

        vinfo_cache: Dict[str, Any] = {}
        consecutive_risk_errors = 0
        net_calls = 0

        for idx, v in enumerate(targets, start=1):
            if stop_event is not None and stop_event.is_set():
                summary.stopped_early = True
                emit(f"[已停止] 收到停止信号，已检测 {summary.checked}/{len(targets)} 个分 P。")
                break

            if cooldown_every > 0 and net_calls > 0 and net_calls % cooldown_every == 0:
                emit(
                    f"[限速冷却] 已连续检测 {net_calls} 个分 P，休息 {cooldown_sec:.0f} 秒降低风控风险..."
                )
                if _sleep_interruptible(cooldown_sec, stop_event):
                    summary.stopped_early = True
                    emit(f"[已停止] 冷却期间收到停止信号，已检测 {summary.checked}/{len(targets)} 个分 P。")
                    break

            cur_bvid = str(v["bvid"])
            cur_page = int(v["page"])
            cur_cid = int(v.get("cid") or 0)
            cur_up = str(v["up_name"])
            cur_pub_date = str(v["pub_date"])
            cur_title = str(v.get("title") or "")
            old_status = str(v.get("subtitle_status") or "")
            old_lan = str(v.get("subtitle_lan") or "")
            old_lines = int(v.get("line_count") or 0)
            old_scene = str(v.get("scene_type") or "unknown")
            old_scene_locked = int(v.get("scene_locked") or 0)
            old_vp = str(v.get("voiceprint_status") or "")
            old_visible = int(v.get("is_visible") if v.get("is_visible") is not None else 1)

            try:
                if cur_cid <= 0:
                    if cur_bvid not in vinfo_cache:
                        vinfo_cache[cur_bvid] = bili.get_video_info(cur_bvid)
                    vinfo = vinfo_cache[cur_bvid]
                    matched = [p for p in vinfo.pages if p.page == cur_page]
                    if not matched:
                        raise RuntimeError(f"视频详情中未找到分 P {cur_page}")
                    cur_cid = int(matched[0].cid)

                net_calls += 1
                tracks = bili.list_subtitle_tracks(cur_bvid, cur_cid)
                consecutive_risk_errors = 0
                summary.checked += 1

                chosen = bili.pick_subtitle_track(tracks, prefer_lans=prefer_lans)
                if chosen is None:
                    summary.still_no_subtitle += 1
                    if len(targets) <= 20 or idx % 20 == 0 or idx == len(targets):
                        emit(
                            f"[{idx}/{len(targets)}] 仍无官方字幕: {cur_up} {cur_bvid} P{cur_page} "
                            f"({cur_pub_date}, 当前={old_lan or old_status}) | 已发现 {summary.found_official} 个"
                        )
                    continue

                raw_sub = bili.fetch_subtitle_json(chosen.subtitle_url)
                cleaned_items = clean_bcc_payload(
                    raw_sub, up_name=cur_up, pub_date=cur_pub_date
                )
                if not cleaned_items:
                    summary.empty_cleaned += 1
                    emit(
                        f"[{idx}/{len(targets)}] 官方轨 [{chosen.lan}] 清洗后为空，保留原有数据: "
                        f"{cur_up} {cur_bvid} P{cur_page} ({cur_pub_date})"
                    )
                    continue

                summary.found_official += 1
                source_tag = (
                    "bilibili_ai"
                    if chosen.lan.startswith("ai-") or chosen.ai_type > 0
                    else "bilibili_cc"
                )
                was_asr_ok = old_status == "ok" and old_lan.startswith("asr")
                should_fuse_qwen3 = bool(
                    fuse_qwen3_v2
                    and old_status == "ok"
                    and old_lan.lower().startswith("asr-qwen3-v2-")
                )
                from .subtitle_fusion import (
                    FUSED_SUBTITLE_LAN,
                    FUSED_SUBTITLE_SOURCE,
                    fuse_qwen3_and_official_subtitles,
                )

                eff_new_lan = FUSED_SUBTITLE_LAN if should_fuse_qwen3 else chosen.lan
                eff_new_source = FUSED_SUBTITLE_SOURCE if should_fuse_qwen3 else source_tag

                item_info: Dict[str, Any] = {
                    "bvid": cur_bvid,
                    "page": cur_page,
                    "up_name": cur_up,
                    "pub_date": cur_pub_date,
                    "title": cur_title,
                    "old_status": old_status,
                    "old_lan": old_lan,
                    "old_lines": old_lines,
                    "new_lan": eff_new_lan,
                    "new_source": eff_new_source,
                    "new_lines": len(cleaned_items),
                    "had_voiceprint": old_vp == "ok",
                    "action": (
                        ("would_fuse" if should_fuse_qwen3 else ("would_upgrade" if was_asr_ok else "would_fill"))
                        if dry_run
                        else ("fused" if should_fuse_qwen3 else ("upgraded" if was_asr_ok else "filled"))
                    ),
                }

                if dry_run:
                    summary.upgraded_items.append(item_info)
                    if cur_bvid not in summary.upgraded_bvids:
                        summary.upgraded_bvids.append(cur_bvid)
                    preview_tag = "预览融合官方字幕" if should_fuse_qwen3 else "预览发现官方字幕"
                    emit(
                        f"[{idx}/{len(targets)}] [{preview_tag}] {cur_up} {cur_bvid} P{cur_page} "
                        f"({cur_pub_date}) [{old_lan or old_status} {old_lines}条 -> "
                        f"{eff_new_lan} (官方{len(cleaned_items)}条)] | {cur_title[:28]}"
                    )
                    continue

                meta_dict = _parse_extra_meta(v.get("extra_meta"))
                next_vp_status = ""
                fusion_detail = ""
                if should_fuse_qwen3:
                    with db.session() as conn:
                        existing_qwen = [
                            dict(r)
                            for r in conn.execute(
                                """
                                SELECT start_sec, end_sec, content, speaker_name, speaker_conf, source
                                  FROM subtitles
                                 WHERE bvid = ? AND page = ?
                                 ORDER BY start_sec ASC, end_sec ASC
                                """,
                                (cur_bvid, cur_page),
                            ).fetchall()
                        ]
                    official_dicts = [
                        {
                            "start_sec": it.start_sec,
                            "end_sec": it.end_sec,
                            "content": it.content,
                            "speaker_name": "",
                            "speaker_conf": 0.0,
                            "source": source_tag,
                        }
                        for it in cleaned_items
                    ]
                    fused_dicts, fstats = fuse_qwen3_and_official_subtitles(
                        existing_qwen,
                        official_dicts,
                        up_name=cur_up,
                        pub_date=cur_pub_date,
                        scene_type=old_scene,
                    )
                    rows = [
                        SubtitleRow(
                            up_name=cur_up,
                            bvid=cur_bvid,
                            page=cur_page,
                            pub_date=cur_pub_date,
                            start_sec=r["start_sec"],
                            end_sec=r["end_sec"],
                            content=r["content"],
                            scene_type=old_scene,
                            speaker_name=str(r.get("speaker_name") or ""),
                            speaker_conf=float(r.get("speaker_conf") or 0.0),
                            is_visible=old_visible,
                            source=str(r.get("source") or FUSED_SUBTITLE_SOURCE),
                        )
                        for r in fused_dicts
                    ]
                    if (
                        old_vp == "ok"
                        and fstats.speakers_unlabeled == 0
                        and (old_scene == "solo" or fstats.speakers_ambiguous == 0)
                    ):
                        next_vp_status = "ok"
                    meta_dict["subtitle_fusion"] = {
                        "qwen_lan": old_lan,
                        "official_lan": chosen.lan,
                        "qwen_kept": fstats.qwen_kept,
                        "official_gap_filled": fstats.official_gap_filled,
                        "official_singing_kept": fstats.official_singing_kept,
                        "official_music_dropped": fstats.official_music_dropped,
                        "official_profanity_dropped": fstats.official_profanity_dropped,
                        "singing_regions": fstats.singing_regions,
                        "speakers_inherited": fstats.speakers_inherited,
                        "voiceprint_preserved": next_vp_status == "ok",
                        "fused_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                    prof_tag = (
                        f"-粗口拦截:{fstats.official_profanity_dropped}"
                        if fstats.official_profanity_dropped > 0
                        else ""
                    )
                    fusion_detail = (
                        f" (Q:{fstats.qwen_kept}+补漏:{fstats.official_gap_filled}"
                        f"+演唱:{fstats.official_singing_kept}-乱码:{fstats.official_music_dropped}{prof_tag})"
                    )
                else:
                    rows = [
                        SubtitleRow(
                            up_name=cur_up,
                            bvid=cur_bvid,
                            page=cur_page,
                            pub_date=cur_pub_date,
                            start_sec=it.start_sec,
                            end_sec=it.end_sec,
                            content=it.content,
                            scene_type=old_scene,
                            is_visible=old_visible,
                            source=source_tag,
                        )
                        for it in cleaned_items
                    ]
                    meta_dict["official_upgrade"] = {
                        "from_status": old_status,
                        "from_lan": old_lan,
                        "from_lines": old_lines,
                        "to_lan": chosen.lan,
                        "to_source": source_tag,
                        "upgraded_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }

                vid_rec = VideoRecord(
                    bvid=cur_bvid,
                    page=cur_page,
                    cid=cur_cid,
                    up_uid=v.get("up_uid"),
                    up_name=cur_up,
                    raw_up_name=str(v.get("raw_up_name") or ""),
                    title=cur_title,
                    part_title=str(v.get("part_title") or ""),
                    pub_date=cur_pub_date,
                    pub_ts=int(v.get("pub_ts") or 0),
                    duration_sec=int(v.get("duration_sec") or 0),
                    subtitle_lan=eff_new_lan,
                    subtitle_status="ok",
                    line_count=len(rows),
                    scene_type=old_scene,
                    scene_confidence=float(v.get("scene_confidence") or 0.0),
                    scene_reason=str(v.get("scene_reason") or ""),
                    scene_locked=old_scene_locked,
                    voiceprint_status=next_vp_status,
                    is_visible=old_visible,
                    extra_meta=meta_dict,
                )

                inserted, dup = db.save_video_and_subtitles(
                    vid_rec, rows, replace_existing=True
                )
                item_info["new_lines"] = inserted
                if should_fuse_qwen3:
                    summary.fused_with_qwen3 += 1
                    summary.upgraded_from_asr += 1
                    summary.old_lines_replaced += old_lines
                elif was_asr_ok:
                    summary.upgraded_from_asr += 1
                    summary.old_lines_replaced += old_lines
                else:
                    summary.filled_from_empty += 1
                summary.new_lines_inserted += inserted
                if old_vp == "ok" and next_vp_status != "ok":
                    summary.voiceprint_reset_parts += 1
                summary.upgraded_items.append(item_info)
                if cur_bvid not in summary.upgraded_bvids:
                    summary.upgraded_bvids.append(cur_bvid)

                log_verb = "official_fuse" if should_fuse_qwen3 else "official_upgrade"
                db.log_ingest(
                    run_id,
                    cur_bvid,
                    cur_page,
                    "ok",
                    f"{log_verb} prev={old_status}/{old_lan}({old_lines}) "
                    f"-> lan={eff_new_lan} inserted={inserted} dup={dup}{fusion_detail}",
                )
                vp_note = "（已重置声纹状态待重标）" if (old_vp == "ok" and next_vp_status != "ok") else ""
                tag_action = "融合Qwen3+官方" if should_fuse_qwen3 else ("覆盖ASR" if was_asr_ok else "补齐无字幕")
                emit(
                    f"[{idx}/{len(targets)}] [{tag_action}成功] {cur_up} {cur_bvid} P{cur_page} "
                    f"({cur_pub_date}) [{old_lan or old_status} {old_lines}条 -> "
                    f"{eff_new_lan} {inserted}条{fusion_detail}]{vp_note} | {cur_title[:28]}"
                )

                if auto_tag_scenes and old_scene == "unknown" and not old_scene_locked:
                    tagged = run_scene_tagging(
                        db, config, bvid=cur_bvid, only_unknown=True, dry_run=False
                    )
                    if tagged:
                        labels = ", ".join(f"P{r.page}={r.new_scene_type}" for r in tagged)
                        emit(f"    -> 场景初筛完成: {cur_bvid} ({labels})")
            except BilibiliAPIError as exc:
                summary.failed += 1
                msg = f"[{idx}/{len(targets)}] {cur_bvid} P{cur_page} 检测官方字幕失败: {exc}"
                summary.errors.append(msg)
                emit(msg)
                db.log_ingest(run_id, cur_bvid, cur_page, "failed", f"official_check: {msg}")
                if exc.code in (-352, -412, -509, -799):
                    consecutive_risk_errors += 1
                    if consecutive_risk_errors >= 3:
                        summary.stopped_early = True
                        emit(
                            f"[风控保护] 连续触发 {consecutive_risk_errors} 次 B 站风控/限流 ({exc.code})，"
                            "已提前暂停扫描，请稍后再继续。"
                        )
                        break
                else:
                    consecutive_risk_errors = 0
            except Exception as exc:
                summary.failed += 1
                msg = f"[{idx}/{len(targets)}] {cur_bvid} P{cur_page} 检测官方字幕异常: {exc}"
                summary.errors.append(msg)
                emit(msg)
                db.log_ingest(run_id, cur_bvid, cur_page, "failed", f"official_check: {msg}")
                if "HTTP 412" in str(exc) or "HTTP 429" in str(exc):
                    consecutive_risk_errors += 1
                    if consecutive_risk_errors >= 3:
                        summary.stopped_early = True
                        emit(
                            f"[风控保护] 连续触发 {consecutive_risk_errors} 次限流，"
                            "已提前暂停扫描，请稍后再继续。"
                        )
                        break
                else:
                    consecutive_risk_errors = 0
    finally:
        if own_client:
            bili.close()
        summary.elapsed_sec = round(time.perf_counter() - t0, 2)

    if dry_run:
        emit(
            f"预览检测完成：检查 {summary.checked}/{summary.candidates} 个分 P，"
            f"发现 {summary.found_official} 个已有 B 站官方字幕，"
            f"仍无字幕 {summary.still_no_subtitle}，失败 {summary.failed}（耗时 {summary.elapsed_sec:.1f}s）"
        )
    else:
        vp_tip = (
            f"，其中 {summary.voiceprint_reset_parts} 个分 P 已重置声纹状态可重新标注"
            if summary.voiceprint_reset_parts > 0
            else ""
        )
        emit(
            f"官方字幕检测完成：检查 {summary.checked}/{summary.candidates} 个分 P，"
            f"覆盖 ASR {summary.upgraded_from_asr} 个，补齐无字幕 {summary.filled_from_empty} 个，"
            f"写入 {summary.new_lines_inserted:,} 条官方字幕（替换旧 ASR {summary.old_lines_replaced:,} 条），"
            f"仍无字幕 {summary.still_no_subtitle}，失败 {summary.failed}{vp_tip}（耗时 {summary.elapsed_sec:.1f}s）"
        )
    return summary
