"""统一命令行入口：建库、B站登录校验、合集抓取入库、场景初筛、搜索查询与本地检索软件."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Optional

import qrcode
import uvicorn

from .bilibili_client import BilibiliClient
from .clip_planner import plan_clip_job
from .config import VALID_SCENE_TYPES, load_config, save_cookie_to_env
from .db import CorpusDB
from .ingest import (
    VALID_OFFICIAL_SUB_SCOPES,
    get_official_subtitle_upgrade_stats,
    ingest_bvids,
    ingest_from_up,
    ingest_local_file,
    parse_bvid_inputs,
    preview_bvid_info,
    seed_demo_data,
    upgrade_asr_with_official_subtitles,
)
from .metrics import SiteMetricsDB
from .normalizer import run_corpus_normalization
from .quality_audit import audit_subtitles_quality, clean_structural_anomalies
from .scene_tagger import run_scene_tagging
from .search import SearchQuery, SearchService
from .sync_delta import (
    apply_delta,
    apply_scene_tags,
    apply_speakers,
    build_manifest,
    export_delta,
    export_scene_tags,
    export_speakers,
)


def _print_json(data: object) -> None:
    try:
        print(json.dumps(data, ensure_ascii=False, indent=2), flush=True)
    except (BrokenPipeError, OSError):
        pass


def cmd_init_db(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    db.init_db()
    print(f"[OK] 数据库初始化完成: {db.db_path}")
    return 0


def cmd_check_auth(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db, cookie=args.cookie)
    if not cfg.bilibili_cookie:
        print("[WARN] 当前未配置 BILIBILI_COOKIE / SESSDATA（可用 `python run.py login` 扫码登录）")
        return 1
    with BilibiliClient(cookie=cfg.bilibili_cookie, delay=0.0, jitter=0.0) as bili:
        info = bili.verify_login()
    _print_json(info)
    return 0 if info.get("is_login") else 1


def cmd_login(args: argparse.Namespace) -> int:
    """在终端展示 B 站官方登录二维码，手机 B 站扫码后自动保存 Cookie 到 .env."""
    qr_info = BilibiliClient.generate_login_qrcode()
    url = qr_info["url"]
    key = qr_info["qrcode_key"]

    qr = qrcode.QRCode(border=1)
    qr.add_data(url)
    qr.make(fit=True)
    print("=== 请使用手机 B 站 App 扫描下方二维码登录 ===")
    qr.print_ascii(invert=True)
    print(f"(也可直接打开本地软件 http://127.0.0.1:8000 在「抓取入库与登录管理」页面扫码)")

    deadline = time.time() + 180
    last_code = None
    while time.time() < deadline:
        res = BilibiliClient.poll_login_qrcode(key)
        code = int(res.get("code", -1))
        if code != last_code:
            if code == 86101:
                print("等待扫码...")
            elif code == 86090:
                print("已扫码，请在手机上点击确认登录...")
            last_code = code
        if code == 0 and res.get("cookie"):
            env_path = save_cookie_to_env(res["cookie"])
            with BilibiliClient(cookie=res["cookie"], delay=0.0, jitter=0.0) as bili:
                info = bili.verify_login()
            print(f"[OK] 登录成功！账号：{info.get('uname')} (UID: {info.get('mid')})")
            print(f"[OK] Cookie 已自动保存至: {env_path}")
            return 0
        if code == 86038:
            print("[ERROR] 二维码已失效，请重新执行 `python run.py login`。")
            return 1
        time.sleep(2)
    print("[ERROR] 扫码超时，请重试。")
    return 1


def cmd_list_collections(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    targets = [m for m in cfg.members] if args.up.lower() == "all" else [cfg.resolve_member(args.up)]
    with BilibiliClient(cookie=cfg.bilibili_cookie, delay=0.5, jitter=0.2) as bili:
        for m in targets:
            if m is None:
                continue
            cols = bili.discover_collections(m.uid)
            print(f"=== {m.up_name} ({m.official_name}, UID={m.uid}) ===")
            for c in cols:
                mark = "  <-- [已配置直播回放]" if c.collection_id == m.replay_series_id else ""
                print(f"  [{c.kind}] {c.collection_id} | {c.name} (total={c.total}){mark}")
    return 0


def cmd_seed_demo(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = seed_demo_data(db)
    print(
        f"[OK] 已写入演示语料: {res['videos']} 场视频，"
        f"新增字幕 {res['lines_inserted']} 条，忽略重复 {res['lines_duplicate']} 条"
    )
    return 0


def cmd_ingest_bvid(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db, cookie=args.cookie)
    db = CorpusDB(cfg.db_path)
    parsed_bvids = parse_bvid_inputs(args.bvids)
    if not parsed_bvids:
        print("[ERROR] 未能识别出有效的 BV 号，请传入 BV 号或 B 站视频链接（如 BV1xx411c7mD）。")
        return 1
    if args.preview:
        previews = [preview_bvid_info(db, cfg, bv) for bv in parsed_bvids]
        _print_json(previews[0] if len(previews) == 1 else previews)
        return 0
    if not cfg.bilibili_cookie:
        print(
            "[WARN] 未检测到 BILIBILI_COOKIE / BILIBILI_SESSDATA。"
            "B 站 AI 字幕 (ai-zh) 需要登录 Cookie，建议先运行 `python run.py login`。"
        )
    pages = [int(p) for p in args.pages.split(",") if p.strip()] if args.pages else None
    summary = ingest_bvids(
        db,
        cfg,
        parsed_bvids,
        up_name_override=args.up_name,
        pages_filter=pages,
        pub_date_override=args.pub_date,
        scene_type_override=args.scene_type,
        auto_tag_scenes=not args.no_auto_tag,
        force=args.force,
        retry_no_sub=args.retry_no_sub,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(summary.__dict__)
    return 0 if summary.parts_failed == 0 else 1


def cmd_ingest_up(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db, cookie=args.cookie)
    db = CorpusDB(cfg.db_path)
    if not cfg.bilibili_cookie:
        print(
            "[WARN] 未检测到 BILIBILI_COOKIE / BILIBILI_SESSDATA。"
            "B 站 AI 字幕 (ai-zh) 需要登录态，请先执行 `python run.py login` 或配置 .env。"
        )
    targets = [m.up_name for m in cfg.members] if args.up.lower() == "all" else [args.up]
    eff_limit = None if args.limit == 0 else args.limit
    overall = []
    has_err = False
    try:
        for target in targets:
            print(
                f"==> 开始拉取 UP 主 [{target}] (source={args.source}, limit={eff_limit}) ...",
                flush=True,
            )
            summary = ingest_from_up(
                db,
                cfg,
                target,
                limit=eff_limit,
                source=args.source,
                series_id=args.series_id,
                season_id=args.season_id,
                keyword=args.keyword,
                title_contains=args.title_contains,
                since_date=args.since,
                until_date=args.until,
                force=args.force,
                retry_no_sub=args.retry_no_sub,
                progress_cb=lambda m: print(m, flush=True),
            )
            overall.append({"target": target, **summary.__dict__})
            if summary.parts_failed > 0:
                has_err = True
    except KeyboardInterrupt:
        print(
            "\n[INTERRUPTED] 收到 Ctrl+C，已入库的场次均已安全提交到 SQLite。"
            "下次直接重新运行相同命令即可秒级跳过已入库视频，继续断点续抓！"
        )
    _print_json(overall)
    return 0 if not has_err else 1


def cmd_retry_failed(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db, cookie=args.cookie)
    db = CorpusDB(cfg.db_path)
    db.init_db()
    bvids = db.list_retry_bvids(include_no_subtitle=args.include_no_sub)
    if not bvids:
        print("[OK] 当前没有需要重试的失败/待处理场次。")
        return 0
    print(f"==> 共发现 {len(bvids)} 个待重试 BV 号，开始补抓...", flush=True)
    summary = ingest_bvids(
        db,
        cfg,
        bvids,
        retry_no_sub=args.include_no_sub,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(summary.__dict__)
    return 0 if summary.parts_failed == 0 else 1


def cmd_check_official_subtitles(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db, cookie=args.cookie)
    db = CorpusDB(cfg.db_path)
    if args.stats_only:
        _print_json(get_official_subtitle_upgrade_stats(db, include_hidden=args.include_hidden))
        return 0
    eff_limit = None if args.limit == 0 else args.limit
    eff_days = args.days if (args.days is not None and args.days > 0) else None
    try:
        summary = upgrade_asr_with_official_subtitles(
            db,
            cfg,
            scope=args.scope,
            bvid=args.bvid,
            page=args.page,
            up_name=args.up,
            date_from=args.date_from,
            date_to=args.date_to,
            days=eff_days,
            limit=eff_limit,
            include_hidden=args.include_hidden,
            dry_run=args.dry_run,
            auto_tag_scenes=not args.no_auto_tag,
            fuse_qwen3_v2=not args.no_fuse,
            delay=args.delay,
            progress_cb=lambda m: print(m, flush=True),
        )
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] 收到 Ctrl+C，已完成覆盖的分 P 均已安全提交入库，未完成部分可随时续跑。")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", flush=True)
        return 1
    _print_json(summary.__dict__)
    return 0 if summary.failed == 0 else 1


def cmd_optimize_db(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = db.optimize_db()
    _print_json(res)
    return 0


def cmd_normalize_corpus(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = run_corpus_normalization(
        db,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(res)
    return 0


def cmd_correct_lyrics(args: argparse.Namespace) -> int:
    from .lyric_corrector import run_corpus_lyric_correction

    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    songs = [s.strip() for s in args.song.split(",") if s.strip()] if args.song else None
    res = run_corpus_lyric_correction(
        db,
        dry_run=args.dry_run,
        song_filter=songs,
        limit_parts=args.limit_parts,
        scan_all=args.all_parts,
        workers=args.workers,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(res)
    return 0


def cmd_update_lyrics(args: argparse.Namespace) -> int:
    from .lyrics_library import add_qq_song, discover_new_songs, update_lyrics_library

    if args.discover:
        _print_json(discover_new_songs())
        return 0
    if args.add_qq:
        singers = [s.strip() for s in args.singers.split(",") if s.strip()] if args.singers else None
        res = add_qq_song(
            args.add_qq.strip(),
            song_type=args.type,
            singers=singers,
            title=args.title,
        )
        _print_json(res)
        return 0
    titles = [t.strip() for t in args.title.split(",") if t.strip()] if args.title else None
    res = update_lyrics_library(
        refresh=args.refresh,
        titles=titles,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(res)
    return 0


def cmd_backfill_asr(args: argparse.Namespace) -> int:
    from .asr_backfill import run_asr_backfill

    cfg = load_config(db_path=args.db, cookie=args.cookie)
    db = CorpusDB(cfg.db_path)
    eff_limit = None if args.limit == 0 else args.limit
    try:
        summary = run_asr_backfill(
            db,
            cfg,
            bvid=args.bvid,
            page=args.page,
            up_name=args.up,
            date_from=args.date_from,
            date_to=args.date_to,
            days=args.days if (args.days and args.days > 0) else None,
            limit=eff_limit,
            min_duration=args.min_duration,
            max_duration=args.max_duration,
            shortest_first=args.shortest_first,
            force=args.force,
            retranscribe_legacy_asr=args.retranscribe_legacy_asr,
            retranscribe_mode=args.retranscribe,
            source_lan=args.source_lan,
            include_asr_empty=args.include_asr_empty,
            fuse_official=args.fuse_official,
            engine=args.engine,
            model_name=args.model,
            aligner_model_name=args.aligner,
            device=args.device,
            compute_type=args.compute_type,
            batch_size=args.batch_size,
            beam_size=args.beam_size,
            word_timestamps=not args.no_word_timestamps,
            chunk_length=args.chunk_length,
            max_new_tokens=args.max_new_tokens,
            qwen_backend=args.qwen_backend,
            vllm_url=args.vllm_url,
            gpu_memory_utilization=args.gpu_memory_utilization,
            workers=args.workers,
            prefetch=args.prefetch,
            shard_index=args.shard_index,
            shard_total=args.shard_total,
            use_hf_mirror=args.hf_mirror,
            keep_audio=args.keep_audio,
            progress_cb=lambda m: print(m, flush=True),
        )
        _print_json(summary.__dict__)
        return 0 if summary.parts_failed == 0 else 1
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] 收到 Ctrl+C，已完成转录的分 P 均已安全提交入库，下次重跑会自动跳过。")
        return 0


def cmd_resplit_asr(args: argparse.Namespace) -> int:
    from .asr_backfill import resplit_legacy_asr

    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = resplit_legacy_asr(
        db,
        max_chars=args.max_chars,
        dry_run=args.dry_run,
        progress_cb=lambda m: print(m, flush=True),
    )
    _print_json(res)
    return 0


def cmd_ingest_local(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    ins, dup = ingest_local_file(
        db,
        args.file,
        up_name=cfg.resolve_up_name(raw_name=args.up_name),
        bvid=args.bvid,
        page=args.page,
        pub_date=args.pub_date,
        title=args.title or "",
        part_title=args.part_title or "",
        scene_type=args.scene_type,
        force=args.force,
    )
    print(f"[OK] 本地字幕导入完成: 新增 {ins} 条，忽略重复 {dup} 条")
    return 0


def cmd_tag_scenes(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    results = run_scene_tagging(
        db,
        cfg,
        bvid=args.bvid,
        only_unknown=args.only_unknown,
        fallback_solo=not args.keep_unknown_solo,
        dry_run=args.dry_run,
    )
    if args.json:
        _print_json([r.__dict__ for r in results])
    else:
        mode = "预览 (dry-run)" if args.dry_run else "已写入数据库"
        print(f"=== 轻量场景初筛结果 [{mode}]，共 {len(results)} 个分 P ===")
        for r in results:
            flag = " [LOCKED]" if r.skipped_locked else ""
            print(
                f"- {r.up_name} | {r.bvid} P{r.page} | "
                f"{r.old_scene_type} -> {r.new_scene_type} (conf={r.confidence:.2f}){flag}"
            )
            print(f"  标题: {r.title}")
            print(f"  依据: {'; '.join(r.reasons)}")
    return 0


def cmd_set_scene(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    n = db.update_scene_type(
        args.bvid,
        args.page,
        args.scene_type,
        confidence=1.0,
        reason=args.reason,
        lock=not args.no_lock,
    )
    print(f"[OK] 已更新 {n} 条视频分 P 的 scene_type={args.scene_type} (lock={not args.no_lock})")
    return 0


def cmd_set_visibility(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    n = db.update_visibility(args.bvid, args.page, args.visible)
    print(f"[OK] 已更新 {n} 条视频分 P 的 is_visible={args.visible}")
    return 0


def cmd_delete_video(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = db.delete_video(args.bvid, args.page)
    if not res["found"]:
        scope = f" P{args.page}" if args.page is not None else ""
        print(f"[WARN] 未找到视频记录: {args.bvid}{scope}")
        return 1
    print(
        f"[OK] 已删除 {res['bvid']}"
        + (f" P{res['page']}" if res["page"] is not None else "（全部分 P）")
        + f"：移除 {res['deleted_videos']} 个分 P、{res['deleted_subtitles']} 条字幕、{res['deleted_logs']} 条抓取日志。"
    )
    return 0


def cmd_replace_video(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    try:
        res = db.replace_video_source(
            source_bvid=args.source_bvid,
            target_bvid=args.target_bvid,
            source_page=args.page,
            target_page=args.target_page,
            inherit_meta=not args.no_inherit_meta,
            reason=args.reason,
        )
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 1
    _print_json(res)
    return 0


def cmd_unreplace_video(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = db.restore_replaced_video(
        source_bvid=args.source_bvid,
        source_page=args.page,
        restore_visibility=not args.keep_hidden,
    )
    if not res.get("found"):
        print(f"[WARN] 未找到视频记录: {args.source_bvid}")
        return 1
    _print_json(res)
    return 0


def cmd_list_replacements(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    _print_json(db.list_video_replacements())
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    svc = SearchService(db)
    up_list = [x.strip() for x in args.up.split(",") if x.strip()] if args.up else None
    speaker_list = [x.strip() for x in args.speaker.split(",") if x.strip()] if args.speaker else None
    scene_list = (
        [x.strip() for x in args.scene.split(",") if x.strip()] if args.scene else None
    )
    res = svc.search(
        SearchQuery(
            q=args.q or "",
            up_names=up_list,
            speakers=speaker_list,
            date_from=args.date_from,
            date_to=args.date_to,
            scene_types=scene_list,
            bvid=args.bvid,
            include_hidden=args.include_hidden,
            fuzzy=not args.exact,
            context_lines=args.context,
            sort=args.sort,
            limit=args.limit,
            offset=args.offset,
        )
    )
    if args.export_clips:
        ids = [it["id"] for it in res["items"]]
        manifest = plan_clip_job(db, subtitle_ids=ids)
        out_path = Path(args.export_clips)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"[OK] 已导出 {manifest['segment_count']} 段切片任务清单至: {out_path}")

    if args.json:
        _print_json(res)
    else:
        p = res["pagination"]
        print(
            f"=== 检索结果: q={res['query']!r} | 共命中 {p['total']} 条 "
            f"(显示 {p['offset'] + 1}..{p['offset'] + len(res['items'])}) ==="
        )
        for it in res["items"]:
            print(
                f"[#{it['id']}] {it['up_name']} | {it['pub_date']} | "
                f"{it['bvid']} P{it['page']} | {it['start_sec']:.2f}s-{it['end_sec']:.2f}s "
                f"({it['start_hms']}) | scene={it['scene_type']}"
            )
            print(f"    字幕: {it['content']}")
            if it.get("context_before"):
                for c in it["context_before"]:
                    print(f"    [前文 {c['start_sec']:.2f}s] {c['content']}")
            if it.get("context_after"):
                for c in it["context_after"]:
                    print(f"    [后文 {c['start_sec']:.2f}s] {c['content']}")
            print(f"    空降: {it['jump_url']}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    _print_json(db.get_stats())
    return 0


def cmd_audit_quality(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = audit_subtitles_quality(
        db,
        bvid=args.bvid,
        days=int(args.days),
        min_count=int(args.min_count),
        top_n=int(args.top),
    )
    _print_json(res)
    return 0


def cmd_clean_anomalies(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = clean_structural_anomalies(
        db,
        bvid=args.bvid,
        days=int(args.days),
        dry_run=bool(args.dry_run),
    )
    _print_json(res)
    return 0


def cmd_sync_manifest(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    manifest = build_manifest(db)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    else:
        print(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")))
    return 0


def cmd_export_delta(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    remote_manifest = {}
    if args.remote_manifest:
        rm_path = Path(args.remote_manifest)
        if rm_path.exists():
            raw = rm_path.read_text(encoding="utf-8").strip()
            if raw:
                remote_manifest = json.loads(raw)
    res = export_delta(db, remote_manifest, args.out, max_parts=int(getattr(args, "max_parts", 0) or 0))
    _print_json(res)
    return 0


def cmd_apply_delta(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = apply_delta(db, args.delta_file)
    _print_json(res)
    return 0


def cmd_apply_scene_tags(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = apply_scene_tags(db, args.patch_file)
    _print_json(res)
    return 0


def cmd_apply_speakers(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    res = apply_speakers(db, args.patch_file)
    _print_json(res)
    return 0


def cmd_build_voiceprint_bank(args: argparse.Namespace) -> int:
    from .voiceprint import build_voiceprint_bank_from_cache

    res = build_voiceprint_bank_from_cache()
    _print_json(res)
    return 0


def cmd_run_voiceprint(args: argparse.Namespace) -> int:
    from .voiceprint import parse_voiceprint_candidates, run_voiceprint_batch

    cfg = load_config(db_path=args.db)
    db = CorpusDB(cfg.db_path)
    bvids = [b.strip() for b in str(args.bvid or "").replace("，", ",").split(",") if b.strip()] or None
    candidates = None
    if getattr(args, "candidates", None):
        try:
            candidates = parse_voiceprint_candidates(args.candidates, strict=True)
        except ValueError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        if candidates and not bvids:
            print("[ERROR] 使用 --candidates 手动限定候选成员时必须同时指定 --bvid。", file=sys.stderr)
            return 1
    res = run_voiceprint_batch(
        db,
        cfg,
        scope=args.scope,
        limit=args.limit,
        shard_index=args.shard_index,
        shard_total=args.shard_total,
        device=args.device,
        batch_size=args.batch_size,
        num_threads=args.threads,
        prefetch=args.prefetch,
        force=args.force,
        bvids=bvids,
        page=args.page,
        candidates=candidates,
    )
    _print_json(res)
    return 0


def cmd_backfill_metrics(args: argparse.Namespace) -> int:
    cfg = load_config(db_path=args.db)
    metrics_db = SiteMetricsDB(cfg.db_path.parent / "site_metrics.db")
    rebuild = bool(getattr(args, "rebuild_visitors", False))
    if cfg.db_path.exists():
        from .search import SearchService

        db = CorpusDB(cfg.db_path)
        svc = SearchService(db)
        with db.session() as conn:
            res = metrics_db.import_nginx_access_logs(
                log_dir=args.log_dir,
                search_hit_checker=lambda term: 1 if svc.has_any_hit(term, fuzzy=True, conn=conn) else 0,
                rebuild_visitors=rebuild,
            )
    else:
        res = metrics_db.import_nginx_access_logs(
            log_dir=args.log_dir,
            rebuild_visitors=rebuild,
        )
    _print_json(res)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .api import create_app

    cfg = load_config(db_path=args.db)
    enable_admin = not args.public_only
    app = create_app(db_path=cfg.db_path, enable_admin=enable_admin)
    host = args.host or cfg.api_host
    port = args.port or cfg.api_port
    if enable_admin:
        print(
            f"[INFO] 本地后端（含调试台与运维接口）已启动: http://{host}:{port}/debug  "
            f"(OpenAPI: http://{host}:{port}/docs)"
        )
    else:
        print(
            f"[INFO] 公网只读后端已启动（已关闭 admin 与调试台）: http://{host}:{port}/docs"
        )
    uvicorn.run(app, host=host, port=port)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="zhijiang-corpus",
        description="枝江直播回放 AI 字幕语料库与检索工具（第一阶段本地原型）",
    )
    parser.add_argument("--db", default=None, help="SQLite 数据库文件路径（默认读 ZJ_DB_PATH）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_init = sub.add_parser("init-db", help="初始化 SQLite 数据库与 FTS5 索引")
    p_init.set_defaults(func=cmd_init_db)

    p_login = sub.add_parser("login", help="终端扫码登录 B 站并自动保存 Cookie 到 .env")
    p_login.set_defaults(func=cmd_login)

    p_auth = sub.add_parser("check-auth", help="检查当前 B 站 Cookie 登录状态是否有效")
    p_auth.add_argument("--cookie", default=None, help="临时校验指定 Cookie")
    p_auth.set_defaults(func=cmd_check_auth)

    p_cols = sub.add_parser("list-collections", help="查看 6 位成员 B 站空间里的合集/视频列表")
    p_cols.add_argument("up", nargs="?", default="all", help="UP 简称或 all")
    p_cols.set_defaults(func=cmd_list_collections)

    p_demo = sub.add_parser("seed-demo", help="写入演示字幕数据（仅用于离线功能测试）")
    p_demo.set_defaults(func=cmd_seed_demo)

    p_bvid = sub.add_parser("ingest-bvid", help="抓取指定 BV 号（或 B 站视频链接）的分 P 与字幕并增量入库")
    p_bvid.add_argument("bvids", nargs="+", help="一个或多个 BV 号 / B 站视频链接")
    p_bvid.add_argument("--up-name", default=None, help="手动指定归属直播间（如 嘉然 / 贝拉 / A-SOUL）")
    p_bvid.add_argument("--pages", default=None, help="仅抓取指定分 P（逗号分隔，如 1,2）")
    p_bvid.add_argument("--pub-date", default=None, help="手动覆盖直播日期 YYYY-MM-DD（第三方补档常用）")
    p_bvid.add_argument("--scene-type", default=None, choices=VALID_SCENE_TYPES, help="直接指定并锁定场景标签")
    p_bvid.add_argument("--no-auto-tag", action="store_true", help="入库后不自动执行场景初筛")
    p_bvid.add_argument("--preview", action="store_true", help="仅预检视频详情、分 P 与入库状态，不写入数据库")
    p_bvid.add_argument("--cookie", default=None, help="临时覆盖 B 站 Cookie")
    p_bvid.add_argument("--force", action="store_true", help="强制覆盖已有分 P 字幕")
    p_bvid.add_argument("--retry-no-sub", action="store_true", help="重试此前标记为无字幕的分 P")
    p_bvid.set_defaults(func=cmd_ingest_bvid)

    p_up = sub.add_parser("ingest-up", help="按 UP 主「直播回放」合集/列表抓取并增量入库")
    p_up.add_argument("up", help="UP 简称（嘉然/贝拉/乃琳/向晚/心宜/思诺）、UID 或 all")
    p_up.add_argument("--limit", type=int, default=5, help="每位 UP 最多抓取场次（默认 5，传 0 抓全量）")
    p_up.add_argument("--source", default="auto", choices=["auto", "series", "season", "space"], help="列表来源（默认 auto 自动使用内置「直播回放」series_id）")
    p_up.add_argument("--series-id", type=int, default=None, help="手动指定 series_id")
    p_up.add_argument("--season-id", type=int, default=None, help="手动指定 season_id")
    p_up.add_argument("--keyword", default="回放", help="仅 source=space 时生效的搜索关键词")
    p_up.add_argument("--title-contains", default=None, help="本地二次标题过滤子串")
    p_up.add_argument("--since", default=None, help="起始发布日期 YYYY-MM-DD")
    p_up.add_argument("--until", default=None, help="截止发布日期 YYYY-MM-DD")
    p_up.add_argument("--cookie", default=None, help="临时覆盖 B 站 Cookie")
    p_up.add_argument("--force", action="store_true", help="强制覆盖已有字幕")
    p_up.add_argument("--retry-no-sub", action="store_true", help="重试此前无字幕场次")
    p_up.set_defaults(func=cmd_ingest_up)

    p_loc = sub.add_parser("ingest-local", help="导入本地 B 站 BCC JSON 或 SRT 字幕文件")
    p_loc.add_argument("file", help="本地 .json 或 .srt 文件路径")
    p_loc.add_argument("--up-name", required=True, help="UP 主简称（如 嘉然）")
    p_loc.add_argument("--bvid", required=True, help="对应 BV 号")
    p_loc.add_argument("--page", type=int, default=1, help="分 P 号（默认 1）")
    p_loc.add_argument("--pub-date", required=True, help="发布日期 YYYY-MM-DD")
    p_loc.add_argument("--title", default="", help="视频标题")
    p_loc.add_argument("--part-title", default="", help="分 P 标题")
    p_loc.add_argument("--scene-type", default="unknown", choices=VALID_SCENE_TYPES)
    p_loc.add_argument("--force", action="store_true", help="强制替换该分 P 已有字幕")
    p_loc.set_defaults(func=cmd_ingest_local)

    p_tag = sub.add_parser("tag-scenes", help="运行轻量规则场景初筛（单播/双播/团播/联动/特别场次）")
    p_tag.add_argument("--bvid", default=None, help="仅对指定 BV 号运行")
    p_tag.add_argument("--only-unknown", action="store_true", help="仅处理当前为 unknown 的场次")
    p_tag.add_argument("--keep-unknown-solo", action="store_true", help="无多人特征时不自动标 solo，保留 unknown")
    p_tag.add_argument("--dry-run", action="store_true", help="仅预览打标结果，不写入数据库")
    p_tag.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    p_tag.set_defaults(func=cmd_tag_scenes)

    p_set_s = sub.add_parser("set-scene", help="人工修正并锁定指定视频的 scene_type")
    p_set_s.add_argument("bvid", help="BV 号")
    p_set_s.add_argument("scene_type", choices=VALID_SCENE_TYPES, help="目标场景类型")
    p_set_s.add_argument("--page", type=int, default=None, help="指定分 P（不填则更新全部分 P）")
    p_set_s.add_argument("--reason", default="manual_cli", help="标注备注")
    p_set_s.add_argument("--no-lock", action="store_true", help="不锁定（允许后续自动初筛覆盖）")
    p_set_s.set_defaults(func=cmd_set_scene)

    p_vis = sub.add_parser("set-visibility", help="设置视频/分 P 可见性（is_visible=1/0）")
    p_vis.add_argument("bvid", help="BV 号")
    p_vis.add_argument("visible", type=int, choices=[0, 1], help="1=可见，0=隐藏")
    p_vis.add_argument("--page", type=int, default=None, help="指定分 P")
    p_vis.set_defaults(func=cmd_set_visibility)

    p_del = sub.add_parser("delete-video", help="彻底删除已入库的指定场次分 P（或整个 BV 号全部分 P）及其字幕，便于重新抓取")
    p_del.add_argument("bvid", help="BV 号")
    p_del.add_argument("--page", type=int, default=None, help="指定分 P（不填则删除该 BV 号的全部分 P）")
    p_del.set_defaults(func=cmd_delete_video)

    p_rep = sub.add_parser("replace-video", help="隐藏旧场次数据并换源重定向至已入库的新 BV 数据")
    p_rep.add_argument("source_bvid", help="原被隐藏场次的 BV 号")
    p_rep.add_argument("target_bvid", help="替换后的新 BV 号（须已入库）")
    p_rep.add_argument("--page", type=int, default=None, help="仅隐藏原 BV 的指定分 P（不填则全部分 P）")
    p_rep.add_argument("--target-page", type=int, default=None, help="限定重定向到新 BV 的指定分 P")
    p_rep.add_argument("--no-inherit-meta", action="store_true", help="不把原场次的直播间/日期/场景标签继承给新 BV")
    p_rep.add_argument("--reason", default="原回放已隐藏，已换源至新数据", help="换源说明")
    p_rep.set_defaults(func=cmd_replace_video)

    p_unrep = sub.add_parser("unreplace-video", help="取消旧场次的换源重定向并恢复可见性")
    p_unrep.add_argument("source_bvid", help="原 BV 号")
    p_unrep.add_argument("--page", type=int, default=None, help="仅恢复指定分 P（不填则全部分 P）")
    p_unrep.add_argument("--keep-hidden", action="store_true", help="仅清除重定向指向，仍保持隐藏状态")
    p_unrep.set_defaults(func=cmd_unreplace_video)

    p_lrep = sub.add_parser("list-replacements", help="查看所有已隐藏并换源重定向的场次列表")
    p_lrep.set_defaults(func=cmd_list_replacements)

    p_search = sub.add_parser("search", help="关键词搜索字幕语料")
    p_search.add_argument("q", nargs="?", default="", help="搜索关键词（空格分隔多词 AND）")
    p_search.add_argument("--up", default=None, help="直播间（UP 主频道）过滤（可逗号分隔，如 嘉然,贝拉）")
    p_search.add_argument("--speaker", default=None, help="发言人过滤（声纹识别，单播默认本人，可逗号分隔，如 嘉然,乃琳）")
    p_search.add_argument("--date-from", default=None, help="起始日期 YYYY-MM-DD")
    p_search.add_argument("--date-to", default=None, help="结束日期 YYYY-MM-DD")
    p_search.add_argument("--scene", default=None, help="scene_type 过滤（可逗号分隔）")
    p_search.add_argument("--bvid", default=None, help="限定单个 BV 号")
    p_search.add_argument("--context", type=int, default=0, help="显示前后上下文字幕条数")
    p_search.add_argument("--sort", default="date_desc", choices=["date_desc", "date_asc", "relevance"])
    p_search.add_argument("--exact", action="store_true", help="关闭同音/别称模糊扩展，仅严格精确匹配")
    p_search.add_argument("--include-hidden", action="store_true", help="包含隐藏条目")
    p_search.add_argument("--limit", type=int, default=20, help="每页返回条数")
    p_search.add_argument("--offset", type=int, default=0, help="分页偏移量")
    p_search.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    p_search.add_argument("--export-clips", default=None, help="预留：导出 FFmpeg 切片清单 JSON 路径")
    p_search.set_defaults(func=cmd_search)

    p_retry = sub.add_parser("retry-failed", help="仅重试此前抓取失败或待登录的 BV 号")
    p_retry.add_argument("--include-no-sub", action="store_true", help="同时重试此前标记无字幕的场次")
    p_retry.add_argument("--cookie", default=None, help="临时覆盖 B 站 Cookie")
    p_retry.set_defaults(func=cmd_retry_failed)

    p_off = sub.add_parser(
        "check-official-subtitles",
        help="检测过往无官方字幕分 P（含 ASR 补录 / no_subtitle / asr_empty）是否已新生成 B 站官方字幕，有则用官方字幕覆盖 ASR",
    )
    p_off.add_argument(
        "--scope",
        default="all",
        choices=list(VALID_OFFICIAL_SUB_SCOPES),
        help="检测范围：all=全部过往无官方字幕分P（ASR+无字幕+空语音，默认）；asr_only=仅已有ASR分P；no_sub_only=仅无字幕与空语音",
    )
    p_off.add_argument("--bvid", default=None, help="限定检测指定 BV 号（支持逗号分隔多个）")
    p_off.add_argument("--page", type=int, default=None, help="限定检测指定分 P（配合 --bvid）")
    p_off.add_argument("--up", default=None, help="限定主播简称（如 嘉然）")
    p_off.add_argument("--date-from", default=None, help="起始日期 YYYY-MM-DD")
    p_off.add_argument("--date-to", default=None, help="截止日期 YYYY-MM-DD")
    p_off.add_argument("--days", type=int, default=0, help="快捷限定最近 N 天内发布的分 P（0=全量历史）")
    p_off.add_argument("--limit", type=int, default=0, help="最多检测分 P 数（默认 0=全部符合条件分 P）")
    p_off.add_argument("--delay", type=float, default=None, help="每次 B 站接口请求间隔秒数（默认读 ZJ_REQUEST_DELAY）")
    p_off.add_argument("--dry-run", action="store_true", help="仅检测预览哪些分 P 已有新官方字幕，不覆盖数据库")
    p_off.add_argument("--stats-only", action="store_true", help="仅输出当前库中候选 ASR/无字幕分 P 统计，不发网络请求")
    p_off.add_argument("--include-hidden", action="store_true", help="包含已软隐藏/换源的分 P")
    p_off.add_argument("--no-auto-tag", action="store_true", help="覆盖后不对 unknown 场次自动执行场景初筛")
    p_off.add_argument(
        "--no-fuse",
        action="store_true",
        help="禁用 Qwen3 v2 + 官方字幕自动融合（默认对 asr-qwen3-v2-* 自动互补融合为 fused-qwen3-ai-zh，开启后直接覆盖）",
    )
    p_off.add_argument("--cookie", default=None, help="临时覆盖 B 站 Cookie")
    p_off.set_defaults(func=cmd_check_official_subtitles)

    p_opt = sub.add_parser("optimize-db", help="批量抓完后压缩优化 FTS5 索引并回收 WAL")
    p_opt.set_defaults(func=cmd_optimize_db)

    p_norm = sub.add_parser(
        "normalize-corpus",
        help="按 config/correction_rules.json 对存量数据库执行枝江专有名词纠错修复（FTS5 加速）",
    )
    p_norm.add_argument("--dry-run", action="store_true", help="仅预览将修正条数与样例，不写库")
    p_norm.add_argument("--batch-size", type=int, default=500, help="每事务更新条数（默认 500）")
    p_norm.set_defaults(func=cmd_normalize_corpus)

    p_lyrics = sub.add_parser(
        "correct-lyrics",
        help="按 config/lyrics/zhijiang_original_songs.json 对存量数据库执行枝江原创曲歌词对齐纠错（FTS5 加速）",
    )
    p_lyrics.add_argument("--dry-run", action="store_true", help="仅预览将修正条数与样例，不写库")
    p_lyrics.add_argument("--song", default=None, help="仅处理指定歌名（逗号分隔）")
    p_lyrics.add_argument("--limit-parts", type=int, default=None, help="最多扫描的候选分 P 数")
    p_lyrics.add_argument("--all-parts", action="store_true", help="扫描全库所有分 P（不经 FTS5 过滤，100% 召回）")
    p_lyrics.add_argument("--workers", type=int, default=8, help="并行只读扫描进程数（默认 8）")
    p_lyrics.set_defaults(func=cmd_correct_lyrics)

    p_ulyr = sub.add_parser(
        "update-lyrics",
        help="更新/发现枝江成员原创曲官方歌词库（config/lyrics/zhijiang_original_songs.json）",
    )
    p_ulyr.add_argument("--refresh", action="store_true", help="全量重新抓取已有歌词")
    p_ulyr.add_argument("--discover", action="store_true", help="列出 QQ 音乐上成员新发布但未收录的歌曲")
    p_ulyr.add_argument("--add-qq", default=None, help="新增一首 QQ 音乐歌曲 mid 到歌词库")
    p_ulyr.add_argument("--type", default="solo", choices=("solo", "duo", "group"), help="新歌类型")
    p_ulyr.add_argument("--singers", default=None, help="演唱成员（逗号分隔）")
    p_ulyr.add_argument("--title", default=None, help="指定歌名（更新时可逗号分隔）")
    p_ulyr.set_defaults(func=cmd_update_lyrics)

    p_asr = sub.add_parser(
        "backfill-asr",
        help="本地 GPU 语音转录补录与已推理场次重录（支持 Qwen3-ASR / faster-whisper）",
    )
    p_asr.add_argument(
        "--engine",
        default="qwen3",
        choices=["qwen3", "whisper", "auto"],
        help="ASR 推理引擎（默认 qwen3；auto=已安装 qwen-asr 时优先 Qwen3，否则回退 Whisper）",
    )
    p_asr.add_argument(
        "--model",
        default=None,
        help="模型名或简写（qwen3 默认 Qwen/Qwen3-ASR-1.7B，支持 1.7b/0.6b；whisper 默认 large-v3-turbo）",
    )
    p_asr.add_argument(
        "--aligner",
        default="Qwen/Qwen3-ForcedAligner-0.6B",
        help="Qwen3 强制时间戳对齐模型（默认 Qwen/Qwen3-ForcedAligner-0.6B，传 none 关闭）",
    )
    p_asr.add_argument(
        "--retranscribe",
        default="none",
        choices=["none", "legacy", "whisper", "asr_all", "official_fuse", "all"],
        help=(
            "已推理场次重录模式：none=仅补录无字幕分P；legacy=仅重录旧粗断句Whisper；"
            "whisper=重录全部Whisper场次；asr_all=重录全部已ASR推理场次（不动B站官方字幕，自动跳过已是目标模型分P）；"
            "official_fuse=对已有B站官方字幕且尚未融合的分P跑Qwen3并与官方互补融合为fused-qwen3-ai-zh；"
            "all=重录全部已入库分P（含官方字幕）"
        ),
    )
    p_asr.add_argument(
        "--fuse-official",
        action="store_true",
        help="将本次 Qwen3 推理结果与分 P 原有的 B 站官方字幕互补融合为 fused-qwen3-ai-zh（可配合 --bvid / --date-from / --days 使用）",
    )
    p_asr.add_argument(
        "--days",
        type=int,
        default=0,
        help="快捷限定最近 N 天内发布的分 P（0=不限，常配合 --retranscribe official_fuse 使用）",
    )
    p_asr.add_argument(
        "--source-lan",
        default=None,
        help="按源 subtitle_lan 精准/通配筛选重录（例如 asr-v2-large-v3-turbo、asr-*、ai-zh）",
    )
    p_asr.add_argument(
        "--include-asr-empty",
        action="store_true",
        help="同时将此前识别为空（subtitle_status=asr_empty）的分 P 纳入补录/重推理",
    )
    p_asr.add_argument("--bvid", default=None, help="仅补录/重录指定 BV 号")
    p_asr.add_argument("--page", type=int, default=None, help="仅补录/重录指定分 P（配合 --bvid）")
    p_asr.add_argument("--up", default=None, help="仅补录/重录指定 UP 主（如 嘉然）")
    p_asr.add_argument("--date-from", default=None, help="起始发布日期过滤 YYYY-MM-DD")
    p_asr.add_argument("--date-to", default=None, help="截止发布日期过滤 YYYY-MM-DD")
    p_asr.add_argument("--limit", type=int, default=5, help="本次最多处理分 P 数（默认 5，0=全部符合条件分 P）")
    p_asr.add_argument("--min-duration", type=int, default=15, help="跳过小于此秒数的碎片分 P（默认 15s）")
    p_asr.add_argument("--max-duration", type=int, default=None, help="仅处理不超过此秒数的分 P")
    p_asr.add_argument("--shortest-first", action="store_true", help="优先处理时长较短的分 P（适合试跑）")
    p_asr.add_argument("--force", action="store_true", help="强制覆盖已有字幕（连已是当前目标模型的分 P 也重新推理）")
    p_asr.add_argument(
        "--retranscribe-legacy-asr",
        action="store_true",
        help="兼容旧参数：等同于 --retranscribe legacy（仅重录 asr-large-v3-turbo）",
    )
    p_asr.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"], help="推理设备")
    p_asr.add_argument("--compute-type", default="auto", help="计算精度（auto: qwen3 用 bfloat16，whisper 用 int8_float16）")
    p_asr.add_argument("--batch-size", type=int, default=None, help="GPU 批处理大小（默认 qwen3=4，whisper=12）")
    p_asr.add_argument("--beam-size", type=int, default=2, help="Whisper 解码束宽（默认 2，仅 whisper 生效）")
    p_asr.add_argument("--chunk-length", type=int, default=None, help="分段上限秒数（默认 qwen3=30s，whisper=10s）")
    p_asr.add_argument("--max-new-tokens", type=int, default=512, help="Qwen3 单语音块最大生成 token 数（默认 512）")
    p_asr.add_argument(
        "--qwen-backend",
        default="auto",
        choices=["auto", "transformers", "vllm", "vllm-http"],
        help="Qwen3 推理后端（默认 auto：检测到本地 WSL2 vLLM 服务时自动走 vllm-http，否则走 transformers；Linux/WSL2 可用 vllm 直连）",
    )
    p_asr.add_argument(
        "--vllm-url",
        default=None,
        help="指定本地/局域网 Qwen3 vLLM 推理服务地址（如 http://127.0.0.1:18923，设置后自动启用 vllm-http）",
    )
    p_asr.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
        help="进程内 vLLM 显存占用上限（仅 --qwen-backend vllm 生效，12GB 卡配 aligner 默认 0.58）",
    )
    p_asr.add_argument("--word-timestamps", action="store_true", help="开启词级时间戳对齐（现已默认开启，保留参数兼容）")
    p_asr.add_argument("--no-word-timestamps", action="store_true", help="关闭字/词级时间戳对齐（qwen3 下不加载 ForcedAligner）")
    p_asr.add_argument("--workers", type=int, default=1, help="单进程内 GPU 推理线程数（默认 1，多并行请用分片多进程）")
    p_asr.add_argument("--prefetch", type=int, default=2, help="后台预取下载+FFmpeg 转码线程数（推荐 1~2）")
    p_asr.add_argument("--shard-index", type=int, default=0, help="多进程分片序号（0 开始）")
    p_asr.add_argument("--shard-total", type=int, default=1, help="多进程分片总数（如 2 表示双进程独立 CUDA 并行）")
    p_asr.add_argument("--hf-mirror", action="store_true", help="使用 hf-mirror.com 镜像下载模型")
    p_asr.add_argument("--keep-audio", action="store_true", help="保留临时音频文件（调试用）")
    p_asr.add_argument("--cookie", default=None, help="临时覆盖 B 站 Cookie")
    p_asr.set_defaults(func=cmd_backfill_asr)

    p_resplit = sub.add_parser(
        "resplit-asr",
        help="对存量 ASR 超长句字幕执行多级智能重断句与异常符号清理（纯 CPU 几秒完成）",
    )
    p_resplit.add_argument("--max-chars", type=int, default=22, help="单行目标字数上限（默认 22 字）")
    p_resplit.add_argument("--dry-run", action="store_true", help="仅预览重断句前后行数，不写库")
    p_resplit.set_defaults(func=cmd_resplit_asr)

    p_stats = sub.add_parser("stats", help="查看当前语料库统计概览")
    p_stats.set_defaults(func=cmd_stats)

    p_audit = sub.add_parser("audit-quality", help="字幕质量体检：检测同音可疑错字、重叠重复行与微短碎片风暴")
    p_audit.add_argument("--bvid", default=None, help="仅体检指定 BV 号")
    p_audit.add_argument("--days", type=int, default=7, help="体检近 N 天发布的分 P（0=全库，默认 7）")
    p_audit.add_argument("--min-count", type=int, default=2, help="同音可疑词最低出现次数（默认 2）")
    p_audit.add_argument("--top", type=int, default=40, help="最多返回前 N 组可疑同音词（默认 40）")
    p_audit.set_defaults(func=cmd_audit_quality)

    p_clean = sub.add_parser("clean-anomalies", help="幂等清理微短重复碎片风暴与重叠重复残片（严格保护人工精校行）")
    p_clean.add_argument("--bvid", default=None, help="仅清理指定 BV 号")
    p_clean.add_argument("--days", type=int, default=0, help="仅清理近 N 天发布的分 P（默认 0=全库）")
    p_clean.add_argument("--dry-run", action="store_true", help="仅预检统计与抽样，不写入数据库")
    p_clean.set_defaults(func=cmd_clean_anomalies)

    p_manifest = sub.add_parser("sync-manifest", help="导出当前数据库分 P 清单（用于增量同步比对）")
    p_manifest.add_argument("--out", default=None, help="写入指定文件路径（不填则直接输出到 stdout）")
    p_manifest.set_defaults(func=cmd_sync_manifest)

    p_edelta = sub.add_parser("export-delta", help="对比云端清单，仅导出新增或变动的分 P 增量补丁包")
    p_edelta.add_argument("--remote-manifest", required=True, help="从云端拉取的 manifest JSON 文件路径")
    p_edelta.add_argument("--out", required=True, help="输出增量补丁路径（.json.gz）")
    p_edelta.add_argument(
        "--max-parts",
        type=int,
        default=0,
        help="单次最多导出分 P 数（0 表示不限；大批量更新时可设如 200 分批上传防低配云主机 OOM）",
    )
    p_edelta.set_defaults(func=cmd_export_delta)

    p_adelta = sub.add_parser("apply-delta", help="在云端 SQLite WAL 模式下热应用增量补丁包（零停服）")
    p_adelta.add_argument("delta_file", help="增量补丁路径（.json.gz）")
    p_adelta.set_defaults(func=cmd_apply_delta)

    p_atags = sub.add_parser("apply-scene-tags", help="在云端热应用纯场景标签轻量补丁（不触碰字幕正文）")
    p_atags.add_argument("patch_file", help="标签补丁路径（.json.gz）")
    p_atags.set_defaults(func=cmd_apply_scene_tags)

    p_aspk = sub.add_parser("apply-speakers", help="在云端热应用纯声纹发言人标注轻量补丁（零 FTS5 重写）")
    p_aspk.add_argument("patch_file", help="声纹补丁路径（.json.gz）")
    p_aspk.set_defaults(func=cmd_apply_speakers)

    p_vp_bank = sub.add_parser("build-voiceprint-bank", help="从 2021~2026 跨时期特征缓存编译正式 6 人声纹模型包")
    p_vp_bank.set_defaults(func=cmd_build_voiceprint_bank)

    p_vp = sub.add_parser("run-voiceprint", help="批量执行声纹发言人标注（默认优先 CUDA GPU 批量推理，支持断点续跑）")
    p_vp.add_argument(
        "--scope",
        default="multi_and_watch",
        choices=["multi_and_watch", "multi_only", "all"],
        help="标注范围（默认 multi_and_watch：双播/团播/特别场 + 影厅/电影反应回）",
    )
    p_vp.add_argument("--limit", type=int, default=0, help="最多处理分 P 数量（0=全部待标注）")
    p_vp.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="推理设备（默认 auto：自动优先 CUDA GPU，不可用时回退 CPU）",
    )
    p_vp.add_argument("--batch-size", type=int, default=128, help="GPU 批量推理 Batch Size（默认 128）")
    p_vp.add_argument("--threads", type=int, default=4, help="CPU 回退模式下的单进程 ONNX 线程数（默认 4）")
    p_vp.add_argument("--prefetch", type=int, default=6, help="后台并发下载+FFmpeg 转码线程数（默认 6）")
    p_vp.add_argument("--shard-index", type=int, default=0, help="多进程分片序号")
    p_vp.add_argument("--shard-total", type=int, default=1, help="多进程分片总数")
    p_vp.add_argument("--bvid", default=None, help="仅对指定 BV 号执行声纹标注（多个用逗号分隔；指定后不受 scope 限制）")
    p_vp.add_argument("--page", type=int, default=None, help="仅对指定分 P 序号执行声纹标注（配合 --bvid）")
    p_vp.add_argument("--candidates", default=None, help="手动限定候选发言人（逗号分隔，如 贝拉,乃琳；需配合 --bvid 使用，并写入 extra_meta 记忆）")
    p_vp.add_argument("--force", action="store_true", help="强制重跑已标注分 P")
    p_vp.set_defaults(func=cmd_run_voiceprint)

    p_bmetrics = sub.add_parser("backfill-metrics", help="从 Nginx access.log* 幂等补回历史真实访问人数（UV/PV）与热搜榜")
    p_bmetrics.add_argument("--log-dir", default="/var/log/nginx", help="Nginx 日志目录（默认 /var/log/nginx）")
    p_bmetrics.add_argument(
        "--rebuild-visitors",
        action="store_true",
        help="清空旧访客表并仅按 JS 验证过的真实浏览器日志重建 UV/PV（剔除伪装 UA 的裸扫爬虫）",
    )
    p_bmetrics.set_defaults(func=cmd_backfill_metrics)

    p_serve = sub.add_parser("serve", help="启动后端 API 服务（默认本地含调试台，--public-only 为公网只读模式）")
    p_serve.add_argument("--host", default=None, help="监听地址（默认 127.0.0.1）")
    p_serve.add_argument("--port", type=int, default=None, help="监听端口（默认 8000）")
    p_serve.add_argument("--public-only", action="store_true", help="仅暴露公网只读检索 API（模拟云端部署）")
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
