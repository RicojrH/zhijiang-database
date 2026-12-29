"""端到端自动化测试：建库、清洗、增量去重、FTS5 中文检索、场景初筛、切片规划与 FastAPI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest
from fastapi.testclient import TestClient

from zhijiang_corpus.api import create_app
from zhijiang_corpus.asr_backfill import (
    _is_whisper_hallucination,
    _sanitize_asr_text,
    _split_text_proportionally,
    list_no_subtitle_targets,
    resplit_legacy_asr,
)
from zhijiang_corpus.bilibili_client import SubtitleTrack, VideoInfo, VideoPageInfo
from zhijiang_corpus.cleaner import clean_bcc_payload, clean_srt_text
from zhijiang_corpus.clip_planner import plan_clip_job
from zhijiang_corpus.config import load_config
from zhijiang_corpus.db import CorpusDB
from zhijiang_corpus.ingest import ingest_bvids, ingest_local_file, seed_demo_data
from zhijiang_corpus.normalizer import (
    apply_domain_corrections,
    build_fuzzy_fts_query,
    run_corpus_normalization,
)
from zhijiang_corpus.scene_tagger import run_scene_tagging
from zhijiang_corpus.search import SearchQuery, SearchService
from zhijiang_corpus.wbi import extract_wbi_keys, sign_wbi_params


def test_wbi_signing_deterministic() -> None:
    nav = {
        "wbi_img": {
            "img_url": "https://i0.hdslb.com/bfs/wbi/7cd084941338484aae1ad9425b84077c.png",
            "sub_url": "https://i0.hdslb.com/bfs/wbi/4932caff0ff746eab6f01bf08b70ac45.png",
        }
    }
    img_key, sub_key = extract_wbi_keys(nav)
    assert img_key == "7cd084941338484aae1ad9425b84077c"
    assert sub_key == "4932caff0ff746eab6f01bf08b70ac45"
    signed = sign_wbi_params(
        {"bvid": "BV1xx411c7mD", "cid": 123456, "note": "a!b'c(d)e*"},
        img_key,
        sub_key,
        timestamp=1700000000,
    )
    assert signed["wts"] == "1700000000"
    assert signed["note"] == "abcde"
    assert len(signed["w_rid"]) == 32


def test_cleaner_bcc_and_srt() -> None:
    raw_bcc = {
        "body": [
            {"from": 10.126, "to": 12.5, "content": "  嘉然\u200b今天  吃什么 &amp; 唱歌  "},
            {"from": 10.13, "to": 12.5, "content": "嘉然今天 吃什么 & 唱歌"},  # 完全重复去重
            {"from": 13.0, "to": 14.0, "content": "[音乐]"},
            {"from": 15.0, "to": 14.0, "content": "..."},  # 纯标点噪声
            {"from": -2.0, "to": -1.0, "content": "负时间校正"},
        ]
    }
    cleaned = clean_bcc_payload(raw_bcc)
    assert len(cleaned) == 2
    assert cleaned[0].start_sec == 0.0
    assert cleaned[0].end_sec == 0.0
    assert cleaned[0].content == "负时间校正"
    assert cleaned[1].start_sec == 10.13
    assert cleaned[1].content == "嘉然今天 吃什么 & 唱歌"

    # 校验繁转简归一化
    trad = clean_bcc_payload({"body": [{"from": 1.0, "to": 2.0, "content": "元宵節快樂，看我手語！"}]})
    assert trad[0].content == "元宵节快乐，看我手语！"

    srt = (
        "1\n00:01:02,500 --> 00:01:05,250\n你好，枝江！\n\n"
        "2\n00:01:06,000 --> 00:01:08,000\n（掌声）\n"
    )
    srt_items = clean_srt_text(srt)
    assert len(srt_items) == 1
    assert srt_items[0].start_sec == 62.5
    assert srt_items[0].end_sec == 65.25
    assert srt_items[0].content == "你好，枝江！"


def test_full_pipeline_search_tagging_dedup_and_clips(tmp_path: Path) -> None:
    db_file = tmp_path / "test_corpus.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)

    # 1. 首次写入 demo 数据 + 重复写入验证去重
    first = seed_demo_data(db)
    assert first["videos"] == 6
    assert first["lines_inserted"] > 20
    assert first["lines_duplicate"] == 0

    second = seed_demo_data(db)
    assert second["lines_inserted"] == 0
    assert second["lines_duplicate"] == first["lines_inserted"]

    # 2. 轻量场景初筛（验证标题无法区分的贝拉+向晚双播也能被字幕识别！）
    tagged = run_scene_tagging(db, cfg, dry_run=False)
    by_bvid = {r.bvid: r for r in tagged}
    assert by_bvid["BV1DEMO000001"].new_scene_type == "solo"     # 嘉然单播
    assert by_bvid["BV1DEMO000002"].new_scene_type == "duo"      # 贝拉+向晚（纯靠字幕识别）
    assert by_bvid["BV1DEMO000003"].new_scene_type == "group"    # 乃琳团播
    assert by_bvid["BV1DEMO000004"].new_scene_type == "solo"     # 向晚单播
    assert by_bvid["BV1DEMO000005"].new_scene_type == "duo"      # 心宜+思诺小心思
    assert by_bvid["BV1DEMO000006"].new_scene_type == "special"  # 思诺生日会

    # 3. 人工锁定后再次初筛不会被覆盖
    db.update_scene_type("BV1DEMO000002", 1, "group", reason="人工复核", lock=True)
    retagged = run_scene_tagging(db, cfg, dry_run=False)
    by_bvid2 = {r.bvid: r for r in retagged}
    assert by_bvid2["BV1DEMO000002"].skipped_locked is True
    assert db.get_video("BV1DEMO000002", 1)["scene_type"] == "group"

    # 4. 中文 1字 / 2字 / 长短语 / 英文 / 多关键词 / 过滤 / 分页 / 上下文检索
    svc = SearchService(db)

    # 3字短语 + 跨 UP 命中
    r_essay = svc.search(SearchQuery(q="小作文"))
    assert r_essay["pagination"]["total"] == 5

    # 2字中文精确检索 + UP 过滤
    r_po = svc.search(SearchQuery(q="破防", up_names=["向晚"]))
    assert r_po["pagination"]["total"] == 1
    assert r_po["items"][0]["bvid"] == "BV1DEMO000004"

    # 1字中文检索
    r_one = svc.search(SearchQuery(q="笑", limit=3, offset=0))
    assert r_one["pagination"]["total"] >= 3
    assert len(r_one["items"]) == 3
    assert r_one["pagination"]["has_more"] is True

    # 英文混排检索
    r_en = svc.search(SearchQuery(q="A-SOUL"))
    assert r_en["pagination"]["total"] == 1
    assert r_en["items"][0]["up_name"] == "乃琳"

    # 多词 AND + 日期过滤 + scene_type 过滤 + 上下文
    r_multi = svc.search(
        SearchQuery(
            q="卧底 然然",
            date_from="2024-08-01",
            date_to="2024-08-31",
            scene_types=["group"],
            context_lines=1,
        )
    )
    assert r_multi["pagination"]["total"] == 1
    hit = r_multi["items"][0]
    assert len(hit["context_before"]) == 1
    assert len(hit["context_after"]) == 1

    # 软隐藏 is_visible = 0 默认不可见，include_hidden=True 可见
    db.update_visibility("BV1DEMO000004", 1, 0)
    assert svc.search(SearchQuery(q="破防", up_names=["向晚"]))["pagination"]["total"] == 0
    assert (
        svc.search(SearchQuery(q="破防", up_names=["向晚"], include_hidden=True))[
            "pagination"
        ]["total"]
        == 1
    )

    # 5. FFmpeg 切片清单规划（相邻两句自动合并为一段）
    win = svc.get_subtitle_window("BV1DEMO000001", 1)
    first_two_ids = [win["items"][0]["id"], win["items"][1]["id"]]
    manifest = plan_clip_job(
        db,
        subtitle_ids=first_two_ids,
        pad_before_sec=1.0,
        pad_after_sec=1.0,
        merge_gap_sec=3.0,
    )
    assert manifest["segment_count"] == 1
    assert manifest["segments"][0]["subtitle_ids"] == first_two_ids
    assert manifest["segments"][0]["ffmpeg_cut_cmd"][0] == "ffmpeg"


def test_local_import_and_mocked_bvid_incremental_ingest(tmp_path: Path) -> None:
    db_file = tmp_path / "ingest.db"
    cfg = load_config(db_path=db_file)
    db = CorpusDB(db_file)

    # 本地 BCC JSON 导入
    bcc_path = tmp_path / "sample_bcc.json"
    bcc_path.write_text(
        json.dumps(
            {
                "body": [
                    {"from": 1.0, "to": 3.5, "content": "欢迎来到测试直播回放"},
                    {"from": 4.0, "to": 6.5, "content": "今天状态很不错"},
                ]
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    ins, dup = ingest_local_file(
        db,
        bcc_path,
        up_name="嘉然",
        bvid="BV1LOCAL00001",
        page=1,
        pub_date="2025-02-01",
        title="本地测试回放",
    )
    assert (ins, dup) == (2, 0)

    # 模拟 B站客户端抓取多 P 视频并验证增量跳过
    class FakeBiliClient:
        has_sessdata = True

        def __init__(self) -> None:
            self.view_calls = 0

        def get_video_info(self, bvid: str) -> VideoInfo:
            self.view_calls += 1
            return VideoInfo(
                bvid=bvid,
                aid=99999,
                title="【直播回放】模拟抓取测试",
                desc="测试简介",
                up_uid=672328094,
                raw_up_name="嘉然今天吃什么",
                pub_ts=1739500000,
                pub_date="2025-02-14",
                duration_sec=3600,
                pages=[
                    VideoPageInfo(page=1, cid=111, part_title="P1 上半场", duration_sec=1800),
                    VideoPageInfo(page=2, cid=222, part_title="P2 下半场", duration_sec=1800),
                ],
            )

        def list_subtitle_tracks(self, bvid: str, cid: int) -> List[SubtitleTrack]:
            if cid == 111:
                return [
                    SubtitleTrack(
                        lan="ai-zh",
                        lan_doc="中文（自动生成）",
                        subtitle_url="https://example.com/p1.json",
                        ai_type=1,
                    )
                ]
            return []  # P2 模拟无字幕

        @staticmethod
        def pick_subtitle_track(tracks: Any, prefer_lans: Any = None) -> Any:
            return tracks[0] if tracks else None

        def fetch_subtitle_json(self, subtitle_url: str) -> Dict[str, Any]:
            return {
                "body": [
                    {"from": 10.0, "to": 13.0, "content": "情人节快乐嘉心糖！"},
                    {"from": 14.0, "to": 17.5, "content": "我们一起唱情歌吧！"},
                ]
            }

    fake = FakeBiliClient()
    s1 = ingest_bvids(db, cfg, ["BV1MOCK000001"], client=fake)  # type: ignore[arg-type]
    assert s1.parts_ok == 1
    assert s1.parts_no_subtitle == 1
    assert s1.lines_inserted == 2

    # 再次增量运行（即使带 up_name_override，如 ingest_from_up）：必须走秒级预判跳过，不重复发任何网络请求
    s2 = ingest_bvids(db, cfg, ["BV1MOCK000001"], up_name_override="嘉然", client=fake)  # type: ignore[arg-type]
    assert s2.parts_skipped == 1
    assert s2.lines_inserted == 0
    assert fake.view_calls == 1

    # 若无字幕分 P 已被 Whisper 判定为 asr_empty，后续增量抓取不得将其重置为 no_subtitle 或重复转录
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET subtitle_status = 'asr_empty' WHERE bvid = 'BV1MOCK000001' AND page = 2"
        )
    assert db.is_bvid_completed("BV1MOCK000001", allow_no_subtitle=True) is True
    assert db.is_bvid_completed("BV1MOCK000001", allow_no_subtitle=False) is True
    s3 = ingest_bvids(db, cfg, ["BV1MOCK000001"], client=fake)  # type: ignore[arg-type]
    assert s3.parts_skipped == 1
    assert db.get_video("BV1MOCK000001", 2)["subtitle_status"] == "asr_empty"

    assert db.optimize_db()["status"] == "ok"


def test_fastapi_endpoints_public_and_admin_separation(tmp_path: Path) -> None:
    db_file = tmp_path / "api.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)
    cfg = load_config(db_path=db_file)
    run_scene_tagging(db, cfg, dry_run=False)

    # 1. 云端公网只读模式（enable_admin=False）：不暴露任何 admin 接口或调试页
    pub_app = create_app(db_path=db_file, enable_admin=False)
    pub_client = TestClient(pub_app)
    assert pub_client.get("/api/v1/health").status_code == 200
    assert pub_client.get("/api/v1/members").status_code == 200
    assert pub_client.get("/debug").status_code == 404
    assert pub_client.get("/api/v1/admin/auth/status").status_code == 404
    assert pub_client.get("/api/v1/admin/cloud/config").status_code == 404
    assert pub_client.get("/api/v1/admin/announcements").status_code == 404
    assert pub_client.get("/api/v1/admin/asr/status").status_code == 404
    assert pub_client.get("/api/v1/admin/voiceprint/status").status_code == 404
    assert pub_client.patch(
        "/api/v1/admin/videos/BV1DEMO000001/scene",
        json={"page": 1, "scene_type": "special"},
    ).status_code == 404

    st = pub_client.get("/api/v1/stats").json()
    assert "db_path" not in st  # 公网统计不暴露服务器本地磁盘路径
    assert st["video_parts_total"] == 6
    assert st["subtitles_total"] > 20
    assert st["latest_video"] is not None
    assert st["latest_video"]["bvid"].startswith("BV1")
    assert st["latest_video"]["video_url"].startswith("https://www.bilibili.com/video/")
    assert st["by_up"]
    for up_item in st["by_up"]:
        if up_item["ok_parts"] > 0:
            lv = up_item.get("latest_video")
            assert lv is not None
            assert lv["bvid"].startswith("BV1")
            assert lv["video_url"].startswith("https://www.bilibili.com/video/")
    assert isinstance(st["announcements"], list)
    assert "visitors" in st and st["visitors"]["total_uv"] == 0
    # 校验访问统计：同一浏览器二次访问 UV 去重、PV 累加，爬虫不计入
    st_v1 = pub_client.get(
        "/api/v1/stats?track=1",
        headers={"User-Agent": "Mozilla/5.0 Chrome/120.0", "X-Forwarded-For": "203.0.113.10"},
    ).json()
    assert st_v1["visitors"]["total_uv"] == 1
    assert st_v1["visitors"]["total_pv"] == 1
    st_v2 = pub_client.get(
        "/api/v1/stats?track=1",
        headers={"User-Agent": "Mozilla/5.0 Chrome/120.0", "X-Forwarded-For": "203.0.113.10"},
    ).json()
    assert st_v2["visitors"]["total_uv"] == 1
    assert st_v2["visitors"]["total_pv"] == 2
    st_bot = pub_client.get(
        "/api/v1/stats?track=1",
        headers={"User-Agent": "Googlebot/2.1", "X-Forwarded-For": "203.0.113.99"},
    ).json()
    assert st_bot["visitors"]["total_uv"] == 1
    assert st_bot["visitors"]["total_pv"] == 2

    # 校验从 Nginx 历史日志幂等补回访问人数
    from zhijiang_corpus.metrics import SiteMetricsDB

    ng_dir = tmp_path / "nginx_logs"
    ng_dir.mkdir()
    (ng_dir / "access.log").write_text(
        '198.51.100.1 - - [26/Nov/2026:12:00:00 +0000] "GET / HTTP/2.0" 200 4096 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.1 - - [26/Nov/2026:12:00:01 +0000] "GET /api/v1/members HTTP/2.0" 200 500 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.1 - - [26/Nov/2026:12:05:00 +0000] "GET / HTTP/2.0" 200 4096 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.2 - - [26/Nov/2026:13:00:00 +0000] "GET / HTTP/2.0" 200 4096 "-" "Mozilla/5.0 Safari/605"\n'
        '198.51.100.2 - - [26/Nov/2026:13:00:01 +0000] "GET /api/v1/stats?track=1 HTTP/2.0" 200 500 "-" "Mozilla/5.0 Safari/605"\n'
        '198.51.100.3 - - [26/Nov/2026:13:10:00 +0000] "GET /api/v1/stats HTTP/2.0" 200 500 "-" "Mozilla/5.0"\n'
        '198.51.100.4 - - [26/Nov/2026:13:20:00 +0000] "GET / HTTP/2.0" 200 4096 "-" "Googlebot/2.1"\n'
        '198.51.100.5 - - [26/Nov/2026:13:25:00 +0000] "GET / HTTP/2.0" 200 4096 "-" "Mozilla/5.0 Chrome/120"\n',
        encoding="utf-8",
    )
    mdb = SiteMetricsDB(tmp_path / "ng_metrics.db")
    bf1 = mdb.import_nginx_access_logs(log_dir=ng_dir)
    assert bf1["hits_matched"] == 3
    assert bf1["scanners_filtered"] == 1
    assert bf1["visitors"]["total_uv"] == 2
    assert bf1["visitors"]["total_pv"] == 3
    # 重复执行一次必须幂等，不翻倍
    bf2 = mdb.import_nginx_access_logs(log_dir=ng_dir)
    assert bf2["visitors"]["total_uv"] == 2
    assert bf2["visitors"]["total_pv"] == 3
    ann_res = pub_client.get("/api/v1/announcements")
    assert ann_res.status_code == 200
    assert isinstance(ann_res.json()["items"], list)
    assert len(ann_res.json()["items"]) >= 1

    sr = pub_client.get("/api/v1/search", params={"q": "小作文", "up_name": "嘉然,向晚"}).json()
    assert sr["pagination"]["total"] == 2
    # 校验规范化的 B 站空降 URL（带尾部斜杠、单 P 不带冗余 p=1）
    first_item = sr["items"][0]
    assert first_item["jump_url"].startswith(f"https://www.bilibili.com/video/{first_item['bvid']}/?t=")
    assert first_item["video_url"] == f"https://www.bilibili.com/video/{first_item['bvid']}/"

    # 2. 本地运维模式（enable_admin=True）：允许调用 /api/v1/admin/* 与 /debug
    loc_app = create_app(db_path=db_file, enable_admin=True)
    loc_client = TestClient(loc_app)
    assert loc_client.get("/debug").status_code == 200

    patch = loc_client.patch(
        "/api/v1/admin/videos/BV1DEMO000001/scene",
        json={"page": 1, "scene_type": "special", "lock": True, "reason": "api_test"},
    )
    assert patch.status_code == 200

    sr2 = loc_client.get("/api/v1/search", params={"q": "小作文", "scene_type": "special"}).json()
    assert any(it["bvid"] == "BV1DEMO000001" for it in sr2["items"])

    # 校验【突击】单播优先规则（排除双人/多人联机突击）
    from zhijiang_corpus.scene_tagger import classify_video_scene

    tuji_solo = classify_video_scene(
        {
            "bvid": "BV1TUJI00001",
            "page": 1,
            "up_name": "嘉然",
            "title": "【直播回放】【突击】一起看叶问2！ 2026年09月05日22点场",
            "part_title": "",
            "scene_type": "unknown",
            "extra_meta": "{}",
        },
        [(10.0, "贝拉和乃琳上次说的这个电影真好看"), (700.0, "贝拉乃琳")],
        cfg.members,
    )
    assert tuji_solo.new_scene_type == "solo"
    tuji_duo = classify_video_scene(
        {
            "bvid": "BV1TUJI00002",
            "page": 1,
            "up_name": "乃琳",
            "title": "【直播回放】【突击】和然比一起生化9！ 2026年03月10日18点场",
            "part_title": "",
            "scene_type": "unknown",
            "extra_meta": "{}",
        },
        [(10.0, "然比快来")],
        cfg.members,
    )
    assert tuji_duo.new_scene_type == "duo"

    hit_id = sr["items"][0]["id"]
    plan = loc_client.post("/api/v1/admin/clips/plan", json={"subtitle_ids": [hit_id]}).json()
    assert plan["segment_count"] == 1
    assert plan["segments"][0]["subtitle_ids"] == [hit_id]

    # 3. 本地运维中心接口：场景锁定汇总 + ASR 进度 + 纯标签轻量补丁导出与热应用
    sc_sum = loc_client.get("/api/v1/admin/scenes/summary").json()
    assert sc_sum["total_locked_bvids"] >= 1
    asr_st = loc_client.get("/api/v1/admin/asr/status").json()
    assert "progress" in asr_st and "job" in asr_st

    from zhijiang_corpus.sync_delta import apply_scene_tags, export_scene_tags

    cloud_db_file = tmp_path / "cloud_tags.db"
    cloud_db = CorpusDB(cloud_db_file)
    cloud_db.init_db()
    seed_demo_data(cloud_db)
    patch_file = tmp_path / "scene_tags.json.gz"
    exp_tag = export_scene_tags(db, patch_file, only_locked=True)
    assert exp_tag["parts_exported"] >= 1
    ap_tag = apply_scene_tags(cloud_db, patch_file)
    assert ap_tag["parts_updated"] == 1
    assert cloud_db.get_video("BV1DEMO000001", 1)["scene_type"] == "special"
    assert cloud_db.get_video("BV1DEMO000001", 1)["scene_locked"] == 1

    # 4. 声纹发言人先验、分桶对齐、精准发言人过滤、以及纯声纹云端轻量补丁校验
    from zhijiang_corpus.sync_delta import apply_speakers, export_speakers
    from zhijiang_corpus.voiceprint import (
        _SOLO_BUCKET_SAMPLES,
        _snap_audio_bounds,
        active_candidates_for_video,
    )

    assert "心宜" not in active_candidates_for_video(up_name="嘉然", pub_date="2022-08-01", scene_type="group")
    assert "向晚" not in active_candidates_for_video(up_name="嘉然", pub_date="2026-08-01", scene_type="group")
    assert active_candidates_for_video(up_name="贝拉", pub_date="2026-11-01", scene_type="solo") == ["贝拉"]
    assert active_candidates_for_video(up_name="心宜", pub_date="2026-08-09", scene_type="duo", title="【双人电台】") == ["心宜", "思诺"]
    assert active_candidates_for_video(
        up_name="嘉然",
        pub_date="2026-12-15",
        scene_type="duo",
        title="【直播回放】【突击】和糕糕心宜一起三角洲摸金！ 2026年12月14日20点场",
    ) == ["嘉然", "心宜"]
    assert active_candidates_for_video(
        up_name="心宜",
        pub_date="2026-12-15",
        scene_type="duo",
        title="【直播回放】【2D】和然然糕糕三角洲！^ ^ 2026年12月14日17点场",
    ) == ["心宜", "嘉然"]
    s0, e0 = _snap_audio_bounds(10.0, 10.95, 320000, 16000)
    assert e0 - s0 == 15360  # 0.95s 精确对齐到 96 帧桶 (0.96s)
    # 校验单播 5 档粗桶对齐（防止单播炸出 23 种帧长桶导致 cuDNN 反复搜参）
    for dur_s in (0.6, 1.3, 2.0, 2.8, 4.5):
        ss, ee = _snap_audio_bounds(
            5.0, 5.0 + dur_s, 320000, 16000, bucket_samples=_SOLO_BUCKET_SAMPLES
        )
        assert (ee - ss) in _SOLO_BUCKET_SAMPLES

    # 校验单播 CAM++-only 路径：跳过 WeSpeaker 前向 + 尾批档位填充后截断至真实样本数
    import numpy as np
    from zhijiang_corpus.voiceprint import VoiceprintEngine

    class _DummyCamp:
        def __init__(self) -> None:
            self.seen_shapes: List[tuple[int, ...]] = []

        def run(self, _out_names: Any, feed: Dict[str, Any]) -> List[np.ndarray]:
            arr = next(iter(feed.values()))
            self.seen_shapes.append(tuple(arr.shape))
            # 返回按每条样本特征均值生成的非零单位向量，验证填充位不会污染真实样本
            b = arr.shape[0]
            out = np.zeros((b, 4), dtype=np.float32)
            out[:, 0] = arr.mean(axis=(1, 2)) + 1.0
            out[:, 1] = 1.0
            return [out]

    class _FailWesp:
        def run(self, *args: Any, **kwargs: Any) -> Any:
            raise AssertionError("单播 need_wesp=False 不应调用 WeSpeaker 前向")

    dummy_eng = object.__new__(VoiceprintEngine)
    dummy_eng.batch_size = 64
    dummy_eng.w_camp = 0.75
    dummy_eng.w_wesp = 0.25
    dummy_eng._ort_camp = _DummyCamp()
    dummy_eng._ort_wesp = _FailWesp()
    dummy_eng._ort_camp_in = "x"
    dummy_eng._ort_wesp_in = "feats"

    out_slots: List[Any] = [None] * 5
    buckets = {
        120: [(i, np.full((120, 80), float(i + 1), dtype=np.float32), None) for i in range(5)]
    }
    dummy_eng._flush_gpu_buckets(buckets, out_slots, need_wesp=False)
    assert dummy_eng._ort_camp.seen_shapes == [(8, 120, 80)]  # 5 条尾批对齐至固定档位 8
    assert all(slot is not None and slot[1] is None for slot in out_slots)
    assert np.allclose(np.linalg.norm(out_slots[0][0]), 1.0, atol=1e-5)

    vp_st = loc_client.get("/api/v1/admin/voiceprint/status").json()
    assert "progress" in vp_st and "job" in vp_st
    assert "cuda_available" in vp_st["progress"]

    # 模拟本地写入声纹标注（含双人重叠与 其他/原声），验证 speaker_filter 跨频道检索与轻量同步补丁
    with db.session() as conn:
        sub_ids = [r[0] for r in conn.execute("SELECT id FROM subtitles WHERE bvid='BV1DEMO000001' ORDER BY start_sec").fetchall()]
        conn.execute("UPDATE subtitles SET speaker_name='嘉然+乃琳', speaker_conf=0.88 WHERE id=?", (sub_ids[0],))
        if len(sub_ids) > 1:
            conn.execute("UPDATE subtitles SET speaker_name='其他/原声', speaker_conf=0.91 WHERE id=?", (sub_ids[1],))
        conn.execute("UPDATE videos SET voiceprint_status='ok' WHERE bvid='BV1DEMO000001' AND page=1")

    sr_sp = loc_client.get("/api/v1/search", params={"bvid": "BV1DEMO000001", "up_name": "乃琳", "speaker_filter": "true"}).json()
    assert sr_sp["pagination"]["total"] == 1
    assert sr_sp["items"][0]["speaker_name"] == "嘉然+乃琳"

    sp_patch = tmp_path / "speakers.json.gz"
    exp_sp = export_speakers(db, sp_patch)
    assert exp_sp["parts_exported"] == 1
    ap_sp = apply_speakers(cloud_db, sp_patch)
    assert ap_sp["parts_applied"] == 1
    assert cloud_db.get_video("BV1DEMO000001", 1)["voiceprint_status"] == "ok"


def test_asr_backfill_helpers(tmp_path: Path) -> None:
    db_file = tmp_path / "asr_helper.db"
    db = CorpusDB(db_file)
    db.init_db()
    from zhijiang_corpus.db import VideoRecord

    # 写入一个 3 秒碎片和一个 600 秒正常无字幕分 P
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SHORT0001",
            page=1,
            cid=1,
            up_name="心宜",
            pub_date="2026-01-01",
            duration_sec=3,
            subtitle_status="no_subtitle",
        ),
        [],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1LONG00001",
            page=1,
            cid=2,
            up_name="心宜",
            pub_date="2026-01-02",
            duration_sec=600,
            subtitle_status="no_subtitle",
        ),
        [],
    )
    targets = list_no_subtitle_targets(db, min_duration=15, limit=10)
    assert [t["bvid"] for t in targets] == ["BV1LONG00001"]
    assert _is_whisper_hallucination("以下是B站虚拟偶像嘉然") is True
    assert _is_whisper_hallucination("今天晚上吃什么呀") is False

    # 校验 ASR 异常标点清洗与多级断句切分
    assert _sanitize_asr_text("我们去玩吧﹐然后回家﹒") == "我们去玩吧，然后回家。"
    long_text = (
        "今天晚上大家一起来枝江看直播吧，我觉得这个新衣服真的特别好看，"
        "而且背景音乐也非常带感，你们觉得呢？如果喜欢的话记得点个关注呀！"
    )
    pieces = _split_text_proportionally(10.0, 40.0, long_text, max_chars=22)
    assert len(pieces) >= 4
    assert all(len(text) <= 28 for _, _, text in pieces)
    assert pieces[0][0] == pytest.approx(10.0, abs=0.05)
    assert pieces[-1][1] == pytest.approx(40.0, abs=0.05)
    for i in range(len(pieces) - 1):
        assert pieces[i][0] <= pieces[i][1] <= pieces[i + 1][0] + 0.01

    # 无标点超长连续口语也必须强制软切分
    unpunct = "其实我今天本来是想早点起床准备直播的但是闹钟响了之后我又赖床了半个小时结果差点迟到"
    pieces_u = _split_text_proportionally(0.0, 20.0, unpunct, max_chars=22)
    assert len(pieces_u) >= 2
    assert all(len(text) <= 28 for _, _, text in pieces_u)

    # 校验 resplit_legacy_asr 仅重切旧版 ASR 且保留 asr-large-v3-turbo 标记供 GPU 重录识别
    from zhijiang_corpus.db import SubtitleRow

    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1LEGACY001",
            page=1,
            cid=3,
            up_name="嘉然",
            pub_date="2026-01-03",
            duration_sec=120,
            subtitle_status="ok",
            subtitle_lan="asr-large-v3-turbo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1LEGACY001",
                page=1,
                pub_date="2026-01-03",
                start_sec=0.0,
                end_sec=30.0,
                content=long_text,
                source="asr-large-v3-turbo",
            )
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1NEWASR001",
            page=1,
            cid=4,
            up_name="嘉然",
            pub_date="2026-01-04",
            duration_sec=120,
            subtitle_status="ok",
            subtitle_lan="asr-v2-large-v3-turbo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1NEWASR001",
                page=1,
                pub_date="2026-01-04",
                start_sec=0.0,
                end_sec=3.0,
                content="短句无需重切",
                source="asr-v2-large-v3-turbo",
            )
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFICIAL1",
            page=1,
            cid=5,
            up_name="嘉然",
            pub_date="2026-01-05",
            duration_sec=120,
            subtitle_status="ok",
            subtitle_lan="ai-zh",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1OFFICIAL1",
                page=1,
                pub_date="2026-01-05",
                start_sec=0.0,
                end_sec=3.0,
                content="官方字幕不动",
                source="ai-zh",
            )
        ],
    )

    res = resplit_legacy_asr(db, max_chars=22, dry_run=False)
    assert res["parts_modified"] == 1
    assert res["rows_after"] > res["rows_before"]

    with db.connect() as conn:
        vrow = conn.execute(
            "SELECT subtitle_lan, line_count FROM videos WHERE bvid='BV1LEGACY001' AND page=1"
        ).fetchone()
        assert vrow["subtitle_lan"] == "asr-large-v3-turbo"
        assert vrow["line_count"] >= 4

    # 校验 --retranscribe-legacy-asr 目标筛选只选中旧版 asr-large-v3-turbo，跳过 v2 与官方字幕
    legacy_targets = list_no_subtitle_targets(db, min_duration=15, limit=10, retranscribe_legacy_asr=True)
    assert [t["bvid"] for t in legacy_targets] == ["BV1LEGACY001"]


def test_domain_normalization_and_fuzzy_search(tmp_path: Path) -> None:
    # 1. Tier 1 & Tier 2 纠错与排除保护校验
    assert apply_domain_corrections("欢迎 a sou 和佳然、欣怡、奶麒麟、奶淇淋、顶晚人、星球仪！") == (
        "欢迎 A-SOUL 和嘉然、心宜、奶淇琳、奶淇琳、顶碗人、心球仪！"
    )
    # 保留 小海螺 / 小螺，排除 斯诺克 / 家乐福 / 不是心仪 / 心仪的 / 一心一意 / 小心一点
    assert apply_domain_corrections("欢迎小海螺和小螺，我喜欢打斯诺克，也喜欢斯诺！") == (
        "欢迎小海螺和小螺，我喜欢打斯诺克，也喜欢思诺！"
    )
    assert apply_domain_corrections("心宜不是心仪，送你心仪的礼物，欢迎心仪公主") == (
        "心宜不是心仪，送你心仪的礼物，欢迎心宜公主"
    )
    assert apply_domain_corrections("一心一意小心一点，乃零三分，陪诺零点庆生") == (
        "一心一意小心一点，乃0三分，陪诺零点庆生"
    )
    assert apply_domain_corrections("去家乐福买东西，还有家乐", up_name="嘉然", pub_date="2022-03-01") == "去家乐福买东西，还有珈乐"
    assert apply_domain_corrections("去农家乐，参加乐队比赛，大家乐意", up_name="嘉然", pub_date="2022-03-01") == "去农家乐，参加乐队比赛，大家乐意"
    assert apply_domain_corrections("2022年5月10日后不再替换嘉乐和家乐", up_name="乃琳", pub_date="2022-05-11") == "2022年5月10日后不再替换嘉乐和家乐"
    assert apply_domain_corrections("思诺去农家乐参加乐队", up_name="思诺", pub_date="2026-10-15") == "思诺去农家乐参加乐队"
    assert apply_domain_corrections("我是一宝", up_name="心宜") == "我是宜宝"
    assert apply_domain_corrections("我是一宝", up_name="嘉然") == "我是一宝"

    # 1b. v1.1 扩充词表与护栏保护校验
    assert apply_domain_corrections("怡宝说然然不加好友", up_name="嘉然", pub_date="2026-11-21") == "宜宝说然然不加好友"
    assert apply_domain_corrections("口渴买一瓶怡宝矿泉水喝怡宝", up_name="心宜", pub_date="2026-11-21") == "口渴买一瓶怡宝矿泉水喝怡宝"
    assert apply_domain_corrections("2022年喝怡宝不算宜宝", up_name="嘉然", pub_date="2022-06-01") == "2022年喝怡宝不算宜宝"
    assert apply_domain_corrections("冉冉升起，但冉冉和染笔、燃比都很可爱，冉冉比地球大") == (
        "冉冉升起，但然然和然比、然比都很可爱，然然比地球大"
    )
    assert apply_domain_corrections("婉婉道来，婉婉和碗笔还有奈宝一起吃玉米爸爸") == (
        "婉婉道来，晚晚和晚比还有乃宝一起吃玉米粑粑"
    )
    assert apply_domain_corrections("我是夹心糖，不是水果夹心糖果", up_name="嘉然") == "我是嘉心糖，不是水果夹心糖果"
    assert apply_domain_corrections("星球一呼叫，但不是这颗星球一同诞生", up_name="心宜") == "心球仪呼叫，但不是这颗星球一同诞生"
    assert apply_domain_corrections("hi小洛，我不是小洛克也不是小洛可可", up_name="思诺") == "hi小诺，我不是小洛克也不是小洛可可"
    assert apply_domain_corrections("小罗跟诺说是历史最低价，诺宝跟小罗说晚安，不是小罗伯特", up_name="思诺") == "小螺跟诺说是历史最低价，诺宝跟小螺说晚安，不是小罗伯特"
    assert apply_domain_corrections("祝我们男老师单播顺利，趁南老师直播给南老师工位打扫，也请奶老师和奈老师吃饭，高中男老师不变") == (
        "祝我们乃老师单播顺利，趁乃老师直播给乃老师工位打扫，也请乃老师和乃老师吃饭，高中男老师不变"
    )

    # 1c. v1.2 全成员高频漏识与护栏回归校验（嘉然/嘉心糖/然宝/然姐/戴安娜/小宜/宜宝/诺宝/乃宝/乃老师/贝拉/A-SOUL）
    assert apply_domain_corrections("家人跑了", up_name="嘉然", pub_date="2026-12-17") == "嘉然跑了"
    assert (
        apply_domain_corrections("假心它才飞，爱家人才对，家人就是美。", up_name="嘉然", pub_date="2026-12-17")
        == "嘉心糖才飞，爱嘉然才对，嘉然就是美。"
    )
    assert apply_domain_corrections("我们一家人就不说两家话，谁不爱家人呢？", up_name="心宜", pub_date="2026-12-17") == (
        "我们一家人就不说两家话，谁不爱家人呢？"
    )
    assert apply_domain_corrections("关注家人顿顿解馋，健身小家人和佳人小姐，乱世佳人不变", up_name="嘉然", pub_date="2026-12-17") == (
        "关注嘉然顿顿解馋，健身小嘉然和嘉然小姐，乱世佳人不变"
    )
    assert apply_domain_corrections("我是A索嘉然达安娜，冉宝燃宝染宝和冉姐燃姐", up_name="嘉然", pub_date="2026-12-17") == (
        "我是A-SOUL嘉然 Diana，然宝然宝然宝和然姐然姐"
    )
    assert apply_domain_corrections("我相信宜宝的审美，坐姿仪宝和心球仪宝宝还有地球仪宝宝", up_name="心宜", pub_date="2026-12-15") == (
        "我相信宜宝的审美，坐姿宜宝和心球仪宝宝还有地球仪宝宝"
    )
    assert apply_domain_corrections("一宝有点太远了，如有一宝和唯一宝贝不变", up_name="嘉然", pub_date="2026-12-15") == (
        "宜宝有点太远了，如有一宝和唯一宝贝不变"
    )
    assert apply_domain_corrections("给小姨戴手套，小仪堂堂登场，小姨妈和小仪式感不变", up_name="心宜", pub_date="2026-12-17") == (
        "给小宜戴手套，小宜堂堂登场，小姨妈和小仪式感不变"
    )
    assert apply_domain_corrections("谢谢罗宝洛宝糯宝，罗宝石和佩洛宝箱不变", up_name="思诺", pub_date="2026-11-26") == (
        "谢谢诺宝诺宝诺宝，罗宝石和佩洛宝箱不变"
    )
    assert apply_domain_corrections("给男老师发信息，因为南老师很强，江南老师不变", up_name="思诺", pub_date="2026-11-26") == (
        "给乃老师发信息，因为乃老师很强，江南老师不变"
    )
    assert apply_domain_corrections("奶包有电流声，酸奶包装和很奶包不变", up_name="乃琳", pub_date="2026-11-16") == (
        "乃宝有电流声，酸奶包装和很奶包不变"
    )
    assert apply_domain_corrections("佩拉在我身边，阿卡佩拉和洛佩拉不变", up_name="嘉然", pub_date="2025-06-16") == (
        "贝拉在我身边，阿卡佩拉和洛佩拉不变"
    )
    assert apply_domain_corrections("心球一糖画，实心球一砸不变", up_name="心宜", pub_date="2026-12-09") == (
        "心球仪糖画，实心球一砸不变"
    )

    # 2. 同音模糊查询 + 中阿数词双向模糊扩展 + 规则文件热重载校验
    from zhijiang_corpus.normalizer import expand_numeral_variants, load_rules

    expr, expanded = build_fuzzy_fts_query("小海诺", fuzzy=True)
    assert '"小 海 诺"' in expr and '"小 海 螺"' in expr and '"小 螺"' in expr
    assert "小海诺" in expanded

    assert "百分之三十九" in expand_numeral_variants("39%")
    assert "39%" in expand_numeral_variants("百分之三十九")
    assert "十二点" in expand_numeral_variants("12点")
    assert "12点" in expand_numeral_variants("十二点")
    assert "两点" in expand_numeral_variants("2点")
    assert "2点" in expand_numeral_variants("两点")
    assert "二零二六年" in expand_numeral_variants("2026年")
    assert "1周年" in expand_numeral_variants("一周年")
    assert expand_numeral_variants("一心一意") == ["一心一意"]
    assert expand_numeral_variants("二创") == ["二创"]

    # 校验 correction_rules.json 修改后自动按 mtime/size 热重载（无需 cache_clear）
    tmp_rules = tmp_path / "hot_rules.json"
    tmp_rules.write_text(
        json.dumps({"replace_rules": [], "fuzzy_groups": [["甲词", "乙词"]]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert "乙词" in load_rules(tmp_rules).fuzzy_lookup.get("甲词", ())
    tmp_rules.write_text(
        json.dumps({"replace_rules": [], "fuzzy_groups": [["甲词", "乙词", "丙词"]]}, ensure_ascii=False),
        encoding="utf-8",
    )
    assert "丙词" in load_rules(tmp_rules).fuzzy_lookup.get("甲词", ())

    # 3. 存量批量修复 + 模糊搜索端到端校验
    db_file = tmp_path / "norm.db"
    db = CorpusDB(db_file)
    db.init_db()
    from zhijiang_corpus.db import SubtitleRow, VideoRecord

    db.save_video_and_subtitles(
        VideoRecord(bvid="BV1NORM00001", page=1, up_name="心宜", pub_date="2026-01-01", subtitle_status="ok"),
        [
            SubtitleRow(up_name="心宜", bvid="BV1NORM00001", page=1, pub_date="2026-01-01", start_sec=1.0, end_sec=3.0, content="欣怡和斯诺欢迎奶麒麟和小海螺"),
            SubtitleRow(up_name="心宜", bvid="BV1NORM00001", page=1, pub_date="2026-01-01", start_sec=4.0, end_sec=6.0, content="心宜不是心仪哦"),
            SubtitleRow(up_name="心宜", bvid="BV1NORM00001", page=1, pub_date="2026-01-01", start_sec=7.0, end_sec=9.0, content="进度达到百分之三十九，晚上12点下播"),
        ],
    )
    # 模拟历史遗留未清洗入库后执行批量修复
    res = run_corpus_normalization(db, dry_run=False)
    assert res["updated"] == 1

    svc = SearchService(db)
    # 搜 小海诺（模糊模式）能同时搜到保留原文的 小海螺！
    r_fuzzy = svc.search(SearchQuery(q="小海诺", fuzzy=True))
    assert r_fuzzy["pagination"]["total"] == 1
    assert "小海螺" in r_fuzzy["items"][0]["content"]
    # 精确模式不扩展
    r_exact = svc.search(SearchQuery(q="小海诺", fuzzy=False))
    assert r_exact["pagination"]["total"] == 0
    # 搜 思诺 能搜到被修复后的 斯诺 -> 思诺
    r_sinuo = svc.search(SearchQuery(q="思诺", fuzzy=False))
    assert r_sinuo["pagination"]["total"] == 1
    # 中阿数词双向模糊检索端到端校验
    assert svc.search(SearchQuery(q="39%", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="十二点", fuzzy=True))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="十二点", fuzzy=False))["pagination"]["total"] == 0


def test_incremental_delta_sync_and_live_stats(tmp_path: Path) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_db = CorpusDB(tmp_path / "local.db")
    cloud_db = CorpusDB(tmp_path / "cloud.db")
    local_db.init_db()
    cloud_db.init_db()

    # 初始共同数据：旧分 P（2026-11-20）
    v_old = VideoRecord(bvid="BV1SYNC00001", page=1, up_name="嘉然", pub_date="2026-11-20", subtitle_status="ok", scene_type="solo")
    s_old = [SubtitleRow(up_name="嘉然", bvid="BV1SYNC00001", page=1, pub_date="2026-11-20", start_sec=10.0, end_sec=12.0, content="旧直播玉米粑粑")]
    local_db.save_video_and_subtitles(v_old, s_old)
    cloud_db.save_video_and_subtitles(v_old, s_old)

    # 本地新入库 1 场最新直播（2026-11-28），云端尚未同步
    v_new = VideoRecord(bvid="BV1SYNC00002", page=1, up_name="思诺", pub_date="2026-11-28", subtitle_status="ok", scene_type="solo")
    s_new = [
        SubtitleRow(up_name="思诺", bvid="BV1SYNC00002", page=1, pub_date="2026-11-28", start_sec=5.0, end_sec=8.0, content="小海诺增量同步成功啦"),
        SubtitleRow(up_name="思诺", bvid="BV1SYNC00002", page=1, pub_date="2026-11-28", start_sec=9.0, end_sec=12.0, content="首页时间跨度也会自动更新"),
    ]
    local_db.save_video_and_subtitles(v_new, s_new)

    # 1. 拉取云端清单并仅导出增量补丁
    remote_manifest = build_manifest(cloud_db)
    delta_file = tmp_path / "delta.json.gz"
    exp = export_delta(local_db, remote_manifest, delta_file)
    assert exp["parts_new"] == 1
    assert exp["parts_changed"] == 1
    assert exp["subtitles_exported"] == 2

    # 2. 在云端公网只读接口保持挂载的同时热应用补丁
    pub_app = create_app(db_path=cloud_db.db_path, enable_admin=False)
    client = TestClient(pub_app)
    before_stats = client.get("/api/v1/stats").json()
    assert before_stats["date_max"] == "2026-11-20"
    assert before_stats["subtitles_total"] == 1

    res = apply_delta(cloud_db, delta_file)
    assert res["parts_applied"] == 1
    assert res["subtitles_inserted"] == 2

    # 3. 不重启服务，公网 /api/v1/stats 与 /api/v1/search 立刻生效
    after_stats = client.get("/api/v1/stats").json()
    assert after_stats["date_max"] == "2026-11-28"
    assert after_stats["subtitles_total"] == 3
    assert after_stats["video_parts_ok"] == 2

    sr = client.get("/api/v1/search", params={"q": "增量同步成功"}).json()
    assert sr["pagination"]["total"] == 1
    assert sr["items"][0]["bvid"] == "BV1SYNC00002"

    # 4. 再次导出增量应为 0 变动
    exp2 = export_delta(local_db, build_manifest(cloud_db), delta_file)
    assert exp2["parts_changed"] == 0

    # 5. 分批差量导出（max_parts=1）保护校验：多场更新 + 删除分批同步不遗漏、不提前删
    v_b1 = VideoRecord(bvid="BV1CHUNK0001", page=1, up_name="嘉然", pub_date="2026-11-29", subtitle_status="ok", scene_type="solo")
    v_b2 = VideoRecord(bvid="BV1CHUNK0002", page=1, up_name="贝拉", pub_date="2026-11-30", subtitle_status="ok", scene_type="solo")
    local_db.save_video_and_subtitles(
        v_b1, [SubtitleRow(up_name="嘉然", bvid="BV1CHUNK0001", page=1, pub_date="2026-11-29", start_sec=1.0, end_sec=3.0, content="分批同步第一场")]
    )
    local_db.save_video_and_subtitles(
        v_b2, [SubtitleRow(up_name="贝拉", bvid="BV1CHUNK0002", page=1, pub_date="2026-11-30", start_sec=1.0, end_sec=3.0, content="分批同步第二场")]
    )
    local_db.delete_video("BV1SYNC00001", page=1)

    chunk_file = tmp_path / "chunk_delta.json.gz"
    c1 = export_delta(local_db, build_manifest(cloud_db), chunk_file, max_parts=1)
    assert c1["parts_changed"] == 1
    assert c1["parts_total_changed"] == 2
    assert c1["parts_remaining"] == 1
    assert c1["parts_deleted"] == 0
    assert c1["parts_total_deleted"] == 1
    apply_delta(cloud_db, chunk_file)
    assert cloud_db.get_video("BV1SYNC00001", 1) is not None  # 最后一批才下发删除

    c2 = export_delta(local_db, build_manifest(cloud_db), chunk_file, max_parts=1)
    assert c2["parts_changed"] == 1
    assert c2["parts_remaining"] == 0
    assert c2["parts_deleted"] == 1
    apply_delta(cloud_db, chunk_file)
    assert cloud_db.get_video("BV1CHUNK0001", 1) is not None
    assert cloud_db.get_video("BV1CHUNK0002", 1) is not None
    assert cloud_db.get_video("BV1SYNC00001", 1) is None
    assert export_delta(local_db, build_manifest(cloud_db), chunk_file, max_parts=1)["parts_changed"] == 0


def test_room_and_speaker_independent_search(tmp_path: Path) -> None:
    """验证「直播间 (up_name)」与「发言人 (speaker)」同级独立组合检索逻辑（单播默认本人）."""
    from zhijiang_corpus.db import SubtitleRow, VideoRecord

    db = CorpusDB(tmp_path / "speaker_search.db")
    db.init_db()

    # 1) 嘉然直播间 - 团播（已声纹标注：嘉然、乃琳、嘉然+乃琳、其他/原声）
    v_group = VideoRecord(
        bvid="BV1SPK000001", page=1, up_name="嘉然", pub_date="2026-11-20",
        subtitle_status="ok", scene_type="group", voiceprint_status="ok",
    )
    s_group = [
        SubtitleRow(up_name="嘉然", bvid="BV1SPK000001", page=1, pub_date="2026-11-20", start_sec=10.0, end_sec=12.0, content="火锅真好吃呀", scene_type="group", speaker_name="嘉然", speaker_conf=0.96),
        SubtitleRow(up_name="嘉然", bvid="BV1SPK000001", page=1, pub_date="2026-11-20", start_sec=20.0, end_sec=22.0, content="火锅我也喜欢吃", scene_type="group", speaker_name="乃琳", speaker_conf=0.95),
        SubtitleRow(up_name="嘉然", bvid="BV1SPK000001", page=1, pub_date="2026-11-20", start_sec=30.0, end_sec=32.0, content="火锅一起吃吧", scene_type="group", speaker_name="嘉然+乃琳", speaker_conf=0.91),
        SubtitleRow(up_name="嘉然", bvid="BV1SPK000001", page=1, pub_date="2026-11-20", start_sec=40.0, end_sec=42.0, content="火锅电影旁白原声", scene_type="group", speaker_name="其他/原声", speaker_conf=0.88),
    ]
    db.save_video_and_subtitles(v_group, s_group)

    # 2) 嘉然直播间 - 单播（未跑声纹，默认发言人为嘉然本人）
    v_jr_solo = VideoRecord(
        bvid="BV1SPK000002", page=1, up_name="嘉然", pub_date="2026-11-21",
        subtitle_status="ok", scene_type="solo", voiceprint_status="",
    )
    db.save_video_and_subtitles(
        v_jr_solo,
        [SubtitleRow(up_name="嘉然", bvid="BV1SPK000002", page=1, pub_date="2026-11-21", start_sec=5.0, end_sec=7.0, content="单播吃火锅咯", scene_type="solo")],
    )

    # 3) 乃琳直播间 - 单播（未跑声纹，默认发言人为乃琳本人）
    v_nl_solo = VideoRecord(
        bvid="BV1SPK000003", page=1, up_name="乃琳", pub_date="2026-11-22",
        subtitle_status="ok", scene_type="solo", voiceprint_status="",
    )
    db.save_video_and_subtitles(
        v_nl_solo,
        [SubtitleRow(up_name="乃琳", bvid="BV1SPK000003", page=1, pub_date="2026-11-22", start_sec=8.0, end_sec=10.0, content="乃琳单播聊火锅", scene_type="solo")],
    )

    pub_app = create_app(db_path=db.db_path, enable_admin=False)
    client = TestClient(pub_app)
    assert client.get("/").status_code == 200

    # A. 仅限直播间=嘉然（不过滤发言人）-> 嘉然直播间全部 5 条（含乃琳、合唱、原声、单播）
    r_room = client.get("/api/v1/search", params={"q": "火锅", "up_name": "嘉然"}).json()
    assert r_room["pagination"]["total"] == 5

    # B. 仅限发言人=乃琳（跨全部直播间）-> 乃琳单播(1) + 嘉然团播里乃琳(1) + 嘉然+乃琳合唱(1) = 3 条
    r_sp = client.get("/api/v1/search", params={"q": "火锅", "speaker": "乃琳"}).json()
    assert r_sp["pagination"]["total"] == 3
    assert {it["content"] for it in r_sp["items"]} == {"火锅我也喜欢吃", "火锅一起吃吧", "乃琳单播聊火锅"}

    # C. 指定直播间=嘉然 且 发言人=乃琳 -> 只出嘉然直播间里乃琳说的话（含合唱）= 2 条，不含乃琳自己的单播
    r_both_nl = client.get("/api/v1/search", params={"q": "火锅", "up_name": "嘉然", "speaker": "乃琳"}).json()
    assert r_both_nl["pagination"]["total"] == 2
    assert {it["content"] for it in r_both_nl["items"]} == {"火锅我也喜欢吃", "火锅一起吃吧"}

    # D. 指定直播间=嘉然 且 发言人=嘉然 -> 嘉然团播本人(1) + 嘉然+乃琳(1) + 嘉然单播默认本人(1) = 3 条（排除乃琳独白与电影原声）
    r_both_jr = client.get("/api/v1/search", params={"q": "火锅", "up_name": "嘉然", "speaker": "嘉然"}).json()
    assert r_both_jr["pagination"]["total"] == 3
    assert {it["content"] for it in r_both_jr["items"]} == {"火锅真好吃呀", "火锅一起吃吧", "单播吃火锅咯"}


def test_delete_video_api_reingest_and_delta_sync(tmp_path: Path) -> None:
    """验证已入库场次的按分P/整场删除、FTS5 索引同步、公网隔离、删除后重抓及增量同步云端删除."""
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    db_file = tmp_path / "delete_test.db"
    db = CorpusDB(db_file)
    db.init_db()

    # 写入一个双 P 场次（P1 有字幕，P2 尚未生成 AI 字幕被误导入为 no_subtitle）+ 另一场正常录播
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1DEL000001",
            page=1,
            up_name="嘉然",
            title="误提前导入的回放",
            part_title="P1 上半场",
            pub_date="2026-11-28",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1DEL000001",
                page=1,
                pub_date="2026-11-28",
                start_sec=1.0,
                end_sec=3.0,
                content="待删除测试台词独一无二",
                scene_type="solo",
            )
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1DEL000001",
            page=2,
            up_name="嘉然",
            title="误提前导入的回放",
            part_title="P2 下半场",
            pub_date="2026-11-28",
            subtitle_status="no_subtitle",
            scene_type="solo",
        ),
        [],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1KEEP00001",
            page=1,
            up_name="乃琳",
            title="保留的正常场次",
            pub_date="2026-11-27",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="乃琳",
                bvid="BV1KEEP00001",
                page=1,
                pub_date="2026-11-27",
                start_sec=5.0,
                end_sec=8.0,
                content="保留场次正常字幕",
                scene_type="solo",
            )
        ],
    )
    db.log_ingest("run1", "BV1DEL000001", 2, "no_subtitle", "no track yet")

    # 模拟云端已有相同初始数据
    cloud_db = CorpusDB(tmp_path / "delete_cloud.db")
    cloud_db.init_db()
    init_delta = tmp_path / "init_delta.json.gz"
    export_delta(db, build_manifest(cloud_db), init_delta)
    apply_delta(cloud_db, init_delta)
    assert cloud_db.get_video("BV1DEL000001", 1) is not None
    assert cloud_db.get_video("BV1DEL000001", 2) is not None

    # 1. 公网只读模式禁止删除接口
    pub_client = TestClient(create_app(db_path=db_file, enable_admin=False))
    assert pub_client.delete("/api/v1/admin/videos/BV1DEL000001?page=2").status_code == 404

    # 2. 本地管理模式：支持按 BV/标题筛选 + 删除单分P + 删除整场 BV
    loc_client = TestClient(create_app(db_path=db_file, enable_admin=True))
    vlist = loc_client.get("/api/v1/videos", params={"status": "", "q": "BV1DEL000001"}).json()
    assert vlist["total"] == 2

    # 删除 P2（no_subtitle 分P），P1 保持完好
    r_del_p2 = loc_client.delete("/api/v1/admin/videos/BV1DEL000001", params={"page": 2})
    assert r_del_p2.status_code == 200
    d2 = r_del_p2.json()
    assert d2["deleted_videos"] == 1
    assert d2["deleted_subtitles"] == 0
    assert db.get_video("BV1DEL000001", 2) is None
    assert db.get_video("BV1DEL000001", 1) is not None

    # 删除整个 BV1DEL000001（剩余的 P1 及其字幕和 FTS5 索引一并移除）
    r_del_all = loc_client.delete("/api/v1/admin/videos/BV1DEL000001")
    assert r_del_all.status_code == 200
    da = r_del_all.json()
    assert da["deleted_videos"] == 1
    assert da["deleted_subtitles"] == 1
    assert db.get_video("BV1DEL000001", 1) is None
    assert db.is_bvid_completed("BV1DEL000001", allow_no_subtitle=True) is False
    # FTS5 全文检索已同步清空
    sr = loc_client.get("/api/v1/search", params={"q": "待删除测试台词独一无二"}).json()
    assert sr["pagination"]["total"] == 0
    # 再次删除同一 BV 返回 404
    assert loc_client.delete("/api/v1/admin/videos/BV1DEL000001").status_code == 404
    # 保留的场次不受影响
    assert db.get_video("BV1KEEP00001", 1) is not None

    # 3. 增量同步将本地删除同步到云端（零停服移除云端误导入场次与 FTS5 索引）
    del_delta = tmp_path / "del_delta.json.gz"
    exp = export_delta(db, build_manifest(cloud_db), del_delta)
    assert exp["parts_deleted"] == 2
    ap = apply_delta(cloud_db, del_delta)
    assert ap["parts_deleted"] == 2
    assert ap["subtitles_deleted"] == 1
    assert cloud_db.get_video("BV1DEL000001", 1) is None
    assert cloud_db.get_video("BV1DEL000001", 2) is None
    assert cloud_db.get_video("BV1KEEP00001", 1) is not None
    assert SearchService(cloud_db).search(SearchQuery(q="待删除测试台词独一无二"))["pagination"]["total"] == 0


def test_qwen3_asr_engine_and_retranscribe_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import wave
    import numpy as np

    from zhijiang_corpus.asr_backfill import (
        DEFAULT_ZHIJIANG_QWEN3_CONTEXT,
        LocalQwen3AsrEngine,
        _align_text_with_qwen_timestamps,
        _build_qwen3_dynamic_batches,
        _estimate_qwen3_max_new_tokens,
        _is_qwen3_context_echo,
        _resolve_qwen3_batch_budget,
        list_asr_targets,
        resolve_asr_source,
        resolve_asr_subtitle_lan,
        resolve_model_name,
        run_asr_backfill,
        segment_audio_for_qwen3,
    )
    from zhijiang_corpus.cloud_ops import get_asr_progress
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import SubtitleRow, VideoRecord

    # 1. 模型别名、subtitle_lan 与 source 映射校验
    assert resolve_model_name("qwen3", None) == "Qwen/Qwen3-ASR-1.7B"
    assert resolve_model_name("qwen3", "0.6b") == "Qwen/Qwen3-ASR-0.6B"
    assert resolve_asr_subtitle_lan("qwen3", "1.7b") == "asr-qwen3-v2-1.7b"
    assert resolve_asr_subtitle_lan("qwen3", "Qwen/Qwen3-ASR-0.6B") == "asr-qwen3-v2-0.6b"
    assert resolve_asr_subtitle_lan("whisper", "large-v3-turbo", word_timestamps=True) == "asr-v2-large-v3-turbo"
    assert resolve_asr_source("qwen3") == "asr_qwen3"
    assert resolve_asr_source("whisper") == "asr_whisper"

    # 2. 长音频分段器（纯 NumPy 能量 VAD 兜底模式）
    sr = 16000
    t_speech = np.linspace(0, 12.0, int(12.0 * sr), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2 * np.pi * 440.0 * t_speech).astype(np.float32)
    sil = np.zeros(int(2.0 * sr), dtype=np.float32)
    wave_arr = np.concatenate([tone, sil, tone])
    chunks = segment_audio_for_qwen3(
        wave_arr, sample_rate=sr, max_chunk_sec=10.0, use_silero_vad=False
    )
    assert len(chunks) >= 2
    assert all((ce - cs) <= 10.6 for cs, ce, _ in chunks)
    assert chunks[0][0] >= 0.0
    assert chunks[-1][1] <= len(wave_arr) / sr + 0.05

    # 3. 带标点文本 + ForcedAlignResult 时间戳融合校验
    fake_align = types.SimpleNamespace(
        items=[
            types.SimpleNamespace(text="今", start_time=0.10, end_time=0.25),
            types.SimpleNamespace(text="天", start_time=0.25, end_time=0.40),
            types.SimpleNamespace(text="晚", start_time=0.40, end_time=0.55),
            types.SimpleNamespace(text="上", start_time=0.55, end_time=0.70),
            types.SimpleNamespace(text="大", start_time=1.35, end_time=1.50),
            types.SimpleNamespace(text="家", start_time=1.50, end_time=1.65),
            types.SimpleNamespace(text="看", start_time=1.65, end_time=1.80),
            types.SimpleNamespace(text="A", start_time=1.80, end_time=1.95),
            types.SimpleNamespace(text="SOUL", start_time=1.95, end_time=2.35),
            types.SimpleNamespace(text="直", start_time=2.35, end_time=2.55),
            types.SimpleNamespace(text="播", start_time=2.55, end_time=2.75),
            types.SimpleNamespace(text="吧", start_time=2.75, end_time=2.95),
        ]
    )
    aligned_lines = _align_text_with_qwen_timestamps(
        "今天晚上，大家看A-SOUL直播吧！",
        fake_align,
        chunk_start=100.0,
        chunk_end=105.0,
    )
    assert len(aligned_lines) == 2
    assert aligned_lines[0][2] == "今天晚上，"
    assert aligned_lines[0][0] == pytest.approx(100.10, abs=0.05)
    assert aligned_lines[0][1] == pytest.approx(100.70, abs=0.05)
    assert aligned_lines[1][2] == "大家看A-SOUL直播吧！"
    assert aligned_lines[1][0] == pytest.approx(101.35, abs=0.05)
    assert aligned_lines[1][1] == pytest.approx(102.95, abs=0.05)

    # 3b. 开引号/书名号不挂到上一句行尾，英文缩写 don't 不在撇号处被切碎
    fake_align_punct = types.SimpleNamespace(
        items=[
            types.SimpleNamespace(text="要", start_time=0.10, end_time=0.25),
            types.SimpleNamespace(text="是", start_time=0.25, end_time=0.40),
            types.SimpleNamespace(text="玩", start_time=0.40, end_time=0.55),
            types.SimpleNamespace(text="了", start_time=0.55, end_time=0.70),
            types.SimpleNamespace(text="生", start_time=1.35, end_time=1.50),
            types.SimpleNamespace(text="化", start_time=1.50, end_time=1.65),
            types.SimpleNamespace(text="危", start_time=1.65, end_time=1.80),
            types.SimpleNamespace(text="机", start_time=1.80, end_time=1.95),
        ]
    )
    punct_lines = _align_text_with_qwen_timestamps(
        "要是玩了《生化危机》",
        fake_align_punct,
        chunk_start=0.0,
        chunk_end=3.0,
    )
    assert len(punct_lines) == 2
    assert punct_lines[0][2] == "要是玩了"
    assert punct_lines[1][2] == "《生化危机》"

    fake_align_en = types.SimpleNamespace(
        items=[
            types.SimpleNamespace(text="I", start_time=0.10, end_time=0.20),
            types.SimpleNamespace(text="don't", start_time=0.20, end_time=0.45),
            types.SimpleNamespace(text="know", start_time=0.45, end_time=0.70),
        ]
    )
    en_aligned = _align_text_with_qwen_timestamps(
        "I don't know",
        fake_align_en,
        chunk_start=0.0,
        chunk_end=2.0,
        max_chars=4,
    )
    assert all(not ln[2].endswith("'") for ln in en_aligned)
    assert "don't" in " ".join(ln[2] for ln in en_aligned)

    # 3b2. 标点优先断句：ForcedAligner 词中抖动停顿绝不得把句末 1~2 字（如 了、怖、鼠啊、塞）单独切开
    fake_align_jitter = types.SimpleNamespace(
        items=[
            types.SimpleNamespace(text="我", start_time=0.10, end_time=0.20),
            types.SimpleNamespace(text="看", start_time=0.20, end_time=0.30),
            types.SimpleNamespace(text="不", start_time=0.30, end_time=0.40),
            types.SimpleNamespace(text="下", start_time=0.40, end_time=0.50),
            types.SimpleNamespace(text="去", start_time=0.50, end_time=0.60),
            # 模拟 ForcedAligner 在句末“了”前出现 1.2s 抖动停顿
            types.SimpleNamespace(text="了", start_time=1.80, end_time=1.90),
            types.SimpleNamespace(text="救", start_time=1.95, end_time=2.05),
            types.SimpleNamespace(text="命", start_time=2.05, end_time=2.15),
            types.SimpleNamespace(text="啊", start_time=2.15, end_time=2.30),
        ]
    )
    jitter_lines = _align_text_with_qwen_timestamps(
        "我看不下去了，救命啊！",
        fake_align_jitter,
        chunk_start=10.0,
        chunk_end=15.0,
    )
    assert len(jitter_lines) == 1
    assert jitter_lines[0][2] == "我看不下去了，救命啊！"

    # 25 字无逗号完整句在 +4 容差内保留完整，不切出 3 字残尾“喘气儿。”
    long_txt = "他在之前在雪地里面打那个碎花裙的时候都没有大喘气儿。"
    fake_align_long = types.SimpleNamespace(
        items=[
            types.SimpleNamespace(text=ch, start_time=i * 0.15, end_time=(i + 1) * 0.15)
            for i, ch in enumerate(long_txt[:-1])
        ]
    )
    long_lines = _align_text_with_qwen_timestamps(
        long_txt,
        fake_align_long,
        chunk_start=0.0,
        chunk_end=6.0,
        max_chars=22,
    )
    assert len(long_lines) == 1
    assert long_lines[0][2] == long_txt

    # 3c. Qwen3 AudioEncoder 窗口注意力掩码热补丁幂等性校验
    from zhijiang_corpus.asr_backfill import _patch_qwen3_audio_encoder_attention_mask

    patched_ok = _patch_qwen3_audio_encoder_attention_mask()
    assert patched_ok is True
    assert _patch_qwen3_audio_encoder_attention_mask() is True
    from qwen_asr.core.transformers_backend.modeling_qwen3_asr import Qwen3ASRAudioEncoder

    assert getattr(Qwen3ASRAudioEncoder.forward, "_zhijiang_attn_mask_patched", False) is True

    # 4. 构造真实 16kHz 单声道 WAV 测试 LocalQwen3AsrEngine 端到端转录与领域纠错
    wav_file = tmp_path / "sample.wav"
    pcm = (np.clip(tone[: int(3.0 * sr)], -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    class _FakeQwenModel:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def transcribe(self, **kwargs):
            self.calls.append(kwargs)
            n = len(kwargs["audio"])
            return [
                types.SimpleNamespace(
                    language="Chinese",
                    text="欢迎佳然和奶麒麟来到之江直播间！",
                    time_stamps=None,
                )
                for _ in range(n)
            ]

    fake_qwen = _FakeQwenModel()
    qwen_engine = LocalQwen3AsrEngine(
        model_name="Qwen/Qwen3-ASR-1.7B",
        device="cpu",
        batch_size=2,
        chunk_length=30,
        _model_instance=fake_qwen,
    )
    items, elapsed = qwen_engine.transcribe_file(
        wav_file,
        initial_prompt=qwen_engine.build_prompt(up_name="嘉然", title="测试直播"),
        language="zh",
        up_name="嘉然",
        pub_date="2026-05-01",
    )
    assert elapsed >= 0.0
    assert len(items) == 1
    assert items[0].content == "欢迎嘉然和奶淇琳来到之江直播间！" or "嘉然" in items[0].content
    assert "奶淇琳" in items[0].content
    assert fake_qwen.calls and fake_qwen.calls[0]["language"] == ["Chinese"]

    # 4b. Qwen3 动态按成员热词 + 歌回自适应语种 + 加权均衡切句 + Context 复读拦截校验
    from zhijiang_corpus.asr_backfill import (
        _destretch_token_span,
        _weighted_text_len,
        pick_qwen3_language_for_title,
    )

    built_ctx = qwen_engine.build_prompt(up_name="贝拉", title="【直播回放】【突击】测试标题")
    assert "当前主播：" not in built_ctx
    assert "标题：" not in built_ctx
    assert "贝极星" in built_ctx
    assert "小海诺" not in built_ctx
    assert "心球仪" not in built_ctx
    assert "乃老师" in built_ctx and "诺宝" in built_ctx

    sinuo_ctx = qwen_engine.build_prompt(up_name="思诺", title="【直播回放】【2D】小诺影厅~")
    assert "诺宝" in sinuo_ctx and "小海螺" in sinuo_ctx and "小螺" in sinuo_ctx and "乃老师" in sinuo_ctx

    duo_ctx = qwen_engine.build_prompt(up_name="贝拉", title="【双播】和然比一起玩游戏")
    assert "贝极星" in duo_ctx and "嘉心糖" in duo_ctx

    grp_ctx = qwen_engine.build_prompt(up_name="贝拉", title="A-SOUL五周年团播")
    assert "小海诺" in grp_ctx and "嘉心糖" in grp_ctx

    assert pick_qwen3_language_for_title("【直播回放】周五杂谈", "") == "zh"
    assert pick_qwen3_language_for_title("【直播回放】春日歌回弹唱", "") is None
    assert pick_qwen3_language_for_title("【直播回放】周五晚间", "英语KTV翻唱") is None

    # 中英加权长度：英文短句不再按 22 个 ASCII 字符过早切碎
    en_line = "Hello everyone welcome to the live stream"
    assert _weighted_text_len(en_line) < 22.0
    en_pieces = _split_text_proportionally(0.0, 4.0, en_line, max_chars=22)
    assert len(en_pieces) == 1 and en_pieces[0][2] == en_line

    # ForcedAligner 首字在静音区被拉长到 8 秒时自动收紧去拉伸
    ds, de = _destretch_token_span([(0.0, 8.2), (8.2, 8.4), (8.4, 8.6)])
    assert ds >= 7.5 and de == pytest.approx(8.6, abs=0.05)

    assert _is_qwen3_context_echo(
        "嘉人、贝拉、乃琳、向晚、心宜、思诺、珈乐、A-SOUL、枝江、枝江娱乐、枝江大学、小心思、嘉心糖、顶碗人、贝极星、奶淇琳、小海诺、心球仪、小作文、二创计画；当前主播：贝拉；标题：【直播回放】",
        DEFAULT_ZHIJIANG_QWEN3_CONTEXT,
    ) is True
    assert _is_qwen3_context_echo("小心思、嘉心糖、顶碗人、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True
    assert _is_qwen3_context_echo("贝极星、奶淇琳、小海诺、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True
    assert _is_qwen3_context_echo("拉、乃琳、向晚、心宜、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True
    # 正常口语提到成员/粉丝名绝对不能误杀
    assert _is_qwen3_context_echo("欢迎嘉然和奶淇琳来到枝江直播间！", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False
    assert _is_qwen3_context_echo("嘉然、贝拉、乃琳都在！", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False
    assert _is_qwen3_context_echo("我是来自枝江娱乐的思诺格拉蒂斯哦。", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False
    assert _is_qwen3_context_echo("嘉心糖，这这这首。", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False
    assert _is_qwen3_context_echo("嘉然。", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False

    class _FakeEchoQwenModel:
        def transcribe(self, **kwargs):
            n = len(kwargs["audio"])
            return [
                types.SimpleNamespace(
                    language="Chinese",
                    text=(
                        "嘉然、贝拉、乃琳、向晚、心宜、思诺、珈乐、A-SOUL、"
                        "枝江、枝江娱乐、枝江大学、小心思、嘉心糖、顶碗人、"
                        "贝极星、奶淇琳、小海诺、心球仪、小作文、二创计划"
                    ),
                    time_stamps=None,
                )
                for _ in range(n)
            ]

    echo_engine = LocalQwen3AsrEngine(
        model_name="Qwen/Qwen3-ASR-1.7B",
        device="cpu",
        batch_size=2,
        chunk_length=30,
        _model_instance=_FakeEchoQwenModel(),
    )
    echo_items, _ = echo_engine.transcribe_file(
        wav_file,
        initial_prompt=echo_engine.build_prompt(up_name="乃琳", title="测试直播"),
        language="zh",
        up_name="乃琳",
        pub_date="2026-11-28",
    )
    assert echo_items == []

    # 4c. 长度排序动态分桶 + 显存安全预算 + 动态 max_new_tokens 校验
    max_items_12g, budget_12g = _resolve_qwen3_batch_budget(
        model_name="Qwen/Qwen3-ASR-1.7B", base_batch_size=6, vram_gb=11.9, device="cuda"
    )
    assert max_items_12g == 10
    assert budget_12g == 92.0
    # 0.6B 在 12GB 卡上可获得更宽松预算
    max_items_06b, budget_06b = _resolve_qwen3_batch_budget(
        model_name="Qwen/Qwen3-ASR-0.6B", base_batch_size=6, vram_gb=11.9, device="cuda"
    )
    assert max_items_06b > max_items_12g
    assert budget_06b > budget_12g
    # 显式 batch_size=1 严格保持单条
    assert _resolve_qwen3_batch_budget(
        model_name="Qwen/Qwen3-ASR-1.7B", base_batch_size=1, vram_gb=11.9, device="cuda"
    )[0] == 1

    # 混合 5 个 30s 长块 + 10 个 4s 短块：30s 块按 <=3 条拆批（<=90s<=92s），短块按 max_items=10 合并且不与长块混排
    mixed_chunks = (
        [(float(i * 40), float(i * 40 + 30), None) for i in range(5)]
        + [(float(300 + i * 6), float(300 + i * 6 + 4), None) for i in range(10)]
    )
    dyn_batches = _build_qwen3_dynamic_batches(
        mixed_chunks, max_batch_items=max_items_12g, max_padded_audio_sec=budget_12g
    )
    assert sum(len(b) for b in dyn_batches) == 15
    assert [len(b) for b in dyn_batches] == [3, 2, 10]
    # 每批 padded 音频总时长严格不超过安全预算
    for b in dyn_batches:
        max_d = max(ce - cs for cs, ce, _ in b)
        assert max_d * len(b) <= budget_12g

    # 动态 max_new_tokens：短块大幅收缩防幻觉拖死整批，长块保留足够余量且不超过上限
    assert _estimate_qwen3_max_new_tokens(3.0, ceiling=512) == 67
    assert _estimate_qwen3_max_new_tokens(10.0, ceiling=512) == 130
    assert _estimate_qwen3_max_new_tokens(30.0, ceiling=512) == 310
    assert _estimate_qwen3_max_new_tokens(30.0, ceiling=256) == 256

    class _RecordingTokensQwenModel:
        def __init__(self) -> None:
            self.max_new_tokens = 512
            self.seen_max_tokens: list[int] = []

        def transcribe(self, **kwargs):
            self.seen_max_tokens.append(self.max_new_tokens)
            return [
                types.SimpleNamespace(language="Chinese", text="短音频测试", time_stamps=None)
                for _ in kwargs["audio"]
            ]

    rec_model = _RecordingTokensQwenModel()
    rec_engine = LocalQwen3AsrEngine(
        model_name="Qwen/Qwen3-ASR-1.7B",
        device="cpu",
        batch_size=4,
        max_new_tokens=512,
        _model_instance=rec_model,
    )
    rec_engine.transcribe_file(wav_file, language="zh")
    assert rec_model.seen_max_tokens and rec_model.seen_max_tokens[0] < 100
    assert rec_model.max_new_tokens == 512  # 推理结束后恢复原值

    # 5. 多模式重推理筛选 + 端到端重录覆盖与 voiceprint_status 自动重置校验
    db_file = tmp_path / "retrans.db"
    db = CorpusDB(db_file)
    db.init_db()

    def _seed_part(
        bvid: str,
        pub_date: str,
        status: str,
        lan: str,
        text: str = "",
        src: str = "asr_whisper",
        vp_status: str = "",
    ) -> None:
        rows = (
            [
                SubtitleRow(
                    up_name="嘉然",
                    bvid=bvid,
                    page=1,
                    pub_date=pub_date,
                    start_sec=0.0,
                    end_sec=3.0,
                    content=text,
                    source=src,
                )
            ]
            if text
            else []
        )
        db.save_video_and_subtitles(
            VideoRecord(
                bvid=bvid,
                page=1,
                cid=100,
                up_name="嘉然",
                pub_date=pub_date,
                duration_sec=180,
                subtitle_status=status,
                subtitle_lan=lan,
                voiceprint_status=vp_status,
            ),
            rows,
        )
        if vp_status:
            with db.session() as conn:
                conn.execute(
                    "UPDATE videos SET voiceprint_status = ? WHERE bvid = ? AND page = 1",
                    (vp_status, bvid),
                )

    _seed_part("BV1NOSUB0001", "2026-01-01", "no_subtitle", "")
    _seed_part("BV1EMPTY0001", "2026-01-02", "asr_empty", "asr-v2-large-v3-turbo")
    _seed_part("BV1LEGAC0001", "2026-01-03", "ok", "asr-large-v3-turbo", "旧粗断句字幕", "asr_whisper", "ok")
    _seed_part("BV1WHISP0001", "2026-02-01", "ok", "asr-v2-large-v3-turbo", "旧Whisper精断句字幕", "asr_whisper", "ok")
    _seed_part("BV1QWEN30001", "2026-03-01", "ok", "asr-qwen3-1.7b", "修复前旧版Qwen3字幕", "asr_qwen3", "ok")
    _seed_part("BV1QWEN3V201", "2026-03-15", "ok", "asr-qwen3-v2-1.7b", "已升级Qwen3v2精修字幕", "asr_qwen3", "ok")
    _seed_part("BV1OFFIC0001", "2026-04-01", "ok", "ai-zh", "官方字幕不要误改", "bilibili_ai", "ok")

    target_lan = "asr-qwen3-v2-1.7b"
    assert [t["bvid"] for t in list_asr_targets(db, limit=20, retranscribe_mode="none")] == ["BV1NOSUB0001"]
    assert [t["bvid"] for t in list_asr_targets(db, limit=20, retranscribe_mode="legacy")] == ["BV1LEGAC0001"]
    assert sorted(
        t["bvid"]
        for t in list_asr_targets(db, limit=20, retranscribe_mode="whisper", target_subtitle_lan=target_lan)
    ) == ["BV1LEGAC0001", "BV1WHISP0001"]
    # asr_all 断点续跑自动选中旧版 Whisper + 修复前旧版 Qwen3 (asr-qwen3-1.7b)，跳过已升级的 v2 (BV1QWEN3V201)
    assert sorted(
        t["bvid"]
        for t in list_asr_targets(db, limit=20, retranscribe_mode="asr_all", target_subtitle_lan=target_lan)
    ) == ["BV1LEGAC0001", "BV1QWEN30001", "BV1WHISP0001"]
    assert sorted(
        t["bvid"]
        for t in list_asr_targets(
            db,
            limit=20,
            retranscribe_mode="asr_all",
            target_subtitle_lan=target_lan,
            include_asr_empty=True,
        )
    ) == ["BV1EMPTY0001", "BV1LEGAC0001", "BV1QWEN30001", "BV1WHISP0001"]
    assert sorted(
        t["bvid"]
        for t in list_asr_targets(
            db,
            limit=20,
            retranscribe_mode="asr_all",
            target_subtitle_lan=target_lan,
            include_ok_force=True,
        )
    ) == ["BV1LEGAC0001", "BV1QWEN30001", "BV1QWEN3V201", "BV1WHISP0001"]
    assert [
        t["bvid"]
        for t in list_asr_targets(
            db,
            limit=20,
            retranscribe_mode="whisper",
            target_subtitle_lan=target_lan,
            date_from="2026-02-01",
        )
    ] == ["BV1WHISP0001"]
    assert [
        t["bvid"]
        for t in list_asr_targets(
            db,
            limit=20,
            source_lan="asr-v2-*",
            target_subtitle_lan=target_lan,
        )
    ] == ["BV1WHISP0001"]

    # 校验 get_asr_progress 返回 Qwen3 v2 / 旧版 Qwen3 v1 与 Whisper 细粒度统计
    prog = get_asr_progress(db)
    assert prog["no_subtitle_parts"] == 1
    assert prog["asr_empty_parts"] == 1
    assert prog["qwen3_asr_done"] == 2
    assert prog["qwen3_v2_asr_done"] == 1
    assert prog["qwen3_v1_remaining"] == 1
    assert prog["whisper_asr_remaining"] == 2
    assert prog["asr_all_parts"] == 4
    assert len(prog["by_lan"]) == 4

    # 端到端重推理执行：Mock B 站下载与转码，把 BV1WHISP0001 从 Whisper 升级为 Qwen3
    import zhijiang_corpus.asr_backfill as asr_mod

    class _FakeBiliClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get_audio_stream_urls(self, bvid: str, cid: int):
            return ["https://example.invalid/audio.m4a"]

        def download_stream_file(self, urls, out_path: Path, bvid: str = ""):
            out_path.write_bytes(b"fake-m4a")
            return out_path

    def _fake_convert(inp: Path, out_wav: Path) -> Path:
        out_wav.write_bytes(wav_file.read_bytes())
        return out_wav

    monkeypatch.setattr(asr_mod, "BilibiliClient", _FakeBiliClient)
    monkeypatch.setattr(asr_mod, "convert_to_16k_wav", _fake_convert)

    cfg = load_config(db_path=db_file)
    summary = run_asr_backfill(
        db,
        cfg,
        bvid="BV1WHISP0001",
        retranscribe_mode="asr_all",
        engine="qwen3",
        model_name="1.7b",
        limit=10,
        workers=1,
        prefetch=1,
        engine_factory=lambda: LocalQwen3AsrEngine(
            model_name="Qwen/Qwen3-ASR-1.7B",
            device="cpu",
            _model_instance=_FakeQwenModel(),
        ),
    )
    assert summary.engine == "qwen3"
    assert summary.subtitle_lan == "asr-qwen3-v2-1.7b"
    assert summary.parts_ok == 1
    assert summary.parts_failed == 0

    upgraded = db.get_video("BV1WHISP0001", 1)
    assert upgraded is not None
    assert upgraded["subtitle_lan"] == "asr-qwen3-v2-1.7b"
    # 重推理覆盖新字幕后，voiceprint_status 必须自动清零以便重跑声纹标注
    assert upgraded["voiceprint_status"] == ""
    with db.session() as conn:
        sub_rows = conn.execute(
            "SELECT content, source FROM subtitles WHERE bvid='BV1WHISP0001' AND page=1"
        ).fetchall()
    assert len(sub_rows) == 1
    assert "奶淇琳" in sub_rows[0]["content"]
    assert sub_rows[0]["source"] == "asr_qwen3"

    # 断点续跑校验：不加 force 再次执行同一命令时应自动跳过已升级的 BV1WHISP0001
    summary_resume = run_asr_backfill(
        db,
        cfg,
        bvid="BV1WHISP0001",
        retranscribe_mode="asr_all",
        engine="qwen3",
        model_name="1.7b",
        limit=10,
        engine_factory=lambda: LocalQwen3AsrEngine(
            model_name="Qwen/Qwen3-ASR-1.7B",
            device="cpu",
            _model_instance=_FakeQwenModel(),
        ),
    )
    assert summary_resume.candidates == 0

    # 校验搜索接口正确返回 ASR 标识（新 ASR / 旧 ASR / 非 ASR）及对应提示文案
    svc = SearchService(db)
    res_all = svc.search(SearchQuery(q="", limit=20))
    by_bv = {it["bvid"]: it for it in res_all["items"]}
    assert by_bv["BV1OFFIC0001"]["is_asr"] is False
    assert by_bv["BV1OFFIC0001"]["asr_tier"] == ""
    assert by_bv["BV1OFFIC0001"]["asr_notice"] == ""
    assert by_bv["BV1OFFIC0001"]["source_label"] == "源：B站官方AI字幕"

    assert by_bv["BV1LEGAC0001"]["is_asr"] is True
    assert by_bv["BV1LEGAC0001"]["asr_tier"] == "legacy"
    assert by_bv["BV1LEGAC0001"]["source_label"] == "源：旧ASR语音识别"
    assert "误差较大" in by_bv["BV1LEGAC0001"]["asr_notice"]

    # 修复前旧版 Qwen3 (asr-qwen3-1.7b) 必须返回 legacy_qwen3 强提醒
    assert by_bv["BV1QWEN30001"]["is_asr"] is True
    assert by_bv["BV1QWEN30001"]["asr_tier"] == "legacy_qwen3"
    assert by_bv["BV1QWEN30001"]["source_label"] == "源：旧版ASR（Qwen3待重录）"
    assert "修复前" in by_bv["BV1QWEN30001"]["asr_notice"]
    assert "重录升级" in by_bv["BV1QWEN30001"]["asr_notice"]

    # 已升级为 Qwen3 v2 (asr-qwen3-v2-1.7b) 返回 new 标识
    assert by_bv["BV1WHISP0001"]["is_asr"] is True
    assert by_bv["BV1WHISP0001"]["asr_tier"] == "new"
    assert by_bv["BV1WHISP0001"]["source_label"] == "源：本地ASR语音识别（Qwen3 v2）"
    assert "Qwen3 v2" in by_bv["BV1WHISP0001"]["asr_notice"]
    assert "官方字幕" in by_bv["BV1WHISP0001"]["asr_notice"]
    assert "自动语音识别" in by_bv["BV1WHISP0001"]["asr_notice"]


def test_hot_searches_recording_dedup_blocklist_and_nginx_backfill(tmp_path: Path) -> None:
    from zhijiang_corpus.metrics import SiteMetricsDB, normalize_hot_search_term

    # 1. 词条清洗与防垃圾词/屏蔽词校验
    assert normalize_hot_search_term("  小作文  ") == ("小作文", "小作文")
    assert normalize_hot_search_term("A-SOUL") == ("a-soul", "A-SOUL")
    assert normalize_hot_search_term("123456") is None
    assert normalize_hot_search_term("...") is None
    assert normalize_hot_search_term("a") is None
    assert normalize_hot_search_term("https://example.com") is None
    assert normalize_hot_search_term("BV15g1xzhERi") is None
    assert normalize_hot_search_term("这是一个故意超过十六个字的超长无意义句子测试") is None
    assert normalize_hot_search_term("违禁测试词", blocklist=["违禁"]) is None

    # 2. SiteMetricsDB 热搜记录、同访客当日去重、大小写归并、周期查询与屏蔽词过滤
    mdb = SiteMetricsDB(tmp_path / "hot_metrics.db")
    ua1 = "Mozilla/5.0 Chrome/120.0"
    ua2 = "Mozilla/5.0 Safari/605.1"

    # 命中数为 0 或爬虫绝不记录
    assert mdb.record_search("小作文", "198.51.100.1", ua1, hit_count=0) is False
    assert mdb.record_search("小作文", "198.51.100.1", "Googlebot/2.1", hit_count=10) is False

    # 同一访客同日重复搜同一词仅计 1 次
    assert mdb.record_search("小作文", "198.51.100.1", ua1, hit_count=12) is True
    assert mdb.record_search("小作文", "198.51.100.1", ua1, hit_count=12) is False
    # 不同访客搜同一词累加
    assert mdb.record_search("小作文", "198.51.100.2", ua2, hit_count=12) is True
    # 大小写归并
    assert mdb.record_search("A-SOUL", "198.51.100.1", ua1, hit_count=5) is True
    assert mdb.record_search("a-soul", "198.51.100.2", ua2, hit_count=5) is True
    # 历史旧日期词条（仅在总榜出现，不出现在今日/近7天）
    assert mdb.record_search("传说的世界", "198.51.100.3", ua1, hit_count=8, search_date="2025-01-01") is True

    res_today = mdb.get_hot_searches(period="today", limit=10)
    assert [it["keyword"] for it in res_today["items"]] == ["小作文", "a-soul"] or {
        it["keyword"] for it in res_today["items"]
    } == {"小作文", "a-soul"}
    assert all(it["count"] == 2 for it in res_today["items"])

    res_all = mdb.get_hot_searches(period="all", limit=10)
    assert len(res_all["items"]) == 3
    assert any(it["keyword"] == "传说的世界" for it in res_all["items"])
    # 屏蔽词生效
    res_blocked = mdb.get_hot_searches(period="all", limit=10, blocklist=["小作文"])
    assert all(it["keyword"] != "小作文" for it in res_blocked["items"])

    # 3. Nginx 日志回灌热搜（含 URL 编码中文、忽略翻页 offset>0、有效词回调过滤与幂等性）
    ng_dir = tmp_path / "nginx_hot"
    ng_dir.mkdir()
    (ng_dir / "access.log").write_text(
        '198.51.100.10 - - [26/Nov/2026:12:00:00 +0000] "GET /api/v1/search?q=%E5%98%89%E5%BF%83%E7%B3%96&limit=20&offset=0 HTTP/2.0" 200 1024 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.10 - - [26/Nov/2026:12:01:00 +0000] "GET /api/v1/search?q=%E5%98%89%E5%BF%83%E7%B3%96&limit=20&offset=20 HTTP/2.0" 200 1024 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.11 - - [26/Nov/2026:12:05:00 +0000] "GET /api/v1/search?q=%E5%98%89%E5%BF%83%E7%B3%96 HTTP/2.0" 200 1024 "-" "Mozilla/5.0 Safari/605"\n'
        '198.51.100.12 - - [26/Nov/2026:12:06:00 +0000] "GET /api/v1/search?q=%E4%B8%8D%E5%AD%98%E5%9C%A8%E8%AF%8D HTTP/2.0" 200 512 "-" "Mozilla/5.0 Chrome/120"\n'
        '198.51.100.13 - - [26/Nov/2026:12:07:00 +0000] "GET /api/v1/search?q=%E5%98%89%E5%BF%83%E7%B3%96 HTTP/2.0" 200 1024 "-" "Googlebot/2.1"\n',
        encoding="utf-8",
    )
    mdb_ng = SiteMetricsDB(tmp_path / "ng_hot_metrics.db")
    bf1 = mdb_ng.import_nginx_access_logs(
        log_dir=ng_dir,
        search_hit_checker=lambda term: 50 if term == "嘉心糖" else 0,
    )
    assert bf1["hot_terms_imported"] == 1
    hot_ng = mdb_ng.get_hot_searches(period="all", limit=10)["items"]
    assert len(hot_ng) == 1
    assert hot_ng[0]["keyword"] == "嘉心糖"
    assert hot_ng[0]["count"] == 2
    # 重复回灌幂等不翻倍
    mdb_ng.import_nginx_access_logs(
        log_dir=ng_dir,
        search_hit_checker=lambda term: 50 if term == "嘉心糖" else 0,
    )
    hot_ng2 = mdb_ng.get_hot_searches(period="all", limit=10)["items"]
    assert hot_ng2[0]["count"] == 2

    # 4. 公网静默记录 + 隐藏公网热搜 + 本地管理后台私密查看热搜
    db_file = tmp_path / "hot_api.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)
    pub_app = create_app(db_path=db_file, enable_admin=False)
    client = TestClient(pub_app)

    h1 = {"User-Agent": "Mozilla/5.0 Chrome/120", "X-Forwarded-For": "203.0.113.1"}
    h2 = {"User-Agent": "Mozilla/5.0 Firefox/121", "X-Forwarded-For": "203.0.113.2"}
    assert client.get("/", headers=h1).status_code == 200
    assert client.get("/api/v1/search", params={"q": "小作文"}, headers=h1).status_code == 200
    assert client.get("/api/v1/search", params={"q": "小作文", "offset": 20}, headers=h1).status_code == 200
    assert client.get("/api/v1/search", params={"q": "小作文"}, headers=h2).status_code == 200
    assert client.get("/api/v1/search", params={"q": "绝对搜不到的外星词"}, headers=h1).status_code == 200

    # 公网不暴露热搜接口，/stats 也不返回热搜词
    assert client.get("/api/v1/hot-searches").status_code == 404
    assert client.get("/api/v1/admin/cloud/hot-searches").status_code == 404
    st = client.get("/api/v1/stats").json()
    assert "hot_searches" not in st
    # 3 次 offset=0 检索（2 次小作文 + 1 次无命中外星词），offset=20 翻页不计入总检索次数
    assert st["visitors"]["total_searches"] == 3
    assert st["visitors"]["today_searches"] == 3

    # 本地管理后台可私密查看热搜榜
    loc_app = create_app(db_path=db_file, enable_admin=True)
    loc_client = TestClient(loc_app)
    hot_resp = loc_client.get(
        "/api/v1/admin/cloud/hot-searches",
        params={"source": "local", "period": "7d", "limit": 10},
    )
    assert hot_resp.status_code == 200
    hot_data = hot_resp.json()
    assert hot_data["period"] == "7d"
    assert hot_data["source"] == "local"
    assert len(hot_data["items"]) == 1
    assert hot_data["items"][0]["keyword"] == "小作文"
    assert hot_data["items"][0]["count"] == 2
    assert hot_data["items"][0]["badge"] == "热"

    # 5. 验证 limit=50 与 limit=0（展示全部）不被 30 条上限截断
    mdb_many = SiteMetricsDB(tmp_path / "many_hot.db")
    for idx in range(55):
        mdb_many.record_search(
            f"热词测试{idx:02d}",
            f"203.0.113.{idx + 1}",
            "Mozilla/5.0 Chrome/120",
            hit_count=5,
            blocklist=[],
        )
    res_50 = mdb_many.get_hot_searches(period="all", limit=50, blocklist=[])
    assert len(res_50["items"]) == 50
    assert res_50["total_terms"] == 55
    res_all = mdb_many.get_hot_searches(period="all", limit=0, blocklist=[])
    assert len(res_all["items"]) == 55
    assert res_all["total_terms"] == 55
    assert (
        loc_client.get(
            "/api/v1/admin/cloud/hot-searches",
            params={"source": "local", "period": "all", "limit": 0},
        ).status_code
        == 200
    )


def test_manual_bvid_ingest_preview_and_admin_api(tmp_path: Path, monkeypatch) -> None:
    import time as _time
    from fastapi.testclient import TestClient
    from zhijiang_corpus.ingest import parse_bvid_inputs, preview_bvid_info

    # 1. URL / 混合分隔符 BV 提取与去重
    parsed = parse_bvid_inputs(
        [
            "https://www.bilibili.com/video/bv1Ab411c7mD/?p=2&t=30",
            "BV1Ab411c7mD, BV1Xy411z9kQ，https://www.bilibili.com/video/BV1MN411p7rS/",
            "无效文本",
        ]
    )
    assert parsed == ["BV1Ab411c7mD", "BV1Xy411z9kQ", "BV1MN411p7rS"]

    db_file = tmp_path / "bvid_manual.db"
    db = CorpusDB(db_file)
    db.init_db()
    cfg = load_config(db_path=db_file)

    class FakeThirdPartyBili:
        has_sessdata = True

        def __init__(self, *args, **kwargs):
            pass

        def close(self) -> None:
            pass

        def get_video_info(self, bvid: str) -> VideoInfo:
            return VideoInfo(
                bvid=bvid,
                aid=778899,
                title="【第三方补档】2021年08月15日 A-SOUL 晚间团播回放",
                desc="热心粉丝补档",
                up_uid=99999999,
                raw_up_name="枝江录播搬运组",
                pub_ts=1735689600,
                pub_date="2025-01-01",
                duration_sec=3600,
                pages=[
                    VideoPageInfo(page=1, cid=5001, part_title="P1 正片", duration_sec=3000),
                    VideoPageInfo(page=2, cid=5002, part_title="P2 无字幕花絮", duration_sec=600),
                ],
            )

        def list_subtitle_tracks(self, bvid: str, cid: int) -> list[SubtitleTrack]:
            if cid == 5001:
                return [SubtitleTrack(lan="ai-zh", lan_doc="中文（自动生成）", subtitle_url="https://mock/sub", ai_type=1)]
            return []

        @staticmethod
        def pick_subtitle_track(tracks, prefer_lans=()):
            return tracks[0] if tracks else None

        def fetch_subtitle_json(self, url: str) -> dict:
            return {
                "body": [
                    {"from": 10.0, "to": 14.0, "content": "欢迎来到今晚的枝江团播特别场！"},
                    {"from": 15.0, "to": 19.0, "content": "小作文环节开始啦。"},
                ]
            }

    fake = FakeThirdPartyBili()

    # 2. 预检接口：识别为第三方上传、提取标题日期、检测在库状态
    prev = preview_bvid_info(db, cfg, "https://www.bilibili.com/video/BV1Ab411c7mD/?p=1", client=fake)  # type: ignore[arg-type]
    assert prev["bvid"] == "BV1Ab411c7mD"
    assert prev["is_official_member"] is False
    assert prev["suggested_up_name"] == "A-SOUL"
    assert prev["pub_date"] == "2025-01-01"
    assert prev["inferred_stream_date"] == "2021-08-15"
    assert prev["page_count"] == 2
    assert prev["existing_parts"] == 0

    # 3. 通过 ingest_bvids 指定直播间/日期/锁定场景/分P入库
    summary = ingest_bvids(
        db,
        cfg,
        ["https://www.bilibili.com/video/BV1Ab411c7mD/"],
        up_name_override="未区分直播间",
        pub_date_override="2021-08-15",
        scene_type_override="group",
        pages_filter=[1, 2],
        client=fake,  # type: ignore[arg-type]
    )
    assert summary.parts_ok == 1
    assert summary.parts_no_subtitle == 1
    assert summary.lines_inserted == 2
    assert summary.ingested_bvids == ["BV1Ab411c7mD"]
    assert summary.no_subtitle_bvids == ["BV1Ab411c7mD"]

    v1 = db.get_video("BV1Ab411c7mD", 1)
    assert v1 is not None
    assert v1["up_name"] == "A-SOUL"
    assert v1["pub_date"] == "2021-08-15"
    assert v1["scene_type"] == "group"
    assert v1["scene_locked"] == 1
    v2 = db.get_video("BV1Ab411c7mD", 2)
    assert v2 is not None
    assert v2["subtitle_status"] == "no_subtitle"
    assert v2["scene_type"] == "group"

    # A-SOUL 第三方场次在任意成员直播间下都能搜到
    svc = SearchService(db)
    sr = svc.search(SearchQuery(q="团播特别场", up_names=["嘉然"]))
    assert sr["pagination"]["total"] == 1
    assert sr["items"][0]["bvid"] == "BV1Ab411c7mD"
    assert sr["items"][0]["pub_date"] == "2021-08-15"

    # 4. 本地管理后台 API：预检 + 参数校验 + 启动指定 BV 抓取
    monkeypatch.setattr("zhijiang_corpus.ingest.BilibiliClient", FakeThirdPartyBili)
    admin_app = create_app(db_path=db_file, enable_admin=True)
    client = TestClient(admin_app)

    r_prev = client.get("/api/v1/admin/ingest/preview-bvid", params={"bvid": "BV1Ab411c7mD"})
    assert r_prev.status_code == 200
    assert r_prev.json()["existing_parts"] == 2

    # 无效 BV / 无效日期应直接返回 400
    assert client.post("/api/v1/admin/ingest/start", json={"bvids": ["not_a_bv"]}).status_code == 400
    assert (
        client.post(
            "/api/v1/admin/ingest/start",
            json={"bvids": ["BV1Xy411z9kQ"], "pub_date_override": "2025/01/01"},
        ).status_code
        == 400
    )

    r_start = client.post(
        "/api/v1/admin/ingest/start",
        json={
            "target": "bvid",
            "bvids": ["https://www.bilibili.com/video/BV1Xy411z9kQ/?p=1"],
            "up_name_override": "嘉然",
            "pages": [1],
            "pub_date_override": "2024-06-01",
            "scene_type_override": "solo",
        },
    )
    assert r_start.status_code == 200
    assert r_start.json()["bvids"] == ["BV1Xy411z9kQ"]

    for _ in range(50):
        st = client.get("/api/v1/admin/ingest/status").json()
        if not st["running"]:
            break
        _time.sleep(0.05)

    assert st["running"] is False
    assert st["last_bvids"] == ["BV1Xy411z9kQ"]
    v_new = db.get_video("BV1Xy411z9kQ", 1)
    assert v_new is not None
    assert v_new["up_name"] == "嘉然"
    assert v_new["pub_date"] == "2024-06-01"
    assert v_new["scene_type"] == "solo"
    assert v_new["scene_locked"] == 1
    assert db.get_video("BV1Xy411z9kQ", 2) is None


def test_replace_video_source_redirect_sync_and_restore(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_path = tmp_path / "local_rep.db"
    cloud_path = tmp_path / "cloud_rep.db"
    local_db = CorpusDB(local_path)
    cloud_db = CorpusDB(cloud_path)
    local_db.init_db()
    cloud_db.init_db()

    # 1. 初始状态：旧场次已入库并同步到云端（嘉然 2023-05-20 锁定 solo）
    old_vid = VideoRecord(
        bvid="BV1OLD000001",
        page=1,
        up_name="嘉然",
        title="【直播回放】2023年5月20日 嘉然晚间杂谈",
        pub_date="2023-05-20",
        subtitle_lan="ai-zh",
        subtitle_status="ok",
        scene_type="solo",
        scene_confidence=1.0,
        scene_locked=1,
    )
    old_rows = [
        SubtitleRow(
            up_name="嘉然",
            bvid="BV1OLD000001",
            page=1,
            pub_date="2023-05-20",
            start_sec=10.0,
            end_sec=14.0,
            content="旧源测试台词：今天晚上特别开心呀",
            scene_type="solo",
        )
    ]
    local_db.save_video_and_subtitles(old_vid, old_rows, replace_existing=True)
    cloud_db.save_video_and_subtitles(old_vid, old_rows, replace_existing=True)

    # 2. 新换的第三方补档 BV 入库（上传日期较晚且归属第三方）
    new_vid = VideoRecord(
        bvid="BV1NEW000002",
        page=1,
        up_name="A-SOUL",
        title="【补档】2023.5.20 嘉然录播",
        pub_date="2025-11-01",
        subtitle_lan="ai-zh",
        subtitle_status="ok",
        scene_type="unknown",
    )
    new_rows = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1NEW000002",
            page=1,
            pub_date="2025-11-01",
            start_sec=12.0,
            end_sec=16.0,
            content="新源测试台词：今天晚上特别开心呀",
            scene_type="unknown",
        )
    ]
    local_db.save_video_and_subtitles(new_vid, new_rows, replace_existing=True)

    # 3. 通过 Admin API 隐藏旧场次并换源重定向至新 BV
    app = create_app(db_path=local_path, enable_admin=True)
    client = TestClient(app)

    # 目标不存在时应报 400
    assert (
        client.post(
            "/api/v1/admin/videos/BV1OLD000001/replace",
            json={"target_bvid": "BV1MISSING999"},
        ).status_code
        == 400
    )

    r_rep = client.post(
        "/api/v1/admin/videos/BV1OLD000001/replace",
        json={
            "target_bvid": "https://www.bilibili.com/video/BV1NEW000002/",
            "inherit_meta": True,
            "reason": "官方原回放已隐藏",
        },
    )
    assert r_rep.status_code == 200
    rep_data = r_rep.json()
    assert rep_data["hidden_parts"] == 1
    assert rep_data["updated_target_parts"] == 1

    # 旧场次被隐藏，新场次继承原直播间/日期/锁定场景
    v_old = local_db.get_video("BV1OLD000001", 1)
    v_new = local_db.get_video("BV1NEW000002", 1)
    assert v_old is not None and v_old["is_visible"] == 0
    assert v_new is not None and v_new["is_visible"] == 1
    assert v_new["up_name"] == "嘉然"
    assert v_new["pub_date"] == "2023-05-20"
    assert v_new["scene_type"] == "solo"
    assert v_new["scene_locked"] == 1

    # 常规检索不重复，只命中新源
    sr_kw = client.get("/api/v1/search", params={"q": "特别开心"}).json()
    assert sr_kw["pagination"]["total"] == 1
    assert sr_kw["items"][0]["bvid"] == "BV1NEW000002"
    assert sr_kw["items"][0]["up_name"] == "嘉然"
    assert sr_kw["items"][0]["pub_date"] == "2023-05-20"

    # 按旧 BV 检索与上下文读取自动重定向到新 BV
    sr_old = client.get("/api/v1/search", params={"bvid": "BV1OLD000001"}).json()
    assert sr_old["pagination"]["total"] == 1
    assert sr_old["items"][0]["bvid"] == "BV1NEW000002"
    assert sr_old["redirected_from"]["source_bvid"] == "BV1OLD000001"
    assert sr_old["redirected_from"]["target_bvid"] == "BV1NEW000002"

    ctx_old = client.get("/api/v1/videos/BV1OLD000001/subtitles", params={"page": 1}).json()
    assert ctx_old["video"]["bvid"] == "BV1NEW000002"
    assert ctx_old["redirected_from"]["target_bvid"] == "BV1NEW000002"
    assert ctx_old["count"] == 1

    # 管理后台接口可查看已隐藏/已换源列表及映射清单
    adm_vids = client.get("/api/v1/admin/videos", params={"include_hidden": "true"}).json()
    by_bv = {x["bvid"]: x for x in adm_vids["items"]}
    assert by_bv["BV1OLD000001"]["replaced_by"]["bvid"] == "BV1NEW000002"
    assert by_bv["BV1NEW000002"]["replaces"][0]["bvid"] == "BV1OLD000001"

    reps = client.get("/api/v1/admin/replacements").json()["items"]
    assert len(reps) == 1
    assert reps[0]["source_bvid"] == "BV1OLD000001"
    assert reps[0]["target_bvid"] == "BV1NEW000002"

    # 4. 增量同步到云端后，云端同样隐藏旧场次并自动重定向至新场次
    delta_file = tmp_path / "rep_delta.json.gz"
    exp = export_delta(local_db, build_manifest(cloud_db), delta_file)
    assert exp["parts_changed"] == 2
    apply_delta(cloud_db, delta_file)

    cloud_svc = SearchService(cloud_db)
    cloud_kw = cloud_svc.search(SearchQuery(q="特别开心"))
    assert cloud_kw["pagination"]["total"] == 1
    assert cloud_kw["items"][0]["bvid"] == "BV1NEW000002"
    cloud_old = cloud_svc.search(SearchQuery(bvid="BV1OLD000001"))
    assert cloud_old["pagination"]["total"] == 1
    assert cloud_old["items"][0]["bvid"] == "BV1NEW000002"

    # 5. 取消换源并恢复旧场次可见性
    r_unrep = client.delete("/api/v1/admin/videos/BV1OLD000001/replace")
    assert r_unrep.status_code == 200
    assert local_db.get_video("BV1OLD000001", 1)["is_visible"] == 1
    assert client.get("/api/v1/admin/replacements").json()["items"] == []


def test_upgrade_asr_with_official_subtitles_and_sync(tmp_path: Path) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.ingest import (
        get_official_subtitle_upgrade_stats,
        upgrade_asr_with_official_subtitles,
    )
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_path = tmp_path / "local_off.db"
    cloud_path = tmp_path / "cloud_off.db"
    cfg = load_config(db_path=local_path)
    local_db = CorpusDB(local_path)
    cloud_db = CorpusDB(cloud_path)
    local_db.init_db()
    cloud_db.init_db()

    # 1) 已有 ASR 字幕 + 人工锁定双播 + 已跑声纹 + 归档元数据（待被官方 ai-zh 覆盖）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1ASR000001",
            page=1,
            cid=1001,
            up_uid=672328094,
            up_name="嘉然",
            raw_up_name="二创计画",
            title="【直播回放】双人联动测试回 2026年12月08日",
            part_title="P1",
            pub_date="2026-12-08",
            duration_sec=3600,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            scene_type="duo",
            scene_confidence=1.0,
            scene_reason="manual_locked",
            scene_locked=1,
            voiceprint_status="ok",
            is_visible=1,
            extra_meta={"archive_source": "erchuang_missing"},
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1ASR000001",
                page=1,
                pub_date="2026-12-08",
                start_sec=10.0,
                end_sec=13.0,
                content="烂掉的ASR错别字幻觉字幕",
                scene_type="duo",
                speaker_name="嘉然",
                speaker_conf=0.95,
                source="asr_qwen3",
            )
        ],
    )
    with local_db.session() as conn:
        conn.execute(
            "UPDATE videos SET voiceprint_status = 'ok' WHERE bvid = 'BV1ASR000001' AND page = 1"
        )

    # 2) 此前无字幕分 P（cid=0，验证自动反查 view 接口补全 cid + 自动场景初筛）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1NOSUB0002",
            page=1,
            cid=0,
            up_uid=672353429,
            up_name="贝拉",
            raw_up_name="贝拉kira",
            title="【直播回放】贝拉单播练舞杂谈 2026年12月07日",
            part_title="P1",
            pub_date="2026-12-07",
            duration_sec=2400,
            subtitle_lan="",
            subtitle_status="no_subtitle",
            scene_type="unknown",
        ),
        [],
    )

    # 3) 此前 asr_empty，B站返回了空内容字幕轨（不得误覆盖）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1EMPTY0003",
            page=1,
            cid=3003,
            up_name="乃琳",
            title="【直播回放】纯音乐测试",
            pub_date="2026-12-06",
            duration_sec=600,
            subtitle_lan="asr-large-v3-turbo",
            subtitle_status="asr_empty",
        ),
        [],
    )

    # 4) 此前 ASR 补录，但 B 站至今仍无官方字幕（必须保留原 ASR 字幕）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1STILL0004",
            page=1,
            cid=4004,
            up_name="向晚",
            title="【直播回放】仍无官方字幕测试",
            pub_date="2026-12-05",
            duration_sec=1800,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="向晚",
                bvid="BV1STILL0004",
                page=1,
                pub_date="2026-12-05",
                start_sec=5.0,
                end_sec=8.0,
                content="保留的ASR字幕不能丢",
                source="asr_qwen3",
            )
        ],
    )

    # 5) 原本就是官方 ai-zh 字幕（不应被纳入扫描）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFCL0005",
            page=1,
            cid=5005,
            up_name="心宜",
            title="【直播回放】原本就是官方字幕",
            pub_date="2026-12-09",
            duration_sec=1800,
            subtitle_lan="ai-zh",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="心宜",
                bvid="BV1OFFCL0005",
                page=1,
                pub_date="2026-12-09",
                start_sec=1.0,
                end_sec=4.0,
                content="原官方字幕",
                source="bilibili_ai",
            )
        ],
    )

    # 6) 已软隐藏的 ASR 分 P（默认不包含）
    local_db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1HIDDN0006",
            page=1,
            cid=6006,
            up_name="思诺",
            title="【直播回放】已隐藏ASR",
            pub_date="2026-12-04",
            duration_sec=1200,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            is_visible=0,
        ),
        [
            SubtitleRow(
                up_name="思诺",
                bvid="BV1HIDDN0006",
                page=1,
                pub_date="2026-12-04",
                start_sec=1.0,
                end_sec=3.0,
                content="隐藏分P旧ASR",
                is_visible=0,
                source="asr_qwen3",
            )
        ],
    )

    # 先同步初始状态到云端，验证后续覆盖可热同步上云
    init_delta = tmp_path / "init_off.json.gz"
    export_delta(local_db, build_manifest(cloud_db), init_delta)
    apply_delta(cloud_db, init_delta)

    stats = get_official_subtitle_upgrade_stats(local_db)
    assert stats["total_candidates"] == 4
    assert stats["asr_ok_parts"] == 2
    assert stats["no_subtitle_parts"] == 1
    assert stats["asr_empty_parts"] == 1

    class FakeUpgradeClient:
        has_sessdata = True

        def __init__(self) -> None:
            self.queried_bvids: List[str] = []

        def get_video_info(self, bvid: str) -> VideoInfo:
            assert bvid == "BV1NOSUB0002"
            return VideoInfo(
                bvid=bvid,
                aid=2222,
                title="【直播回放】贝拉单播练舞杂谈 2026年12月07日",
                desc="",
                up_uid=672353429,
                raw_up_name="贝拉kira",
                pub_ts=1796600000,
                pub_date="2026-12-07",
                duration_sec=2400,
                pages=[VideoPageInfo(page=1, cid=2002, part_title="P1", duration_sec=2400)],
            )

        def list_subtitle_tracks(self, bvid: str, cid: int) -> List[SubtitleTrack]:
            self.queried_bvids.append(bvid)
            if bvid == "BV1ASR000001" and cid == 1001:
                return [
                    SubtitleTrack(
                        lan="ai-zh",
                        lan_doc="中文（自动生成）",
                        subtitle_url="https://example.com/asr1_official.json",
                        ai_type=1,
                    )
                ]
            if bvid == "BV1NOSUB0002" and cid == 2002:
                return [
                    SubtitleTrack(
                        lan="zh-CN",
                        lan_doc="中文（中国）",
                        subtitle_url="https://example.com/nosub2_cc.json",
                        ai_type=0,
                    )
                ]
            if bvid == "BV1EMPTY0003" and cid == 3003:
                return [
                    SubtitleTrack(
                        lan="ai-zh",
                        lan_doc="中文（自动生成）",
                        subtitle_url="https://example.com/empty3.json",
                        ai_type=1,
                    )
                ]
            return []

        @staticmethod
        def pick_subtitle_track(tracks: Any, prefer_lans: Any = None) -> Any:
            return tracks[0] if tracks else None

        def fetch_subtitle_json(self, subtitle_url: str) -> Dict[str, Any]:
            if "asr1_official" in subtitle_url:
                return {
                    "body": [
                        {"from": 10.0, "to": 14.0, "content": "哈喽大家好这是清晰的B站官方AI字幕"},
                        {"from": 15.0, "to": 18.5, "content": "嘉心糖们晚上好呀！"},
                    ]
                }
            if "nosub2_cc" in subtitle_url:
                return {
                    "body": [
                        {"from": 20.0, "to": 24.0, "content": "大家好我是贝拉今天一个人练舞聊天"},
                        {"from": 25.0, "to": 29.0, "content": "贝极星们晚上好呀今天来跳新舞"},
                        {"from": 30.0, "to": 34.0, "content": "大家吃晚饭了吗待会儿我们继续杂谈"},
                    ]
                }
            return {"body": [{"from": 1.0, "to": 2.0, "content": "[音乐]"}]}

    # 无 Cookie 时必须直接拒绝，不静默误判无字幕
    class NoCookieClient(FakeUpgradeClient):
        has_sessdata = False

    with pytest.raises(RuntimeError, match="SESSDATA"):
        upgrade_asr_with_official_subtitles(
            local_db, cfg, client=NoCookieClient(), verify_login=False  # type: ignore[arg-type]
        )

    # 先跑 Dry-Run：只检测不写库
    fake_dry = FakeUpgradeClient()
    dry_sum = upgrade_asr_with_official_subtitles(
        local_db,
        cfg,
        dry_run=True,
        client=fake_dry,  # type: ignore[arg-type]
        verify_login=False,
    )
    assert dry_sum.candidates == 4
    assert dry_sum.checked == 4
    assert dry_sum.found_official == 2
    assert dry_sum.upgraded_from_asr == 0
    assert dry_sum.filled_from_empty == 0
    assert dry_sum.empty_cleaned == 1
    assert dry_sum.still_no_subtitle == 1
    assert "BV1OFFCL0005" not in fake_dry.queried_bvids
    assert "BV1HIDDN0006" not in fake_dry.queried_bvids
    assert local_db.get_video("BV1ASR000001", 1)["subtitle_lan"] == "asr-qwen3-1.7b"

    # 正式执行覆盖
    fake_real = FakeUpgradeClient()
    real_sum = upgrade_asr_with_official_subtitles(
        local_db,
        cfg,
        dry_run=False,
        auto_tag_scenes=True,
        client=fake_real,  # type: ignore[arg-type]
        verify_login=False,
    )
    assert real_sum.candidates == 4
    assert real_sum.checked == 4
    assert real_sum.found_official == 2
    assert real_sum.upgraded_from_asr == 1
    assert real_sum.filled_from_empty == 1
    assert real_sum.empty_cleaned == 1
    assert real_sum.still_no_subtitle == 1
    assert real_sum.old_lines_replaced == 1
    assert real_sum.new_lines_inserted == 5
    assert real_sum.voiceprint_reset_parts == 1

    # 验证 BV1ASR000001：官方字幕完整覆盖 ASR、保留归档/场景元数据、重置声纹状态
    v1 = local_db.get_video("BV1ASR000001", 1)
    assert v1 is not None
    assert v1["subtitle_lan"] == "ai-zh"
    assert v1["subtitle_status"] == "ok"
    assert v1["line_count"] == 2
    assert v1["scene_type"] == "duo"
    assert v1["scene_locked"] == 1
    assert v1["up_name"] == "嘉然"
    assert v1["pub_date"] == "2026-12-08"
    assert v1["voiceprint_status"] == ""
    meta1 = json.loads(v1["extra_meta"])
    assert meta1["archive_source"] == "erchuang_missing"
    assert meta1["official_upgrade"]["from_lan"] == "asr-qwen3-1.7b"
    assert meta1["official_upgrade"]["to_lan"] == "ai-zh"

    svc = SearchService(local_db)
    assert svc.search(SearchQuery(q="错别字幻觉"))["pagination"]["total"] == 0
    r_new = svc.search(SearchQuery(q="清晰的B站官方AI字幕"))
    assert r_new["pagination"]["total"] == 1
    assert r_new["items"][0]["source"] == "bilibili_ai"

    # 验证 BV1NOSUB0002：自动补全 cid、写入 bilibili_cc、自动场景初筛
    v2 = local_db.get_video("BV1NOSUB0002", 1)
    assert v2 is not None
    assert v2["cid"] == 2002
    assert v2["subtitle_lan"] == "zh-CN"
    assert v2["subtitle_status"] == "ok"
    assert v2["line_count"] == 3
    assert v2["scene_type"] == "solo"

    # 验证 BV1EMPTY0003 与 BV1STILL0004 未被破坏
    assert local_db.get_video("BV1EMPTY0003", 1)["subtitle_status"] == "asr_empty"
    assert local_db.get_video("BV1STILL0004", 1)["subtitle_lan"] == "asr-qwen3-1.7b"
    assert svc.search(SearchQuery(q="保留的ASR字幕不能丢"))["pagination"]["total"] == 1

    # 验证增量同步上云能自动检测 subtitle_lan 变动并覆盖云端旧 ASR
    up_delta = tmp_path / "upgrade_delta.json.gz"
    exp = export_delta(local_db, build_manifest(cloud_db), up_delta)
    assert exp["parts_changed"] == 2
    apply_delta(cloud_db, up_delta)
    cloud_v1 = cloud_db.get_video("BV1ASR000001", 1)
    assert cloud_v1 is not None and cloud_v1["subtitle_lan"] == "ai-zh"
    assert cloud_v1["voiceprint_status"] == ""
    cloud_svc = SearchService(cloud_db)
    assert cloud_svc.search(SearchQuery(q="错别字幻觉"))["pagination"]["total"] == 0
    assert cloud_svc.search(SearchQuery(q="清晰的B站官方AI字幕"))["pagination"]["total"] == 1

    # 验证 Admin API 端点与公网隔离
    admin_client = TestClient(create_app(db_path=local_path, enable_admin=True))
    st_resp = admin_client.get("/api/v1/admin/official-subtitles/status")
    assert st_resp.status_code == 200
    st_json = st_resp.json()
    assert st_json["stats"]["total_candidates"] == 2
    assert st_json["stats"]["asr_ok_parts"] == 1
    assert st_json["job"]["running"] is False
    assert (
        admin_client.post(
            "/api/v1/admin/official-subtitles/start",
            json={"date_from": "bad-date"},
        ).status_code
        == 400
    )
    assert admin_client.post("/api/v1/admin/official-subtitles/stop").status_code == 200

    pub_client = TestClient(create_app(db_path=local_path, enable_admin=False))
    assert pub_client.get("/api/v1/admin/official-subtitles/status").status_code == 404


def test_admin_patch_single_subtitle_content_fts_and_delta(tmp_path: Path) -> None:
    """验证管理后台单条字幕修改：正文/时间戳更新、FTS5 即时同步、异常校验、云端增量同步与公网隔离."""
    from fastapi.testclient import TestClient

    from backend.app import create_app
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_path = tmp_path / "local_edit.db"
    cloud_path = tmp_path / "cloud_edit.db"
    db = CorpusDB(local_path)
    db.init_db()
    cloud_db = CorpusDB(cloud_path)
    cloud_db.init_db()

    rec = VideoRecord(
        bvid="BV1EDIT00001",
        page=1,
        up_name="嘉然",
        title="【直播回放】测试单句编辑",
        pub_date="2026-03-13",
        subtitle_lan="ai-zh",
        subtitle_status="ok",
        scene_type="solo",
    )
    subs = [
        SubtitleRow(
            up_name="嘉然",
            bvid="BV1EDIT00001",
            page=1,
            pub_date="2026-03-13",
            start_sec=100.0,
            end_sec=103.5,
            content="只有我知道这已经是大家骑手的句式了吗",
            scene_type="solo",
        ),
        SubtitleRow(
            up_name="嘉然",
            bvid="BV1EDIT00001",
            page=1,
            pub_date="2026-03-13",
            start_sec=105.0,
            end_sec=108.0,
            content="第二句正常字幕",
            scene_type="solo",
        ),
    ]
    db.save_video_and_subtitles(rec, subs)

    # 先把初始数据同步到云端
    init_patch = tmp_path / "init_delta.json.gz"
    export_delta(db, build_manifest(cloud_db), init_patch)
    apply_delta(cloud_db, init_patch)

    with db.session() as conn:
        rows = conn.execute(
            "SELECT id, content FROM subtitles WHERE bvid = 'BV1EDIT00001' ORDER BY start_sec ASC"
        ).fetchall()
    sub1_id = int(rows[0]["id"])
    sub2_id = int(rows[1]["id"])

    client = TestClient(create_app(db_path=local_path, enable_admin=True))

    # 1. 修改正文（含首尾空白与换行清洗）
    resp = client.patch(
        f"/api/v1/admin/subtitles/{sub1_id}",
        json={"content": "  只有我知道这已经是大家\n起手的句式了吗  "},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "ok"
    assert body["changed"] is True
    assert body["old_content"] == "只有我知道这已经是大家骑手的句式了吗"
    assert body["content"] == "只有我知道这已经是大家 起手的句式了吗"
    assert body["start_sec"] == 100.0
    assert body["end_sec"] == 103.5
    assert body["jump_url"] == "https://www.bilibili.com/video/BV1EDIT00001/?t=100"

    # FTS5 索引应立即同步：搜旧词“骑手”无结果，搜新词“起手”命中
    old_hit = client.get("/api/v1/search", params={"q": "骑手", "fuzzy": "false"}).json()
    assert old_hit["pagination"]["total"] == 0
    new_hit = client.get("/api/v1/search", params={"q": "起手", "fuzzy": "false"}).json()
    assert new_hit["pagination"]["total"] == 1
    assert new_hit["items"][0]["id"] == sub1_id

    # 2. 同时修正正文与起止时间
    resp_ts = client.patch(
        f"/api/v1/admin/subtitles/{sub1_id}",
        json={
            "content": "只有我知道这已经是大家起手的句式了吗",
            "start_sec": 101.25,
            "end_sec": 104.5,
        },
    )
    assert resp_ts.status_code == 200
    body_ts = resp_ts.json()
    assert body_ts["start_sec"] == 101.25
    assert body_ts["end_sec"] == 104.5
    assert body_ts["jump_url"] == "https://www.bilibili.com/video/BV1EDIT00001/?t=101"

    # 3. 异常参数校验：空正文 / 时间倒挂 / 唯一键冲突 / 不存在的 ID
    assert client.patch(f"/api/v1/admin/subtitles/{sub1_id}", json={"content": "   "}).status_code == 400
    assert (
        client.patch(
            f"/api/v1/admin/subtitles/{sub1_id}",
            json={"content": "测试", "start_sec": 120.0, "end_sec": 110.0},
        ).status_code
        == 400
    )
    assert (
        client.patch(
            f"/api/v1/admin/subtitles/{sub2_id}",
            json={
                "content": "只有我知道这已经是大家起手的句式了吗",
                "start_sec": 101.25,
                "end_sec": 104.5,
            },
        ).status_code
        == 400
    )
    assert client.patch("/api/v1/admin/subtitles/99999999", json={"content": "不存在"}).status_code == 404

    # 4. 云端增量同步应自动感知该分 P 的 updated_at 变化并将修改后的字幕推送上云
    edit_patch = tmp_path / "edit_delta.json.gz"
    exp = export_delta(db, build_manifest(cloud_db), edit_patch)
    assert exp["parts_changed"] == 1
    apply_delta(cloud_db, edit_patch)

    cloud_client = TestClient(create_app(db_path=cloud_path, enable_admin=False))
    assert cloud_client.get("/").status_code == 200
    cloud_old = cloud_client.get("/api/v1/search", params={"q": "骑手", "fuzzy": "false"}).json()
    assert cloud_old["pagination"]["total"] == 0
    cloud_new = cloud_client.get("/api/v1/search", params={"q": "起手", "fuzzy": "false"}).json()
    assert cloud_new["pagination"]["total"] == 1
    assert cloud_new["items"][0]["content"] == "只有我知道这已经是大家起手的句式了吗"

    # 5. 云端只读模式严禁暴露单句修改接口
    assert (
        cloud_client.patch(f"/api/v1/admin/subtitles/{sub1_id}", json={"content": "非法修改"}).status_code
        == 404
    )

    # 6. 调试台页面包含单句编辑入口
    debug_html = client.get("/debug").text
    assert "openSubtitleEdit(" in debug_html
    assert "openContextSubtitleEdit(" in debug_html


def test_voiceprint_auto_tags_unknown_solo_before_candidates(tmp_path: Path) -> None:
    """声纹前防呆：已有字幕但仍为 unknown 且未锁定的单播突击场次，应先自动标为 solo，防止走 5 人候选集串台."""
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.voiceprint import (
        active_candidates_for_video,
        auto_tag_unknown_before_voiceprint,
    )

    db_path = tmp_path / "vp_unknown_guard.db"
    db = CorpusDB(db_path)
    db.init_db()
    cfg = load_config(db_path=db_path)

    # 1. 未锁定的突击单播（scene_type=unknown）
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1VPUNKNOWN1",
            page=1,
            up_name="心宜",
            title="【直播回放】【突击】你好呀球～ 2026年12月17日17点场",
            pub_date="2026-12-17",
            duration_sec=3600,
            subtitle_lan="asr-qwen3-v2-1.7b",
            subtitle_status="ok",
            line_count=3,
            scene_type="unknown",
        ),
        [
            SubtitleRow("心宜", "BV1VPUNKNOWN1", 1, "2026-12-17", 1.0, 4.0, "球你好呀，今天突击播一会儿", "unknown"),
            SubtitleRow("心宜", "BV1VPUNKNOWN1", 1, "2026-12-17", 5.0, 8.0, "PVZ好玩啊，我一直在玩", "unknown"),
            SubtitleRow("心宜", "BV1VPUNKNOWN1", 1, "2026-12-17", 10.0, 13.0, "大家晚安拜拜", "unknown"),
        ],
    )
    # 2. 人工锁定 unknown 的场次不应被自动覆盖
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1VPUNKNOWN2",
            page=1,
            up_name="心宜",
            title="【直播回放】【突击】人工锁定测试",
            pub_date="2026-12-17",
            duration_sec=1200,
            subtitle_lan="asr-qwen3-v2-1.7b",
            subtitle_status="ok",
            line_count=1,
            scene_type="unknown",
            scene_locked=1,
        ),
        [
            SubtitleRow("心宜", "BV1VPUNKNOWN2", 1, "2026-12-17", 1.0, 4.0, "锁定测试", "unknown"),
        ],
    )

    logs: list[str] = []
    tagged = auto_tag_unknown_before_voiceprint(db, cfg, emit=logs.append)
    assert tagged == 1
    assert any("BV1VPUNKNOWN1 P1->solo" in m for m in logs)

    with db.session() as conn:
        v1 = conn.execute("SELECT scene_type FROM videos WHERE bvid='BV1VPUNKNOWN1'").fetchone()
        s1 = conn.execute("SELECT DISTINCT scene_type FROM subtitles WHERE bvid='BV1VPUNKNOWN1'").fetchall()
        v2 = conn.execute("SELECT scene_type FROM videos WHERE bvid='BV1VPUNKNOWN2'").fetchone()

    assert v1["scene_type"] == "solo"
    assert [r["scene_type"] for r in s1] == ["solo"]
    assert v2["scene_type"] == "unknown"

    # 标为 solo 后，候选人应严格锁定为 ["心宜"]
    cands = active_candidates_for_video(
        up_name="心宜",
        pub_date="2026-12-17",
        scene_type=v1["scene_type"],
        title="【直播回放】【突击】你好呀球～ 2026年12月17日17点场",
    )
    assert cands == ["心宜"]


def test_voiceprint_explicit_and_saved_candidates(tmp_path: Path) -> None:
    """显式候选成员与 extra_meta 持久化候选名单应优先于默认日期/标题推断，且未传 bvid 时应拒绝全局缩窄."""
    import pytest
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.voiceprint import (
        active_candidates_for_video,
        list_voiceprint_targets,
        parse_voiceprint_candidates,
        run_voiceprint_batch,
    )

    assert parse_voiceprint_candidates("贝拉, 乃琳+贝拉") == ["贝拉", "乃琳"]
    with pytest.raises(ValueError):
        parse_voiceprint_candidates("贝拉,不存在成员", strict=True)

    # 标题未带搭档名的双播，显式传入或 extra_meta 记忆后应精准缩窄为 2 人
    assert active_candidates_for_video(
        up_name="贝拉",
        pub_date="2026-12-18",
        scene_type="duo",
        title="【直播回放】【3D】和你好 2026年12月18日19点场",
        candidates=["贝拉", "乃琳"],
    ) == ["贝拉", "乃琳"]
    assert active_candidates_for_video(
        up_name="贝拉",
        pub_date="2026-12-18",
        scene_type="duo",
        title="【直播回放】【3D】和你好 2026年12月18日19点场",
        extra_meta='{"voiceprint_candidates": ["贝拉", "乃琳"]}',
    ) == ["贝拉", "乃琳"]

    db_path = tmp_path / "vp_cands.db"
    db = CorpusDB(db_path)
    db.init_db()
    cfg = load_config(db_path=db_path)
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1VPCAND0001",
            page=1,
            up_name="贝拉",
            title="【直播回放】【3D】和你好 2026年12月18日19点场",
            pub_date="2026-12-18",
            duration_sec=3600,
            subtitle_lan="fused-qwen3-ai-zh",
            subtitle_status="ok",
            line_count=1,
            scene_type="duo",
            extra_meta={"voiceprint_candidates": ["贝拉", "乃琳"]},
        ),
        [SubtitleRow("贝拉", "BV1VPCAND0001", 1, "2026-12-18", 1.0, 3.0, "大家好", "duo")],
    )
    targets = list_voiceprint_targets(db, bvids=["BV1VPCAND0001"], force=True)
    assert len(targets) == 1
    assert active_candidates_for_video(
        up_name=targets[0]["up_name"],
        pub_date=targets[0]["pub_date"],
        scene_type=targets[0]["scene_type"],
        title=targets[0]["title"],
        extra_meta=targets[0]["extra_meta"],
    ) == ["贝拉", "乃琳"]

    # 未指定 bvid 时禁止全局 candidates 覆盖
    with pytest.raises(ValueError):
        run_voiceprint_batch(db, cfg, candidates=["贝拉", "乃琳"])

    # list_videos 应透出已记忆的 voiceprint_candidates 与 voiceprint_status，供运维台弹窗预选
    vids = SearchService(db).list_videos(q="BV1VPCAND0001")
    assert vids["total"] == 1
    assert vids["items"][0]["voiceprint_candidates"] == ["贝拉", "乃琳"]
    assert "voiceprint_status" in vids["items"][0]

    # /debug 与 /api/v1/admin/voiceprint/start 参数校验
    from fastapi.testclient import TestClient

    from backend.app import create_app

    app = create_app(db_path=db_path, enable_admin=True)
    client = TestClient(app)
    resp_html = client.get("/debug")
    assert resp_html.status_code == 200
    assert 'id="vpRerunModal"' in resp_html.text
    assert 'id="vpConsoleCandidates"' in resp_html.text
    assert "openVpRerunModal(" in resp_html.text

    # 传 candidates 但未传 bvid 应返回 400
    r_bad = client.post(
        "/api/v1/admin/voiceprint/start",
        json={"scope": "all", "candidates": ["嘉然", "乃琳"], "force": True},
    )
    assert r_bad.status_code == 400
    r_bad2 = client.post(
        "/api/v1/admin/voiceprint/start",
        json={"scope": "all", "bvid": "BV1VPCAND0001", "candidates": "嘉然,不存在成员", "force": True},
    )
    assert r_bad2.status_code == 400


def test_admin_asr_and_voiceprint_eta_estimation(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from backend.app import create_app
    from backend.routers.admin import compute_eta_from_samples

    now = 1_797_660_000.0
    # 1. 运行中按连续样本测速：每 10s 完成 1 场 1 小时录播（360x 实时倍率），剩 10 小时应预计约 100s
    samples = [
        (now - 30.0, 3600),
        (now - 20.0, 3600),
        (now - 10.0, 3600),
        (now - 0.0, 3600),
    ]
    eta_run = compute_eta_from_samples(
        samples,
        remaining_parts=10,
        remaining_audio_sec=10 * 3600.0,
        running=True,
        started_at=now - 45.0,
        now_ts=now,
        label="多人/观影回",
    )
    assert eta_run["available"] is True
    assert eta_run["status"] == "running"
    assert abs(eta_run["speed_x"] - 360.0) < 1.0
    assert 95 <= eta_run["remaining_sec"] <= 105
    assert eta_run["finish_time_text"]

    # 2. 刚启动尚无完成样本 -> warming_up
    eta_warm = compute_eta_from_samples(
        [],
        remaining_parts=5,
        remaining_audio_sec=5 * 3600.0,
        running=True,
        started_at=now - 2.0,
        now_ts=now,
        label="官方字幕融合",
    )
    assert eta_warm["available"] is False
    assert eta_warm["status"] == "warming_up"

    # 3. 剩余 0 场 -> done
    eta_done = compute_eta_from_samples(
        samples,
        remaining_parts=0,
        remaining_audio_sec=0.0,
        running=False,
        now_ts=now,
    )
    assert eta_done["status"] == "done"

    # 4. 空闲状态但近期有连续跑批 -> idle_ref 参考耗时
    eta_idle = compute_eta_from_samples(
        samples,
        remaining_parts=5,
        remaining_audio_sec=5 * 3600.0,
        running=False,
        now_ts=now + 120.0,
        label="官方字幕融合",
    )
    assert eta_idle["available"] is True
    assert eta_idle["status"] == "idle_ref"
    assert eta_idle["finish_time_text"] == ""

    # 5. 接口级校验：/api/v1/admin/asr/status 与 /api/v1/admin/voiceprint/status 均返回 eta
    db_path = tmp_path / "eta_api.db"
    db = CorpusDB(db_path)
    db.init_db()
    app = create_app(db_path=db_path, enable_admin=True)
    client = TestClient(app)

    asr_resp = client.get("/api/v1/admin/asr/status")
    assert asr_resp.status_code == 200
    asr_data = asr_resp.json()
    assert "eta" in asr_data and "eta_tracks" in asr_data
    assert "official_fuse" in asr_data["eta_tracks"] and "qwen3_v1" in asr_data["eta_tracks"]

    vp_resp = client.get("/api/v1/admin/voiceprint/status")
    assert vp_resp.status_code == 200
    vp_data = vp_resp.json()
    assert "eta" in vp_data and "status" in vp_data["eta"]

    # 6. 回归测试：声纹标注刷新 videos.updated_at 不应污染 ASR/融合 ETA（应优先读取 ingest_logs + run_id 边界）
    from datetime import datetime, timedelta, timezone
    from zhijiang_corpus.db import VideoRecord

    db_iso = CorpusDB(tmp_path / "eta_isolation.db")
    db_iso.init_db()
    base_dt = datetime.now(timezone.utc) - timedelta(hours=1)
    # 写入 4 场已融合分P（每场 3600s，真实 ASR 融合耗时每场 30s -> 真实 120x），
    # 再模拟声纹标注随后以 1200x（每场 3s）刷新这 4 场的 videos.updated_at，外加 1 场待融合分P（3600s）
    for i in range(4):
        bvid = f"BV1FUSE0000{i + 1}"
        db_iso.save_video_and_subtitles(
            VideoRecord(
                bvid=bvid,
                page=1,
                up_name="嘉然",
                title=f"融合测试 {i + 1}",
                pub_date="2026-12-18",
                duration_sec=3600,
                subtitle_lan="fused-qwen3-ai-zh",
                subtitle_status="ok",
                line_count=100,
                scene_type="solo",
                voiceprint_status="ok",
            ),
            [],
        )
        asr_t = (base_dt + timedelta(seconds=i * 30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        vp_t = (base_dt + timedelta(minutes=20, seconds=i * 3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        with db_iso.session() as conn:
            conn.execute(
                "INSERT INTO ingest_logs (run_id, bvid, page, status, detail, created_at) VALUES (?, ?, 1, 'ok', ?, ?)",
                ("run_fuse_batch", bvid, "engine=qwen3 lan=fused-qwen3-ai-zh prev=ai-zh inserted=100 sec=28.0", asr_t),
            )
            conn.execute(
                "UPDATE videos SET updated_at = ? WHERE bvid = ? AND page = 1",
                (vp_t, bvid),
            )
    # 再写入 1 场孤立单场补录（不同 run_id，间隔 2 分钟），验证不会稀释批量速率或把 idle_ref 清空
    db_iso.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1FUSE00099",
            page=1,
            up_name="嘉然",
            title="零星单场融合",
            pub_date="2026-12-19",
            duration_sec=3600,
            subtitle_lan="fused-qwen3-ai-zh",
            subtitle_status="ok",
            line_count=100,
            scene_type="solo",
            voiceprint_status="ok",
        ),
        [],
    )
    lone_t = (base_dt + timedelta(seconds=3 * 30 + 120)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with db_iso.session() as conn:
        conn.execute(
            "INSERT INTO ingest_logs (run_id, bvid, page, status, detail, created_at) VALUES (?, 'BV1FUSE00099', 1, 'ok', ?, ?)",
            ("run_single_adhoc", "engine=qwen3 lan=fused-qwen3-ai-zh prev=ai-zh inserted=100 sec=29.0", lone_t),
        )
    # 写入 1 场尚未融合的官方字幕分P，触发 official_fuse 的 idle_ref 估算
    db_iso.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1PEND00001",
            page=1,
            up_name="嘉然",
            title="待融合官方字幕",
            pub_date="2026-12-19",
            duration_sec=3600,
            subtitle_lan="ai-zh",
            subtitle_status="ok",
            line_count=100,
            scene_type="solo",
            voiceprint_status="ok",
        ),
        [],
    )

    iso_client = TestClient(create_app(db_path=db_iso.db_path, enable_admin=True))
    iso_asr = iso_client.get("/api/v1/admin/asr/status").json()
    fuse_eta = iso_asr["eta_tracks"]["official_fuse"]
    assert fuse_eta["available"] is True
    assert fuse_eta["status"] == "idle_ref"
    # 必须反映真实 ASR 融合速率 ~120x，而不是被声纹 updated_at 污染后的 1200x，也不被孤立单场稀释
    assert 115.0 <= fuse_eta["speed_x"] <= 125.0

    # 7. 运行中仅完成 2 个分P且无历史基线时应立刻排除冷启动耗时，按第 1→2 场间隔收敛到真实稳态速率
    eta_two = compute_eta_from_samples(
        [(now - 30.0, 3600, "r1"), (now, 3600, "r1")],
        remaining_parts=10,
        remaining_audio_sec=10 * 3600.0,
        running=True,
        started_at=now - 180.0,  # 模拟 150s 冷启动预取耗时
        now_ts=now,
        label="官方字幕融合",
    )
    assert eta_two["available"] is True
    assert 115.0 <= eta_two["speed_x"] <= 125.0

    # 8. 运行初期样本少时与近 72h 历史均值平滑融合，防止单场 240x 安静游戏回把 ETA 剧烈拉偏
    hist_base = now - 3600.0
    hist_samples = [(hist_base + i * 30.0, 3600, "r_prev") for i in range(40)]  # 历史稳定 120x
    spike_samples = hist_samples + [
        (now - 15.0, 3600, "r_cur"),
        (now, 3600, "r_cur"),  # 本轮仅完成 1 个 15s (240x) 安静游戏回间隔
    ]
    eta_smooth = compute_eta_from_samples(
        spike_samples,
        remaining_parts=100,
        remaining_audio_sec=100 * 3600.0,
        running=True,
        started_at=now - 100.0,
        now_ts=now,
        label="官方字幕融合",
    )
    assert eta_smooth["available"] is True
    assert eta_smooth["sample_parts"] == 36
    # 融合后应保持在 ~121x–125x 附近，绝不会跳到 240x
    assert 118.0 <= eta_smooth["speed_x"] <= 128.0


def test_asr_backfill_broken_pipe_and_worker_crash_no_deadlock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """回归测试：stdout 管道断开不打崩 GPU 线程；GPU 线程意外死亡不与预取线程死锁."""
    import struct
    import wave

    import zhijiang_corpus.asr_backfill as asr_mod
    from zhijiang_corpus.asr_backfill import BaseAsrEngine, run_asr_backfill
    from zhijiang_corpus.cleaner import CleanedSubtitleItem
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, VideoRecord

    wav_file = tmp_path / "dummy.wav"
    with wave.open(str(wav_file), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<1600h", *([0] * 1600)))

    class _FakeBiliClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def get_audio_stream_urls(self, bvid: str, cid: int):
            return ["https://example.invalid/audio.m4a"]

        def download_stream_file(self, urls, out_path: Path, bvid: str = ""):
            out_path.write_bytes(b"fake-m4a")
            return out_path

    def _fake_convert(inp: Path, out_wav: Path) -> Path:
        out_wav.write_bytes(wav_file.read_bytes())
        return out_wav

    monkeypatch.setattr(asr_mod, "BilibiliClient", _FakeBiliClient)
    monkeypatch.setattr(asr_mod, "convert_to_16k_wav", _fake_convert)

    class _SimpleOkEngine(BaseAsrEngine):
        engine_name = "qwen3"
        model_name = "Qwen/Qwen3-ASR-1.7B"
        device = "cpu"
        compute_type = "fp32"
        subtitle_lan = "asr-qwen3-v2-1.7b"
        subtitle_source = "asr_qwen3"

        def transcribe_file(self, wav_path: Path, **kwargs):
            return (
                [CleanedSubtitleItem(start_sec=0.0, end_sec=2.0, content="嘉然今天吃什么")],
                0.05,
            )

    # 1) 模拟父进程重启导致 stdout 管道在运行中途断开（BrokenPipeError / OSError(22)）
    db1 = CorpusDB(tmp_path / "broken_pipe.db")
    db1.init_db()
    for i in (1, 2):
        db1.save_video_and_subtitles(
            VideoRecord(
                bvid=f"BV1PIPE0000{i}",
                page=1,
                cid=100 + i,
                up_name="嘉然",
                title=f"管道断开测试{i}",
                pub_date="2026-12-19",
                duration_sec=120,
                subtitle_lan="",
                subtitle_status="no_subtitle",
            ),
            [],
        )

    emit_calls = 0

    def _flaky_progress_cb(msg: str) -> None:
        nonlocal emit_calls
        emit_calls += 1
        if emit_calls >= 3:
            raise BrokenPipeError("[Errno 22] Invalid argument")

    summary1 = run_asr_backfill(
        db1,
        load_config(db_path=db1.db_path),
        engine="qwen3",
        model_name="1.7b",
        limit=10,
        workers=1,
        prefetch=2,
        engine_factory=_SimpleOkEngine,
        progress_cb=_flaky_progress_cb,
    )
    assert summary1.parts_ok == 2
    assert summary1.parts_failed == 0
    # 触发一次管道异常后即熔断日志回调，不再反复抛错
    assert emit_calls == 3
    with db1.session() as conn:
        ok_logs = conn.execute("SELECT COUNT(*) FROM ingest_logs WHERE status = 'ok'").fetchone()[0]
    assert ok_logs == 2

    # 2) 模拟 GPU Worker 抛出 BaseException 直接退出，验证不会与满队列预取线程死锁
    db2 = CorpusDB(tmp_path / "worker_crash.db")
    db2.init_db()
    for i in range(1, 5):
        db2.save_video_and_subtitles(
            VideoRecord(
                bvid=f"BV1DEAD0000{i}",
                page=1,
                cid=200 + i,
                up_name="乃琳",
                title=f"防死锁测试{i}",
                pub_date="2026-12-19",
                duration_sec=120,
                subtitle_lan="",
                subtitle_status="no_subtitle",
            ),
            [],
        )

    class _FatalCrashEngine(_SimpleOkEngine):
        def transcribe_file(self, wav_path: Path, **kwargs):
            raise SystemExit("simulated fatal worker exit")

    summary2 = run_asr_backfill(
        db2,
        load_config(db_path=db2.db_path),
        engine="qwen3",
        model_name="1.7b",
        limit=10,
        workers=1,
        prefetch=2,
        engine_factory=_FatalCrashEngine,
    )
    assert summary2.wall_sec < 10.0
    assert summary2.parts_ok == 0


def test_stats_latest_video_prefers_page_one_and_populates_by_up(tmp_path: Path) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord

    db = CorpusDB(tmp_path / "latest_p1.db")
    db.init_db()
    # 乃琳同一场多 P：故意把 P2 的 updated_at 设得比 P1 更晚，模拟多线程声纹乱序写回
    for page, updated_at in ((1, "2026-12-27T17:09:52Z"), (2, "2026-12-27T17:10:07Z")):
        db.save_video_and_subtitles(
            VideoRecord(
                bvid="BV1MULTIPAGE1",
                page=page,
                cid=1000 + page,
                up_name="乃琳",
                title="【直播回放】【突击】鸣潮4.0！ 2026年12月27日14点场",
                pub_date="2026-12-28",
                pub_ts=1798390245,
                duration_sec=3600,
                subtitle_lan="fused-qwen3-ai-zh",
                subtitle_status="ok",
            ),
            [
                SubtitleRow(
                    bvid="BV1MULTIPAGE1",
                    page=page,
                    up_name="乃琳",
                    pub_date="2026-12-28",
                    start_sec=1.0,
                    end_sec=3.0,
                    content=f"测试P{page}",
                )
            ],
        )
        with db.session() as conn:
            conn.execute(
                "UPDATE videos SET updated_at = ? WHERE bvid = ? AND page = ?",
                (updated_at, "BV1MULTIPAGE1", page),
            )
    # 思诺另一场较早回放
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1SINUO00001",
            page=1,
            cid=2001,
            up_name="思诺",
            title="【直播回放】【电台】爱七日～ 2026年12月27日23点场",
            pub_date="2026-12-28",
            pub_ts=1798389676,
            duration_sec=5400,
            subtitle_lan="fused-qwen3-ai-zh",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                bvid="BV1SINUO00001",
                page=1,
                up_name="思诺",
                pub_date="2026-12-28",
                start_sec=1.0,
                end_sec=3.0,
                content="晚安电台",
            )
        ],
    )

    st = db.get_stats()
    assert st["latest_video"]["bvid"] == "BV1MULTIPAGE1"
    assert st["latest_video"]["page"] == 1
    assert st["latest_video"]["video_url"] == "https://www.bilibili.com/video/BV1MULTIPAGE1/"

    by_up = {row["up_name"]: row for row in st["by_up"]}
    assert by_up["乃琳"]["latest_video"]["bvid"] == "BV1MULTIPAGE1"
    assert by_up["乃琳"]["latest_video"]["page"] == 1
    assert by_up["思诺"]["latest_video"]["bvid"] == "BV1SINUO00001"
    assert by_up["思诺"]["latest_video"]["page"] == 1


def test_apply_delta_row_level_diff_preserves_ids_and_avoids_fts_bloat(tmp_path: Path) -> None:
    """验证 apply_delta 按行 diff：纯声纹/场景变动零删插零 FTS5 写入，局部改字只动受影响行."""
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_db = CorpusDB(tmp_path / "local.db")
    cloud_db = CorpusDB(tmp_path / "cloud.db")
    local_db.init_db()
    cloud_db.init_db()

    vid = VideoRecord(
        bvid="BV1DIFF000001",
        page=1,
        up_name="嘉然",
        pub_date="2026-12-28",
        subtitle_status="ok",
        scene_type="group",
    )
    rows = [
        SubtitleRow(up_name="嘉然", bvid="BV1DIFF000001", page=1, pub_date="2026-12-28", start_sec=1.0, end_sec=3.0, content="第一句不变文本", scene_type="group"),
        SubtitleRow(up_name="嘉然", bvid="BV1DIFF000001", page=1, pub_date="2026-12-28", start_sec=4.0, end_sec=6.0, content="第二句旧错别字", scene_type="group"),
        SubtitleRow(up_name="嘉然", bvid="BV1DIFF000001", page=1, pub_date="2026-12-28", start_sec=7.0, end_sec=9.0, content="第三句不变文本", scene_type="group"),
    ]
    local_db.save_video_and_subtitles(vid, rows)

    p0 = tmp_path / "d0.json.gz"
    export_delta(local_db, build_manifest(cloud_db), p0)
    r0 = apply_delta(cloud_db, p0)
    assert r0["subtitles_inserted"] == 3

    with cloud_db.session() as conn:
        orig_ids = [
            int(r["id"])
            for r in conn.execute("SELECT id FROM subtitles ORDER BY start_sec ASC").fetchall()
        ]
        max_id_before = int(conn.execute("SELECT MAX(id) FROM subtitles").fetchone()[0])
        fts_rows_before = int(conn.execute("SELECT COUNT(*) FROM subtitles_fts_data").fetchone()[0])

    # 1) 仅更新声纹发言人与场景标签（不改字幕正文）：应原地 UPDATE，零删插、原 ID 与 FTS5 段全不变
    with local_db.session() as conn:
        conn.execute(
            "UPDATE subtitles SET speaker_name = '乃琳', speaker_conf = 0.95, scene_type = 'duo' WHERE bvid = 'BV1DIFF000001' AND start_sec = 1.0"
        )
        conn.execute(
            "UPDATE videos SET voiceprint_status = 'ok', scene_type = 'duo', updated_at = '2099-01-01T00:00:01Z' WHERE bvid = 'BV1DIFF000001'"
        )
    p1 = tmp_path / "d1.json.gz"
    export_delta(local_db, build_manifest(cloud_db), p1)
    r1 = apply_delta(cloud_db, p1)
    assert r1["parts_applied"] == 1
    assert r1["subtitles_inserted"] == 0
    assert r1["subtitles_deleted"] == 0
    assert r1["subtitles_meta_updated"] == 1
    assert r1["subtitles_unchanged"] == 2

    with cloud_db.session() as conn:
        ids_after_meta = [
            int(r["id"])
            for r in conn.execute("SELECT id FROM subtitles ORDER BY start_sec ASC").fetchall()
        ]
        max_id_after_meta = int(conn.execute("SELECT MAX(id) FROM subtitles").fetchone()[0])
        fts_rows_after_meta = int(conn.execute("SELECT COUNT(*) FROM subtitles_fts_data").fetchone()[0])
        spk = conn.execute("SELECT speaker_name, speaker_conf, scene_type FROM subtitles WHERE id = ?", (orig_ids[0],)).fetchone()
    assert ids_after_meta == orig_ids
    assert max_id_after_meta == max_id_before
    assert fts_rows_after_meta == fts_rows_before
    assert spk["speaker_name"] == "乃琳"
    assert abs(float(spk["speaker_conf"]) - 0.95) < 1e-4
    assert spk["scene_type"] == "duo"

    # 2) 仅修正第 2 条字幕的错别字：只删插第 2 条，第 1/3 条保持原 ID 不动，FTS5 同步准确
    with local_db.session() as conn:
        sub2_id = int(conn.execute("SELECT id FROM subtitles WHERE start_sec = 4.0").fetchone()[0])
    local_db.update_subtitle_content(sub2_id, "第二句已修正正文")
    with local_db.session() as conn:
        conn.execute("UPDATE videos SET updated_at = '2099-01-01T00:00:02Z' WHERE bvid = 'BV1DIFF000001'")

    p2 = tmp_path / "d2.json.gz"
    export_delta(local_db, build_manifest(cloud_db), p2)
    r2 = apply_delta(cloud_db, p2)
    assert r2["subtitles_inserted"] == 1
    assert r2["subtitles_deleted"] == 1
    assert r2["subtitles_unchanged"] == 2

    with cloud_db.session() as conn:
        ids_after_edit = [
            int(r["id"])
            for r in conn.execute("SELECT id FROM subtitles ORDER BY start_sec ASC").fetchall()
        ]
    assert ids_after_edit[0] == orig_ids[0]
    assert ids_after_edit[2] == orig_ids[2]
    assert ids_after_edit[1] != orig_ids[1]

    svc = SearchService(cloud_db)
    assert svc.search(SearchQuery(q="已修正正文"))["pagination"]["total"] == 1
    assert svc.search(SearchQuery(q="旧错别字"))["pagination"]["total"] == 0
    assert svc.search(SearchQuery(q="第一句不变文本", speakers=["乃琳"]))["pagination"]["total"] == 1












