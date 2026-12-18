from zhijiang_corpus.asr_backfill import (
    DEFAULT_ZHIJIANG_QWEN3_CONTEXT,
    _is_qwen3_context_echo,
    _is_whisper_hallucination,
)
from zhijiang_corpus.search import classify_subtitle_asr
from zhijiang_corpus.subtitle_fusion import (
    FUSED_SUBTITLE_LAN,
    FUSED_SUBTITLE_SOURCE,
    fuse_qwen3_and_official_subtitles,
)


def test_repetition_hallucination_preserves_normal_streamer_speech():
    # Live streamers frequently repeat short words/exclamations; must not drop chunks.
    assert _is_whisper_hallucination("讨厌讨厌讨厌讨厌讨厌") is False
    assert _is_whisper_hallucination("别别别别别别别别") is False
    assert _is_whisper_hallucination("对对对对对对") is False
    assert _is_whisper_hallucination("哈哈哈哈哈哈哈哈") is False
    long_chunk = (
        "自我介绍一下啊，各位嘉心糖晚上好，这里是枝江最潮流最懂梗的梗天使，"
        "讨厌讨厌讨厌讨厌讨厌，配合一下嘛，我在开始直播之前看到有宝宝配了一个流泪的表情包。"
    )
    assert _is_whisper_hallucination(long_chunk) is False
    assert _is_qwen3_context_echo(long_chunk, DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is False

    # True runaway decoder loops must still be caught.
    assert _is_whisper_hallucination("啊" * 16) is True
    assert _is_whisper_hallucination("谢谢" * 9) is True
    assert _is_whisper_hallucination("正常前缀" + "谢谢" * 15) is True
    assert _is_whisper_hallucination("以下是B站虚拟偶像嘉然") is True


def test_classify_fused_subtitle_source():
    meta = classify_subtitle_asr(FUSED_SUBTITLE_SOURCE, FUSED_SUBTITLE_LAN)
    assert meta["is_asr"] is False
    assert meta["asr_tier"] == "fused"
    assert "融合" in meta["source_label"]
    assert "Qwen3" in meta["source_label"]

    q2 = classify_subtitle_asr("asr_qwen3", "asr-qwen3-v2-1.7b")
    assert q2["is_asr"] is True
    assert q2["asr_tier"] == "new"
    assert "自动融合" in q2["asr_notice"]
    assert "自动覆盖" not in q2["asr_notice"]


def test_fuse_qwen3_and_official_complementary_merge():
    qwen = [
        {"start_sec": 499.6, "end_sec": 504.9, "content": "就是导播镜头没有跟上，因为是卡了。", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 565.2, "end_sec": 567.9, "content": "不会是刷到了那个视频吧？", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 1613.0, "end_sec": 1615.7, "content": "怎么跟然部长讲话的？", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 4656.5, "end_sec": 4662.9, "content": "像海地震，我是愚不智。", "speaker_name": "嘉然", "speaker_conf": 0.8},
    ]
    official = [
        # Garbled English BGM -> should be dropped
        {"start_sec": 352.5, "end_sec": 355.8, "content": "♪ Green green dp by a humble and company ♪", "speaker_name": "其他/原声", "speaker_conf": 0.0},
        # Gap-fill block -> should be rescued without duplicating 565s seam
        {"start_sec": 521.3, "end_sec": 523.4, "content": "各位嘉心糖晚上好", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 563.0, "end_sec": 567.9, "content": "不会是不会是刷到了那个视频吧", "speaker_name": "嘉然", "speaker_conf": 0.9},
        # Overlapping speech with typo -> Qwen3 should win
        {"start_sec": 1612.8, "end_sec": 1617.2, "content": "怎么跟任部长讲话的", "speaker_name": "嘉然", "speaker_conf": 0.9},
        # Genuine Chinese singing cluster -> Official singing should override
        {"start_sec": 4653.9, "end_sec": 4655.7, "content": "♪ 无解的眼神 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 4655.7, "end_sec": 4658.6, "content": "♪ 心像海底针 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 4658.6, "end_sec": 4663.1, "content": "♪ 光是猜测我食欲不振 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 4663.1, "end_sec": 4668.2, "content": "♪ 有点烦人又有点迷人 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(qwen, official, up_name="嘉然", pub_date="2026-12-17")
    texts = [r["content"] for r in fused]

    assert stats.official_music_dropped == 1
    assert not any("Green green" in t for t in texts)
    assert "各位嘉心糖晚上好" in texts
    assert sum(1 for t in texts if "刷到了那个视频吧" in t) == 1
    assert "怎么跟然部长讲话的？" in texts
    assert not any("任部长" in t for t in texts)
    assert "♪ 心像海底针 ♪" in texts
    assert not any("像海地震" in t for t in texts)


def test_upgrade_official_auto_fuses_qwen3_v2_and_overwrites_legacy(tmp_path):
    from zhijiang_corpus.bilibili_client import SubtitleTrack
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.ingest import upgrade_asr_with_official_subtitles

    db_path = tmp_path / "fuse_upgrade.db"
    cfg = load_config(db_path=db_path)
    db = CorpusDB(db_path)
    db.init_db()

    # Part 1: Qwen3 v2 -> should auto-fuse with newly arrived official ai-zh
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1QWENV2001",
            page=1,
            cid=101,
            up_name="嘉然",
            title="【直播回放】测试融合",
            pub_date="2026-12-17",
            duration_sec=3600,
            subtitle_lan="asr-qwen3-v2-1.7b",
            subtitle_status="ok",
            scene_type="solo",
            voiceprint_status="ok",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1QWENV2001",
                page=1,
                pub_date="2026-12-17",
                start_sec=100.0,
                end_sec=103.0,
                content="怎么跟然部长讲话的？",
                scene_type="solo",
                speaker_name="嘉然",
                speaker_conf=0.95,
                source="asr_qwen3",
            )
        ],
    )
    # Part 2: Legacy Qwen3 v1 -> should still be directly overwritten by official ai-zh
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1QWENV1002",
            page=1,
            cid=102,
            up_name="嘉然",
            title="【直播回放】旧版v1",
            pub_date="2026-12-10",
            duration_sec=3600,
            subtitle_lan="asr-qwen3-1.7b",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1QWENV1002",
                page=1,
                pub_date="2026-12-10",
                start_sec=10.0,
                end_sec=12.0,
                content="旧版乱码",
                scene_type="solo",
                source="asr_qwen3",
            )
        ],
    )

    class FakeBili:
        has_sessdata = True

        def list_subtitle_tracks(self, bvid, cid):
            return [SubtitleTrack(lan="ai-zh", lan_doc="中文", subtitle_url=f"https://example.com/{bvid}", ai_type=1)]

        def pick_subtitle_track(self, tracks, prefer_lans=None):
            return tracks[0]

        def fetch_subtitle_json(self, url):
            if "BV1QWENV2001" in url:
                return {
                    "body": [
                        {"from": 10.0, "to": 14.0, "content": "♪ Green green dp by a humble company ♪"},
                        {"from": 50.0, "to": 54.0, "content": "各位嘉心糖晚上好"},
                        {"from": 99.8, "to": 103.5, "content": "怎么跟任部长讲话的"},
                    ]
                }
            return {"body": [{"from": 10.0, "to": 12.0, "content": "官方新版正文"}]}

    summary = upgrade_asr_with_official_subtitles(
        db, cfg, client=FakeBili(), verify_login=False, delay=0.0, jitter=0.0
    )
    assert summary.found_official == 2
    assert summary.fused_with_qwen3 == 1

    v1 = db.get_video("BV1QWENV2001", 1)
    assert v1["subtitle_lan"] == FUSED_SUBTITLE_LAN
    with db.session() as conn:
        sub1 = [dict(r) for r in conn.execute("SELECT content, speaker_name, source FROM subtitles WHERE bvid='BV1QWENV2001' ORDER BY start_sec")]
    texts1 = [r["content"] for r in sub1]
    assert "各位嘉心糖晚上好" in texts1
    assert "怎么跟然部长讲话的？" in texts1
    assert not any("Green green" in t for t in texts1)
    assert not any("任部长" in t for t in texts1)
    assert all(r["source"] == FUSED_SUBTITLE_SOURCE for r in sub1)
    # Kept Qwen3 line preserves original speaker tag
    assert next(r["speaker_name"] for r in sub1 if "然部长" in r["content"]) == "嘉然"

    v2 = db.get_video("BV1QWENV1002", 1)
    assert v2["subtitle_lan"] == "ai-zh"


def test_list_and_run_asr_backfill_official_fuse(tmp_path, monkeypatch):
    from zhijiang_corpus.asr_backfill import BaseAsrEngine, list_asr_targets, run_asr_backfill
    from zhijiang_corpus.cleaner import CleanedSubtitleItem
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord

    db_path = tmp_path / "asr_fuse.db"
    cfg = load_config(db_path=db_path)
    db = CorpusDB(db_path)
    db.init_db()

    # Official ai-zh target (should be picked & fused)
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFFUSE01",
            page=1,
            cid=201,
            up_name="贝拉",
            title="【直播回放】融合测试",
            pub_date="2026-12-17",
            duration_sec=1200,
            subtitle_lan="ai-zh",
            subtitle_status="ok",
            scene_type="solo",
            voiceprint_status="ok",
        ),
        [
            SubtitleRow(
                up_name="贝拉",
                bvid="BV1OFFFUSE01",
                page=1,
                pub_date="2026-12-17",
                start_sec=5.0,
                end_sec=9.0,
                content="♪ Green green dp humble company ♪",
                scene_type="solo",
                speaker_name="其他/原声",
                speaker_conf=0.0,
                source="bilibili_ai",
            ),
            SubtitleRow(
                up_name="贝拉",
                bvid="BV1OFFFUSE01",
                page=1,
                pub_date="2026-12-17",
                start_sec=20.0,
                end_sec=24.0,
                content="这是官方独有的补漏句",
                scene_type="solo",
                speaker_name="贝拉",
                speaker_conf=0.92,
                source="bilibili_ai",
            ),
            SubtitleRow(
                up_name="贝拉",
                bvid="BV1OFFFUSE01",
                page=1,
                pub_date="2026-12-17",
                start_sec=60.0,
                end_sec=64.0,
                content="拉姐跳得很好看",
                scene_type="solo",
                speaker_name="贝拉",
                speaker_conf=0.91,
                source="bilibili_ai",
            ),
        ],
    )
    with db.session() as conn:
        conn.execute("UPDATE videos SET voiceprint_status = 'ok' WHERE bvid = 'BV1OFFFUSE01' AND page = 1")
    # Already fused (must be skipped!)
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1FUSED0002",
            page=1,
            cid=202,
            up_name="嘉然",
            title="【直播回放】已融合",
            pub_date="2026-12-17",
            duration_sec=1200,
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
        ),
        [],
    )
    # Official target where fake ASR returns empty (safety guard: must keep official intact!)
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OFFEMPTY3",
            page=1,
            cid=203,
            up_name="乃琳",
            title="【直播回放】空输出保护",
            pub_date="2026-12-17",
            duration_sec=1200,
            subtitle_lan="ai-zh",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="乃琳",
                bvid="BV1OFFEMPTY3",
                page=1,
                pub_date="2026-12-17",
                start_sec=10.0,
                end_sec=14.0,
                content="原官方字幕绝不能被空ASR清空",
                scene_type="solo",
                source="bilibili_ai",
            )
        ],
    )

    targets = list_asr_targets(db, retranscribe_mode="official_fuse", date_from="2026-12-17", limit=10)
    assert {t["bvid"] for t in targets} == {"BV1OFFFUSE01", "BV1OFFEMPTY3"}

    # Patch audio download & ffmpeg conversion so test runs completely offline on CPU
    from zhijiang_corpus import asr_backfill as mod

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_audio_stream_urls(self, bvid, cid):
            return ["https://example.com/audio.m4a"]

        def download_stream_file(self, urls, out_path, **kw):
            out_path.write_bytes(b"fake")
            return out_path

        def close(self):
            pass

    monkeypatch.setattr(mod, "BilibiliClient", FakeClient)
    monkeypatch.setattr(mod, "convert_to_16k_wav", lambda src, dst, **kw: dst.write_bytes(b"RIFF") and dst or dst)

    class FakeQwenEngine(BaseAsrEngine):
        engine_name = "qwen3"
        model_name = "Qwen/Qwen3-ASR-1.7B"
        subtitle_lan = "asr-qwen3-v2-1.7b"
        subtitle_source = "asr_qwen3"
        device = "cpu"
        compute_type = "float32"

        def load(self):
            pass

        def transcribe_file(self, wav_path, **kw):
            if "BV1OFFEMPTY3" in str(wav_path):
                return [], 0.1
            return [
                CleanedSubtitleItem(start_sec=60.1, end_sec=63.8, content="拉姐跳得很好看！")
            ], 0.2

    summary = run_asr_backfill(
        db,
        cfg,
        retranscribe_mode="official_fuse",
        date_from="2026-12-17",
        limit=10,
        engine="qwen3",
        workers=1,
        prefetch=1,
        engine_factory=lambda: FakeQwenEngine(),
    )
    assert summary.parts_fused == 1
    assert summary.parts_empty == 1

    v_ok = db.get_video("BV1OFFFUSE01", 1)
    assert v_ok["subtitle_lan"] == FUSED_SUBTITLE_LAN
    # Solo stream already had voiceprint_status='ok': speakers inherited via time-overlap -> NO rerun needed!
    assert v_ok["voiceprint_status"] == "ok"
    with db.session() as conn:
        rows_ok = [dict(r) for r in conn.execute("SELECT content, speaker_name FROM subtitles WHERE bvid='BV1OFFFUSE01' ORDER BY start_sec")]
    texts_ok = [r["content"] for r in rows_ok]
    assert "这是官方独有的补漏句" in texts_ok
    assert "拉姐跳得很好看！" in texts_ok
    assert next(r["speaker_name"] for r in rows_ok if "拉姐跳得很好看" in r["content"]) == "贝拉"
    assert not any("Green green" in t for t in texts_ok)

    # Multi-speaker overlap check: crossing two speakers flags speakers_ambiguous > 0
    duo_fused, duo_stats = fuse_qwen3_and_official_subtitles(
        [{"start_sec": 10.0, "end_sec": 15.0, "content": "嘉然和贝拉一起说话！", "speaker_name": "", "speaker_conf": 0.0}],
        [
            {"start_sec": 10.0, "end_sec": 12.5, "content": "嘉然说话", "speaker_name": "嘉然", "speaker_conf": 0.9},
            {"start_sec": 12.5, "end_sec": 15.0, "content": "贝拉说话", "speaker_name": "贝拉", "speaker_conf": 0.9},
        ],
        up_name="嘉然",
        pub_date="2026-12-17",
        scene_type="duo",
    )
    assert duo_stats.speakers_inherited == 1
    assert duo_stats.speakers_ambiguous == 1
    assert duo_fused[0]["speaker_name"] in ("嘉然", "贝拉")

    # Safety guard verified: empty ASR kept original official ai-zh intact!
    v_emp = db.get_video("BV1OFFEMPTY3", 1)
    assert v_emp["subtitle_lan"] == "ai-zh"
    assert v_emp["line_count"] == 1


def test_fusion_preserves_interlude_speech_and_stronger_qwen_singing():
    # Two singing clusters separated by 7s of spoken chat -> spoken chat must stay on Qwen3!
    qwen = [
        {"start_sec": 100.0, "end_sec": 103.0, "content": "哼唱片段", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 113.0, "end_sec": 119.0, "content": "中间跟嘉心糖聊两句，然部长太帅了！", "speaker_name": "嘉然", "speaker_conf": 0.95},
        # In 200-230s, Qwen3 captures MORE Chinese lyrics than Official -> Qwen3 should NOT be downgraded
        {"start_sec": 200.0, "end_sec": 210.0, "content": "微笑再美再甜，不是你的都不特别，眼泪再苦再咸，有你安慰又是晴天。", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 210.5, "end_sec": 220.0, "content": "靠得再近再贴，少了拥抱就算太远，全世界只对你有感觉。", "speaker_name": "嘉然", "speaker_conf": 0.9},
    ]
    official = [
        # Verse 1 (100-112s): Official much fuller than Qwen3 -> Official overrides
        {"start_sec": 100.0, "end_sec": 104.0, "content": "♪ 第一段完整中文歌词在这里 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 104.0, "end_sec": 108.0, "content": "♪ 接着唱第二句中文歌词 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 108.0, "end_sec": 112.0, "content": "♪ 第三句中文歌词收尾 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        # Spoken interlude (112.5-119s) with typo
        {"start_sec": 112.5, "end_sec": 115.5, "content": "中间跟嘉心糖聊两句", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 115.5, "end_sec": 119.0, "content": "任部长太帅了", "speaker_name": "嘉然", "speaker_conf": 0.9},
        # Verse 2 (119.5-131s): Official much fuller than Qwen3 -> Official overrides
        {"start_sec": 119.5, "end_sec": 123.5, "content": "♪ 第二段完整中文歌词开始 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 123.5, "end_sec": 127.5, "content": "♪ 第二段副歌继续演唱 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 127.5, "end_sec": 131.5, "content": "♪ 第二段最后一句歌词 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        # 200-220s: Official has 10 choppy fragments with FEWER total CJK chars than Qwen3
        *[{"start_sec": 200.0 + i * 2.0, "end_sec": 202.0 + i * 2.0, "content": f"♪ 碎片{i}词 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8} for i in range(10)],
    ]

    fused, _stats = fuse_qwen3_and_official_subtitles(qwen, official, up_name="嘉然", pub_date="2026-12-17")
    texts = [r["content"] for r in fused]

    assert "♪ 第一段完整中文歌词在这里 ♪" in texts
    assert "♪ 第二段完整中文歌词开始 ♪" in texts
    # Spoken interlude preserved from Qwen3 (not overwritten with Official's typo)
    assert "中间跟嘉心糖聊两句，然部长太帅了！" in texts
    assert not any("任部长" in t for t in texts)
    # Stronger Qwen3 singing at 200-220s NOT downgraded by choppy 10-line Official fragments
    assert any("微笑再美再甜" in t for t in texts)
    assert not any("碎片0词" in t for t in texts)


def test_admin_fusion_workspace_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from backend.app import create_app
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord

    db_path = tmp_path / "admin_fuse.db"
    db = CorpusDB(db_path)
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1ADMINF001",
            page=1,
            cid=501,
            up_name="嘉然",
            title="【直播回放】待融合场次",
            pub_date="2026-12-16",
            duration_sec=3600,
            subtitle_lan="ai-zh",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1ADMINF001",
                page=1,
                pub_date="2026-12-16",
                start_sec=1.0,
                end_sec=3.0,
                content="官方测试句",
                scene_type="solo",
                source="bilibili_ai",
            )
        ],
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1ADMINF002",
            page=1,
            cid=502,
            up_name="嘉然",
            title="【直播回放】已融合场次",
            pub_date="2026-12-17",
            duration_sec=3600,
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
        ),
        [],
    )

    app = create_app(db_path=db_path, enable_admin=True)
    client = TestClient(app)

    r_status = client.get("/api/v1/admin/asr/status")
    assert r_status.status_code == 200
    prog = r_status.json()["progress"]
    assert prog["fused_done_parts"] == 1
    assert prog["official_unfused_parts"] == 1
    assert prog["official_fuse_total_parts"] == 2
    assert prog["official_fuse_pct_parts"] == 50.0

    r_cand = client.get("/api/v1/admin/fusion/candidates", params={"up_name": "嘉然"})
    assert r_cand.status_code == 200
    cand = r_cand.json()
    assert cand["total_parts"] == 1
    assert cand["items"][0]["bvid"] == "BV1ADMINF001"


def test_qwen3_vllm_http_server_and_client_end_to_end(tmp_path, monkeypatch):
    import importlib.util
    import threading
    from dataclasses import dataclass
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from zhijiang_corpus.asr_backfill import LocalQwen3AsrEngine

    srv_path = Path(__file__).resolve().parent.parent / "scripts" / "wsl_qwen3_vllm_server.py"
    spec = importlib.util.spec_from_file_location("wsl_qwen3_vllm_server", srv_path)
    srv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(srv_mod)

    @dataclass
    class FakeAlignItem:
        text: str
        start_time: float
        end_time: float

    class FakeAligner:
        def __init__(self):
            self.calls = []

        def align(self, *, audio, text, language):
            self.calls.append(len(audio))
            out = []
            for txt in text:
                items = [
                    FakeAlignItem(text=ch, start_time=i * 0.2, end_time=(i + 1) * 0.2)
                    for i, ch in enumerate(txt)
                    if ch.strip()
                ]
                out.append(SimpleNamespace(items=items))
            return out

    class FakeVllmModel:
        def __init__(self):
            self.sampling_params = SimpleNamespace(max_tokens=512)
            self.forced_aligner = FakeAligner()
            self.transcribe_calls = []

        def transcribe(self, *, audio, context="", language=None, return_time_stamps=False):
            assert return_time_stamps is False
            self.transcribe_calls.append((len(audio), self.sampling_params.max_tokens))
            res = []
            for idx, _ in enumerate(audio):
                if idx == 1:
                    res.append(SimpleNamespace(language="Chinese", text=""))
                else:
                    res.append(SimpleNamespace(language="Chinese", text=f"嘉然晚上好{idx}"))
            return res

    fake_model = FakeVllmModel()
    runner = srv_mod.Qwen3VllmRunner(
        model_name="Qwen/Qwen3-ASR-1.7B",
        aligner_model_name="Qwen/Qwen3-ForcedAligner-0.6B",
        aligner_max_batch=2,
        aligner_budget_sec=30.0,
        _model_instance=fake_model,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(runner))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}"
        monkeypatch.setenv("ZHIJIANG_QWEN3_VLLM_URL", url)
        # auto mode should discover the running vLLM server seamlessly
        eng = LocalQwen3AsrEngine(model_name="1.7b", qwen_backend="auto")
        assert eng.backend == "vllm-http"
        assert eng.vllm_url == url

        wav1 = np.zeros(16000 * 5, dtype=np.float32)
        wav2 = np.zeros(16000 * 4, dtype=np.float32)
        wav3 = np.zeros(16000 * 6, dtype=np.float32)
        chunks = [(10.0, 15.0, wav1), (20.0, 24.0, wav2), (30.0, 36.0, wav3)]

        items, elapsed = eng.transcribe_file(
            tmp_path / "dummy.wav",
            initial_prompt="嘉然,嘉心糖",
            language="zh",
            up_name="嘉然",
            pub_date="2026-12-18",
            precomputed_chunks=chunks,
        )
        assert elapsed >= 0.0
        assert len(fake_model.transcribe_calls) == 1
        assert fake_model.transcribe_calls[0][0] == 3
        # Empty chunk #1 skipped by ForcedAligner -> only 2 chunks aligned
        assert sum(fake_model.forced_aligner.calls) == 2
        texts = [it.content for it in items]
        assert any("嘉然晚上好0" in x for x in texts)
        assert any("嘉然晚上好2" in x for x in texts)
        assert items[0].start_sec >= 10.0
        assert items[-1].start_sec >= 30.0

        # Mismatched model should raise in explicit vllm-http mode
        try:
            LocalQwen3AsrEngine(model_name="0.6b", qwen_backend="vllm-http", vllm_url=url)
            assert False, "expected RuntimeError on model mismatch"
        except RuntimeError as exc:
            assert "模型配置不匹配" in str(exc)
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_qwen3_inprocess_vllm_two_stage_aligner(tmp_path):
    from dataclasses import dataclass
    from types import SimpleNamespace

    import numpy as np

    from zhijiang_corpus.asr_backfill import LocalQwen3AsrEngine

    @dataclass
    class FakeAlignItem:
        text: str
        start_time: float
        end_time: float

    class FakeAligner:
        def __init__(self):
            self.aligned_texts = []

        def align(self, *, audio, text, language):
            self.aligned_texts.extend(text)
            return [
                SimpleNamespace(
                    items=[
                        FakeAlignItem(text=ch, start_time=i * 0.15, end_time=(i + 1) * 0.15)
                        for i, ch in enumerate(t)
                    ]
                )
                for t in text
            ]

    class FakeVllm:
        def __init__(self):
            self.sampling_params = SimpleNamespace(max_tokens=512)
            self.forced_aligner = FakeAligner()

        def transcribe(self, *, audio, context="", language=None, return_time_stamps=False):
            assert return_time_stamps is False
            return [SimpleNamespace(language="Chinese", text="枝江你好")] * len(audio)

    fake = FakeVllm()
    eng = LocalQwen3AsrEngine(qwen_backend="vllm", _model_instance=fake)
    assert eng.backend == "vllm"
    chunks = [(5.0, 9.0, np.zeros(16000 * 4, dtype=np.float32))]
    items, _ = eng.transcribe_file(
        tmp_path / "dummy.wav",
        initial_prompt="",
        language="zh",
        precomputed_chunks=chunks,
    )
    assert len(items) == 1
    assert "枝江你好" in items[0].content
    assert fake.forced_aligner.aligned_texts == ["枝江你好"]




