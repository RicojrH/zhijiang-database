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


def test_vllm_streaming_wav_spans_and_aligner_oom_halving(tmp_path, monkeypatch):
    import importlib.util
    import threading
    import wave
    from dataclasses import dataclass
    from http.server import ThreadingHTTPServer
    from pathlib import Path
    from types import SimpleNamespace

    import numpy as np

    from zhijiang_corpus.asr_backfill import LocalQwen3AsrEngine

    srv_path = Path(__file__).resolve().parent.parent / "scripts" / "wsl_qwen3_vllm_server.py"
    spec = importlib.util.spec_from_file_location("wsl_qwen3_vllm_server_oom", srv_path)
    srv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(srv_mod)

    # Write a real 10-second 16kHz mono int16 WAV file
    wav_path = tmp_path / "real_stream.wav"
    sr = 16000
    pcm = (np.sin(np.linspace(0, 200, sr * 10)) * 8000).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    @dataclass
    class FakeAlignItem:
        text: str
        start_time: float
        end_time: float

    class OomProneAligner:
        def __init__(self):
            self.call_sizes = []

        def align(self, *, audio, text, language):
            self.call_sizes.append(len(audio))
            if len(audio) > 1:
                raise RuntimeError("CUDA out of memory")
            return [
                SimpleNamespace(
                    items=[
                        FakeAlignItem(text=ch, start_time=i * 0.1, end_time=(i + 1) * 0.1)
                        for i, ch in enumerate(t)
                    ]
                )
                for t in text
            ]

    class FakeVllm:
        def __init__(self):
            self.sampling_params = SimpleNamespace(max_tokens=512)
            self.forced_aligner = OomProneAligner()
            self.received_lengths = []

        def transcribe(self, *, audio, context="", language=None, return_time_stamps=False):
            self.received_lengths.append([len(a[0]) for a in audio])
            return [SimpleNamespace(language="Chinese", text=f"测试句{i}") for i in range(len(audio))]

    fake = FakeVllm()
    runner = srv_mod.Qwen3VllmRunner(
        model_name="Qwen/Qwen3-ASR-1.7B",
        aligner_model_name="Qwen/Qwen3-ForcedAligner-0.6B",
        aligner_max_batch=4,
        aligner_budget_sec=30.0,
        _model_instance=fake,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.make_handler(runner))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        url = f"http://127.0.0.1:{port}"
        monkeypatch.setenv("ZHIJIANG_QWEN3_VLLM_URL", url)
        eng = LocalQwen3AsrEngine(model_name="1.7b", qwen_backend="vllm-http", vllm_url=url)
        items, _ = eng.transcribe_file(
            wav_path,
            initial_prompt="",
            language="zh",
            precomputed_spans=[(0.5, 2.5), (3.0, 5.5), (6.0, 9.0)],
        )
        # Verify exact sample lengths streamed directly from WAV without full-file float32 load
        assert fake.received_lengths == [[32000, 40000, 48000]]
        # Verify OOM halving ran (initial batch >1 failed, then split down to size 1 and succeeded)
        assert any(sz > 1 for sz in fake.forced_aligner.call_sizes)
        assert fake.forced_aligner.call_sizes.count(1) == 3
        assert len(items) == 3
        assert items[0].start_sec >= 0.5
        assert items[-1].start_sec >= 6.0
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_vllm_retry_recovery_and_circuit_breaker(tmp_path, monkeypatch):
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from zhijiang_corpus import asr_backfill as mod
    from zhijiang_corpus.asr_backfill import (
        BaseAsrEngine,
        VllmServiceUnavailableError,
        _post_vllm_transcribe_chunks,
        run_asr_backfill,
    )
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, VideoRecord

    # 1) Verify retry + health toggle + visible recovery logs when server returns 503 once then recovers
    state = {"calls": 0, "healthy": False}

    class FlakyHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                if state["healthy"]:
                    body = json.dumps({"ok": True}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = b'{"ok": false}'
                    self.send_response(503)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            state["calls"] += 1
            if state["calls"] == 1:
                state["healthy"] = True
                body = b'{"error": "restarting"}'
                self.send_response(503)
            else:
                body = json.dumps({"results": [{"language": "Chinese", "text": "恢复成功", "time_stamps": None}]}).encode("utf-8")
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), FlakyHandler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        health_events = []
        logs = []
        resp = _post_vllm_transcribe_chunks(
            f"http://127.0.0.1:{port}",
            b"dummy",
            timeout=10.0,
            max_retries=3,
            recovery_wait_sec=10.0,
            progress_cb=logs.append,
            on_health_change=health_events.append,
        )
        assert resp["results"][0]["text"] == "恢复成功"
        assert health_events == [False, True]
        assert any("自愈重试" in m for m in logs)
        assert any("自愈恢复" in m for m in logs)
    finally:
        httpd.shutdown()
        httpd.server_close()

    # 2) Verify consecutive vLLM outage circuit breaker stops queue after 2 failures (does not burn all 5 targets)
    db_path = tmp_path / "breaker.db"
    cfg = load_config(db_path=db_path)
    db = CorpusDB(db_path)
    db.init_db()
    for idx in range(1, 6):
        db.save_video_and_subtitles(
            VideoRecord(
                bvid=f"BV1BREAK000{idx}",
                page=1,
                cid=700 + idx,
                up_name="嘉然",
                title=f"熔断测试{idx}",
                pub_date=f"2026-12-1{idx}",
                duration_sec=600,
                subtitle_status="no_subtitle",
            ),
            [],
        )

    class FakeClient:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_audio_stream_urls(self, bvid, cid):
            return ["https://example.com/a.m4a"]

        def download_stream_file(self, urls, out_path, **kw):
            out_path.write_bytes(b"m4a")
            return out_path

        def close(self):
            pass

    monkeypatch.setattr(mod, "BilibiliClient", FakeClient)
    monkeypatch.setattr(mod, "convert_to_16k_wav", lambda src, dst, **kw: dst.write_bytes(b"RIFF") and dst or dst)

    class DeadVllmEngine(BaseAsrEngine):
        engine_name = "qwen3"
        model_name = "Qwen/Qwen3-ASR-1.7B"
        subtitle_lan = "asr-qwen3-v2-1.7b"
        subtitle_source = "asr_qwen3"
        device = "cuda"
        compute_type = "vllm-bf16"

        def transcribe_file(self, wav_path, **kw):
            raise VllmServiceUnavailableError("connection refused")

    breaker_logs = []
    summary = run_asr_backfill(
        db,
        cfg,
        limit=5,
        engine="qwen3",
        workers=1,
        prefetch=1,
        progress_cb=breaker_logs.append,
        engine_factory=lambda: DeadVllmEngine(),
    )
    assert summary.parts_failed == 2
    assert any("自动熔断" in m for m in breaker_logs)


def test_streaming_wav_vad_spans_and_fatal_oom_classification(tmp_path):
    import importlib.util
    import wave
    from pathlib import Path

    import numpy as np

    from zhijiang_corpus.asr_backfill import segment_wav_spans_for_qwen3

    # Build a synthetic 70-second 16kHz mono WAV with two distinct speech bursts + a 40s long speech burst
    sr = 16000
    total_sec = 70
    arr = np.zeros(sr * total_sec, dtype=np.float32)
    t_axis = np.arange(sr * total_sec, dtype=np.float32) / sr
    # Speech 1: 2s..8s
    arr[2 * sr : 8 * sr] = 0.25 * np.sin(2.0 * np.pi * 440.0 * t_axis[2 * sr : 8 * sr])
    # Speech 2: 15s..55s (40s continuous -> must be split by energy valley into <= 24s spans)
    arr[15 * sr : 55 * sr] = 0.25 * np.sin(2.0 * np.pi * 330.0 * t_axis[15 * sr : 55 * sr])
    # Slight dip around 35s to give a clear energy valley
    arr[34 * sr : 36 * sr] *= 0.05

    wav_path = tmp_path / "long_streaming.wav"
    pcm = np.clip(arr * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    spans = segment_wav_spans_for_qwen3(
        wav_path,
        max_chunk_sec=24.0,
        use_silero_vad=False,
        block_sec=20.0,
    )
    assert len(spans) >= 3
    for s, e in spans:
        assert 0.0 <= s < e <= total_sec + 0.01
        assert (e - s) <= 24.5

    # Verify vLLM server classifies unrecovered CUDA OOM as fatal so watchdog restarts cleanly
    srv_path = Path(__file__).resolve().parent.parent / "scripts" / "wsl_qwen3_vllm_server.py"
    spec = importlib.util.spec_from_file_location("wsl_qwen3_vllm_server_fatal", srv_path)
    srv_mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(srv_mod)

    assert srv_mod._is_fatal_engine_error(RuntimeError("CUDA out of memory. Tried to allocate 364.00 MiB"))
    assert srv_mod._is_fatal_engine_error(RuntimeError("EngineDeadError: EngineCore encountered an issue"))
    assert not srv_mod._is_fatal_engine_error(ValueError("bad audio format"))


def test_qwen3_member_context_time_and_scene_gating():
    from zhijiang_corpus.asr_backfill import build_qwen3_member_context

    # 2026 嘉然单播：前置嘉然/然宝/嘉心糖/糖糖/戴安娜，严禁注入过期旧词「珈乐」导致句尾幻觉
    ctx_2026 = build_qwen3_member_context(
        up_name="嘉然",
        title="【直播回放】【3D】梗天使2026版 2026年12月17日20点场",
        pub_date="2026-12-17",
        scene_type="solo",
    )
    assert ctx_2026.startswith("嘉然、")
    for tok in ("嘉然", "然宝", "嘉心糖", "糖糖", "戴安娜", "一个魂"):
        assert tok in ctx_2026
    assert "珈乐" not in ctx_2026

    # 2022-05-10 及之前老场次：仍保留「珈乐」与「皇珈骑士」
    ctx_2022 = build_qwen3_member_context(
        up_name="嘉然",
        title="【直播回放】日常",
        pub_date="2022-03-01",
        scene_type="solo",
    )
    assert "珈乐" in ctx_2022
    assert "皇珈骑士" in ctx_2022

    # 团播场次即便标题不含“团播”关键词，也能根据 scene_type='group' 注入全体在役成员与粉丝名
    ctx_group = build_qwen3_member_context(
        up_name="嘉然",
        title="【直播回放】【3D】蓦然回首毕业季 2025年06月14日19点场",
        pub_date="2025-06-16",
        scene_type="group",
    )
    for tok in ("嘉心糖", "贝极星", "星宝", "奶淇琳", "心球仪", "小海诺", "顶碗人"):
        assert tok in ctx_group
    assert "珈乐" not in ctx_group


def test_fusion_never_overwrites_correct_qwen_hotwords_or_injects_homophone_dups():
    # 1) Singing region where Official has fuller Chinese lyrics overall, EXCEPT:
    #    - Line at 104-108s: Official garbles hotwords ("♪ 家人和夹心糖果 ♪"), Qwen3 got them right ("嘉然和嘉心糖一起唱！")
    #    - Short 3s spoken interlude at 108.5-111.5s: Official has unpunctuated typo, Qwen3 has punctuated spoken line
    # 2) Spoken region with slight timestamp drift (0s overlap):
    #    - Qwen3: "嘉然跑了！" (200-201.2s) vs Official drifted: "家人跑了" (201.4-202.4s)
    #    - Qwen3: "嘉心糖能飞。" (220-221.2s) vs Official drifted: "假心它能飞" (221.4-222.4s)
    qwen = [
        {"start_sec": 100.0, "end_sec": 102.0, "content": "哼唱", "speaker_name": "嘉然", "speaker_conf": 0.9},
        {"start_sec": 104.2, "end_sec": 107.8, "content": "嘉然和嘉心糖一起唱！", "speaker_name": "嘉然", "speaker_conf": 0.95},
        {"start_sec": 108.5, "end_sec": 111.2, "content": "谢谢宝宝们送的礼物！", "speaker_name": "嘉然", "speaker_conf": 0.95},
        {"start_sec": 200.0, "end_sec": 201.2, "content": "嘉然跑了！", "speaker_name": "嘉然", "speaker_conf": 0.95},
        {"start_sec": 220.0, "end_sec": 221.2, "content": "嘉心糖能飞。", "speaker_name": "嘉然", "speaker_conf": 0.95},
    ]
    official = [
        {"start_sec": 100.0, "end_sec": 104.0, "content": "♪ 第一段完整中文歌词非常长 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 104.0, "end_sec": 108.0, "content": "♪ 大家喜欢和水果夹心糖果一起唱 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 108.4, "end_sec": 111.3, "content": "谢谢宝宝送的礼物", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 112.0, "end_sec": 116.0, "content": "♪ 第三段完整中文歌词继续唱下去 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 116.0, "end_sec": 120.0, "content": "♪ 第四段完整中文歌词完美收尾 ♪", "speaker_name": "嘉然", "speaker_conf": 0.8},
        # Slight timestamp drift with garbled homophones (0s overlap, raw char sim < 0.58)
        {"start_sec": 201.4, "end_sec": 202.4, "content": "一家人跑了", "speaker_name": "嘉然", "speaker_conf": 0.8},
        {"start_sec": 221.4, "end_sec": 222.4, "content": "假心它能飞", "speaker_name": "嘉然", "speaker_conf": 0.8},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="嘉然", pub_date="2026-12-17", scene_type="solo"
    )
    texts = [r["content"] for r in fused]

    # Pure lyrics from Official still rescued
    assert "♪ 第一段完整中文歌词非常长 ♪" in texts
    assert "♪ 第三段完整中文歌词继续唱下去 ♪" in texts
    # Qwen3 hotword line protected (NOT overwritten by Official's garbled ♪ line!)
    assert "嘉然和嘉心糖一起唱！" in texts
    assert not any("水果夹心糖果" in t for t in texts)
    assert stats.qwen_hotword_protected >= 1
    # Short spoken interlude inside singing region preserved from Qwen3
    assert "谢谢宝宝们送的礼物！" in texts
    assert "谢谢宝宝送的礼物" not in texts
    # Timestamp-drifted homophone official duplicates blocked
    assert "嘉然跑了！" in texts
    assert not any("一家人跑了" in t for t in texts)
    assert "嘉心糖能飞。" in texts
    assert texts.count("嘉心糖能飞") == 0
    assert stats.official_homophone_deduped >= 2


def test_ingest_force_never_downgrades_qwen3_v2_or_fused_to_raw_official(tmp_path):
    from zhijiang_corpus.bilibili_client import SubtitleTrack, VideoInfo, VideoPageInfo
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.ingest import ingest_bvids

    db = CorpusDB(tmp_path / "protect_qwen.db")
    db.init_db()
    cfg = load_config(db_path=tmp_path / "protect_qwen.db")

    # 1) Existing Qwen3 v2 video
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1QWENPROT1",
            page=1,
            cid=901,
            up_name="嘉然",
            pub_date="2026-12-17",
            title="Qwen3保护测试",
            subtitle_lan="asr-qwen3-v2-1.7b",
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1QWENPROT1",
                page=1,
                pub_date="2026-12-17",
                start_sec=10.0,
                end_sec=13.0,
                content="嘉然和嘉心糖一起玩！",
                scene_type="solo",
                source="asr_qwen3",
            )
        ],
    )
    # 2) Existing fused video
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1FUSEPROT2",
            page=1,
            cid=902,
            up_name="嘉然",
            pub_date="2026-12-17",
            title="已融合保护测试",
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1FUSEPROT2",
                page=1,
                pub_date="2026-12-17",
                start_sec=10.0,
                end_sec=13.0,
                content="已融合高质量字幕不可降级。",
                scene_type="solo",
                source=FUSED_SUBTITLE_SOURCE,
            )
        ],
    )

    class _FakeBili:
        has_sessdata = True

        def get_video_info(self, bvid):
            cid = 901 if bvid == "BV1QWENPROT1" else 902
            return VideoInfo(
                bvid=bvid,
                aid=cid,
                title="保护测试",
                desc="",
                up_uid=672328094,
                raw_up_name="嘉然今天吃什么",
                pub_ts=1797465600,
                pub_date="2026-12-17",
                duration_sec=600,
                pages=[VideoPageInfo(page=1, cid=cid, part_title="P1", duration_sec=600)],
            )

        def list_subtitle_tracks(self, bvid, cid):
            return [SubtitleTrack(lan="ai-zh", lan_doc="中文（自动生成）", subtitle_url="https://mock/sub.json", ai_type=1)]

        def pick_subtitle_track(self, tracks, prefer_lans=None):
            return tracks[0]

        def fetch_subtitle_json(self, url):
            return {
                "body": [
                    {"from": 10.0, "to": 13.0, "content": "大家和水果夹心糖果一起玩"},
                    {"from": 30.0, "to": 33.0, "content": "官方补漏句"},
                ]
            }

    ingest_bvids(
        db,
        cfg,
        ["BV1QWENPROT1", "BV1FUSEPROT2"],
        up_name_override="嘉然",
        force=True,
        client=_FakeBili(),
    )

    v1 = db.get_video("BV1QWENPROT1", 1)
    assert v1["subtitle_lan"] == FUSED_SUBTITLE_LAN
    with db.session() as conn:
        t1 = [r[0] for r in conn.execute("SELECT content FROM subtitles WHERE bvid='BV1QWENPROT1' ORDER BY start_sec")]
        t2 = [r[0] for r in conn.execute("SELECT content FROM subtitles WHERE bvid='BV1FUSEPROT2' ORDER BY start_sec")]
    assert "嘉然和嘉心糖一起玩！" in t1
    assert "官方补漏句" in t1
    assert not any("水果夹心糖果" in x for x in t1)

    v2 = db.get_video("BV1FUSEPROT2", 1)
    assert v2["subtitle_lan"] == FUSED_SUBTITLE_LAN
    assert t2 == ["已融合高质量字幕不可降级。"]


def test_refuse_existing_fused_part_fetches_fresh_official_and_preserves_speakers(
    tmp_path, monkeypatch
) -> None:
    """对已融合分 P 强行 official_fuse 重融时，应从 B 站重拉纯官方轨融合，并从旧 DB 继承声纹发言人."""
    import json
    from zhijiang_corpus import asr_backfill as ab
    from zhijiang_corpus.bilibili_client import SubtitleTrack
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.subtitle_fusion import (
        FUSED_SUBTITLE_LAN,
        FUSED_SUBTITLE_SOURCE,
    )

    db = CorpusDB(tmp_path / "refuse.db")
    db.init_db()
    cfg = load_config()
    bvid = "BV1REFUSE999"

    db.save_video_and_subtitles(
        VideoRecord(
            bvid=bvid,
            page=1,
            cid=777,
            up_name="嘉然",
            pub_date="2026-12-17",
            title="旧融合重跑测试",
            duration_sec=120,
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
            voiceprint_status="ok",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid=bvid,
                page=1,
                pub_date="2026-12-17",
                start_sec=10.0,
                end_sec=13.0,
                content="旧融合遗留的错误行",
                scene_type="solo",
                speaker_name="嘉然",
                speaker_conf=0.92,
                source=FUSED_SUBTITLE_SOURCE,
            ),
            SubtitleRow(
                up_name="嘉然",
                bvid=bvid,
                page=1,
                pub_date="2026-12-17",
                start_sec=40.0,
                end_sec=44.0,
                content="♪ 旧演唱行 ♪",
                scene_type="solo",
                speaker_name="嘉然",
                speaker_conf=0.88,
                source=FUSED_SUBTITLE_SOURCE,
            ),
        ],
    )
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET voiceprint_status = 'ok' WHERE bvid = ? AND page = 1",
            (bvid,),
        )

    class _FakeBiliClient:
        def __init__(self, *args, **kwargs):
            self.has_sessdata = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def list_subtitle_tracks(self, _bvid, _cid):
            return [
                SubtitleTrack(
                    lan="ai-zh",
                    lan_doc="中文（自动生成）",
                    subtitle_url="https://mock/fresh_ai_zh.json",
                    ai_type=1,
                )
            ]

        def pick_subtitle_track(self, tracks, prefer_lans=None):
            return tracks[0]

        def fetch_subtitle_json(self, _url):
            return {
                "body": [
                    {"from": 13.4, "to": 15.8, "content": "你最爱的家人的说话"},
                    {"from": 30.0, "to": 33.0, "content": "纯官方补漏句"},
                ]
            }

        def get_audio_stream_urls(self, _bvid, _cid):
            return ["https://mock/audio.m4a"]

        def download_stream_file(self, _urls, dest, bvid=None):
            dest.write_bytes(b"fake-audio")

    class _FakeEngine(ab.BaseAsrEngine):
        engine_name = "qwen3"
        model_name = "Qwen/Qwen3-ASR-1.7B"
        device = "cpu"
        compute_type = "fp16"
        subtitle_lan = "asr-qwen3-v2-1.7b"
        subtitle_source = "asr_qwen3"

        def transcribe_file(
            self,
            audio_path,
            *,
            initial_prompt="",
            language="zh",
            up_name=None,
            pub_date=None,
            **kwargs,
        ):
            return (
                [
                    ab.CleanedSubtitleItem(start_sec=10.0, end_sec=12.8, content="你最喜欢的嘉然在说话，"),
                ],
                0.1,
            )

    monkeypatch.setattr(ab, "BilibiliClient", _FakeBiliClient)
    monkeypatch.setattr(ab, "convert_to_16k_wav", lambda src, dst: dst.write_bytes(b"fake-wav"))

    summary = ab.run_asr_backfill(
        db,
        cfg,
        target_parts=[(bvid, 1)],
        retranscribe_mode="official_fuse",
        force=True,
        workers=1,
        prefetch=1,
        engine="qwen3",
        engine_factory=_FakeEngine,
    )

    assert summary.parts_ok == 1
    assert summary.parts_fused == 1
    v = db.get_video(bvid, 1)
    assert v["subtitle_lan"] == FUSED_SUBTITLE_LAN
    assert v["voiceprint_status"] == "ok"
    meta = json.loads(v["extra_meta"])
    assert meta["subtitle_fusion"]["official_lan"] == "ai-zh"
    assert meta["subtitle_fusion"]["official_homophone_deduped"] >= 1

    with db.session() as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT start_sec, content, speaker_name FROM subtitles WHERE bvid=? ORDER BY start_sec",
                (bvid,),
            )
        ]
    contents = [r["content"] for r in rows]
    assert "你最喜欢的嘉然在说话，" in contents
    assert "纯官方补漏句" in contents
    assert not any("旧融合遗留" in c for c in contents)
    assert not any("你最爱的家人的说话" in c for c in contents)
    assert all(r["speaker_name"] == "嘉然" for r in rows)


def test_member_slogans_not_dropped_by_context_echo_and_hotwords_present():
    from zhijiang_corpus.asr_backfill import build_qwen3_member_context

    ctx_xinyi = build_qwen3_member_context("心宜", "【2D】杂谈", pub_date="2026-12-20", scene_type="solo")
    ctx_sinuo = build_qwen3_member_context("思诺", "【2D】歌回", pub_date="2026-12-20", scene_type="solo")
    for kw in ("心旷神宜", "心宜不是心仪", "Fiona", "闪耀舞台"):
        assert kw in ctx_xinyi
    for kw in ("思诺snow", "Gladys", "让风传递", "让海听见", "闪耀舞台"):
        assert kw in ctx_sinuo

    slogans = [
        ("心宜", "全宇宙的心球仪们，大家早上好，中午好，晚上好，关注心宜，心旷神宜！"),
        ("心宜", "关注心宜，心旷神宜，我是来自枝江娱乐的心宜 Fiona。"),
        ("心宜", "请关注心宜不是心仪的直播间哦！"),
        ("思诺", "Hello，大家晚上好，让风传递我的思念，让海听见我的声音。"),
        ("思诺", "我是来自枝江娱乐的思诺 Gladys，大家晚上好呀。"),
        ("思诺", "请关注思诺snow，谢谢大家！"),
        ("嘉然", "大家好，这里是 A-SOUL 的嘉然 Diana，关注嘉然，顿顿解馋！"),
        ("贝拉", "大家好，我是贝拉kira，欢迎贝极星们！"),
        ("乃琳", "大家晚上好，我是乃琳 Eileen，冬瓜西瓜哈密瓜，关注乃琳多谢啦！"),
        ("向晚", "大家好，我是向晚大魔王 Ava，顶碗人们晚上好！"),
    ]
    for up, text in slogans:
        solo_ctx = build_qwen3_member_context(up, "单播", pub_date="2026-12-20", scene_type="solo")
        grp_ctx = build_qwen3_member_context(up, "团播", pub_date="2026-12-20", scene_type="group")
        assert _is_qwen3_context_echo(text, solo_ctx) is False
        assert _is_qwen3_context_echo(text, grp_ctx) is False

    assert _is_qwen3_context_echo("小心思、嘉心糖、顶碗人、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True
    assert _is_qwen3_context_echo("贝极星、奶淇琳、小海诺、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True
    assert _is_qwen3_context_echo("拉、乃琳、向晚、心宜、", DEFAULT_ZHIJIANG_QWEN3_CONTEXT) is True


def test_slogan_and_official_id_domain_corrections():
    from zhijiang_corpus.normalizer import apply_domain_corrections

    assert (
        apply_domain_corrections("关注心宜，心旷神怡。", up_name="心宜", pub_date="2026-12-09")
        == "关注心宜，心旷神宜。"
    )
    assert (
        apply_domain_corrections(
            "关注心宜星光声音，我是来自正娱乐的心宜feel呢。", up_name="心宜", pub_date="2026-08-23"
        )
        == "关注心宜，心旷神宜，我是来自枝江娱乐的心宜 Fiona。"
    )
    assert (
        apply_domain_corrections("请关注心宜不是心宜直播间哦。", up_name="心宜", pub_date="2026-12-12")
        == "请关注心宜不是心仪直播间哦。"
    )
    # 正常歌词/成语中的 心旷神怡 不误改
    assert (
        apply_domain_corrections("我站在草原望北京，青青山岗心旷神怡，", up_name="思诺", pub_date="2026-04-10")
        == "我站在草原望北京，青青山岗心旷神怡，"
    )
    assert (
        apply_domain_corrections(
            "暖风传递我的思念，让海听见我的声音。", up_name="思诺", pub_date="2026-12-08"
        )
        == "让风传递我的思念，让海听见我的声音。"
    )
    assert (
        apply_domain_corrections(
            "我是来自浙江娱乐的思诺格拉迪斯，欢迎关注思诺思诺。", up_name="思诺", pub_date="2026-12-01"
        )
        == "我是来自枝江娱乐的思诺Gladys，欢迎关注思诺snow。"
    )
    assert (
        apply_domain_corrections(
            "这里是A-SOUL的嘉然达娜，关注嘉然都能解馋，谢谢。", up_name="嘉然", pub_date="2026-12-12"
        )
        == "这里是A-SOUL的嘉然戴安娜，关注嘉然顿顿解馋，谢谢。"
    )
    assert (
        apply_domain_corrections("搜索贝拉K拉进入主页", up_name="贝拉", pub_date="2026-12-04")
        == "搜索贝拉kira进入主页"
    )
    assert (
        apply_domain_corrections(
            "群演中的心球仪们，大家早上好，中午好，晚上好，关注心心光声音，", up_name="心宜", pub_date="2026-12-12"
        )
        == "全宇宙的心球仪们，大家早上好，中午好，晚上好，关注心宜，心旷神宜，"
    )
    assert (
        apply_domain_corrections(
            "我是来自枝江娱乐的思诺，各位老师大家晚上好呀。", up_name="思诺", pub_date="2026-12-20"
        )
        == "我是来自枝江娱乐的思诺，Gladys大家晚上好呀。"
    )
    # 乃琳仅修复 Eileen，保留粤语口音东嘎西嘎/多贼啦
    assert (
        apply_domain_corrections(
            "我是乃琳艾琳哦，东嘎西嘎哈米嘎，关注乃琳多贼啦！", up_name="乃琳", pub_date="2026-12-11"
        )
        == "我是乃琳 Eileen哦，东嘎西嘎哈米嘎，关注乃琳多贼啦！"
    )










