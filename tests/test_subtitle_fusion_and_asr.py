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
        == "这里是A-SOUL的嘉然 Diana，关注嘉然顿顿解馋，谢谢。"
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


def test_v13_inside_jokes_cp_staff_and_guardrails():
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query

    # 1. A-SOUL / 枝江 / 闪耀舞台 / 运营称呼（驼驼 / 驼姐）
    cases = [
        ("我是A色的乃琳安利哦，东嘎西嘎哈米嘎，关注乃琳多嘴啦！", "嘉然", "2026-11-07",
         "我是A-SOUL的乃琳 Eileen哦，东嘎西嘎哈米嘎，关注乃琳多贼啦！"),
        ("还能在A座的评论区留长评，ASO官方也是枝江娱乐的。", "贝拉", "2026-12-05",
         "还能在A-SOUL的评论区留长评，A-SOUL官方也是枝江娱乐的。"),
        ("浙江聪明二宝和浙江唯一的姐在浙江网吧，但杭州浙江大学和浙江卫视不改。", "贝拉", "2026-10-09",
         "枝江聪明二宝和枝江唯一的姐在枝江网吧，但杭州浙江大学和浙江卫视不改。"),
        ("一总，这是关于山药舞台的项目报告，请托姐和坨坨过目。", "心宜", "2026-05-09",
         "宜总，这是关于闪耀舞台的项目报告，请驼姐和驼驼过目。"),
        ("肉坨坨和一坨坨不改，委托姐、拜托姐姐、洒脱姐也不改，妥姐拖姐和坨姐改成驼姐。", "乃琳", "2026-09-11",
         "肉坨坨和一坨坨不改，委托姐、拜托姐姐、洒脱姐也不改，驼姐驼姐和驼姐改成驼姐。"),
        # 2. 乃琳系（小琳 / 小琳得志 / 乃琳困 / 乃王木木 / 乃比 / 乃姐 / 奶淇琳）
        ("对于小林来说，小林小林真可爱，给小林德志打分！但《小林家的龙女仆》不改，小林莎老师修正为小连杀老师。", "乃琳", "2026-09-19",
         "对于小琳来说，小琳小琳真可爱，给小琳得志打分！但《小林家的龙女仆》不改，小连杀老师修正为小连杀老师。"),
        ("感谢枝江唯一的姐和乃琳坤、奶离困，欢迎关注乃琳奎和奶王木木，谢谢奶精灵与奶昔林！", "乃琳", "2026-12-13",
         "感谢枝江唯一的姐和乃琳困、乃琳困，欢迎关注乃琳Queen和乃王木木，谢谢奶淇琳与奶淇琳！"),
        ("谢谢奶比和奶姐，但奶奶姐姐和老奶奶比我身体好不改。", "嘉然", "2022-06-25",
         "谢谢乃比和乃姐，但奶奶姐姐和老奶奶比我身体好不改。"),
        # 3. 嘉然系（王嘉然 / 毕嘉然 / 然总 / 然部长 / 然不长 / 梗天使 / 嘉然 Diana / 顿顿解馋）
        ("这里是A-SOUL嘉然的安娜，关注嘉然顿顿检查，谢谢加星糖和嘉兴堂！", "嘉然", "2026-09-23",
         "这里是A-SOUL嘉然 Diana，关注嘉然顿顿解馋，谢谢嘉心糖和嘉心糖！"),
        ("王家人、毕家人、冉总、冉部长、燃不长和耿天使都是嘉然梗，但总结完毕，家人不改。", "嘉然", "2026-12-15",
         "王嘉然、毕嘉然、然总、然部长、然不长和梗天使都是嘉然梗，但总结完毕，家人不改。"),
        # 4. 贝拉系（贝拉kira / 贝极星 / 战双帕弥什）
        ("关注贝拉T啦和贝拉提拉，谢谢贝极极、贝奇星和被吉星，但贝极辛苦了不改。", "贝拉", "2026-02-05",
         "关注贝拉kira和贝拉kira，谢谢贝极星、贝极星和贝极星，但贝极辛苦了不改。"),
        ("指挥官爱站双，在战霜里驱逐帕米什，但一站双手一举不改。", "贝拉", "2026-12-12",
         "指挥官爱战双，在战双里驱逐帕弥什，但一站双手一举不改。"),
        # 5. 向晚系（小晚 / 晚比 / 晚宝 / 晚指导 / 晚言晚语 / 向晚大魔王 / 王向晚）
        ("向往大魔王、王向往、笑晚和丁万仁，小婉小碗、玩比玩笔碗比完比、玩宝、玩指导和婉言婉语。", "向晚", "2023-12-16",
         "向晚大魔王、王向晚、向晚和顶碗人，小晚小晚、晚比晚比晚比晚比、晚宝、晚指导和晚言晚语。"),
        # 保护向晚退团后与日常语境（心宜游戏角色小婉 / 一小碗 / 像小碗 / 看完比赛 / 玩宝可梦 / 委婉指导）
        ("我们陪小婉考大学，吃一小碗姜茶，像小碗一样，看完比赛去玩宝可梦，委婉指导一下。", "心宜", "2025-05-23",
         "我们陪小婉考大学，吃一小碗姜茶，像小碗一样，看完比赛去玩宝可梦，委婉指导一下。"),
        # 6. 珈乐系（修复 A-SOUL / 珈乐 场次遗漏 + 王力口乐 + Carol 珈乐）
        ("这里是卡若嘉乐，也叫王力可乐，欢迎皇家骑士来到嘉乐的直播间。", "珈乐", "2021-07-15",
         "这里是Carol 珈乐，也叫王力口乐，欢迎皇珈骑士来到珈乐的直播间。"),
        ("王嘉乐和皇家骑士在团播，但2022年5月后不再替嘉乐和王力可乐。", "A-SOUL", "2022-04-23",
         "王珈乐和皇珈骑士在团播，但2022年5月后不再替珈乐和王力口乐。"),
        # 7. CP 名与 CP 粉丝名（乃贝 / 喜拉乃 / 嘉晚饭 / 果丹皮）
        ("奶贝双播宠洗拉奶和希拉奶，还有喜拉奶，加晚饭和果单皮也超甜；但老奶奶贝拉、多加碗饭、人家晚饭不改。", "乃琳", "2026-04-24",
         "乃贝双播宠喜拉乃和喜拉乃，还有喜拉乃，嘉晚饭和果丹皮也超甜；但老奶奶贝拉、多加碗饭、人家晚饭不改。"),
        # 8. 心宜 & 思诺（小海豹 / 宜总 / 宜姐 / 宜宝 / 今日宜心动 / 沦陷讯号 / 爱七日）
        ("小海报邮箱和粉丝小海宝，祝怡总、怡姐和已宝《沦陷信号》大卖，发今日已心动；偶像小海报和依依宝宝不改。", "心宜", "2026-11-08",
         "小海豹邮箱和粉丝小海豹，祝宜总、宜姐和宜宝《沦陷讯号》大卖，发今日宜心动；偶像小海报和依依宝宝不改。"),
        ("今天是我们的爱妻日，有小七陪思诺！", "思诺", "2026-11-27",
         "今天是我们的爱七日，有小七陪思诺！"),
        # 9. 高频播映游戏（鸣潮 / 爱弥斯），严格保护明朝历史与诗词歌词
        ("刚入坑明朝三点一，抽了满练艾米斯！", "乃琳", "2026-07-22",
         "刚入坑鸣潮三点一，抽了满练爱弥斯！"),
        ("明朝时期的龙须面、明朝花瓶、明朝人、明朝那些事儿、大明朝、今朝思，明朝恋、♪ 明朝雨未熄 ♪ 全部保留。", "贝拉", "2026-10-16",
         "明朝时期的龙须面、明朝花瓶、明朝人、明朝那些事儿、大明朝、今朝思，明朝恋、♪ 明朝雨未熄 ♪ 全部保留。"),
        # 10. 歧义梗（保洁阿姨 / 搪瓷碗 / 欧欧娜）保持原文不误伤，交由 Tier 3 模糊搜索扩展
        ("保洁阿姨来打扫卫生，用搪瓷碗喝热水；今天是菲菲娜还是欧欧娜？", "心宜", "2026-02-28",
         "保洁阿姨来打扫卫生，用搪瓷碗喝热水；今天是菲菲娜还是欧欧娜？"),
        # 11. 第二轮新增规则（驼子 / 困老师 / Ava Ava / 晚姐 / 宜宜 / 小海诺们 / A兽A首 / 切片man / 千咲守岸人维里奈）
        ("被坨子炸掉了，但大胖坨子不改；谢谢坤老师，但杨坤老师不改；期待A首和A兽队长，切片慢剪得快！", "心宜", "2026-08-19",
         "被驼子炸掉了，但大胖坨子不改；谢谢困老师，但杨坤老师不改；期待A-SOUL和A-SOUL队长，切片man剪得快！"),
        ("A八八A八，这里是A-SOUL的向晚；A娃娃A娃向晚，婉姐和碗姐都来了！像玩笔一样闪耀。", "向晚", "2023-12-25",
         "Ava Ava，这里是A-SOUL的向晚；Ava Ava向晚，晚姐和晚姐都来了！像晚比一样闪耀。"),
        ("怡怡今天好开心，但怡怡文不改；大家晚上好，小海那么晚上好，小海那们晚上好！", "思诺", "2026-07-28",
         "宜宜今天好开心，但怡怡文不改；大家晚上好，小海诺们晚上好，小海诺们晚上好！"),
        ("千笑、千孝、守暗人和维丽奈都是鸣潮角色，但影之刃零的花千笑不改。", "乃琳", "2026-11-29",
         "千咲、千咲、守岸人和维里奈都是鸣潮角色，但影之刃零的花千笑不改。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        # 幂等性保障
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    # 11. Tier 3 模糊搜索扩展校验
    for term, must_include in [
        ("小琳", "小林"),
        ("驼姐", "托姐"),
        ("喜拉乃", "喜拉奶"),
        ("嘉晚饭", "加晚饭"),
        ("爱弥斯", "艾米斯"),
        ("鸣潮", "明朝"),
        ("保洁阿宜", "保洁阿姨"),
        ("糖瓷碗", "搪瓷碗"),
    ]:
        _, expanded = build_fuzzy_fts_query(term, fuzzy=True)
        assert must_include in expanded.get(term, []), f"{term} fuzzy expansion missing {must_include}: {expanded}"


def test_v14_diana_dina_and_multi_domain_corrections():
    """v1.4：验证嘉然 Diana、蒂娜/Dina、V圈联动、鸣潮、战双/单机、共看动画及歌手多领域纠词与零误伤防线。"""
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query

    cases = [
        # 1. 嘉然 Diana 规范化 + 独立戴安娜限老团且保护王妃/神奇女侠/皎月/电影角色
        ("大家好，我是A-SOUL嘉然戴安娜，也叫嘉然丹娜和家人丹娜，关注嘉然顿顿佳餐！", "嘉然", "2026-08-01",
         "大家好，我是A-SOUL嘉然 Diana，也叫嘉然 Diana和嘉然 Diana，关注嘉然顿顿解馋！"),
        ("感谢戴安娜和达安娜的舞台，但戴安娜王妃、戴安娜王后、皎月女神戴安娜和神奇女侠不改。", "贝拉", "2026-08-01",
         "感谢Diana和Diana的舞台，但戴安娜王妃、戴安娜王后、皎月女神戴安娜和神奇女侠不改。"),
        ("电影里的戴安娜出场了，心宜和思诺直播间独立戴安娜不改。", "心宜", "2026-08-01",
         "电影里的戴安娜出场了，心宜和思诺直播间独立戴安娜不改。"),
        # 2. 蒂娜 / Dina 内部梗（保护迪迦奥特曼“把迪娜带回”与手风琴“康斯坦丁娜”）
        ("嘉然1.0叫迪娜也叫丁娜，这就是蒂娜梗！", "嘉然", "2026-05-01",
         "嘉然1.0叫蒂娜也叫蒂娜，这就是蒂娜梗！"),
        ("迪迦把迪娜带回了基地，拉起康斯坦丁娜手风琴。", "贝拉", "2026-05-01",
         "迪迦把迪娜带回了基地，拉起康斯坦丁娜手风琴。"),
        # 3. 枝江生态 / 直播弹幕 / V圈联动
        ("大家来瑞平一下这段骚皮操作，感谢建长礼物！", "乃琳", "2026-09-01",
         "大家来锐评一下这段臊皮操作，感谢舰长礼物！"),
        ("阿操、奶草和碗草都在，还有永初塔飞和塔飞联动，但高塔飞过去不改。", "嘉然", "2026-09-01",
         "阿草、乃草和晚草都在，还有永雏塔菲和塔菲联动，但高塔飞过去不改。"),
        ("谢谢鹿早、路早和右恩来玩！", "心宜", "2026-09-01",
         "谢谢露早、露早和柚恩来玩！"),
        # 4. 鸣潮角色与地名（高覆盖 + 保护日常词与跨作词）
        ("林奈、碎主、拉古纳、卡提西亚、克莱塔和黎纳西塔都在星剧学院！", "乃琳", "2026-09-01",
         "琳奈、岁主、拉古那、卡提希娅、珂莱塔和黎那汐塔都在星炬学院！"),
        ("动画里的林奈子在贝拉直播间不改成琳奈。", "贝拉", "2025-09-01",
         "动画里的林奈子在贝拉直播间不改成琳奈。"),
        ("泰提斯、路帕、七秋、坎特雷拉、加贝丽娜、程霄山、生骸和黑海案都打完了。", "嘉然", "2026-09-01",
         "泰缇斯、露帕、七丘、坎特蕾拉、嘉贝莉娜、乘霄山、声骸和黑海岸都打完了。"),
        ("赤霞和泱泱陪我逛拉海诺，福洛洛、求远、路赫斯、向里要、莫特菲、奥古斯特还有千校和守安人！", "乃琳", "2026-09-01",
         "炽霞和秧秧陪我逛拉海洛，弗洛洛、仇远、陆赫斯、相里要、莫特斐、奥古斯塔还有千咲和守岸人！"),
        ("赤霞珠红酒、泱泱五千年、舍近求远全部保留原样。", "思诺", "2026-09-01",
         "赤霞珠红酒、泱泱五千年、舍近求远全部保留原样。"),
        # 5. 战双 / 终末地 / 纸嫁衣 / 三角洲 / 只狼 / 影之刃零 / 丝之歌 / 生化危机
        ("战双里拉米亚、七石、灰鸭、维拉、韩英、塞琳娜、帮比娜塔、路西亚和卡列蒂娜，在中末地选佩利卡，但塞维拉不改。", "贝拉", "2026-09-01",
         "战双里拉弥亚、七实、灰鸦、薇拉、含英、赛琳娜、邦比娜塔、露西亚和卡列尼娜，在终末地选佩丽卡，但塞维拉不改。"),
        ("去哈弗克打零号大巴，再看聂莫离、贤一郎、左伤、思之歌和李昂！", "嘉然", "2026-09-01",
         "去哈夫克打零号大坝，再看聂莫黎、弦一郎、左殇、丝之歌和里昂！"),
        # 6. 放映室共看动画（按主播放映归属精确隔离）
        ("韩丽在黄风谷认识李飞宇、莫大夫、南宫晚、心如音、莫彩环，后来去演月宗和乱心海见大眼神君。", "思诺", "2026-09-01",
         "韩立在黄枫谷认识厉飞雨、墨大夫、南宫婉、辛如音、墨彩环，后来去掩月宗和乱星海见大衍神君。"),
        ("黑神话悟空里的黄风谷在嘉然直播间保持黄风谷不改。", "嘉然", "2026-09-01",
         "黑神话悟空里的黄风谷在嘉然直播间保持黄风谷不改。"),
        ("少安和蓝飞鸿比厨艺，姚辉、居间会、杰德、迪加、掘井和加古拉来了，还找到盘库宝盒！但少安毋躁和蹦迪加一不改。", "贝拉", "2026-10-15",
         "绍安和兰飞鸿比厨艺，遥辉、居间惠、捷德、迪迦、堀井和伽古拉来了，还找到潘库宝盒！但少安毋躁和蹦迪加一不改。"),
        # 7. 歌回 / KTV 常见歌手（保护调侃“陶吉吉”）
        ("今天唱陶哲、徐嘉莹、陈其贞、米金玄师、黄玲的歌、代佩妮和邓子琪，但不改陶吉吉。", "乃琳", "2026-09-01",
         "今天唱陶喆、徐佳莹、陈绮贞、米津玄师、黄龄的歌、戴佩妮和邓紫棋，但不改陶吉吉。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    # Tier 3 模糊搜索扩展校验（含嘉然 Diana、蒂娜/Dina 及多领域核心词）
    for term, must_include in [
        ("嘉然Diana", "嘉然戴安娜"),
        ("蒂娜", "Dina"),
        ("Dina", "蒂娜"),
        ("琳奈", "林奈"),
        ("卡提希娅", "卡提西亚"),
        ("岁主", "碎主"),
        ("陶喆", "陶哲"),
        ("锐评", "瑞平"),
    ]:
        _, expanded = build_fuzzy_fts_query(term, fuzzy=True)
        assert must_include in expanded.get(term, []), f"{term} fuzzy expansion missing {must_include}: {expanded}"


def test_v15_deep_internal_memes_and_live_slang():
    """v1.5：验证深度内部梗（成员外号/CP/枝江世界观/Staff驼族/直播术语/经典宅舞曲目）与零误伤保护。"""
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query

    cases = [
        # 1. 心宜 Fiona 规范化（含防误伤贝拉游戏 NPC 菲奥娜）
        ("祝心菲欧娜和菲欧娜公主生日快乐，飞欧娜女士棒棒！心球姨、乙宝、伊总、易总都来啦。", "心宜", "2026-11-28",
         "祝心宜 Fiona和Fiona公主生日快乐，Fiona女士棒棒！心球仪、宜宝、宜总、宜总都来啦。"),
        ("菲奥娜已经把定位发给我了，贝拉游戏里的菲奥娜不改。", "贝拉", "2026-01-24",
         "菲奥娜已经把定位发给我了，贝拉游戏里的菲奥娜不改。"),
        ("遇到火星乙宝，容易变成光明的火炬，保持火星宜宝！", "思诺", "2025-03-10",
         "遇到火星宜宝，容易变成光明的火炬，保持火星宜宝！"),
        # 2. 嘉然 / 乃琳 / 向晚 / 珈乐 深度内部梗与 CP
        ("盛嘉然、王嘉仁和人部长来了，但任嘉仁不改。", "嘉然", "2026-12-15",
         "圣嘉然、王嘉然和然部长来了，但任嘉仁不改。"),
        ("欢迎来到奶一工作室，林总和伊总、林姐、玲姐、玲玲和坤坤坤坤都在！但格林总、武林总指挥、林林总总、麦玲玲不改。", "乃琳", "2026-07-09",
         "欢迎来到乃依工作室，琳总和宜总、琳姐、琳姐、琳琳和困困困困都在！但格林总、武林总指挥、林林总总、麦玲玲不改。"),
        ("心宜物流游戏里的林总不改，陈兰坤坤坤与带坤坤也不改。", "心宜", "2024-11-25",
         "心宜物流游戏里的林总不改，陈兰坤坤坤与带坤坤也不改。"),
        ("各位碗总们、碗宝们、完笔和万指导，看看汉次方、唐瓷碗、奶杯、吸拉奶、喜拉奶、嘉碗饭和晚辈乐然琳！但考完笔试和牛奶杯不改。", "向晚", "2023-06-29",
         "各位晚总们、晚宝们、晚比和晚指导，看看憨次方、糖瓷碗、乃贝、喜拉乃、喜拉乃、嘉晚饭和晚贝乐然琳！但考完笔试和牛奶杯不改。"),
        ("王立可乐和一哥魂在2021年团播。", "A-SOUL", "2021-06-20",
         "王力口乐和一个魂在2021年团播。"),
        # 3. 枝江世界观与 Staff 驼族内部梗
        ("我们在枝江学员、浙江学员、浙江大楼、浙江百科、浙江综艺、浙江好声音、浙江大头、浙江口人魔和浙江醋鱼！", "嘉然", "2026-07-08",
         "我们在枝江学院、枝江学院、枝江大楼、枝江百科、枝江综艺、枝江好声音、枝江大头、枝江口人魔和枝江醋鱼！"),
        ("姐姐坨、姐姐托、姐姐拖、企鹅坨、企鹅托、领导坨、妈妈坨、剪辑坨、导演托、村民A坨、B坨、枝江醋坨、黑白坨、黑坨白坨、驼驼坨、坨老师、托托老师、坨神、我们的坨和土坨都辛苦了！", "心宜", "2026-11-12",
         "姐姐驼、姐姐驼、姐姐驼、企鹅驼、企鹅驼、领导驼、妈妈驼、剪辑驼、导演驼、村民A驼、B驼、枝江醋驼、黑白驼、黑驼白驼、驼驼驼、驼老师、驼驼老师、驼神、我们的驼和驼驼都辛苦了！"),
        ("小姐姐拖鞋掉了，模拟考古他是一个土坨，是一大坨东西，这些全部保留！", "心宜", "2025-09-21",
         "小姐姐拖鞋掉了，模拟考古他是一个土坨，是一大坨东西，这些全部保留！"),
        ("月华娱乐的零镜少女和二七生，山腰舞台加油，但五二七生日不改。", "心宜", "2026-03-20",
         "乐华娱乐的灵境少女和二期生，闪耀舞台加油，但五二七生日不改。"),
        # 4. 直播形态 / V圈社区黑话 / 经典宅舞神曲
        ("明天二弟哥回、三弟哥回、二弟双波、老哥哥回、甜哥回、杂谈会、电台会、单波、双波和B线直播！", "思诺", "2026-07-16",
         "明天2D歌回、3D歌回、2D双播、老歌歌回、甜歌回、杂谈回、电台回、单播、双播和B限直播！"),
        ("铁哥回来了，USB线断了，电台会放音乐，战双波纳奇和不同阶段全部保留。", "贝拉", "2026-03-17",
         "铁哥回来了，USB线断了，电台会放音乐，战双波纳奇和不同阶段全部保留。"),
        ("七点一万同街和五千同阶，咱们企业式、个人式、相推，看弹幕机瑞评，难崩崩不住蹦不住，磕CP发言文字，射牛限充讲地域笑话，管人吃值球爆言白烂小卡拉咪！", "乃琳", "2026-01-10",
         "七点一万同接和五千同接，咱们企业势、个人势、箱推，看弹幕姬锐评，难绷绷不住绷不住，嗑CP发颜文字，社牛现充讲地狱笑话，管人痴直球暴言摆烂小卡拉米！"),
        ("互相推荐歌曲、家族企业是吧、射牛压死全部保留。", "贝拉", "2026-11-04",
         "互相推荐歌曲、家族企业是吧、射牛压死全部保留。"),
        ("今晚跳桃园恋歌、季明月和达拉崩巴，再打下空部长与下空半星！", "乃琳", "2025-12-25",
         "今晚跳桃源恋歌、寄明月和达拉崩吧，再打夏空部长与夏空伴星！"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    # Tier 3 模糊搜索扩展校验
    for term, must_include in [
        ("心宜Fiona", "心宜菲欧娜"),
        ("憨次方", "汉次方"),
        ("枝江学院", "枝江学员"),
        ("姐姐驼", "姐姐坨"),
        ("乃依工作室", "乃一工作室"),
        ("乃依工作室", "奶一工作室"),
        ("同接", "同街"),
        ("难绷", "难崩"),
        ("桃源恋歌", "桃园恋歌"),
    ]:
        _, expanded = build_fuzzy_fts_query(term, fuzzy=True)
        assert must_include in expanded.get(term, []), f"{term} fuzzy expansion missing {must_include}: {expanded}"


def test_fusion_blocks_foreign_song_cjk_soramimi_and_preserves_japanese_kanji():
    """复现 BV1WmUrzwEhc《雪の華》场景：官方 ai-zh 把日语歌唱成纯汉字空耳，绝不能覆盖 Qwen3 日语轨或跨间奏残留."""
    qwen = [
        # Verse 1 (2720-2806s): Qwen3 识别出部分日语歌词（含假名与日语汉字）
        {"start_sec": 2772.3, "end_sec": 2775.2, "content": "季節が来る。", "speaker_name": "心宜", "speaker_conf": 0.9},
        {"start_sec": 2776.0, "end_sec": 2780.2, "content": "今年、最初の雪の華を", "speaker_name": "心宜", "speaker_conf": 0.9},
        {"start_sec": 2798.4, "end_sec": 2801.3, "content": "ただ、君を愛してる", "speaker_name": "心宜", "speaker_conf": 0.9},
        {"start_sec": 2802.2, "end_sec": 2806.5, "content": "心からそう思った。", "speaker_name": "心宜", "speaker_conf": 0.9},
        # Verse 2 (2819-2860s): 隔了 13s 间奏，该段 Qwen3 仅识别出一条无假名短句，但属于同一首日语歌
        {"start_sec": 2827.3, "end_sec": 2829.5, "content": "那样的気持", "speaker_name": "心宜", "speaker_conf": 0.8},
        # Chorus 3 (2976-2982s): Qwen3 再次识别出日语假名
        {"start_sec": 2976.8, "end_sec": 2979.3, "content": "真っ白な雪の華、", "speaker_name": "心宜", "speaker_conf": 0.9},
    ]
    official = [
        # Verse 1 官方 100% 汉字空耳乱码
        {"start_sec": 2720.9, "end_sec": 2729.4, "content": "♪ 努比的歌给我或者和你那的别有一米诺 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2729.4, "end_sec": 2733.9, "content": "♪ 那个我给你多一点的 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2738.8, "end_sec": 2744.0, "content": "♪ 我知道搜把你的大脑了 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2757.8, "end_sec": 2760.3, "content": "♪ 你有一个习大 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2762.2, "end_sec": 2766.3, "content": "♪ 索罗嗦都可起 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2781.1, "end_sec": 2787.6, "content": "♪ 我到底有你说的那个没第一的 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2787.6, "end_sec": 2793.0, "content": "♪ 可能都给你夕阳 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        # Verse 2 (隔 13s 间奏，无中文口语聊天) 官方纯汉字空耳乱码
        {"start_sec": 2819.2, "end_sec": 2825.5, "content": "♪ 给你个一律多但哪个多寂寞 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2832.5, "end_sec": 2838.6, "content": "♪ 可不能一比格因此马代莫记得此子亦的刻孤独 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2841.6, "end_sec": 2845.5, "content": "♪ 我一诺我的一理由 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        # Chorus 3 官方纯汉字空耳乱码
        {"start_sec": 2959.0, "end_sec": 2966.7, "content": "♪ 一得得KIMI都自动婆罗麻麻衣衣袖泥 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2966.7, "end_sec": 2967.5, "content": "♪ 意大利 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 2984.2, "end_sec": 2987.3, "content": "♪ 我记得我一个朋友 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="心宜", pub_date="2026-12-22", scene_type="solo"
    )
    texts = [r["content"] for r in fused]

    # 全部 13 条官方日语空耳乱码（含间奏后无假名的 Verse 2）均应被拦截
    assert stats.official_foreign_music_dropped == len(official)
    assert stats.official_singing_kept == 0
    for bad in ("努比的歌", "搜把你的大脑", "习大", "索罗嗦", "马代莫", "自动婆罗", "意大利"):
        assert not any(bad in t for t in texts), f"Leaked soramimi {bad!r} in {texts}"

    # Qwen3 日语行应 100% 保留，且保留原汁原味日语汉字（不被 zhconv 改成 爱/华）
    assert "今年、最初の雪の華を" in texts
    assert "ただ、君を愛してる" in texts
    assert "真っ白な雪の華、" in texts


def test_fusion_drops_isolated_instrumental_hallucination_and_keeps_zh_chorus():
    """复现《冷雨夜》贝斯 Solo 中 7.68s 外孤立的 `♪ 声东 ♪` 及孤立单字 `♪ 为 ♪` 拦截，同时保留正常中文/粤语演唱."""
    qwen = [
        {"start_sec": 1999.3, "end_sec": 2002.2, "content": "冷雨夜我在你身边，", "speaker_name": "心宜", "speaker_conf": 0.9},
        {"start_sec": 2003.0, "end_sec": 2004.5, "content": "盼望你会知。", "speaker_name": "心宜", "speaker_conf": 0.9},
    ]
    official = [
        # 贝斯 Solo 间奏里距离副歌 7.68s 的孤立 2 字幻觉（无 Qwen3 重叠）-> 应丢弃
        {"start_sec": 1989.36, "end_sec": 1991.64, "content": "♪ 声东 ♪", "speaker_name": "心宜", "speaker_conf": 0.5},
        # 紧邻副歌正常演唱 -> 应保留（且与 Qwen3 无重叠的句补入）
        {"start_sec": 1999.32, "end_sec": 2002.20, "content": "♪ 冷雨夜我在你身边 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
        {"start_sec": 2005.42, "end_sec": 2007.10, "content": "♪ 可知道我的心 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
        {"start_sec": 2008.22, "end_sec": 2010.06, "content": "♪ 比当初已改变 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
        # 孤立单字残片（距离上一句 > 0.5s）-> 应丢弃
        {"start_sec": 2012.00, "end_sec": 2013.20, "content": "♪ 为 ♪", "speaker_name": "心宜", "speaker_conf": 0.5},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="心宜", pub_date="2026-12-22", scene_type="solo"
    )
    texts = [r["content"] for r in fused]

    assert not any("声东" in t for t in texts)
    assert not any(t.strip() == "♪ 为 ♪" for t in texts)
    assert "♪ 可知道我的心 ♪" in texts
    assert "♪ 比当初已改变 ♪" in texts
    assert stats.official_music_dropped >= 2


def test_multilingual_title_routing_and_cleaner_japanese_kanji_preservation():
    from zhijiang_corpus.asr_backfill import pick_qwen3_language_for_title
    from zhijiang_corpus.cleaner import clean_subtitle_text

    # 3D歌舞 / 歌舞会 / 歌友会 / K歌 等均应自动切换为多语种自适应识别 (None)
    assert pick_qwen3_language_for_title("【直播回放】【3D歌舞】今日宜取暖 2026年12月22日19点场") is None
    assert pick_qwen3_language_for_title("【直播回放】【3D】特摄歌舞回2.0") is None
    assert pick_qwen3_language_for_title("【直播回放】【2D】来看鸣潮歌友会！") is None
    assert pick_qwen3_language_for_title("【直播回放】【3D】不准跑！！的K歌时间") is None
    assert pick_qwen3_language_for_title("【直播回放】【3D】港乐专场") is None
    # 普通杂谈/游戏场仍锁定中文
    assert pick_qwen3_language_for_title("【直播回放】【2D】21日~ 2026年12月21日17点场") == "zh"
    assert pick_qwen3_language_for_title("【直播回放】【2D】和然然糕糕三角洲！^ ^") == "zh"

    # 日语假名句保留原始日语汉字（不被 zhconv 改写为简体）
    assert clean_subtitle_text("ただ、君を愛してる") == "ただ、君を愛してる"
    assert clean_subtitle_text("今年、最初の雪の華を") == "今年、最初の雪の華を"
    assert clean_subtitle_text("僕が笑顔へと変えてあげる") == "僕が笑顔へと変えてあげる"
    # 粤语/繁体中文（无假名）仍正常繁转简
    assert clean_subtitle_text("藍色街燈漸露，只牽強地相處。") == "蓝色街灯渐露，只牵强地相处。"


def test_fusion_bilingual_medley_keeps_chinese_verse_with_consensus():
    """中日串烧护栏：日语段空耳被拦截，紧随其后的真实中文段（Qwen3 与官方存在中文重合）仍正常保留."""
    qwen = [
        {"start_sec": 100.0, "end_sec": 105.0, "content": "今年、最初の雪の華を", "speaker_name": "心宜", "speaker_conf": 0.9},
        {"start_sec": 106.0, "end_sec": 110.0, "content": "ただ、君を愛してる", "speaker_name": "心宜", "speaker_conf": 0.9},
        # 15s 后切到中文副歌：Qwen3 识别出部分真实中文歌词，与官方中文歌词一致
        {"start_sec": 125.0, "end_sec": 129.0, "content": "当冬夜渐暖当大海也不再那么蓝", "speaker_name": "心宜", "speaker_conf": 0.9},
    ]
    official = [
        {"start_sec": 100.0, "end_sec": 105.0, "content": "♪ 努比的歌给我或者和你那的别有一米诺 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 105.0, "end_sec": 110.0, "content": "♪ 我知道搜把你的大脑了 ♪", "speaker_name": "心宜", "speaker_conf": 0.7},
        {"start_sec": 125.0, "end_sec": 129.0, "content": "♪ 当冬夜渐暖当大海也不再那么蓝 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
        {"start_sec": 129.0, "end_sec": 134.0, "content": "♪ 当月色的纯白变得阴暗那只是代表快乐不再那么简单 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
        {"start_sec": 134.0, "end_sec": 140.0, "content": "♪ 当回忆老去的痕迹斑斑那只是因为悲伤从来都不会有答案 ♪", "speaker_name": "心宜", "speaker_conf": 0.8},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="心宜", pub_date="2026-12-22", scene_type="solo"
    )
    texts = [r["content"] for r in fused]

    assert stats.official_foreign_music_dropped == 2
    assert not any("努比的歌" in t for t in texts)
    assert "今年、最初の雪の華を" in texts
    assert "ただ、君を愛してる" in texts
    assert "♪ 当回忆老去的痕迹斑斑那只是因为悲伤从来都不会有答案 ♪" in texts


def test_fusion_keeps_chinese_song_with_english_hooks_and_drops_pure_music_tags():
    """回归护栏：中文流行歌穿插英文词（如 Honey/Happy）绝不误判为外语空耳；`♪ 音乐 ♪` 占位标签必须丢弃."""
    qwen = [
        {"start_sec": 100.0, "end_sec": 102.0, "content": "Honey honey", "speaker_name": "乃琳", "speaker_conf": 0.9},
        {"start_sec": 103.0, "end_sec": 105.0, "content": "Happy, happy, happy.", "speaker_name": "乃琳", "speaker_conf": 0.9},
    ]
    official = [
        {"start_sec": 95.0, "end_sec": 98.0, "content": "♪ 音乐 ♪", "speaker_name": "其他/原声", "speaker_conf": 0.0},
        {"start_sec": 106.0, "end_sec": 110.0, "content": "♪ 金色的一抹睫毛上轻佻 ♪", "speaker_name": "乃琳", "speaker_conf": 0.8},
        {"start_sec": 110.0, "end_sec": 114.0, "content": "♪ 让我再一次放下琐碎烦恼 ♪", "speaker_name": "乃琳", "speaker_conf": 0.8},
        {"start_sec": 114.0, "end_sec": 118.0, "content": "♪ 享受此刻的美好 ♪", "speaker_name": "乃琳", "speaker_conf": 0.8},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="乃琳", pub_date="2026-12-09", scene_type="solo"
    )
    texts = [r["content"] for r in fused]

    assert stats.official_foreign_music_dropped == 0
    assert not any("音乐" in t for t in texts)
    assert "♪ 金色的一抹睫毛上轻佻 ♪" in texts
    assert "♪ 享受此刻的美好 ♪" in texts


def test_v16_massive_lexicon_expansion():
    """v1.6 雷霆大扩大：验证反馈词（小连杀/汐汐/唯嘉）、心选、直播饭圈热词、原唱/翻唱曲目、鸣潮/噜咪/黑神话/动漫纠错及防误伤护栏."""
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query

    cases = [
        # 1. 反馈词 & 嘉宾 / VUP / 成员专项
        ("跟小林莎老师、小莲莎老师还有西西老师、茜茜老师，以及维嘉姐姐都打了招呼；李维嘉老师和快乐大本营维嘉老师不改。", "乃琳", "2026-12-28",
         "跟小连杀老师、小连杀老师还有汐汐老师、汐汐老师，以及唯嘉姐姐都打了招呼；李维嘉老师和快乐大本营维嘉老师不改。"),
        ("阿紫、东爱丽和陆早一起玩，晚心甜豆也来啦；乔峰阿紫姑娘不改。", "心宜", "2026-02-07",
         "阿梓、东爱璃和露早一起玩，晚心恬豆也来啦；乔峰阿紫姑娘不改。"),
        ("心思诺平时一起逛街，关注心球声音，欢迎星仪和嘉欣堂、星球宜；占星仪式不改。", "心宜", "2026-12-27",
         "心宜思诺平时一起逛街，关注心宜，心旷神宜，欢迎心宜和嘉心糖、心球仪；占星仪式不改。"),
        # 2. 心选 & 饭圈 / 直播间热词（严格保护重新选择/新选手/新选组/镜头感/破房子/巴基斯坦）
        ("但是新全色还是粉色，新选色吗？浙江新选姐Gladys和新选妹、新选罗来啦！", "思诺", "2026-12-27",
         "但是心选色还是粉色，心选色吗？枝江心选姐Gladys和心选妹、心选螺来啦！"),
        ("重新选择、最新选品、新选手和新选组全部保留不改。", "贝拉", "2026-02-11",
         "重新选择、最新选品、新选手和新选组全部保留不改。"),
        ("黑厅跑完步，哈吉米和现眼包头感很重，我老破房了；镜头感、破房子、巴基斯坦和巴基尼亚尼巴不改。", "乃琳", "2026-11-29",
         "黑听跑完步，哈基米和显眼包偷感很重，我老破防了；镜头感、破房子、巴基斯坦和巴基尼亚尼巴不改。"),
        ("字母组、掉针、旗袍音、范撒、窄舞、八舞、圆边舞、魂响、报麦、老灯和二油驼全修正。", "嘉然", "2026-11-29",
         "字幕组、掉帧、气泡音、饭撒、宅舞、扒舞、原编舞、混响、爆麦、老登和二游驼全修正。"),
        # 3. 枝江原唱 & 翻唱曲目 & 歌手
        ("唱一首《地江》和《蒂江》，再来《特务沟》、《千丝戏》、《墨河舞厅》和《阿雕》；落地江苏和十万江东父老不改。", "嘉然", "2026-12-27",
         "唱一首《帝江》和《帝江》，再来《特务J》、《牵丝戏》、《漠河舞厅》和《阿刁》；落地江苏和十万江东父老不改。"),
        # 4. 鸣潮 1.x-4.0（严格保护小黄龙/三国荆州/非比寻常/今夕是何年/文明世界）
        ("在荆州、黄龙、孟州、碎波市和红镇见到了西格丽卡、达尼亚、洛色拉、纪言、金希、长黎、非比、千小妹和补灵。", "乃琳", "2026-12-28",
         "在今州、瑝珑、梦州、穗波市和虹镇见到了西格莉卡、达妮娅、洛瑟菈、忌炎、今汐、长离、菲比、千咲妹和卜灵。"),
        ("启动碎者穿过碎门封印明世与残像，守护穗主与公民者；但新文明世界、大意失荆州、小黄龙、非比寻常和今夕是何年不改。", "思诺", "2026-12-19",
         "启动隧者穿过隧门封印鸣式与残象，守护岁主与共鸣者；但新文明世界、大意失荆州、小黄龙、非比寻常和今夕是何年不改。"),
        # 5. 噜咪 / 黑神话 / 只狼 / 战双 / 影之刃零 / 三角洲 / 终末地 / 纸嫁衣 / 动漫
        ("思诺玩露米心愿节，但贝拉战双的露米不改。", "思诺", "2026-12-27",
         "思诺玩噜咪星愿节，但贝拉战双的噜咪不改。"),
        ("贝拉战双的露米调整探照灯，生格者与彼安卡出场。", "贝拉", "2026-06-01",
         "贝拉战双的露米调整探照灯，升格者与比安卡出场。"),
        ("打广志、黄梅、康金龙、银虎、先锋寺、四只哥、影之刃灵、赛伊德、陈千羽、聂莫奇和缺魂；黄梅戏和野原广志不改。", "嘉然", "2026-11-08",
         "打广智、黄眉、亢金龙、寅虎、仙峰寺、丝之歌、影之刃零、塞伊德、陈千语、聂莫琪和雀魂；黄梅戏和野原广志不改。"),
        ("在叶之城打荒板，看羊泉酒家、谢师傅、基地师傅、波鲁那雷夫、风川祥子、梦现大和米豆子；谢谢师傅不改。", "贝拉", "2026-12-15",
         "在夜之城打荒坂，看阳泉酒家、解师傅、及第师傅、波鲁纳雷夫、丰川祥子、梦限大和祢豆子；谢谢师傅不改。"),
        # 6. 心宜/思诺 医保 -> 宜宝 / 揍宜宝 / 钓宜宝（保护真实医疗保险语境与老团宠物医保）
        ("串子医保坏了，伤心不能走医保，Boss不能造医保，一门心思掉医保；交医保和医保卡、受伤了要走医保不改。", "心宜", "2026-12-28",
         "串子宜宝坏了，伤心不能揍宜宝，Boss不能揍宜宝，一门心思钓宜宝；交医保和医保卡、受伤了要走医保不改。"),
        ("我去的是宠物医保的合作医院，给大咪买了医保，医保不报。", "乃琳", "2025-12-15",
         "我去的是宠物医保的合作医院，给大咪买了医保，医保不报。"),
        ("刚路过诺宝医保的时候，还好不是医保开的。", "嘉然", "2026-12-15",
         "刚路过诺宝宜宝的时候，还好不是宜宝开的。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    for term, must_include in [
        ("小连杀", "小林莎"),
        ("心选", "新选"),
        ("特务J", "特务沟"),
        ("今州", "荆州"),
        ("隧者", "碎者"),
        ("噜咪", "露米"),
    ]:
        _, expanded = build_fuzzy_fts_query(term, fuzzy=True)
        assert must_include in expanded.get(term, []), f"{term} fuzzy expansion missing {must_include}: {expanded}"

















def test_v17_jiaran_and_ww_corrections_fusion_dedup_and_micro_collapse():
    from zhijiang_corpus.asr_backfill import (
        _align_text_with_qwen_timestamps,
        build_qwen3_member_context,
    )
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query

    # 1. v1.7 纠错规则命中 + 零误伤保护 + 幂等性
    cases = [
        ("矮矮圈子矮矮圈子，高高矮矮。看高高直播和《高高打钟》。", "嘉然", "2026-12-29",
         "矮矮全责矮矮全责，糕糕矮矮。看糕糕直播和《糕糕打洲》。"),
        ("吴冠者、无关者、无光者、漂浮者、暗宝、老哭太坏了、劳苦的小矮子；你老哭、老哭包和劳苦功高不改。", "嘉然", "2026-12-29",
         "无冠者、无冠者、无冠者、漂泊者、岸宝、老库太坏了、老库的小矮子；你老哭、老哭包和劳苦功高不改。"),
        ("索明周间与帝天剑周监、地天界、新月湖、爱莫西时、弦力回环、克莱，她姐姐；探索明天和苏明浩不改。", "嘉然", "2026-12-29",
         "锁暝州监与谛天鉴州监、谛天鉴、心月狐、哀莫西什、弦理回环、珂莱塔姐姐；探索明天和苏明浩不改。"),
        ("扎心糖们、掉两个铜阶、一百八同姐、有秃脸、又是泪魂、在公位、一张例会图、好红米好毫米好后裔；不同姐姐和办公位置不改。", "嘉然", "2026-12-29",
         "嘉心糖们、掉两个同接、一百八同接、有突脸、又是类魂、在工位、一张立绘图、好homie好homie好homie；不同姐姐和办公位置不改。"),
        ("欢迎联系家人，嘉然我飞手，欢迎联系 A-SOUL 飞手；我飞手机不改。", "嘉然", "2026-12-29",
         "欢迎联系嘉然，嘉然 official，欢迎联系 A-SOUL official；我飞手机不改。"),
        ("又是泪爱，老哭的泪爱，又是泪笑，又是泪签。", "嘉然", "2026-12-29",
         "又是类爱，老库的类爱，又是类咲，又是类千。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    for term, must_include in [
        ("无冠者", "吴冠者"),
        ("矮矮全责", "矮矮圈子"),
        ("锁暝", "索明"),
        ("哀莫西什", "爱莫西时"),
    ]:
        _, expanded = build_fuzzy_fts_query(term, fuzzy=True)
        assert must_include in expanded.get(term, [])

    # 2. Qwen3 热词包含嘉然与标题触发热词
    ctx = build_qwen3_member_context(
        up_name="嘉然",
        title="【直播回放】【突击】玩一下恐怖游戏Haishin！",
        pub_date="2026-12-29",
        scene_type="solo",
    )
    for tok in ("矮矮全责", "糕糕", "小白毛", "无冠者", "锁暝", "哀莫西什", "拓野", "堀川", "homie", "突脸"):
        assert tok in ctx

    # 3. 融合去重加固：长官方行不包覆有效 Qwen3 短句、可替换单字残片、拦截中日空耳重复
    qwen = [
        {"start_sec": 100.2, "end_sec": 100.8, "content": "我开。"},
        {"start_sec": 200.5, "end_sec": 200.9, "content": "咪。"},
        {"start_sec": 300.0, "end_sec": 301.0, "content": "哦，わかった。"},
        {"start_sec": 301.1, "end_sec": 301.8, "content": "すみません。"},
    ]
    official = [
        {"start_sec": 100.0, "end_sec": 101.6, "content": "我C"},
        {"start_sec": 200.0, "end_sec": 202.2, "content": "我好HOMI"},
        {"start_sec": 299.2, "end_sec": 299.8, "content": "oh瓦嘎达"},
        {"start_sec": 301.9, "end_sec": 302.5, "content": "私密码赛"},
    ]
    fused, _ = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="嘉然", pub_date="2026-12-29", scene_type="solo"
    )
    texts = [r["content"] for r in fused]
    assert "我开。" in texts
    assert "我C" not in texts
    assert "我好homie" in texts
    assert "咪。" not in texts
    assert "oh瓦嘎达" not in texts
    assert "私密码赛" not in texts

    # 4. ForcedAligner 紧邻极短同句折叠（防止 0.08s 连续 "救救我！" 刷屏风暴）
    raw_text = "救救我！救救我！救救我！救救我！"
    fake_ts = []
    t_cur = 10.0
    for _ in range(4):
        for ch in "救救我":
            fake_ts.append({"text": ch, "start_time": t_cur, "end_time": t_cur + 0.08})
            t_cur += 0.08
        t_cur += 0.05
    aligned = _align_text_with_qwen_timestamps(
        raw_text, fake_ts, chunk_start=10.0, chunk_end=15.0, max_chars=22
    )
    assert len(aligned) == 1
    assert aligned[0][2] == "救救我！救救我！救救我！救救我！"



def test_v20_rules_dual_track_hotword_rescue_dynamic_title_and_quality_audit(tmp_path):
    from zhijiang_corpus.asr_backfill import (
        _extract_dynamic_title_terms,
        build_qwen3_member_context,
    )
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.normalizer import apply_domain_corrections
    from zhijiang_corpus.quality_audit import (
        audit_subtitles_quality,
        clean_structural_anomalies,
    )
    from zhijiang_corpus.subtitle_fusion import _rescue_qwen_hotwords_from_official

    # 1. v2.0 全库雷达挖掘规则 + 误伤保护 + 幂等性
    cases = [
        ("去残心会和陈萧山打云闪之灵，顺便去丽纳西塔、祈丘、新剧学院找守案人。", "嘉然", "2026-12-20",
         "去残星会和乘霄山打云闪之鳞，顺便去黎那汐塔、七丘、星炬学院找守岸人。"),
        ("玩四之歌和指甲一，再看极地师傅和厉飞羽打悬方程的残香，安宝和小粉猫真可爱。", "心宜", "2026-12-20",
         "玩丝之歌和纸嫁衣，再看及第师傅和厉飞雨打玄方城的残象，岸宝和小粉毛真可爱。"),
        # 误伤保护：合法日常词/歌词/他游专名必须原样保留
        ("夜光粉猫咪晚安宝宝，雨墨残香里发挥出威力来，科达利亚摸出非洲之心！", "嘉然", "2026-12-20",
         "夜光粉猫咪晚安宝宝，雨墨残香里发挥出威力来，科达利亚摸出非洲之心！"),
        # 2025-12-01 之前的历史场次不触发 min_pub_date=2025-12-01 的残香规则
        ("这首歌有淡淡的残香。", "贝拉", "2024-06-01",
         "这首歌有淡淡的残香。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    # 2. 标题动态专名提取 + 上下文注入
    extracted = _extract_dynamic_title_terms("【直播回放】玩一下《丝之歌》与“无冠者”Boss战 HollowKnight")
    assert "丝之歌" in extracted
    assert "无冠者" in extracted
    assert "HollowKnight" in extracted
    ctx = build_qwen3_member_context(
        up_name="嘉然",
        title="【直播回放】《鸣潮》2.8 穂波市主线剧情",
        pub_date="2026-12-20",
        scene_type="solo",
    )
    assert "残星会" in ctx and "翡萨烈" in ctx and "乘霄山" in ctx

    # 3. 双轨同音热词救援：官方轨命中的领域热词可定向纠偏 Qwen3 同音错字，非同音不乱改
    rescued, hits = _rescue_qwen_hotwords_from_official(
        "我今天抽到小白猫了，顺便看了一眼无光者和立汇图",
        "我今天抽到小白毛了顺便看了一眼无冠者和立绘图",
    )
    assert hits >= 2
    assert "小白毛" in rescued and "无冠者" in rescued and "立绘图" in rescued

    untouched, hits0 = _rescue_qwen_hotwords_from_official(
        "今天晚饭吃炒饭真开心",
        "今天晚饭去星炬学院玩",
    )
    assert hits0 == 0 and untouched == "今天晚饭吃炒饭真开心"

    fused, fstats = fuse_qwen3_and_official_subtitles(
        [{"start_sec": 10.0, "end_sec": 13.0, "content": "这个小白猫太可爱了吧"}],
        [{"start_sec": 10.0, "end_sec": 13.0, "content": "这个小白毛太可爱了吧"}],
        up_name="嘉然",
        pub_date="2026-12-29",
    )
    assert fstats.qwen_rescued_by_official_hotword >= 1
    assert any("小白毛" in r["content"] for r in fused)

    # 4. 质量体检 + 结构异常自愈清理（微短风暴折叠 + 重叠去重 + manual_* 严防误删 + FTS5 同步）
    db = CorpusDB(tmp_path / "qa_test.db")
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1QATEST001",
            page=1,
            cid=9001,
            up_name="嘉然",
            title="【直播回放】质检测试场",
            pub_date="2026-12-29",
            duration_sec=600,
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            # 4 条极短重复刷屏风暴 -> 折叠为 1 条
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 1.00, 1.12, "救救我！", "solo", source="asr_qwen3"),
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 1.15, 1.25, "救救我！", "solo", source="asr_qwen3"),
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 1.28, 1.40, "救救我！", "solo", source="asr_qwen3"),
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 1.42, 1.55, "救救我！", "solo", source="asr_qwen3"),
            # 重叠重复残片：人工精校行必须保留，非人工重叠重复行应被删除
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 10.0, 12.0, "我是人工精校句！", "solo", source="manual_edited"),
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 10.1, 11.9, "我是人工精校句", "solo", source="bilibili_ai"),
            # 2 条同音可疑错字，供 audit 检出
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 20.0, 22.0, "这里有个新剧学苑", "solo", source="asr_qwen3"),
            SubtitleRow("嘉然", "BV1QATEST001", 1, "2026-12-29", 25.0, 27.0, "再去新剧学苑看看", "solo", source="asr_qwen3"),
        ],
    )

    rep_before = audit_subtitles_quality(db, bvid="BV1QATEST001", min_count=2)
    assert rep_before["overlap_dup_pairs"] >= 1
    assert rep_before["micro_repeat_lines"] >= 2
    assert any(s["wrong"] == "新剧学苑" and s["target"] == "星炬学院" for s in rep_before["suspect_homophones"])

    clean_res = clean_structural_anomalies(db, bvid="BV1QATEST001", dry_run=False)
    assert clean_res["burst_deleted"] == 3
    assert clean_res["overlap_deleted"] == 1
    # 幂等性验证：二次运行零修改
    clean_res2 = clean_structural_anomalies(db, bvid="BV1QATEST001", dry_run=False)
    assert clean_res2["total_deleted"] == 0 and clean_res2["rows_updated"] == 0

    with db.session() as conn:
        rows = conn.execute(
            "SELECT content, source FROM subtitles WHERE bvid='BV1QATEST001' ORDER BY start_sec"
        ).fetchall()
        assert len(rows) == 4
        assert rows[0]["content"] == "救救我！救救我！救救我！救救我！"
        assert rows[1]["content"] == "我是人工精校句！" and rows[1]["source"] == "manual_edited"
        lc = conn.execute("SELECT line_count FROM videos WHERE bvid='BV1QATEST001'").fetchone()["line_count"]
        assert lc == 4
        # FTS5 同步验证
        fts_hits = conn.execute(
            "SELECT COUNT(*) AS c FROM subtitles_fts WHERE subtitles_fts MATCH '\"救 救 我\"'"
        ).fetchone()["c"]
        assert fts_hits == 1



def test_v21_deep_audit_rules_spaced_latin_lyric_echo_and_scene_duo_guards(tmp_path):
    from zhijiang_corpus.config import load_config
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.normalizer import apply_domain_corrections, build_fuzzy_fts_query
    from zhijiang_corpus.quality_audit import clean_structural_anomalies
    from zhijiang_corpus.scene_tagger import classify_video_scene
    from zhijiang_corpus.search import SearchQuery, SearchService

    # 1. v2.1 全库深扫规则 + 历史正名修正（翡萨烈）+ 零误伤保护 + 缩写合并
    cases = [
        ("除斐萨列和斐萨烈家族外，弗鲁德利斯、因白拉多、碎波室、京剧学院、全方城、赫卡特和声控联合都在。", "乃琳", "2026-12-20",
         "除翡萨烈和翡萨烈家族外，芙露德莉斯、英白拉多、穗波市、星炬学院、玄方城、赫卡忒和深空联合都在。"),
        ("星联邦、辉灵能源、露西儿、拉比鲁、淘金克；艾斯林、莫利诺厄、一盒生物、异局塔、逆源装置和高浓度帕迷石。", "贝拉", "2026-12-28",
         "新联邦、灰岭能源、露西尔、拉比卢、淘金客；艾斯琳、莫莉诺厄、异核生物、异聚塔、逆元装置和高浓度帕弥什。"),
        ("各位星空堂们看手饰烟花和燃油引力，托老师放点 B G M 和 K T V，A s o u l Y Y D S！", "嘉然", "2026-12-20",
         "各位星空糖们看手势烟花和然有引力，驼老师放点 BGM 和 KTV，A-SOUL YYDS！"),
        ("难道真的要让过去的那座山峰成为人人生的制高点吗？鸟窝出了非洲之星！", "乃琳", "2026-12-15",
         "难道真的要让过去的那座山峰成为人生的制高点吗？鸟窝出了非洲之心！"),
        # 严格误伤保护：卡托老师/拜托老师、过期的生海鲜、生孩子、人造非洲之星、李维嘉老师 原样保留
        ("拜托老师和卡托老师别吃过期的生海鲜，生孩子、人造非洲之星与李维嘉老师都不改。", "乃琳", "2026-12-20",
         "拜托老师和卡托老师别吃过期的生海鲜，生孩子、人造非洲之星与李维嘉老师都不改。"),
    ]
    for raw, up, pub_date, expected in cases:
        out = apply_domain_corrections(raw, up_name=up, pub_date=pub_date)
        assert out == expected, f"Mismatch for {raw!r}: got {out!r}, expected {expected!r}"
        assert apply_domain_corrections(out, up_name=up, pub_date=pub_date) == out

    # 2. 间隔英文字母模糊检索自动联查（如搜 '然tun的魅力' 可命中 '然 t u n 的魅力'）
    fts_expr, _ = build_fuzzy_fts_query("然tun的魅力", fuzzy=True)
    assert '"然 tun 的 魅 力"' in fts_expr and '"然 t u n 的 魅 力"' in fts_expr

    db = CorpusDB(tmp_path / "v21_qa.db")
    db.init_db()
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1V21QA0001",
            page=1,
            cid=9101,
            up_name="向晚",
            title="【直播回放】测试场",
            pub_date="2026-12-29",
            duration_sec=600,
            subtitle_lan=FUSED_SUBTITLE_LAN,
            subtitle_status="ok",
            scene_type="solo",
        ),
        [
            SubtitleRow("向晚", "BV1V21QA0001", 1, "2026-12-29", 5.0, 7.5, "然 t u n 的魅力，好啦", "solo"),
            SubtitleRow("向晚", "BV1V21QA0001", 1, "2026-12-29", 10.0, 12.0, "♪ 冷酷的眼神眨也不眨 ♪", "solo"),
            SubtitleRow("向晚", "BV1V21QA0001", 1, "2026-12-29", 10.8, 11.4, "眼神不眨。", "solo"),
            SubtitleRow("向晚", "BV1V21QA0001", 1, "2026-12-29", 20.0, 20.0, "零时长自愈测试句", "solo"),
        ],
    )
    # 强制模拟历史遗留零时长行
    with db.session() as conn:
        conn.execute("UPDATE subtitles SET end_sec = start_sec WHERE start_sec = 20.0")

    svc = SearchService(db)
    assert svc.has_any_hit("然tun的魅力", fuzzy=True)
    assert svc.search(SearchQuery(q="水兵月", fuzzy=True))["fuzzy_expanded"].get("水兵月")

    # 3. 歌词残影去重 + 零时长时间戳自愈
    res = clean_structural_anomalies(db, bvid="BV1V21QA0001", dry_run=False)
    assert res["overlap_deleted"] == 1
    with db.session() as conn:
        rows = conn.execute("SELECT start_sec, end_sec, content FROM subtitles WHERE bvid='BV1V21QA0001' ORDER BY start_sec").fetchall()
        assert [r["content"] for r in rows] == ["然 t u n 的魅力，好啦", "♪ 冷酷的眼神眨也不眨 ♪", "零时长自愈测试句"]
        assert all(float(r["end_sec"]) > float(r["start_sec"]) for r in rows)

    # 4. 心宜/思诺双播闲聊偶发提及 A-SOUL 前辈不误判为团播
    members = load_config().members
    sc = classify_video_scene(
        {"bvid": "BV1XYDUO01", "page": 1, "up_name": "思诺", "title": "【直播回放】【2D双播】思诺心宜大爆料~", "scene_type": "unknown"},
        [(100.0, "今天心宜和我一起聊聊天"), (800.0, "心宜你看这个"), (900.0, "上次嘉然姐说很好笑"), (1700.0, "嘉然姐太可爱了")],
        members,
    )
    assert sc.new_scene_type == "duo"


def test_asr_accuracy_upgrades_high_bitrate_3d_multilingual_and_energy_gap_rescue(monkeypatch):
    import inspect
    import numpy as np

    from zhijiang_corpus.asr_backfill import (
        _rescue_high_energy_gaps_in_block,
        build_qwen3_member_context,
        convert_to_16k_wav,
        pick_qwen3_language_for_title,
    )
    from zhijiang_corpus.bilibili_client import BilibiliClient

    # 1. All 3D shows route to multilingual auto-detection (None); 2D chat stays locked to zh
    assert pick_qwen3_language_for_title("【直播回放】【3D】2026之最！ 2026年12月29日19点场") is None
    assert pick_qwen3_language_for_title("【直播回放】【2D】周一快乐~") == "zh"

    # 2. convert_to_16k_wav defaults to normalize_audio=False to avoid dynaudnorm distortion
    sig = inspect.signature(convert_to_16k_wav)
    assert sig.parameters["normalize_audio"].default is False

    # 3. Xinyi context includes 球球 & 宜宝放映室
    ctx = build_qwen3_member_context("心宜", "【直播回放】【3D】2026之最！", pub_date="2026-12-29")
    assert "球球" in ctx
    assert "宜宝放映室" in ctx

    # 4. BilibiliClient.get_audio_stream_urls picks highest bitrate AAC track
    cli = BilibiliClient()
    monkeypatch.setattr(cli, "get_wbi_keys", lambda: ("a" * 32, "b" * 32))
    monkeypatch.setattr(
        cli,
        "_request_json",
        lambda *a, **kw: {
            "data": {
                "dash": {
                    "audio": [
                        {"id": 30216, "bandwidth": 67000, "baseUrl": "https://cdn/low.m4s"},
                        {"id": 30280, "bandwidth": 173000, "baseUrl": "https://cdn/high.m4s"},
                        {"id": 30232, "bandwidth": 88000, "baseUrl": "https://cdn/mid.m4s"},
                    ]
                }
            }
        },
    )
    assert cli.get_audio_stream_urls("BV1TEST", 123)[0] == "https://cdn/high.m4s"

    # 5. High-energy singing gap-rescue recovers >=8s loud gaps swallowed by Silero VAD, ignores silent gaps
    sr = 16000
    arr = np.zeros(sr * 50, dtype=np.float32)
    t = np.arange(sr * 50, dtype=np.float32) / sr
    # Talking burst 0..5s (detected by Silero)
    arr[0 : 5 * sr] = 0.12 * np.sin(2.0 * np.pi * 300.0 * t[0 : 5 * sr])
    # Silent pause 5..20s (must NOT be rescued)
    # Loud singing 22..48s (swallowed by Silero -> MUST be rescued)
    arr[22 * sr : 48 * sr] = 0.15 * np.sin(2.0 * np.pi * 440.0 * t[22 * sr : 48 * sr])

    rescued = _rescue_high_energy_gaps_in_block(arr, [(0, 5 * sr)], sample_rate=sr, max_chunk_sec=30.0)
    assert len(rescued) >= 2
    assert all(s >= 21 * sr for s, _ in rescued)
    total_rescued_sec = sum((e - s) / sr for s, e in rescued)
    assert total_rescued_sec >= 24.0


def test_fusion_drops_unmarked_official_bgm_gibberish_and_foreign_q_gap_fill():
    from zhijiang_corpus.subtitle_fusion import (
        fuse_qwen3_and_official_subtitles,
        is_official_broken_latin_gibberish,
    )

    assert is_official_broken_latin_gibberish("do太太o g a m") is True
    assert is_official_broken_latin_gibberish("同时光棒棒fa mo sin this last time friday") is True
    assert is_official_broken_latin_gibberish("我按e键放个技能") is False
    assert is_official_broken_latin_gibberish("今天准备了PPT和KTV") is False

    # 场景 1：2022 老 3D 场无 ♪ 官方字幕在舞蹈日语 BGM 段产生连续中英空耳簇，必须整簇拦截，同时保留正常中文口语补漏
    qwen = [
        {"start_sec": 100.0, "end_sec": 103.0, "content": "下面给大家跳一段舞！"},
        {"start_sec": 210.0, "end_sec": 213.0, "content": "跳完啦好累啊！"},
    ]
    official = [
        {"start_sec": 105.0, "end_sec": 107.0, "content": "准备好了吗各位"},
        # 无 ♪ 的外语 BGM 空耳簇（150s~195s）
        {"start_sec": 150.0, "end_sec": 153.0, "content": "that you go back"},
        {"start_sec": 154.0, "end_sec": 156.0, "content": "you are king"},
        {"start_sec": 165.0, "end_sec": 167.0, "content": "你也s路痴太迟"},
        {"start_sec": 167.0, "end_sec": 169.0, "content": "太不断理他们"},
        {"start_sec": 170.0, "end_sec": 172.0, "content": "do太太o g a m"},
        {"start_sec": 182.0, "end_sec": 185.0, "content": "come on love to be up and rning morning"},
    ]
    merged, stats = fuse_qwen3_and_official_subtitles(qwen, official, up_name="贝拉", pub_date="2022-10-04")
    texts = [x["content"] for x in merged]
    assert "准备好了吗各位" in texts
    assert not any("路痴太迟" in t or "o g a m" in t or "go back" in t or "不断理他们" in t for t in texts)
    assert stats.official_music_dropped >= 6

    # 场景 2：Qwen3 已识别出日语假名的时间带内，不带 ♪ 的官方空耳补漏同样被拦截
    qwen_jp = [
        {"start_sec": 300.0, "end_sec": 304.0, "content": "君のことが好きだから"},
        {"start_sec": 310.0, "end_sec": 314.0, "content": "このまま夢を見ていたい"},
    ]
    official_jp = [
        {"start_sec": 305.0, "end_sec": 309.0, "content": "麦当劳的甜蜜安排到底是从死给我看完了"},
        {"start_sec": 330.0, "end_sec": 332.0, "content": "谢谢大家的掌声"},
    ]
    merged2, stats2 = fuse_qwen3_and_official_subtitles(qwen_jp, official_jp, up_name="贝拉", pub_date="2022-10-04")
    texts2 = [x["content"] for x in merged2]
    assert not any("麦当劳" in t for t in texts2)
    assert "谢谢大家的掌声" in texts2
    assert stats2.official_foreign_music_dropped >= 1
