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
    assert "融合" in meta["source_label"]
    assert "Qwen3" in meta["source_label"]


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
