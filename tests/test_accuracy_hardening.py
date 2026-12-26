"""Regression tests for accuracy hardening fixes (2026-12-27 audit)."""

from __future__ import annotations

import json
from pathlib import Path

from zhijiang_corpus.asr_backfill import build_qwen3_member_context
from zhijiang_corpus.normalizer import apply_domain_corrections
from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
from zhijiang_corpus.scene_tagger import classify_video_scene
from zhijiang_corpus.subtitle_fusion import fuse_qwen3_and_official_subtitles
from zhijiang_corpus.voiceprint import active_candidates_for_video


def test_bilingual_chinese_song_cluster_preserved():
    # Official ♪ bilingual original song (like 困就不起来 / 恋爱过敏源) must be preserved
    official_lines = [
        {"start_sec": 10.0, "end_sec": 13.0, "content": "♪ Say hello 再见我的过去 ♪"},
        {"start_sec": 13.5, "end_sec": 16.5, "content": "♪ Wake up baby 不要再犹豫 ♪"},
        {"start_sec": 17.0, "end_sec": 20.0, "content": "♪ I just wanna sleep all day ♪"},
        {"start_sec": 20.5, "end_sec": 23.5, "content": "♪ Oh my god 这就是恋爱过敏源 ♪"},
        {"start_sec": 24.0, "end_sec": 27.0, "content": "♪ Sweet dream 每天都想见到你呀 ♪"},
        {"start_sec": 27.5, "end_sec": 30.5, "content": "♪ 困就不起来永远都在做美梦 ♪"},
    ]
    qwen_lines = [{"start_sec": 0.0, "end_sec": 2.0, "content": "大家好"}]
    fused, _ = fuse_qwen3_and_official_subtitles(qwen_lines, official_lines)
    joined = "".join(x["content"] for x in fused)
    assert "恋爱过敏源" in joined
    assert "I just wanna sleep all day" in joined

    # Pure English official ♪ BGM cluster without Chinese must still be dropped
    pure_en_bgm = [
        {"start_sec": 100.0, "end_sec": 103.0, "content": "♪ Every single night I dream of flying away ♪"},
        {"start_sec": 103.5, "end_sec": 106.5, "content": "♪ Walking down the avenue under neon lights ♪"},
        {"start_sec": 107.0, "end_sec": 110.0, "content": "♪ Nothing ever changes when the rain falls down ♪"},
    ]
    fused_f, _ = fuse_qwen3_and_official_subtitles(qwen_lines, pure_en_bgm)
    assert all("neon lights" not in x["content"] for x in fused_f)


def test_fusion_enforces_positive_duration():
    qwen = [{"start_sec": 10.0, "end_sec": 10.0, "content": "大家好呀我是嘉然"}]
    official = [{"start_sec": 10.0, "end_sec": 10.0, "content": "大家好呀我是嘉然"}]
    fused, _ = fuse_qwen3_and_official_subtitles(qwen, official)
    assert len(fused) == 1
    assert fused[0]["end_sec"] > fused[0]["start_sec"]


def test_qwen3_context_hides_prompt_bleed_unless_title_matches():
    base_ctx = build_qwen3_member_context(
        up_name="心宜",
        title="【直播回放】【电台】晚上好聊聊天",
        pub_date="2026-12-20",
    )
    assert "Ave Mujica" not in base_ctx
    assert "母鸡卡" not in base_ctx
    assert "魔法少女的魔女审判" not in base_ctx
    assert "aulos" in base_ctx

    mujica_ctx = build_qwen3_member_context(
        up_name="心宜",
        title="【直播回放】一起看 Ave Mujica 动画",
        pub_date="2026-12-20",
    )
    assert "Ave Mujica" in mujica_ctx


def test_voiceprint_group_boundaries():
    asoul_cands = active_candidates_for_video(
        up_name="乃琳",
        pub_date="2026-12-26",
        scene_type="special",
        title="【直播回放】【六周年纪念直播】好戏开场",
    )
    assert set(asoul_cands) == {"嘉然", "贝拉", "乃琳"}
    assert "心宜" not in asoul_cands
    assert "思诺" not in asoul_cands

    xs_cands = active_candidates_for_video(
        up_name="心宜",
        pub_date="2026-08-01",
        scene_type="duo",
        title="【直播回放】【双播】小心思游戏夜",
    )
    assert set(xs_cands) == {"心宜", "思诺"}
    assert "嘉然" not in xs_cands

    cross_cands = active_candidates_for_video(
        up_name="A-SOUL",
        pub_date="2025-12-31",
        scene_type="special",
        title="【直播回放】枝江春晚全员跨年联欢会",
    )
    assert {"嘉然", "贝拉", "乃琳", "心宜", "思诺"}.issubset(set(cross_cands))

    cp_cands = active_candidates_for_video(
        up_name="乃琳",
        pub_date="2026-03-05",
        scene_type="duo",
        title="【直播回放】【突击】琳嘉初探生化危机9！",
    )
    assert set(cp_cands) == {"乃琳", "嘉然"}

    cp_cands2 = active_candidates_for_video(
        up_name="贝拉",
        pub_date="2026-03-06",
        scene_type="duo",
        title="【直播回放】【3D】嘉贝的体能测试~",
    )
    assert set(cp_cands2) == {"贝拉", "嘉然"}


def test_voiceprint_fp16_norm_overflow_safe():
    import numpy as np
    from zhijiang_corpus.voiceprint import VoiceprintEngine

    clf = VoiceprintEngine.__new__(VoiceprintEngine)
    clf.w_camp = 0.75
    clf.w_wesp = 0.25
    # Values > 256 overflow float16 sum-of-squares (> 65504) if not upcast to float32 first
    raw_c = np.full((2, 192), 300.0, dtype=np.float16)
    raw_c[1, :] = np.nan
    out = [None, None]
    clf._store_embedding_outputs([0, 1], raw_c, None, out, need_wesp=False)
    assert out[0] is not None
    assert np.all(np.isfinite(out[0][0]))
    assert abs(float(np.linalg.norm(out[0][0])) - 1.0) < 1e-4
    assert out[1] is None


def test_scene_tagger_watchalong_and_solo_chat_guards():
    from zhijiang_corpus.config import load_config

    members = load_config().members
    r1 = classify_video_scene(
        {
            "bvid": "BV1testWatch1",
            "page": 1,
            "up_name": "心宜",
            "title": "【直播回放】【2D】来看《鸣潮》2026演唱会！",
            "part_title": "",
            "scene_type": "unknown",
        },
        [],
        members,
    )
    assert r1.new_scene_type == "solo"

    r2 = classify_video_scene(
        {
            "bvid": "BV1testChat1",
            "page": 1,
            "up_name": "贝拉",
            "title": "【直播回放】【3D】生日会后日谈",
            "part_title": "",
            "scene_type": "unknown",
        },
        [(float(i * 10), "今天聊聊生日会后日谈，谢谢贝极星们") for i in range(1, 25)],
        members,
    )
    assert r2.new_scene_type == "solo"


def test_update_scene_type_invalidates_stale_voiceprint(tmp_path: Path):
    db = CorpusDB(tmp_path / "test.db")
    db.init_db()
    vid = VideoRecord(
        bvid="BV1vpReset01",
        page=1,
        up_name="嘉然",
        title="test",
        pub_date="2025-08-20",
        duration_sec=3600,
        subtitle_status="ok",
        line_count=1,
        scene_type="group",
        voiceprint_status="ok",
        extra_meta=json.dumps({"voiceprint_candidates": ["嘉然", "贝拉", "乃琳"]}),
    )
    row = SubtitleRow(
        up_name="嘉然",
        bvid="BV1vpReset01",
        page=1,
        pub_date="2025-08-20",
        start_sec=1.0,
        end_sec=3.0,
        content="你好",
        scene_type="group",
        speaker_name="贝拉",
    )
    db.save_video_and_subtitles(vid, [row], replace_existing=True)
    with db.session() as conn:
        conn.execute(
            "UPDATE videos SET voiceprint_status='ok' WHERE bvid='BV1vpReset01' AND page=1"
        )

    # Same scene_type lock should keep voiceprint_status='ok'
    db.update_scene_type("BV1vpReset01", 1, "group", lock=True)
    with db.session() as conn:
        r_same = conn.execute(
            "SELECT voiceprint_status, extra_meta FROM videos WHERE bvid='BV1vpReset01'"
        ).fetchone()
    assert r_same["voiceprint_status"] == "ok"

    # Crossing group -> solo MUST reset voiceprint_status and clear stale candidates
    db.update_scene_type("BV1vpReset01", 1, "solo", lock=True)
    with db.session() as conn:
        r_changed = conn.execute(
            "SELECT scene_type, voiceprint_status, extra_meta FROM videos WHERE bvid='BV1vpReset01'"
        ).fetchone()
    assert r_changed["scene_type"] == "solo"
    assert r_changed["voiceprint_status"] == ""
    assert "voiceprint_candidates" not in json.loads(r_changed["extra_meta"] or "{}")


def test_correction_rules_aulos_and_jiesan():
    assert "aulos" in apply_domain_corrections("今晚要吹奥洛斯吗", pub_date="2026-12-26")
    assert "奥洛斯" in apply_domain_corrections("今晚要吹奥洛斯吗", pub_date="2024-01-01")
    assert "姐仨" in apply_domain_corrections("咱们解散一起唱吧", up_name="嘉然", pub_date="2026-12-26")
    assert "解散" in apply_domain_corrections("这个战队后来解散了", up_name="嘉然", pub_date="2026-12-26")
    assert "贝拉kira" in apply_domain_corrections("大家好我是贝拉Killer", up_name="贝拉", pub_date="2026-12-26")
    assert "一个魂锐评" in apply_domain_corrections("来看一个魂瑞品", up_name="嘉然", pub_date="2026-12-26")


def test_waiting_room_bgm_gibberish_filtered():
    from zhijiang_corpus.cleaner import is_noise_line

    assert is_noise_line("♪ 从哪里瓦吉尼亚明白 ♪") is True
    assert is_noise_line("♪ 天马比奇比亚伊耶卡通不用 ♪") is True
    assert is_noise_line("You're not only all get that") is True
    assert is_noise_line("大家好呀我是心宜") is False
