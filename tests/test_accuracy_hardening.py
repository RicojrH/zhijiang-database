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


def test_correction_rule_xiaoliq():
    assert apply_domain_corrections("你是不是小弟 Q？什么？") == "你是不是小粒Q？什么？"
    assert apply_domain_corrections("就是晚晚，不是小弟 Q。") == "就是晚晚，不是小粒Q。"
    assert apply_domain_corrections("小丽Q和小力q") == "小粒Q和小粒Q"


def test_manual_subtitle_edit_preserved_across_replace_and_normalization(tmp_path):
    from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
    from zhijiang_corpus.normalizer import run_corpus_normalization
    from zhijiang_corpus.search import SearchQuery, SearchService

    db = CorpusDB(tmp_path / "manual_guard.db")
    db.init_db()
    vid = VideoRecord(
        bvid="BV1ManGuard01",
        page=2,
        up_name="A-SOUL",
        title="卡拉OK回",
        pub_date="2021-07-30",
        duration_sec=3600,
        subtitle_lan="ai-zh",
        subtitle_status="ok",
        line_count=2,
        scene_type="group",
    )
    orig_rows = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1ManGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=470.03,
            end_sec=471.55,
            content="你是不是小弟 Q？什么？",
            scene_type="group",
            speaker_name="贝拉",
            speaker_conf=0.92,
            source="bilibili_ai",
        ),
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1ManGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=480.0,
            end_sec=482.0,
            content="普通未修改台词",
            scene_type="group",
            source="bilibili_ai",
        ),
    ]
    db.save_video_and_subtitles(vid, orig_rows, replace_existing=True)

    with db.session() as conn:
        sid = int(
            conn.execute(
                "SELECT id FROM subtitles WHERE bvid='BV1ManGuard01' AND start_sec=470.03"
            ).fetchone()["id"]
        )

    # 1. 人工修字应自动标记为 manual_edited
    res = db.update_subtitle_content(sid, "你是不是小粒Q？什么？")
    assert res is not None
    assert res["source"] == "manual_edited"

    # 2. 后续 Qwen3 融合整分 P 重写（replace_existing=True）不应覆盖人工改好的行，且不应留下重复机器行
    fused_vid = VideoRecord(
        bvid="BV1ManGuard01",
        page=2,
        up_name="A-SOUL",
        title="卡拉OK回",
        pub_date="2021-07-30",
        duration_sec=3600,
        subtitle_lan="fused-qwen3-ai-zh",
        subtitle_status="ok",
        line_count=2,
        scene_type="group",
    )
    fused_rows = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1ManGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=470.10,
            end_sec=471.50,
            content="你是不是小弟 Q？什么？",
            scene_type="group",
            source="fused_qwen3_official",
        ),
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1ManGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=480.0,
            end_sec=482.0,
            content="融合更新后的台词",
            scene_type="group",
            source="fused_qwen3_official",
        ),
    ]
    db.save_video_and_subtitles(fused_vid, fused_rows, replace_existing=True)

    svc = SearchService(db)
    hit = svc.search(SearchQuery(q="小粒Q", fuzzy=False, limit=10))
    assert hit["pagination"]["total"] == 1
    assert hit["items"][0]["content"] == "你是不是小粒Q？什么？"
    assert hit["items"][0]["source"] == "manual_edited"
    assert hit["items"][0]["speaker_name"] == "贝拉"

    # 不应残留被覆盖的机器错字行，未人工编辑的行应正常更新
    with db.session() as conn:
        all_rows = conn.execute(
            "SELECT content, source FROM subtitles WHERE bvid='BV1ManGuard01' ORDER BY start_sec"
        ).fetchall()
    assert [(r["content"], r["source"]) for r in all_rows] == [
        ("你是不是小粒Q？什么？", "manual_edited"),
        ("融合更新后的台词", "fused_qwen3_official"),
    ]

    # 3. 批量词表清洗也应保护人工精校行不被擅自改写
    with db.session() as conn:
        mid = int(
            conn.execute(
                "SELECT id FROM subtitles WHERE bvid='BV1ManGuard01' AND source='manual_edited'"
            ).fetchone()["id"]
        )
    db.update_subtitle_content(mid, "故意保留贝拉Killer原样")
    stats = run_corpus_normalization(db, dry_run=False)
    assert stats["updated"] == 0
    with db.session() as conn:
        kept = conn.execute("SELECT content FROM subtitles WHERE id=?", (mid,)).fetchone()["content"]
    assert kept == "故意保留贝拉Killer原样"

    # 4. 当新写入的整分 P 全为 manual_* 精校稿时，允许正常替换旧手工稿
    manual_override = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1ManGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=470.03,
            end_sec=471.55,
            content="全新人工SRT精校版小粒Q",
            scene_type="group",
            source="manual_srt_verified",
        ),
    ]
    db.save_video_and_subtitles(fused_vid, manual_override, replace_existing=True)
    with db.session() as conn:
        final_rows = conn.execute(
            "SELECT content, source FROM subtitles WHERE bvid='BV1ManGuard01'"
        ).fetchall()
    assert [(r["content"], r["source"]) for r in final_rows] == [
        ("全新人工SRT精校版小粒Q", "manual_srt_verified")
    ]


def test_manual_speaker_lock_preserved_across_replace_and_voiceprint(tmp_path):
    from zhijiang_corpus.db import (
        CorpusDB,
        MANUAL_SPEAKER_CONF_THRESHOLD,
        SubtitleRow,
        VideoRecord,
    )

    db = CorpusDB(tmp_path / "manual_spk_guard.db")
    db.init_db()
    vid = VideoRecord(
        bvid="BV1SpkGuard01",
        page=2,
        up_name="A-SOUL",
        title="卡拉OK回",
        pub_date="2021-07-30",
        duration_sec=3600,
        subtitle_lan="ai-zh",
        subtitle_status="ok",
        line_count=2,
        scene_type="group",
    )
    rows = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1SpkGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=470.03,
            end_sec=471.55,
            content="旧版文本",
            scene_type="group",
            speaker_name="贝拉",
            speaker_conf=0.672,
            source="bilibili_ai",
        ),
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1SpkGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=475.31,
            end_sec=477.31,
            content="未人工改声纹的句子",
            scene_type="group",
            speaker_name="乃琳",
            speaker_conf=0.798,
            source="bilibili_ai",
        ),
    ]
    db.save_video_and_subtitles(vid, rows, replace_existing=True)

    with db.session() as conn:
        sid = int(
            conn.execute(
                "SELECT id FROM subtitles WHERE bvid='BV1SpkGuard01' AND start_sec=470.03"
            ).fetchone()["id"]
        )

    # 1. 仅人工修正发言人（未改正文）-> speaker_conf = 1.0
    upd = db.update_subtitle_speaker(sid, "嘉然", confidence=1.0)
    assert upd is not None
    assert upd["speaker_name"] == "嘉然"
    assert upd["speaker_conf"] == 1.0

    # 2. 整分 P 融合重写（replace_existing=True）：保留新正文，同时回填人工定标发言人
    fused_rows = [
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1SpkGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=470.10,
            end_sec=471.50,
            content="融合升级后的更优文本",
            scene_type="group",
            speaker_name="贝拉",
            speaker_conf=0.68,
            source="fused_qwen3_official",
        ),
        SubtitleRow(
            up_name="A-SOUL",
            bvid="BV1SpkGuard01",
            page=2,
            pub_date="2021-07-30",
            start_sec=475.31,
            end_sec=477.31,
            content="融合后的普通句子",
            scene_type="group",
            speaker_name="贝拉",
            speaker_conf=0.75,
            source="fused_qwen3_official",
        ),
    ]
    db.save_video_and_subtitles(vid, fused_rows, replace_existing=True)

    with db.session() as conn:
        after_rows = conn.execute(
            "SELECT id, content, speaker_name, speaker_conf FROM subtitles WHERE bvid='BV1SpkGuard01' ORDER BY start_sec"
        ).fetchall()
    assert after_rows[0]["content"] == "融合升级后的更优文本"
    assert after_rows[0]["speaker_name"] == "嘉然"
    assert after_rows[0]["speaker_conf"] == 1.0
    assert after_rows[1]["speaker_name"] == "贝拉"
    assert after_rows[1]["speaker_conf"] == 0.75

    # 3. 模拟 voiceprint 写库条件：人工定标行不被覆盖，机器行可被更新
    with db.session() as conn:
        conn.executemany(
            """
            UPDATE subtitles
               SET speaker_name = ?, speaker_conf = ?
             WHERE id = ?
               AND NOT (speaker_name != '' AND speaker_conf >= ?)
            """,
            [
                ("贝拉", 0.65, int(after_rows[0]["id"]), MANUAL_SPEAKER_CONF_THRESHOLD),
                ("乃琳", 0.82, int(after_rows[1]["id"]), MANUAL_SPEAKER_CONF_THRESHOLD),
            ],
        )
        final_rows = conn.execute(
            "SELECT speaker_name, speaker_conf FROM subtitles WHERE bvid='BV1SpkGuard01' ORDER BY start_sec"
        ).fetchall()
    assert (final_rows[0]["speaker_name"], final_rows[0]["speaker_conf"]) == ("嘉然", 1.0)
    assert (final_rows[1]["speaker_name"], final_rows[1]["speaker_conf"]) == ("乃琳", 0.82)


def test_new_jp_and_weird_asr_correction_rules():
    assert apply_domain_corrections("打死给的，打死给的，OK来了。") == "たすけて，たすけて，OK来了。"
    assert apply_domain_corrections("哦哦哦，我死可以！") == "哦哦哦，すごい！"
    assert apply_domain_corrections("斯密巴塞，好吧没关系") == "すみません，好吧没关系"
    assert apply_domain_corrections("等会儿，瓦嘎奈，") == "等会儿，わからない，"
    assert apply_domain_corrections("痛痛痛一袋哟一袋哟") == "痛痛痛痛いよ痛いよ"
    assert apply_domain_corrections("是，卑鄙我们的感情哎！") == "是，Baby我们的感情哎！"
    assert apply_domain_corrections("不可以，吃肉下播了") == "不可以，耻辱下播了"
    assert apply_domain_corrections("我是来自枝江的 Snogladies") == "我是来自枝江的 思诺 Gladys"
    assert apply_domain_corrections("我是伤心不能揍医保", up_name="心宜") == "我是伤心不能揍宜宝"
    assert apply_domain_corrections("什么要做医保？", up_name="心宜") == "什么要揍宜宝？"
    assert apply_domain_corrections("造鱼宝不准用铁柱哦", up_name="心宜") == "揍宜宝不准用铁柱哦"
    # Routine medical insurance context outside 心宜/思诺 must stay untouched
    assert apply_domain_corrections("去医院报销医保", up_name="心宜") == "去医院报销医保"
    assert apply_domain_corrections("这个反派太卑鄙了", up_name="心宜") == "这个反派太卑鄙了"


def test_fusion_blocks_official_profanity_and_preserves_manual_edits():
    from zhijiang_corpus.subtitle_fusion import is_official_profanity_hallucination

    # False-positive safety checks on normal Chinese phrases
    assert is_official_profanity_hallucination("他妈妈很温柔") is False
    assert is_official_profanity_hallucination("什么叫做爱情") is False
    assert is_official_profanity_hallucination("看到那几把剑了吗") is False
    assert is_official_profanity_hallucination("回我妈的一些消息") is False
    assert is_official_profanity_hallucination("想邀个直升机把我们带到那天上去") is False
    # True-positive checks on real B站 ai-zh profanity hallucinations
    assert is_official_profanity_hallucination("我他妈从热门滑的呀") is True
    assert is_official_profanity_hallucination("天尼玛") is True
    assert is_official_profanity_hallucination("让汗水进来干屁眼") is True
    assert is_official_profanity_hallucination("嘻嘻妈的") is True
    assert is_official_profanity_hallucination("卧槽") is True
    assert is_official_profanity_hallucination("一跳哎我你吗") is True

    qwen = [
        # Manually verified fix on Qwen3 track (must survive fusion & block shifted official duplicate)
        {
            "start_sec": 38.0,
            "end_sec": 41.0,
            "content": "一跳，哎？往里吗？",
            "speaker_name": "思诺",
            "speaker_conf": 0.9,
            "source": "manual_edited",
        },
        {
            "start_sec": 100.0,
            "end_sec": 103.0,
            "content": "大家晚上好呀！",
            "speaker_name": "心宜",
            "speaker_conf": 0.95,
            "source": "asr_qwen3",
        },
    ]
    official = [
        # Slightly time-shifted official misrecognition near manual_edited row -> MUST be blocked
        {"start_sec": 37.6, "end_sec": 40.6, "content": "一跳哎我你吗"},
        # Uncorroborated official gap-fill profanity hallucinations -> MUST be dropped
        {"start_sec": 60.0, "end_sec": 62.5, "content": "我他妈从热门滑的呀"},
        {"start_sec": 65.0, "end_sec": 67.0, "content": "天尼玛"},
        {"start_sec": 70.0, "end_sec": 72.0, "content": "让汗水进来干屁眼"},
        {"start_sec": 75.0, "end_sec": 77.0, "content": "卧槽"},
        # Repairable official gap-fill (打死给的 -> たすけて) -> repaired & rescued cleanly!
        {"start_sec": 80.0, "end_sec": 82.0, "content": "打死给的"},
        # Normal legitimate gap-fill -> preserved
        {"start_sec": 85.0, "end_sec": 88.0, "content": "他妈妈还给我发了消息"},
        # Official singing cluster with one profanity hallucination line -> only bad line dropped
        {"start_sec": 200.0, "end_sec": 204.0, "content": "♪ 正常的第一句中文歌词在这里 ♪"},
        {"start_sec": 204.0, "end_sec": 208.0, "content": "♪ 阿娜达尼玛和我 ♪"},
        {"start_sec": 208.0, "end_sec": 212.0, "content": "♪ 正常的第三句中文歌词收尾啦 ♪"},
        {"start_sec": 212.0, "end_sec": 216.0, "content": "♪ 正常的第四句中文歌词继续唱 ♪"},
    ]

    fused, stats = fuse_qwen3_and_official_subtitles(
        qwen, official, up_name="心宜", pub_date="2026-12-27", scene_type="duo"
    )
    texts = [r["content"] for r in fused]

    assert "一跳，哎？往里吗？" in texts
    assert next(r["source"] for r in fused if r["content"] == "一跳，哎？往里吗？") == "manual_edited"
    assert not any("我你吗" in t for t in texts)
    assert not any("我他妈" in t for t in texts)
    assert not any("天尼玛" in t for t in texts)
    assert not any("干屁眼" in t for t in texts)
    assert not any("卧槽" in t for t in texts)
    assert not any("阿娜达尼玛" in t for t in texts)
    assert "たすけて" in texts
    assert "他妈妈还给我发了消息" in texts
    assert "♪ 正常的第一句中文歌词在这里 ♪" in texts
    assert stats.official_profanity_dropped == 5
