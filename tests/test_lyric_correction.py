"""枝江成员原创曲歌词库与自动纠错引擎单元测试."""

from __future__ import annotations

from pathlib import Path

from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
from zhijiang_corpus.lyric_corrector import (
    correct_part_lyrics,
    correct_subtitle_rows,
    load_lyrics_index,
)
from zhijiang_corpus.lyrics_library import clean_lrc_lines, load_lyrics_library


def test_lyrics_library_loaded_and_clean() -> None:
    lib = load_lyrics_library()
    songs = lib.get("songs", [])
    assert len(songs) >= 35
    titles = {s["title"] for s in songs}
    # 团曲、双人曲、六位成员单曲均有收录
    for expected in (
        "Quiet",
        "超级敏感",
        "传说的世界",
        "Leap Top",
        "Re-sonance（共鸣）",
        "绽放Bloom",
        "Snow Dancing",
        "心跳同频",
        "练习心事",
        "DA DA",
        "风与花Wind & Flowers",
        "蓓蕾Bud",
        "周末出逃计划",
        "独一无二的你",
        "Hopeful Dreamer",
        "帝江",
        "请快乐！HA！HA！HAPPY！",
        "一颗糖果的勇气",
        "Secret Player",
        "水母之歌",
        "Shiny Dancer",
        "我以灵魂注视你的心",
        "一起跳起来",
        "雨季后的星光",
        "Sweet Counter",
        "掌中之吻",
        "四季的心动",
        "困就不起来",
        "Hypnotized（沦陷讯号）",
        "有你的地方",
    ):
        assert expected in titles, f"missing song: {expected}"

    for s in songs:
        assert len(s.get("lines", [])) >= 20, f"too few lines: {s['title']}"
        for line in s["lines"]:
            assert "作词" not in line and "作曲" not in line and "混音" not in line


def test_clean_lrc_lines_strips_metadata_and_singer_labels() -> None:
    raw = """
[00:00.00] 作词 : 测试作者
[00:01.00] 作曲 : 测试作曲
[00:02.00] 超级敏感 - A-SOUL
[00:10.00] A（向晚）：
[00:11.00] 合：超级的敏感 全与你有关
[00:15.00] （嘉然：像微光 温暖依靠）
[00:20.00] 版权所有 未经许可 请勿使用
"""
    lines = clean_lrc_lines(raw, title="超级敏感")
    assert lines == ["超级的敏感 全与你有关", "像微光 温暖依靠"]


def test_correct_part_lyrics_fixes_misheard_singing_cluster() -> None:
    items = [
        (8156.46, 8159.0, "♪ 摩天轮一圈一圈把位置拽到一边 ♪"),
        (8160.22, 8162.0, "♪ 用笑声为你导航 ♪"),
        (8162.16, 8163.2, "♪ 迷路也不怕 ♪"),
        (8167.47, 8170.0, "♪ 大声喊快了宣言 ♪"),
        (8170.62, 8172.5, "♪ 心情开始跳起 ♪"),
        (8189.18, 8190.5, "♪ 一抹情绪变棉花糖 ♪"),
        (8194.48, 8196.5, "♪ 吃更只是考场吹 ♪"),
        (8196.74, 8198.0, "♪ 他们倒头降 ♪"),
        (8205.44, 8207.0, "♪ 我们一起冒险吧 ♪"),
        (8209.08, 8210.5, "♪ 揉挤着你的笑脸 ♪"),
    ]
    new_contents, edits = correct_part_lyrics(items)
    assert edits, "expected lyric edits inside verified singing cluster"
    joined = "\n".join(new_contents)
    assert "把委屈踹到一边" in joined
    assert "大声喊快乐宣言" in joined
    assert "星星开始跳起" in joined
    assert "Emo情绪变棉花糖" in joined
    assert "吃根芝士烤肠" in joined
    assert "它们到投降" in joined
    assert "记住你的笑脸" in joined
    # 不把跨行杂字「场」或「快」误吸进结果
    assert "场 Emo" not in joined
    assert "冒险 快" not in joined
    # 保留音符包裹
    assert new_contents[0].startswith("♪ ") and new_contents[0].endswith(" ♪")


def test_correct_part_lyrics_does_not_touch_normal_chat() -> None:
    items = [
        (10.0, 12.0, "欢迎大家来到今天的直播间"),
        (12.5, 14.5, "我的精神生活大多与你有关"),
        (15.0, 17.0, "我也习惯用宝贝的视角看这个世界"),
        (17.5, 19.5, "所以不要内耗，我会一直爱你"),
        (20.0, 22.0, "接下来我们打两把游戏吧"),
        (22.5, 24.5, "超级的敏感哦，这个敌人藏在这里"),
    ]
    new_contents, edits = correct_part_lyrics(items)
    assert edits == []
    assert new_contents == [it[2] for it in items]


def test_db_save_video_and_subtitles_auto_corrects_lyrics(tmp_path: Path) -> None:
    db = CorpusDB(tmp_path / "test.db")
    db.init_db()
    video = VideoRecord(
        bvid="BV1TestLyric1",
        page=1,
        up_name="嘉然",
        title="歌回测试",
        pub_date="2026-01-01",
    )
    rows = [
        SubtitleRow("嘉然", "BV1TestLyric1", 1, "2026-01-01", 10.0, 13.0, "♪ 摩天轮一圈一圈把位置拽到一边 ♪"),
        SubtitleRow("嘉然", "BV1TestLyric1", 1, "2026-01-01", 13.5, 16.0, "♪ 用笑声为你导航 ♪"),
        SubtitleRow("嘉然", "BV1TestLyric1", 1, "2026-01-01", 16.5, 19.0, "♪ 大声喊快了宣言 ♪"),
        SubtitleRow("嘉然", "BV1TestLyric1", 1, "2026-01-01", 19.5, 22.0, "♪ 心情开始跳起 ♪"),
    ]
    inserted, _ = db.save_video_and_subtitles(video, rows, replace_existing=True)
    assert inserted == 4
    with db.session() as conn:
        contents = [
            r[0]
            for r in conn.execute(
                "SELECT content FROM subtitles WHERE bvid = ? ORDER BY start_sec",
                ("BV1TestLyric1",),
            ).fetchall()
        ]
    assert "把委屈踹到一边" in contents[0]
    assert "大声喊快乐宣言" in contents[2]
    assert "星星开始跳起" in contents[3]


def test_correct_subtitle_rows_preserves_index_order() -> None:
    rows = [
        SubtitleRow("嘉然", "BV1X", 1, "2026-01-01", 20.0, 22.0, "♪ 大声喊快了宣言 ♪"),
        SubtitleRow("嘉然", "BV1X", 1, "2026-01-01", 10.0, 12.0, "♪ 摩天轮一圈一圈把位置拽到一边 ♪"),
        SubtitleRow("嘉然", "BV1X", 1, "2026-01-01", 13.0, 15.0, "♪ 用笑声为你导航 ♪"),
        SubtitleRow("嘉然", "BV1X", 1, "2026-01-01", 16.0, 18.0, "♪ 心情开始跳起 ♪"),
    ]
    fixed, edits = correct_subtitle_rows(rows)
    assert edits
    assert "大声喊快乐宣言" in fixed[0].content
    assert "把委屈踹到一边" in fixed[1].content
    assert "星星开始跳起" in fixed[3].content


def test_lyrics_index_builds_anchors() -> None:
    idx = load_lyrics_index()
    assert idx.songs
    for s in idx.songs:
        assert s.fts_anchors, f"no anchors for {s.title}"


def test_run_corpus_lyric_correction_end_to_end(tmp_path: Path) -> None:
    from zhijiang_corpus.lyric_corrector import run_corpus_lyric_correction
    from zhijiang_corpus.tokenizer import build_fts_query

    db = CorpusDB(tmp_path / "corpus_lyrics.db")
    db.init_db()
    video = VideoRecord(
        bvid="BV1BatchLyric1",
        page=1,
        up_name="嘉然",
        title="歌回存量修复测试",
        pub_date="2025-05-01",
    )
    rows = [
        SubtitleRow("嘉然", "BV1BatchLyric1", 1, "2025-05-01", 10.0, 13.0, "♪ 摩天轮一圈一圈把位置拽到一边 ♪"),
        SubtitleRow("嘉然", "BV1BatchLyric1", 1, "2025-05-01", 13.5, 16.0, "♪ 用笑声为你导航 ♪"),
        SubtitleRow("嘉然", "BV1BatchLyric1", 1, "2025-05-01", 16.5, 19.0, "♪ 大声喊快了宣言 ♪"),
        SubtitleRow("嘉然", "BV1BatchLyric1", 1, "2025-05-01", 19.5, 22.0, "♪ 吃更只是考场吹 ♪"),
    ]
    # 模拟历史存量数据（入库时关闭实时纠错）
    db.save_video_and_subtitles(video, rows, replace_existing=True, apply_lyric_corrections=False)

    dry_res = run_corpus_lyric_correction(db, dry_run=True, scan_all=True, workers=1)
    assert dry_res["parts_modified"] == 1
    assert dry_res["updated"] == 3

    apply_res = run_corpus_lyric_correction(db, dry_run=False, scan_all=True, workers=1)
    assert apply_res["parts_modified"] == 1
    assert apply_res["updated"] == 3

    with db.session() as conn:
        fts_hits = conn.execute(
            "SELECT COUNT(*) FROM subtitles_fts WHERE subtitles_fts MATCH ?",
            (build_fts_query("吃根芝士烤肠"),),
        ).fetchone()[0]
        assert fts_hits == 1

    # 二次执行幂等收敛
    rerun_res = run_corpus_lyric_correction(db, dry_run=True, scan_all=True, workers=1)
    assert rerun_res["updated"] == 0
