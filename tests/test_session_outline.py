"""单场直播大纲、分时段话题关键词与单场时间定位检索测试."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import create_app
from zhijiang_corpus.db import CorpusDB, SubtitleRow, VideoRecord
from zhijiang_corpus.session_outline import build_part_segments

_BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36",
    "X-Forwarded-For": "198.51.100.88",
}


def _build_session_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "session_outline.db"
    db = CorpusDB(db_file)
    db.init_db()

    p1_lines = [
        # 00:00 - 10:00 麦当劳话题
        (10.0, 14.0, "今天点了个麦当劳汉堡套餐", "嘉然"),
        (35.0, 39.0, "麦当劳的薯条刚炸出来超脆", "嘉然"),
        (80.0, 84.0, "你们平时吃麦当劳喜欢配什么酱", "嘉然"),
        (120.0, 125.0, "我最爱甜酸酱配麦乐鸡块和薯条", "乃琳"),
        (180.0, 185.0, "汉堡真的好香啊今天吃麦当劳太满足", "嘉然"),
        # 10:00 - 20:00 恐怖游戏话题
        (615.0, 620.0, "现在打开这个恐怖游戏试试看", "嘉然"),
        (660.0, 665.0, "恐怖游戏里走廊灯突然灭了好吓人", "嘉然"),
        (710.0, 715.0, "走廊转角有个手电筒快捡起来", "乃琳"),
        (760.0, 765.0, "手电筒没电了这恐怖游戏玩不了啦", "嘉然"),
        (820.0, 825.0, "走廊尽头的门锁住了需要找钥匙", "乃琳"),
    ]
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OUTLINE001",
            page=1,
            up_name="嘉然",
            title="【直播回放】跨年杂谈与游戏夜",
            part_title="上半场杂谈",
            pub_date="2026-12-31",
            duration_sec=1300,
            subtitle_lan="fused-qwen3-v2",
            subtitle_status="ok",
            line_count=len(p1_lines),
            scene_type="duo",
            is_visible=1,
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1OUTLINE001",
                page=1,
                pub_date="2026-12-31",
                start_sec=st,
                end_sec=ed,
                content=txt,
                scene_type="duo",
                speaker_name=sp,
                speaker_conf=0.95,
                source="fused_qwen3_official",
            )
            for st, ed, txt, sp in p1_lines
        ],
        replace_existing=True,
        apply_lyric_corrections=False,
    )

    p2_lines = [
        (20.0, 25.0, "下半场开始清唱小情歌吧", "嘉然"),
        (90.0, 95.0, "这首小情歌的副歌音好高", "嘉然"),
        (160.0, 165.0, "弹幕点歌还想听小情歌和星辰大海", "乃琳"),
        (240.0, 245.0, "那我们来合唱一段星辰大海", "嘉然"),
    ]
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OUTLINE001",
            page=2,
            up_name="嘉然",
            title="【直播回放】跨年杂谈与游戏夜",
            part_title="下半场歌回",
            pub_date="2026-12-31",
            duration_sec=700,
            subtitle_lan="fused-qwen3-v2",
            subtitle_status="ok",
            line_count=len(p2_lines),
            scene_type="duo",
            is_visible=1,
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1OUTLINE001",
                page=2,
                pub_date="2026-12-31",
                start_sec=st,
                end_sec=ed,
                content=txt,
                scene_type="duo",
                speaker_name=sp,
                speaker_conf=0.95,
                source="fused_qwen3_official",
            )
            for st, ed, txt, sp in p2_lines
        ],
        replace_existing=True,
        apply_lyric_corrections=False,
    )
    return db_file


def test_build_part_segments_extracts_distinct_topics() -> None:
    rows = [
        {"start_sec": 10, "end_sec": 15, "content": "今天去吃麦当劳汉堡", "speaker_name": "嘉然"},
        {"start_sec": 50, "end_sec": 55, "content": "麦当劳薯条真好吃", "speaker_name": "嘉然"},
        {"start_sec": 90, "end_sec": 95, "content": "麦当劳甜酸酱绝配", "speaker_name": "乃琳"},
        {"start_sec": 620, "end_sec": 625, "content": "晚上排练舞蹈动作", "speaker_name": "嘉然"},
        {"start_sec": 680, "end_sec": 685, "content": "舞蹈动作卡拍子好难", "speaker_name": "贝拉"},
        {"start_sec": 740, "end_sec": 745, "content": "这个舞蹈编排很帅", "speaker_name": "贝拉"},
    ]
    segs = build_part_segments(rows, duration_sec=900, bucket_sec=600, host_name="嘉然")
    assert len(segs) == 2
    assert segs[0]["start_sec"] == 0
    assert segs[0]["line_count"] == 3
    assert "麦当劳" in segs[0]["keywords"]
    assert segs[1]["start_sec"] == 600
    assert any("舞蹈" in kw for kw in segs[1]["keywords"])
    assert "贝拉" in segs[1]["top_speakers"]


def test_public_outline_and_session_time_jump_filters(tmp_path: Path) -> None:
    db_file = _build_session_db(tmp_path)
    client = TestClient(create_app(db_path=db_file, enable_admin=False))

    # 1. 反爬防护：脚本 UA / 无会话访问 /outline 均被 403 拦截
    assert (
        client.get(
            "/api/v1/videos/BV1OUTLINE001/outline",
            headers={"User-Agent": "python-requests/2.31.0", "X-Forwarded-For": "203.0.113.99"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/videos/BV1OUTLINE001/outline",
            headers=_BROWSER_HEADERS,
        ).status_code
        == 403
    )

    # 2. 正常浏览器获取无感会话后可正常读取大纲与前端静态资产
    assert client.get("/", headers=_BROWSER_HEADERS).status_code == 200
    assert client.get("/session-overview.css", headers=_BROWSER_HEADERS).status_code == 200
    assert client.get("/session-overview.js", headers=_BROWSER_HEADERS).status_code == 200
    r_out = client.get("/api/v1/videos/BV1OUTLINE001/outline", headers=_BROWSER_HEADERS)
    assert r_out.status_code == 200
    data = r_out.json()
    assert data["bvid"] == "BV1OUTLINE001"
    assert data["total_lines"] == 14
    assert len(data["parts"]) == 2
    assert data["parts"][0]["page"] == 1
    assert len(data["parts"][0]["segments"]) == 2
    assert "麦当劳" in data["parts"][0]["segments"][0]["keywords"]
    assert "恐怖游戏" in data["parts"][0]["segments"][1]["keywords"]
    assert "小情歌" in data["parts"][1]["segments"][0]["keywords"]
    # 确认大纲响应不含原始字幕全文键
    assert "items" not in data
    assert "content" not in str(data["parts"][0]["segments"][0])

    # 不存在的 BV 号返回 404
    assert client.get("/api/v1/videos/BV1NOTEXIST99/outline", headers=_BROWSER_HEADERS).status_code == 404

    # 3. /search 支持单场内按 page + start_sec/end_sec 精准定位跳转
    r_seg = client.get(
        "/api/v1/search",
        params={"bvid": "BV1OUTLINE001", "page": 1, "start_sec": 600, "end_sec": 1200, "limit": 100},
        headers=_BROWSER_HEADERS,
    )
    assert r_seg.status_code == 200
    seg_items = r_seg.json()["items"]
    assert len(seg_items) == 5
    assert all(it["page"] == 1 and 600 <= it["start_sec"] <= 1200 for it in seg_items)

    # 切换 P2
    r_p2 = client.get(
        "/api/v1/search",
        params={"bvid": "BV1OUTLINE001", "page": 2, "limit": 100},
        headers=_BROWSER_HEADERS,
    )
    assert r_p2.status_code == 200
    assert len(r_p2.json()["items"]) == 4
    assert all(it["page"] == 2 for it in r_p2.json()["items"])

    # 未传 bvid 时禁止单独传 start_sec / page
    r_bad = client.get(
        "/api/v1/search",
        params={"q": "麦当劳", "start_sec": 100},
        headers=_BROWSER_HEADERS,
    )
    assert r_bad.status_code == 400
