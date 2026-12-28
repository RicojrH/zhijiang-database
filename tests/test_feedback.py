"""字幕点击反馈：配置、防刷、落库与管理端聚合测试."""

from __future__ import annotations

import ipaddress
import json
import sqlite3
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from backend.app import create_app
from zhijiang_corpus import cloud_ops
from zhijiang_corpus.config import PROJECT_ROOT
from zhijiang_corpus.db import CorpusDB
from zhijiang_corpus.feedback import (
    FeedbackRateLimiter,
    FeedbackService,
    load_feedback_settings,
    resolve_feedback_client_ip,
    save_feedback_settings,
)
from zhijiang_corpus.ingest import seed_demo_data

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 Chrome/126.0.0.0 Safari/537.36"
)


def _seed_db(tmp_path: Path) -> tuple[Path, int]:
    db_file = tmp_path / "feedback.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)
    with db.session() as conn:
        row = conn.execute(
            "SELECT id FROM subtitles WHERE is_visible = 1 ORDER BY id LIMIT 1"
        ).fetchone()
    assert row is not None
    return db_file, int(row["id"])


def _write_config(path: Path, *, enabled: bool, uid: str = "396896138") -> None:
    path.write_text(
        json.dumps({"enableFeedback": enabled, "bilibiliUid": uid}, ensure_ascii=False),
        encoding="utf-8",
    )


def _configure(monkeypatch: pytest.MonkeyPatch, config_path: Path) -> None:
    monkeypatch.setenv("ZJ_FEEDBACK_CONFIG_PATH", str(config_path))
    monkeypatch.delenv("ZJ_ENABLE_FEEDBACK", raising=False)
    monkeypatch.delenv("ZJ_BILIBILI_UID", raising=False)
    monkeypatch.delenv("ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS", raising=False)
    monkeypatch.delenv("ZJ_FEEDBACK_PER_MINUTE", raising=False)
    monkeypatch.delenv("ZJ_FEEDBACK_DEDUP_HOURS", raising=False)


def test_feedback_config_hot_reload_and_public_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)

    client = TestClient(create_app(db_path=db_file, enable_admin=False))
    cfg = client.get("/api/v1/config")
    assert cfg.status_code == 200
    assert cfg.json() == {"enableFeedback": True, "bilibiliUid": "396896138"}

    # 配置修改后无需重建应用即可关闭入口，公网提交直接 403。
    _write_config(config_path, enabled=False)
    assert client.get("/api/v1/config").json()["enableFeedback"] is False
    disabled = client.post(
        "/api/v1/feedback/subtitle",
        json={
            "subtitle_id": str(subtitle_id),
            "search_query": "测试",
            "is_accurate": 1,
            "reason": None,
        },
        headers={"User-Agent": _BROWSER_UA},
    )
    assert disabled.status_code == 403
    _write_config(config_path, enabled=True)

    bad_payloads = [
        {"subtitle_id": "abc", "is_accurate": 1},
        {"subtitle_id": "99999999999999999999", "is_accurate": 1},
        {"subtitle_id": subtitle_id, "is_accurate": 2},
        {"subtitle_id": subtitle_id, "is_accurate": 0},
        {"subtitle_id": subtitle_id, "is_accurate": 0, "reason": "free_text"},
        {"subtitle_id": subtitle_id, "is_accurate": 1, "reason": "free_text"},
        {"subtitle_id": subtitle_id, "is_accurate": 1, "search_query": "x" * 129},
    ]
    for payload in bad_payloads:
        response = client.post(
            "/api/v1/feedback/subtitle",
            json=payload,
            headers={"User-Agent": _BROWSER_UA},
        )
        assert response.status_code == 422, payload

    missing = client.post(
        "/api/v1/feedback/subtitle",
        json={"subtitle_id": 99999999, "is_accurate": 1},
        headers={"User-Agent": _BROWSER_UA},
    )
    assert missing.status_code == 404

    # 跨域分离部署时，预检必须允许唯一的新增 POST 入口。
    preflight = client.options(
        "/api/v1/feedback/subtitle",
        headers={
            "Origin": "https://zjdb.mprlzy.top",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert "POST" in preflight.headers.get("access-control-allow-methods", "")


def test_feedback_dedup_sanitization_and_24_hour_window(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)

    client = TestClient(create_app(db_path=db_file, enable_admin=False))
    first = client.post(
        "/api/v1/feedback/subtitle",
        json={
            "subtitle_id": str(subtitle_id),
            "search_query": "  玉米\x00\t粑粑   测试  ",
            "is_accurate": 1,
            "reason": None,
        },
        headers={"User-Agent": _BROWSER_UA},
    )
    assert first.status_code == 200
    assert first.json()["duplicate"] is False
    assert first.json()["message"] == "感谢反馈"
    assert first.headers.get("cache-control", "").startswith("no-store")

    duplicate = client.post(
        "/api/v1/feedback/subtitle",
        json={
            "subtitle_id": subtitle_id,
            "search_query": "其他词",
            "is_accurate": 0,
            "reason": "typo",
        },
        headers={"User-Agent": _BROWSER_UA},
    )
    assert duplicate.status_code == 200
    assert duplicate.json()["duplicate"] is True
    assert duplicate.json()["updated"] is True

    conn = sqlite3.connect(str(db_file))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM subtitle_feedback").fetchall()
    assert len(rows) == 1
    # 同一 24 小时窗口内允许纠正误点：仍只有一行，但判定与原因更新为新选择。
    assert rows[0]["search_query"] == "其他词"
    assert rows[0]["is_accurate"] == 0
    assert rows[0]["reason"] == "typo"
    assert rows[0]["status"] == 0

    # 把唯一记录移到 25 小时前，同一 IP 对同一字幕即可再次成功落库。
    conn.execute(
        "UPDATE subtitle_feedback SET created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now', '-25 hours')"
    )
    conn.commit()
    conn.close()

    after_window = client.post(
        "/api/v1/feedback/subtitle",
        json={
            "subtitle_id": subtitle_id,
            "search_query": "关键词",
            "is_accurate": 0,
            "reason": "timeline",
        },
        headers={"User-Agent": _BROWSER_UA},
    )
    assert after_window.status_code == 200
    assert after_window.json()["duplicate"] is False

    with CorpusDB(db_file).session() as check_conn:
        assert check_conn.execute("SELECT COUNT(*) FROM subtitle_feedback").fetchone()[0] == 2


def test_feedback_rate_limit_and_limiter_recovery() -> None:
    now = [1000.0]
    limiter = FeedbackRateLimiter(limit=10, window_seconds=60, clock=lambda: now[0])
    decisions = [limiter.check("203.0.113.10") for _ in range(10)]
    assert all(item.allowed for item in decisions)
    assert decisions[-1].remaining == 0
    blocked = limiter.check("203.0.113.10")
    assert blocked.allowed is False
    assert blocked.retry_after == 60
    assert limiter.check("203.0.113.11").allowed is True
    now[0] += 60.1
    assert limiter.check("203.0.113.10").allowed is True


def test_feedback_endpoint_returns_429_after_ten_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)
    client = TestClient(create_app(db_path=db_file, enable_admin=False))
    payload = {"subtitle_id": subtitle_id, "is_accurate": 1}

    for _ in range(10):
        response = client.post(
            "/api/v1/feedback/subtitle",
            json=payload,
            headers={"User-Agent": _BROWSER_UA},
        )
        assert response.status_code == 200
    limited = client.post(
        "/api/v1/feedback/subtitle",
        json=payload,
        headers={"User-Agent": _BROWSER_UA},
    )
    assert limited.status_code == 429
    assert int(limited.headers.get("retry-after", "0")) >= 1
    assert limited.headers.get("x-ratelimit-limit") == "10"
    assert limited.json()["detail"].startswith("反馈过于频繁")


def test_feedback_ip_resolution_rejects_spoofing_and_honors_trusted_proxy() -> None:
    networks = (ipaddress.ip_network("10.0.0.0/8"),)
    trusted_scope = {
        "type": "http",
        "method": "POST",
        "path": "/api/v1/feedback/subtitle",
        "headers": [(b"x-forwarded-for", b"198.51.100.200, 203.0.113.9")],
        "client": ("10.0.0.2", 12345),
        "scheme": "http",
        "server": ("127.0.0.1", 8000),
    }
    assert resolve_feedback_client_ip(Request(trusted_scope), networks) == "203.0.113.9"

    untrusted_scope = {
        **trusted_scope,
        "headers": [(b"x-forwarded-for", b"198.51.100.200")],
        "client": ("203.0.113.9", 12345),
    }
    assert resolve_feedback_client_ip(Request(untrusted_scope), networks) == "203.0.113.9"

    real_ip_scope = {
        **trusted_scope,
        "headers": [(b"x-real-ip", b"2001:db8::7")],
    }
    assert resolve_feedback_client_ip(Request(real_ip_scope), networks) == "2001:db8::7"


def test_admin_feedback_list_status_patch_and_hotspots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)

    service = FeedbackService(CorpusDB(db_file))
    first = service.submit(
        subtitle_id=subtitle_id,
        search_query="错字",
        is_accurate=0,
        reason="typo",
        client_ip="198.51.100.1",
    )
    service.submit(
        subtitle_id=subtitle_id,
        search_query="时间轴",
        is_accurate=0,
        reason="timeline",
        client_ip="198.51.100.2",
    )
    service.submit(
        subtitle_id=subtitle_id,
        search_query="准确",
        is_accurate=1,
        reason=None,
        client_ip="198.51.100.3",
    )

    admin = TestClient(create_app(db_path=db_file, enable_admin=True))
    listing = admin.get("/api/v1/admin/feedback", params={"status": 0})
    assert listing.status_code == 200
    body = listing.json()
    assert body["total"] == 3
    assert body["counts"]["pending"] == 3
    assert body["counts"]["inaccurate"] == 2
    assert body["settings"]["enableFeedback"] is True
    assert len(body["items"]) == 3

    patch = admin.patch(
        f"/api/v1/admin/feedback/{first['id']}",
        json={"status": 1},
    )
    assert patch.status_code == 200
    assert patch.json()["item"]["status"] == 1
    assert admin.get("/api/v1/admin/feedback", params={"status": 0}).json()["total"] == 2
    assert admin.get("/api/v1/admin/feedback", params={"status": 1}).json()["total"] == 1

    hotspots = admin.get("/api/v1/admin/feedback/hotspots")
    assert hotspots.status_code == 200
    hot = hotspots.json()["items"]
    assert len(hot) == 1
    assert hot[0]["subtitle_id"] == subtitle_id
    assert hot[0]["inaccurate_count"] == 2
    assert hot[0]["accurate_count"] == 1
    assert hot[0]["total_count"] == 3
    assert hot[0]["reporter_count"] == 2
    assert hot[0]["accurate_reporter_count"] == 1
    assert hot[0]["inaccurate_ratio"] == 66.7
    assert hot[0]["reasons"] == ["typo", "timeline"]
    assert hot[0]["subtitle_content"]


def test_admin_feedback_master_toggle_takes_effect_immediately(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)

    admin = TestClient(create_app(db_path=db_file, enable_admin=True))
    off = admin.put(
        "/api/v1/admin/feedback/config",
        params={"source": "local"},
        json={"enableFeedback": False},
    )
    assert off.status_code == 200
    assert off.json()["settings"]["enableFeedback"] is False
    assert json.loads(config_path.read_text(encoding="utf-8"))["enableFeedback"] is False
    assert admin.get("/api/v1/config").json()["enableFeedback"] is False

    public = TestClient(create_app(db_path=db_file, enable_admin=False))
    blocked = public.post(
        "/api/v1/feedback/subtitle",
        json={"subtitle_id": subtitle_id, "is_accurate": 1},
        headers={"User-Agent": _BROWSER_UA},
    )
    assert blocked.status_code == 403

    on = admin.put(
        "/api/v1/admin/feedback/config",
        params={"source": "local"},
        json={"enableFeedback": True},
    )
    assert on.status_code == 200
    assert on.json()["settings"]["enableFeedback"] is True
    assert admin.get("/api/v1/config").json()["enableFeedback"] is True


def test_cloud_feedback_bridge_uses_ssh_read_and_status_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    clients: list[FakeClient] = []
    commands: list[str] = []
    responses = iter(
        [
            {
                "total": 1,
                "items": [{"id": 7, "status": 0}],
                "counts": {"pending": 1},
                "settings": {"enableFeedback": True, "bilibiliUid": "396896138"},
            },
            {"items": [{"subtitle_id": 12, "inaccurate_count": 2}], "total": 1},
            {"id": 7, "status": 1, "updated_at": "2026-12-17T00:00:00Z"},
            {
                "enableFeedback": False,
                "bilibiliUid": "396896138",
                "envOverride": False,
            },
        ]
    )

    def fake_open(*args, **kwargs):
        client = FakeClient()
        clients.append(client)
        return client

    def fake_exec(client, cmd, *, timeout=300):
        commands.append(cmd)
        return 0, json.dumps(next(responses), ensure_ascii=False), ""

    monkeypatch.setattr(cloud_ops, "_open_ssh_client", fake_open)
    monkeypatch.setattr(cloud_ops, "_exec_remote", fake_exec)
    conf = {"cloud_host": "root@example.test", "cloud_app_dir": "/opt/zhijiang"}

    listing = cloud_ops.fetch_cloud_feedback_list(
        conf,
        status=0,
        is_accurate=None,
        limit=50,
        offset=0,
    )
    assert listing["source"] == "cloud"
    assert listing["total"] == 1
    assert "svc.list_feedback(status=0, is_accurate=None, limit=50, offset=0)" in commands[-1]

    hotspots = cloud_ops.fetch_cloud_feedback_hotspots(conf, limit=20)
    assert hotspots["source"] == "cloud"
    assert "svc.get_hotspots(limit=20)" in commands[-1]

    updated = cloud_ops.patch_cloud_feedback_status(conf, 7, 1)
    assert updated["source"] == "cloud"
    assert "svc.update_status(7, 1)" in commands[-1]

    saved = cloud_ops.save_cloud_feedback_enabled(conf, False)
    assert saved["source"] == "cloud"
    assert saved["enableFeedback"] is False
    assert "save_feedback_settings(enable_feedback=False)" in commands[-1]
    assert all(client.closed for client in clients)


def test_feedback_config_loader_fallback_and_env_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "settings.json"
    _write_config(config_path, enabled=False, uid="12345")
    _configure(monkeypatch, config_path)
    assert load_feedback_settings(tmp_path) == {
        "enableFeedback": False,
        "bilibiliUid": "12345",
    }
    monkeypatch.setenv("ZJ_ENABLE_FEEDBACK", "1")
    monkeypatch.setenv("ZJ_BILIBILI_UID", "67890")
    assert load_feedback_settings(tmp_path) == {
        "enableFeedback": True,
        "bilibiliUid": "67890",
    }


def test_subtitle_frontend_keeps_feedback_editable() -> None:
    script = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    styles = (PROJECT_ROOT / "frontend" / "styles.css").read_text(encoding="utf-8")
    assert "hasSubmittedFeedback" not in script
    assert "rememberFeedbackSubmitted" not in script
    assert "感谢反馈" in script
    assert "feedback-inline-status" in script
    assert ".feedback-inline-status.is-success" in styles
    assert ".hit-feedback-row.is-showing-status" in styles


def test_save_feedback_settings_preserves_uid_and_is_atomic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True, uid="12345")
    _configure(monkeypatch, config_path)
    saved = save_feedback_settings(enable_feedback=False)
    assert saved == {"enableFeedback": False, "bilibiliUid": "12345"}
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    assert raw == {"enableFeedback": False, "bilibiliUid": "12345"}


def test_feedback_admin_locates_and_edits_context_inline() -> None:
    html = (PROJECT_ROOT / "backend" / "debug_console.html").read_text(encoding="utf-8")
    assert "data-feedback-locate-start" in html
    assert "data-feedback-locate-content" in html
    assert "async function locateFeedbackSubtitle" in html
    assert "pickFeedbackLocalTarget(items, startSec, feedbackContent)" in html
    assert "feedback-target-line" in html
    assert "openContextSubtitleEdit(${x.id}, this)" in html
    assert "data-local-subtitle-id" in html


def test_delta_sync_remaps_feedback_after_subtitle_edit_and_preserves_deleted_snapshot(
    tmp_path: Path,
) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord
    from zhijiang_corpus.sync_delta import apply_delta, build_manifest, export_delta

    local_db = CorpusDB(tmp_path / "local.db")
    cloud_db = CorpusDB(tmp_path / "cloud.db")
    seed_demo_data(local_db)
    cloud_db.init_db()
    init_delta = tmp_path / "delta_init.json.gz"
    export_delta(local_db, build_manifest(cloud_db), init_delta)
    apply_delta(cloud_db, init_delta)

    with cloud_db.session() as conn:
        target = conn.execute(
            "SELECT id, bvid, page, start_sec, end_sec, content FROM subtitles WHERE is_visible = 1 ORDER BY id LIMIT 1"
        ).fetchone()
    assert target is not None
    old_cloud_id = int(target["id"])
    bvid = str(target["bvid"])
    page = int(target["page"])
    orig_start = float(target["start_sec"])
    orig_end = float(target["end_sec"])
    orig_content = str(target["content"])

    cloud_svc = FeedbackService(cloud_db)
    fb = cloud_svc.submit(
        subtitle_id=old_cloud_id,
        search_query="错字测试",
        is_accurate=0,
        reason="typo",
        client_ip="198.51.100.77",
    )

    # 在本地库定位同一条字幕并修正正文，然后走真实增量同步导出 -> 云端热应用
    with local_db.session() as conn:
        local_sub = conn.execute(
            "SELECT id FROM subtitles WHERE bvid = ? AND page = ? AND start_sec = ? AND end_sec = ?",
            (bvid, page, orig_start, orig_end),
        ).fetchone()
    assert local_sub is not None
    edited_text = orig_content + "（已人工修正）"
    local_db.update_subtitle_content(int(local_sub["id"]), edited_text)

    delta_file = tmp_path / "delta_edit.json.gz"
    exp = export_delta(local_db, build_manifest(cloud_db), delta_file)
    assert exp["parts_changed"] == 1
    res = apply_delta(cloud_db, delta_file)
    assert res["parts_applied"] == 1
    assert res["feedback_remapped"] == 1

    # 同步后云端字幕生成了新 ID，反馈列表与热点必须自动重映射到新 ID 且展示修正后的新文本
    listing = cloud_svc.list_feedback(status=0)
    assert listing["total"] == 1
    item = listing["items"][0]
    assert item["id"] == fb["id"]
    assert item["subtitle_id"] != old_cloud_id
    assert item["subtitle_exists"] == 1
    assert item["subtitle_content"] == edited_text
    assert item["bvid"] == bvid
    assert item["page"] == page

    hot = cloud_svc.get_hotspots()["items"]
    assert len(hot) == 1
    assert hot[0]["subtitle_id"] == item["subtitle_id"]
    assert hot[0]["subtitle_exists"] == 1
    assert hot[0]["subtitle_content"] == edited_text

    # 再测试时间轴微调（正文不变、起止时间整体平移 2 秒）后增量同步仍能重映射
    shifted_start = round(orig_start + 2.0, 2)
    shifted_end = round(orig_end + 2.0, 2)
    local_db.update_subtitle_content(
        int(local_sub["id"]),
        edited_text,
        start_sec=shifted_start,
        end_sec=shifted_end,
    )
    delta_shift = tmp_path / "delta_shift.json.gz"
    export_delta(local_db, build_manifest(cloud_db), delta_shift)
    res_shift = apply_delta(cloud_db, delta_shift)
    assert res_shift["feedback_remapped"] == 1
    item_after_shift = cloud_svc.list_feedback(status=0)["items"][0]
    assert item_after_shift["subtitle_exists"] == 1
    assert item_after_shift["start_sec"] == shifted_start
    assert item_after_shift["subtitle_content"] == edited_text

    # 测试 save_video_and_subtitles(replace_existing=True) 默认防覆盖保护人工改字并重映射反馈关联；
    # 显式 preserve_manual_edits=False 时才允许以官方覆盖版替换并重映射反馈
    vid_meta = cloud_db.get_video(bvid, page)
    assert vid_meta is not None
    replace_vid = VideoRecord(
        bvid=bvid,
        page=page,
        up_name=str(vid_meta["up_name"]),
        pub_date=str(vid_meta["pub_date"]),
        title=str(vid_meta["title"]),
        subtitle_status="ok",
    )
    replace_rows = [
        SubtitleRow(
            up_name=str(vid_meta["up_name"]),
            bvid=bvid,
            page=page,
            pub_date=str(vid_meta["pub_date"]),
            start_sec=shifted_start,
            end_sec=shifted_end,
            content="官方字幕覆盖版",
        )
    ]
    cloud_db.save_video_and_subtitles(replace_vid, replace_rows, replace_existing=True)
    item_after_protected = cloud_svc.list_feedback(status=0)["items"][0]
    assert item_after_protected["subtitle_exists"] == 1
    assert item_after_protected["subtitle_content"] == edited_text

    cloud_db.save_video_and_subtitles(
        replace_vid, replace_rows, replace_existing=True, preserve_manual_edits=False
    )
    item_after_replace = cloud_svc.list_feedback(status=0)["items"][0]
    assert item_after_replace["subtitle_exists"] == 1
    assert item_after_replace["subtitle_content"] == "官方字幕覆盖版"

    # 若整分 P 被删除，仍保留反馈快照而非变成空白失联
    with local_db.session() as conn:
        conn.execute("DELETE FROM subtitles WHERE bvid = ? AND page = ?", (bvid, page))
        conn.execute("DELETE FROM videos WHERE bvid = ? AND page = ?", (bvid, page))
    delta_del = tmp_path / "delta_del.json.gz"
    export_delta(local_db, build_manifest(cloud_db), delta_del)
    apply_delta(cloud_db, delta_del)
    item_after_del = cloud_svc.list_feedback(status=0)["items"][0]
    assert item_after_del["subtitle_exists"] == 0
    assert item_after_del["bvid"] == bvid
    assert item_after_del["subtitle_content"] != ""


def test_legacy_subtitle_feedback_table_migrates_and_backfills_snapshots(tmp_path: Path) -> None:
    db_file = tmp_path / "legacy.db"
    db = CorpusDB(db_file)
    seed_demo_data(db)

    with db.session() as conn:
        sub = conn.execute(
            "SELECT id, bvid, page, content FROM subtitles WHERE is_visible = 1 ORDER BY id LIMIT 1"
        ).fetchone()
        assert sub is not None
        # 模拟旧版无快照列的 subtitle_feedback 表
        conn.execute("DROP TABLE subtitle_feedback")
        conn.execute(
            """
            CREATE TABLE subtitle_feedback (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                subtitle_id   INTEGER NOT NULL,
                search_query  TEXT    NOT NULL DEFAULT '',
                is_accurate   INTEGER NOT NULL DEFAULT 0,
                reason        TEXT,
                client_ip     TEXT    NOT NULL,
                status        INTEGER NOT NULL DEFAULT 0,
                created_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                updated_at    TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            )
            """
        )
        conn.execute(
            """
            INSERT INTO subtitle_feedback (subtitle_id, search_query, is_accurate, reason, client_ip, status)
            VALUES (?, '旧库词', 0, 'typo', '198.51.100.88', 0)
            """,
            (int(sub["id"]),),
        )

    # 显式调 init_db()（模拟老库启动服务）也绝不能因 schema.sql 索引顺序报错
    db.init_db()
    # 未显式调 init_db()，直接通过 FeedbackService 读取也应自动无损迁移并回填快照
    svc = FeedbackService(db)
    listing = svc.list_feedback(status=0)
    assert listing["total"] == 1
    assert listing["items"][0]["bvid"] == sub["bvid"]
    assert listing["items"][0]["subtitle_content"] == sub["content"]
    assert listing["items"][0]["subtitle_exists"] == 1


def test_cross_db_feedback_id_collision_is_guarded_and_auto_repaired(tmp_path: Path) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord, capture_part_feedback_refs

    db_file = tmp_path / "collision.db"
    db = CorpusDB(db_file)
    db.init_db()

    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1REAL00001",
            page=1,
            up_name="嘉然",
            pub_date="2026-12-17",
            title="真实场次",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1REAL00001",
                page=1,
                pub_date="2026-12-17",
                start_sec=758.67,
                end_sec=759.98,
                content="家人跑了",
            ),
        ],
        replace_existing=True,
    )
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1OTHER0002",
            page=1,
            up_name="嘉然",
            pub_date="2025-06-16",
            title="碰撞场次",
            subtitle_status="ok",
        ),
        [
            SubtitleRow(
                up_name="嘉然",
                bvid="BV1OTHER0002",
                page=1,
                pub_date="2025-06-16",
                start_sec=2964.58,
                end_sec=2966.64,
                content="还有拉拉洗衣液的味道",
            ),
        ],
        replace_existing=True,
    )

    with db.session() as conn:
        real_id = int(
            conn.execute("SELECT id FROM subtitles WHERE bvid = 'BV1REAL00001'").fetchone()[0]
        )
        other_id = int(
            conn.execute("SELECT id FROM subtitles WHERE bvid = 'BV1OTHER0002'").fetchone()[0]
        )
        assert real_id != other_id
        # 模拟跨库迁移后，subtitle_id 撞上了另一场次的行 ID，但快照仍保存着真实 BV/时间/正文
        conn.execute(
            """
            INSERT INTO subtitle_feedback (
                subtitle_id, search_query, is_accurate, reason, client_ip, status,
                bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content
            ) VALUES (?, '家人', 0, 'typo', '43.243.192.92', 0,
                      'BV1REAL00001', 1, '2026-12-17', 758.67, 759.98, '嘉然', '家人跑了')
            """,
            (other_id,),
        )

    svc = FeedbackService(db)
    listing = svc.list_feedback(status=0)
    assert listing["total"] == 1
    item = listing["items"][0]
    assert item["bvid"] == "BV1REAL00001"
    assert item["subtitle_content"] == "家人跑了"
    assert item["subtitle_id"] == real_id
    assert item["subtitle_exists"] == 1

    hot = svc.get_hotspots()["items"]
    assert len(hot) == 1
    assert hot[0]["bvid"] == "BV1REAL00001"
    assert hot[0]["subtitle_content"] == "家人跑了"
    assert hot[0]["subtitle_id"] == real_id

    # 若原场次已不存在但 subtitle_id 仍撞上了另一场次的活行，绝不能错连或被对方分 P 捕获覆盖
    with db.session() as conn:
        conn.execute("DELETE FROM subtitles WHERE bvid = 'BV1REAL00001'")
        conn.execute("UPDATE subtitle_feedback SET subtitle_id = ?", (other_id,))
        stolen = capture_part_feedback_refs(conn, "BV1OTHER0002", 1)
        assert stolen == []

    listing_deleted = svc.list_feedback(status=0)
    assert listing_deleted["items"][0]["bvid"] == "BV1REAL00001"
    assert listing_deleted["items"][0]["subtitle_content"] == "家人跑了"
    assert listing_deleted["items"][0]["subtitle_exists"] == 0

    hot_deleted = svc.get_hotspots()["items"]
    assert len(hot_deleted) == 1
    assert hot_deleted[0]["bvid"] == "BV1REAL00001"
    assert hot_deleted[0]["subtitle_content"] == "家人跑了"
    assert hot_deleted[0]["subtitle_exists"] == 0


def test_admin_locate_subtitle_in_session_and_hotspot_ui_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zhijiang_corpus.db import SubtitleRow, VideoRecord

    db_file = tmp_path / "locate.db"
    db = CorpusDB(db_file)
    db.init_db()
    rows = [
        SubtitleRow(
            up_name="嘉然",
            bvid="BV1LOCATE001",
            page=1,
            pub_date="2026-12-17",
            start_sec=float(i * 10),
            end_sec=float(i * 10 + 4),
            content=f"测试台词第{i}句" if i != 42 else "假心它才飞，爱家人才对，",
        )
        for i in range(55)
    ]
    db.save_video_and_subtitles(
        VideoRecord(
            bvid="BV1LOCATE001",
            page=1,
            up_name="嘉然",
            pub_date="2026-12-17",
            title="分页定位测试场次",
            subtitle_status="ok",
        ),
        rows,
        replace_existing=True,
    )
    with db.session() as conn:
        expected_id = int(
            conn.execute(
                "SELECT id FROM subtitles WHERE bvid = 'BV1LOCATE001' AND start_sec = 420.0"
            ).fetchone()[0]
        )

    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)
    admin = TestClient(create_app(db_path=db_file, enable_admin=True))

    # 传入云端异库 ID（本地不存在），仍按 BV + 分P + 时间 + 原文精准算出第 3 页第 3 条
    resp = admin.get(
        "/api/v1/admin/subtitles/locate",
        params={
            "bvid": "BV1LOCATE001",
            "page": 1,
            "start_sec": 420.0,
            "end_sec": 424.0,
            "content": "假心它才飞，爱家人才对，",
            "subtitle_id": 99999999,
            "limit": 20,
            "sort": "date_desc",
        },
    )
    assert resp.status_code == 200
    located = resp.json()
    assert located["found"] is True
    assert located["subtitle_id"] == expected_id
    assert located["index_in_session"] == 42
    assert located["target_page"] == 3

    # 验证跳到 /api/v1/search 的第 3 页（offset=40）时，第 3 条确实就是目标错误行
    search_resp = admin.get(
        "/api/v1/search",
        params={"bvid": "BV1LOCATE001", "sort": "date_desc", "limit": 20, "offset": 40},
    )
    assert search_resp.status_code == 200
    page_items = search_resp.json()["items"]
    assert page_items[2]["id"] == expected_id

    missing = admin.get(
        "/api/v1/admin/subtitles/locate",
        params={"bvid": "BV1NOTEXIST9", "page": 1, "start_sec": 10.0, "content": "不存在"},
    )
    assert missing.status_code == 404

    # 校验运维台前端热点按钮与错误提示行已正确接线
    html = (PROJECT_ROOT / "backend" / "debug_console.html").read_text(encoding="utf-8")
    assert "data-hot-locate-start" in html
    assert "data-hot-locate-content" in html
    assert "async function locateHotspotSubtitle" in html
    assert "async function jumpToLocatedSubtitle" in html
    assert "/api/v1/admin/subtitles/locate" in html
    assert "feedback-located-card" in html
    assert "row.appendChild(td);" in html


def test_new_feedback_reasons_migration_and_admin_reason_filter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)

    # 模拟旧库：存在旧版 5 项 reason CHECK 约束 + 一条历史反馈记录
    with CorpusDB(db_file).session() as conn:
        sub = conn.execute(
            "SELECT bvid, page, pub_date, start_sec, end_sec, up_name, content FROM subtitles WHERE id = ?",
            (subtitle_id,),
        ).fetchone()
        assert sub is not None
        conn.execute("DROP TABLE subtitle_feedback")
        conn.execute(
            """
            CREATE TABLE subtitle_feedback (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                subtitle_id      INTEGER NOT NULL,
                search_query     TEXT    NOT NULL DEFAULT '',
                is_accurate      INTEGER NOT NULL DEFAULT 0 CHECK (is_accurate IN (0, 1)),
                reason           TEXT             CHECK (
                    reason IS NULL OR reason IN ('typo', 'timeline', 'wrong_video', 'missing_text', 'other')
                ),
                client_ip        TEXT    NOT NULL,
                status           INTEGER NOT NULL DEFAULT 0 CHECK (status IN (0, 1, 2)),
                bvid             TEXT    NOT NULL DEFAULT '',
                page             INTEGER NOT NULL DEFAULT 1,
                pub_date         TEXT    NOT NULL DEFAULT '',
                start_sec        REAL    NOT NULL DEFAULT 0.0,
                end_sec          REAL    NOT NULL DEFAULT 0.0,
                up_name          TEXT    NOT NULL DEFAULT '',
                subtitle_content TEXT    NOT NULL DEFAULT '',
                created_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
                updated_at       TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
            )
            """
        )
        conn.execute(
            """
            INSERT INTO subtitle_feedback (
                id, subtitle_id, search_query, is_accurate, reason, client_ip, status,
                bvid, page, pub_date, start_sec, end_sec, up_name, subtitle_content
            ) VALUES (42, ?, '历史错词', 0, 'wrong_video', '198.51.100.10', 0,
                      ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                subtitle_id,
                sub["bvid"],
                sub["page"],
                sub["pub_date"],
                sub["start_sec"],
                sub["end_sec"],
                sub["up_name"],
                sub["content"],
            ),
        )

    # 公网提交新增原因时，应自动无损迁移旧 CHECK 约束并保留历史记录与主键序列
    public = TestClient(create_app(db_path=db_file, enable_admin=False))
    speaker_resp = public.post(
        "/api/v1/feedback/subtitle",
        json={
            "subtitle_id": subtitle_id,
            "search_query": "声纹测试",
            "is_accurate": 0,
            "reason": "wrong_speaker",
        },
        headers={"User-Agent": _BROWSER_UA, "X-Forwarded-For": "198.51.100.11"},
    )
    assert speaker_resp.status_code == 200
    assert speaker_resp.json()["id"] > 42

    # 通过服务层用另一个 IP 再写入 wrong_scene
    svc = FeedbackService(CorpusDB(db_file))
    scene_res = svc.submit(
        subtitle_id=subtitle_id,
        search_query="场次测试",
        is_accurate=0,
        reason="wrong_scene",
        client_ip="198.51.100.12",
    )
    assert scene_res["duplicate"] is False

    admin = TestClient(create_app(db_path=db_file, enable_admin=True))
    all_res = admin.get("/api/v1/admin/feedback", params={"status": 0})
    assert all_res.status_code == 200
    all_body = all_res.json()
    assert all_body["total"] == 3
    reason_map = {item["value"]: item["label"] for item in all_body["reasons"]}
    assert reason_map["wrong_speaker"] == "发言人标错"
    assert reason_map["wrong_scene"] == "场次标签错误"
    assert reason_map["wrong_video"] == "对应回放 / 分P错误"

    # 按错误类型筛选
    by_speaker = admin.get("/api/v1/admin/feedback", params={"status": 0, "reason": "wrong_speaker"})
    assert by_speaker.status_code == 200
    assert by_speaker.json()["total"] == 1
    assert by_speaker.json()["items"][0]["reason"] == "wrong_speaker"

    by_scene = admin.get("/api/v1/admin/feedback", params={"status": 0, "reason": "wrong_scene"})
    assert by_scene.status_code == 200
    assert by_scene.json()["total"] == 1
    assert by_scene.json()["items"][0]["reason"] == "wrong_scene"

    # 历史数据保留原 id=42 和旧 key wrong_video
    by_video = admin.get("/api/v1/admin/feedback", params={"status": 0, "reason": "wrong_video"})
    assert by_video.status_code == 200
    assert by_video.json()["total"] == 1
    assert by_video.json()["items"][0]["id"] == 42

    # 非法 reason 筛选直接拒绝
    bad_filter = admin.get("/api/v1/admin/feedback", params={"reason": "not_a_reason"})
    assert bad_filter.status_code == 400

    # 热点聚合正常包含新原因并按预设顺序排列
    hot = admin.get("/api/v1/admin/feedback/hotspots").json()["items"]
    assert len(hot) == 1
    assert hot[0]["reasons"] == ["wrong_speaker", "wrong_scene", "wrong_video"]

    # 前端与管理台文案接线校验
    script = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert '"wrong_speaker"' in script and "发言人标错" in script
    assert '"wrong_scene"' in script and "场次标签错误" in script
    assert "对应回放 / 分P错误" in script
    assert "对应影片 / 集数错误" not in script

    html = (PROJECT_ROOT / "backend" / "debug_console.html").read_text(encoding="utf-8")
    assert 'id="feedbackReasonFilter"' in html
    assert "wrong_speaker: '发言人标错'" in html
    assert "wrong_scene: '场次标签错误'" in html
    assert "对应回放 / 分P错误" in html
    assert "对应影片 / 集数错误" not in html


def test_cloud_feedback_bridge_forwards_reason_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    commands: list[str] = []

    class FakeClient:
        def close(self) -> None:
            pass

    monkeypatch.setattr(cloud_ops, "_open_ssh_client", lambda *a, **kw: FakeClient())

    def fake_exec(client, cmd, *, timeout=300):
        commands.append(cmd)
        return 0, json.dumps({"total": 0, "items": [], "counts": {}}), ""

    monkeypatch.setattr(cloud_ops, "_exec_remote", fake_exec)
    conf = {"cloud_host": "root@example.test", "cloud_app_dir": "/opt/zhijiang"}
    cloud_ops.fetch_cloud_feedback_list(
        conf,
        status=0,
        is_accurate=0,
        reason="wrong_speaker",
        limit=50,
        offset=0,
    )
    assert "reason='wrong_speaker'" in commands[-1]


def test_no_result_search_feedback_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    db_file, subtitle_id = _seed_db(tmp_path)
    config_path = tmp_path / "feedback.json"
    _write_config(config_path, enabled=True)
    _configure(monkeypatch, config_path)
    monkeypatch.setenv("ZJ_FEEDBACK_TRUSTED_PROXY_CIDRS", "127.0.0.1/32")

    pub = TestClient(create_app(db_path=db_file, enable_admin=False), client=("127.0.0.1", 50000))
    admin = TestClient(create_app(db_path=db_file, enable_admin=True), client=("127.0.0.1", 50000))

    # 1. 空搜索词直接 422；普通字幕反馈接口拒绝 no_result 原因
    assert pub.post(
        "/api/v1/feedback/no-result",
        json={"search_query": "   "},
        headers={"User-Agent": _BROWSER_UA},
    ).status_code == 422
    assert pub.post(
        "/api/v1/feedback/subtitle",
        json={"subtitle_id": subtitle_id, "is_accurate": 0, "reason": "no_result"},
        headers={"User-Agent": _BROWSER_UA},
    ).status_code == 422

    # 2. 正常提交无结果反馈（带直播间与模糊扩展上下文）
    r1 = pub.post(
        "/api/v1/feedback/no-result",
        json={
            "search_query": "心选色",
            "up_name": "心宜,思诺",
            "speaker": "思诺",
            "fuzzy": True,
        },
        headers={"User-Agent": _BROWSER_UA, "X-Forwarded-For": "203.0.113.10"},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["ok"] is True
    assert d1["duplicate"] is False
    assert "筛查并修正" in d1["message"]

    # 同 IP 24h 内重复提交同一词去重，但提交不同词允许落库
    r1_dup = pub.post(
        "/api/v1/feedback/no-result",
        json={"search_query": "心选色", "up_name": "心宜", "fuzzy": True},
        headers={"User-Agent": _BROWSER_UA, "X-Forwarded-For": "203.0.113.10"},
    )
    assert r1_dup.status_code == 200
    assert r1_dup.json()["duplicate"] is True
    assert r1_dup.json()["id"] == d1["id"]

    r2 = pub.post(
        "/api/v1/feedback/no-result",
        json={"search_query": "特务J", "up_name": "心宜", "fuzzy": False},
        headers={"User-Agent": _BROWSER_UA, "X-Forwarded-For": "203.0.113.10"},
    )
    assert r2.status_code == 200
    assert r2.json()["duplicate"] is False

    # 不同 IP 再次反馈“心选色”会在热点榜按词聚合
    r3 = pub.post(
        "/api/v1/feedback/no-result",
        json={"search_query": "心选色", "fuzzy": True},
        headers={"User-Agent": _BROWSER_UA, "X-Forwarded-For": "203.0.113.11"},
    )
    assert r3.status_code == 200
    assert r3.json()["duplicate"] is False

    # 关闭总开关时返回 403
    _write_config(config_path, enabled=False)
    assert pub.post(
        "/api/v1/feedback/no-result",
        json={"search_query": "某台词"},
        headers={"User-Agent": _BROWSER_UA},
    ).status_code == 403
    _write_config(config_path, enabled=True)

    # 3. 后台反馈列表可按 reason=no_result 精确筛选，且包含 counts.no_result
    lst = admin.get("/api/v1/admin/feedback", params={"status": 0, "reason": "no_result"})
    assert lst.status_code == 200
    payload = lst.json()
    assert payload["total"] == 3
    assert payload["counts"]["no_result"] == 3
    queries = [it["search_query"] for it in payload["items"]]
    assert queries.count("心选色") == 2
    assert "特务J" in queries
    assert any("直播间：心宜" in it["subtitle_content"] for it in payload["items"])

    # 4. 热点榜按无结果搜索词独立聚合
    hot = admin.get("/api/v1/admin/feedback/hotspots").json()["items"]
    by_q = {it["latest_search_query"]: it for it in hot if int(it["subtitle_id"]) == 0}
    assert by_q["心选色"]["inaccurate_count"] == 2
    assert by_q["心选色"]["reporter_count"] == 2
    assert by_q["特务J"]["inaccurate_count"] == 1

    # 5. 前端与后台模板接线校验
    app_js = (PROJECT_ROOT / "frontend" / "app.js").read_text(encoding="utf-8")
    assert "/api/v1/feedback/no-result" in app_js
    assert "如果你确信这句话说过但无匹配结果" in app_js
    console_html = (PROJECT_ROOT / "backend" / "debug_console.html").read_text(encoding="utf-8")
    assert 'value="no_result"' in console_html
    assert "data-feedback-try-query" in console_html



