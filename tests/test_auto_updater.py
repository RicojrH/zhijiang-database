"""自动更新与 vLLM 按需启停助手核心逻辑单元测试."""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts.auto_updater.config import (
    SingleInstanceLock,
    UpdaterConfig,
    load_updater_config,
    save_updater_config,
)
from scripts.auto_updater.pipeline import UpdatePipeline
from scripts.auto_updater.probe import PendingSummary
from scripts.auto_updater.scheduler import UpdaterController
from scripts.auto_updater.tray_icon import STATE_COLORS, render_tray_image
from scripts.auto_updater.vllm_manager import VllmManager


def test_config_roundtrip_and_pause_persistence(tmp_path: Path) -> None:
    cfg_path = tmp_path / "cfg.json"
    cfg = UpdaterConfig(paused=True, interval_minutes=45, terminate_wsl_after_vllm=True)
    save_updater_config(cfg, cfg_path)

    loaded = load_updater_config(cfg_path)
    assert loaded.paused is True
    assert loaded.interval_minutes == 45
    assert loaded.terminate_wsl_after_vllm is True

    # 越界值应自动钳制
    clamped = UpdaterConfig(interval_minutes=1, startup_delay_seconds=-10, vllm_port=99999).normalized()
    assert clamped.interval_minutes == 5
    assert clamped.startup_delay_seconds == 0
    assert clamped.vllm_port == 65535


def test_single_instance_lock_prevents_duplicates() -> None:
    name = "Local\\ZhijiangTestUniqueMutex_998123"
    lock1 = SingleInstanceLock(name)
    lock2 = SingleInstanceLock(name)
    assert lock1.acquire() is True
    try:
        assert lock2.acquire() is False
    finally:
        lock1.release()
    assert lock2.acquire() is True
    lock2.release()


def test_tray_icon_renders_all_states() -> None:
    for st in STATE_COLORS:
        img = render_tray_image(st, size=64)
        assert img.size == (64, 64)
        assert img.mode == "RGBA"


def test_pipeline_skips_vllm_when_no_pending_asr() -> None:
    vllm = MagicMock(spec=VllmManager)
    pipeline = UpdatePipeline(vllm)
    cfg = UpdaterConfig(enable_cloud_sync=False, enable_voiceprint=False)
    logs: list[str] = []

    same_stats = PendingSummary(
        pending_asr=0, pending_fuse=0, pending_voiceprint=0,
        subtitles_total=1000, video_parts_ok=10, date_max="2026-12-28",
    )
    with patch("scripts.auto_updater.pipeline.probe_local_pending", return_value=same_stats), \
         patch.object(pipeline, "_run_cmd", return_value=0) as mock_cmd:
        res = pipeline.run(cfg, logs.append, lambda _s, _t: None, threading.Event())

    assert res.ok is True
    assert res.used_vllm is False
    assert res.updated is False
    vllm.ensure_started.assert_not_called()
    vllm.stop.assert_not_called()
    assert mock_cmd.call_count == 2  # ingest-up + check-official-subtitles


def test_pipeline_starts_and_stops_vllm_when_pending_and_even_on_error() -> None:
    vllm = MagicMock(spec=VllmManager)
    vllm.ensure_started.return_value = (True, True)
    pipeline = UpdatePipeline(vllm)
    cfg = UpdaterConfig(
        enable_cloud_sync=False,
        enable_voiceprint=False,
        terminate_wsl_after_vllm=True,
    )
    logs: list[str] = []

    before = PendingSummary(0, 0, 0, 1000, 10, "2026-12-28")
    mid = PendingSummary(2, 1, 0, 1000, 10, "2026-12-28")
    after = PendingSummary(0, 0, 0, 1250, 12, "2026-12-29")

    def _fake_cmd(cmd, _log, _cancel):
        if "official_fuse" in cmd:
            return 1  # 模拟融合步骤失败
        return 0

    with patch("scripts.auto_updater.pipeline.probe_local_pending", side_effect=[before, mid, after, after]), \
         patch.object(pipeline, "_run_cmd", side_effect=_fake_cmd):
        res = pipeline.run(cfg, logs.append, lambda _s, _t: None, threading.Event())

    assert res.used_vllm is True
    assert res.delta_parts == 2
    assert res.delta_subs == 250
    vllm.ensure_started.assert_called_once()
    vllm.stop.assert_called_once()
    _, kwargs = vllm.stop.call_args
    assert kwargs["terminate_wsl"] is True


def test_pipeline_preserves_manually_started_vllm() -> None:
    vllm = MagicMock(spec=VllmManager)
    vllm.ensure_started.return_value = (True, False)  # 已由用户提前手动启动
    pipeline = UpdatePipeline(vllm)
    cfg = UpdaterConfig(enable_cloud_sync=False, enable_voiceprint=False)

    mid = PendingSummary(1, 0, 0, 1000, 10, "2026-12-28")
    with patch("scripts.auto_updater.pipeline.probe_local_pending", return_value=mid), \
         patch.object(pipeline, "_run_cmd", return_value=0):
        res = pipeline.run(cfg, lambda _m: None, lambda _s, _t: None, threading.Event())

    assert res.used_vllm is True
    vllm.ensure_started.assert_called_once()
    vllm.stop.assert_not_called()


def test_controller_pause_and_resume(tmp_path: Path) -> None:
    cfg_path = tmp_path / "updater.json"
    cfg = UpdaterConfig(paused=False, interval_minutes=60, startup_delay_seconds=120)
    with patch("scripts.auto_updater.scheduler.save_updater_config") as mock_save, \
         patch("scripts.auto_updater.scheduler.save_runtime_state"):
        ctrl = UpdaterController(cfg)
        ctrl.set_paused(True)
        snap = ctrl.get_snapshot()
        assert snap["paused"] is True
        assert snap["state"] == "paused"
        assert snap["next_check_ts"] is None

        ctrl.set_paused(False)
        snap2 = ctrl.get_snapshot()
        assert snap2["paused"] is False
        assert snap2["state"] == "idle"
        assert snap2["next_check_ts"] is not None
        assert mock_save.call_count == 2
