"""Tests for process_manager lifecycle logic: failure cooldown and
download-aware startup timeout.

These exercise the pure decision helpers plus ensure_model/_switch_model
behavior, without spawning real MLX subprocesses.
"""

import importlib
import time

import pytest
from fastapi import HTTPException


@pytest.fixture()
def pm(tmp_config, log_dir):
    """Reload config + process_manager against the temp config, fresh state."""
    import mlx_serve.config

    importlib.reload(mlx_serve.config)
    import mlx_serve.events as events

    events.configure(log_dir)

    import mlx_serve.process_manager as process_manager

    importlib.reload(process_manager)
    return process_manager


# ---------------------------------------------------------------------------
# Bug 2 — failure cooldown / circuit breaker
# ---------------------------------------------------------------------------


def test_failure_cooldown_blocks_recent_failure(pm):
    pm._record_failure("test-text-model", "startup_timeout")
    assert pm._failure_cooldown_remaining("test-text-model") > 0


def test_failure_cooldown_expires_after_window(pm):
    pm._record_failure("test-text-model", "startup_timeout")
    # Pretend the failure happened a full cooldown ago.
    pm._last_failure_at = time.monotonic() - (pm.config.FAILURE_COOLDOWN + 1)
    assert pm._failure_cooldown_remaining("test-text-model") == 0


def test_failure_cooldown_only_affects_failed_model(pm):
    pm._record_failure("test-text-model", "startup_timeout")
    assert pm._failure_cooldown_remaining("test-vision-model") == 0


def test_clear_failure_resets_cooldown(pm):
    pm._record_failure("test-text-model", "startup_timeout")
    pm._clear_failure()
    assert pm._failure_cooldown_remaining("test-text-model") == 0


@pytest.mark.asyncio
async def test_ensure_model_short_circuits_during_cooldown(pm, monkeypatch):
    """A request for a recently-failed model returns 503 immediately and
    does NOT spawn another subprocess (the infinite-respawn bug)."""
    spawned = False

    async def fake_switch(model_name):
        nonlocal spawned
        spawned = True

    monkeypatch.setattr(pm, "_switch_model", fake_switch)
    pm._record_failure("test-text-model", "startup_timeout")

    with pytest.raises(HTTPException) as exc:
        await pm.ensure_model("test-text-model")

    assert exc.value.status_code == 503
    assert spawned is False


# ---------------------------------------------------------------------------
# Bug 1 — download-aware readiness timeout + downloading state/event
# ---------------------------------------------------------------------------


def test_readiness_timeout_uses_download_timeout_when_not_cached(pm, monkeypatch):
    monkeypatch.setattr(pm, "_is_model_cached", lambda cfg: False)
    cfg = pm.config.MODELS["test-text-model"]
    assert pm._readiness_timeout(cfg) == pm.config.DOWNLOAD_TIMEOUT


def test_readiness_timeout_uses_startup_timeout_when_cached(pm, monkeypatch):
    monkeypatch.setattr(pm, "_is_model_cached", lambda cfg: True)
    cfg = pm.config.MODELS["test-text-model"]
    assert pm._readiness_timeout(cfg) == pm.config.STARTUP_TIMEOUT


def test_diagnose_failure_reports_actual_timeout(pm):
    """On a startup/download timeout, the reported timeout_seconds reflects the
    deadline actually used, not the bare STARTUP_TIMEOUT."""

    class StillRunning:
        returncode = None

        def poll(self):
            return None  # process alive -> this is a timeout, not a crash

    pm._process = StillRunning()
    detail = pm._diagnose_failure(timeout_seconds=pm.config.DOWNLOAD_TIMEOUT)
    assert detail["reason"] == "startup_timeout"
    assert detail["timeout_seconds"] == pm.config.DOWNLOAD_TIMEOUT


@pytest.mark.asyncio
async def test_switch_emits_downloading_event_when_not_cached(pm, monkeypatch):
    """When a model isn't cached, the switch enters DOWNLOADING and emits a
    model.downloading event so the hang is visible to the user."""
    import mlx_serve.events as events

    monkeypatch.setattr(pm, "_is_model_cached", lambda cfg: False)

    class FakeProc:
        pid = 4321

        def poll(self):
            return None

    monkeypatch.setattr(pm.subprocess, "Popen", lambda *a, **k: FakeProc())
    # Don't run the real health loop (would poll a nonexistent server).
    monkeypatch.setattr(pm.asyncio, "create_task", lambda coro: coro.close())

    await pm._switch_model("test-text-model")

    downloading = events.get_events(event_type="model.downloading")
    assert any(e["model"] == "test-text-model" for e in downloading)
    assert pm._state == pm.ModelState.DOWNLOADING


def test_build_command_uses_max_kv_size_for_vision(pm, monkeypatch, tmp_path):
    """Vision models get mlx_vlm's --max-kv-size, never --max-kv-cache-size."""
    exe = tmp_path / "mlx_vlm.server"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(pm, "_MLX_VLM_SERVER", exe)

    cfg = pm.config.ModelConfig(
        name="vision-model", type="vision", hf_path="/models/vision", max_kv_cache_size=4096
    )
    cmd = pm._build_command(cfg)

    assert cmd[cmd.index("--max-kv-size") + 1] == "4096"
    assert "--max-kv-cache-size" not in cmd


def test_build_command_ignores_kv_cap_for_text(pm, monkeypatch, tmp_path, caplog):
    """mlx_lm.server has no token-based KV cap, so the flag must be omitted."""
    import logging

    caplog.set_level(logging.WARNING)
    exe = tmp_path / "mlx_lm.server"
    exe.write_text("#!/bin/sh\n")
    monkeypatch.setattr(pm, "_MLX_LM_SERVER", exe)

    cfg = pm.config.ModelConfig(
        name="text-model", type="text", hf_path="/models/text", max_kv_cache_size=4096
    )
    cmd = pm._build_command(cfg)

    assert "--max-kv-size" not in cmd
    assert "--max-kv-cache-size" not in cmd
    assert "max_kv_cache_size is ignored" in caplog.text


# ---------------------------------------------------------------------------
# Readiness gate — /health 200 is not enough while mlx_vlm is preloading
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, {"status": "ok"}, "ready"),  # mlx_lm / older mlx_vlm: no readiness fields
        (200, {"model_ready": True, "preload_in_progress": False}, "ready"),
        (200, {"model_ready": False, "preload_in_progress": True}, "loading"),
        (200, {"model_ready": False, "preload_in_progress": False}, "loading"),
        (
            200,
            {
                "model_ready": False,
                "preload_in_progress": False,
                "preload_failures": {"default": {"error": "boom"}},
            },
            "failed",
        ),
        (503, {"model_ready": True}, "loading"),
    ],
)
def test_health_status(pm, status, body, expected):
    import httpx

    assert pm._health_status(httpx.Response(status, json=body)) == expected


def test_health_status_non_json_200_is_ready(pm):
    import httpx

    assert pm._health_status(httpx.Response(200, text="OK")) == "ready"


# ---------------------------------------------------------------------------
# Worker exit after READY — reap instead of serving 500 forever
# ---------------------------------------------------------------------------


class _ExitedProc:
    """A Popen stand-in for a worker that has already exited."""

    pid = 4242

    def __init__(self, code=-9):
        self.returncode = code

    def poll(self):
        return self.returncode


def _make_ready(pm, model="test-text-model", proc=None):
    pm._active_model = model
    pm._state = pm.ModelState.READY
    pm._process = proc or _ExitedProc()


def test_get_status_reaps_exited_worker(pm):
    _make_ready(pm)
    status = pm.get_status()
    assert status["state"] == "idle"
    assert status["pid"] is None
    assert status["active_model"] is None


def test_reap_leaves_live_worker_alone(pm):
    class Live:
        pid = 1

        def poll(self):
            return None

    _make_ready(pm, proc=Live())
    assert pm._reap_exited_worker() is False
    assert pm._state == pm.ModelState.READY


@pytest.mark.asyncio
async def test_ensure_model_reloads_after_worker_exit(pm, monkeypatch):
    """A worker that died after READY must be reloaded on the next request, not proxied to."""
    _make_ready(pm)
    switched = []

    async def fake_switch(model_name):
        switched.append(model_name)
        pm._active_model = model_name
        pm._state = pm.ModelState.READY
        pm._process = None

    monkeypatch.setattr(pm, "_switch_model", fake_switch)
    cold = await pm.ensure_model("test-text-model")
    assert switched == ["test-text-model"]
    assert cold is True
    # No failure cooldown: the crash is not a load failure.
    assert pm._failure_cooldown_remaining("test-text-model") == 0
