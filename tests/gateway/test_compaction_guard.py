import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.gateway.test_compress_command import _make_runner, _make_history, _make_event


def test_hygiene_threshold_per_model():
    from gateway.run import _hygiene_model_threshold
    cfg = {"compression": {"model_thresholds": {"local-27b": 0.75}}}
    assert _hygiene_model_threshold("local-27b", cfg) == 0.75
    assert _hygiene_model_threshold("other", cfg) == 0.85
    assert _hygiene_model_threshold("other", {}) == 0.85


@pytest.mark.asyncio
async def test_two_manual_calls_and_auto_share_guard():
    runner = _make_runner(_make_history())
    entered, release = asyncio.Event(), asyncio.Event()
    async def work(event):
        entered.set()
        await release.wait()
        return "done"
    runner._handle_compress_command_inner = AsyncMock(side_effect=work)
    event = _make_event()
    key = runner._session_key_for_source(event.source)
    first = asyncio.create_task(runner._handle_compress_command(event))
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert await runner._session_has_compression_in_flight(key)
        assert not await runner._session_has_compression_in_flight("other")
        assert "already" in await asyncio.wait_for(runner._handle_compress_command(event), 2)
        assert runner._handle_compress_command_inner.await_count == 1
    finally:
        release.set()
        await first
    assert not await runner._session_has_compression_in_flight(key)


@pytest.mark.asyncio
async def test_aborted_manual_summary_never_says_success_or_rewrites():
    history = _make_history()
    runner = _make_runner(history)
    agent = MagicMock(session_id="sess-1", _cached_system_prompt="", tools=None,
                      _compression_skipped_due_to_lock=False, _last_compaction_in_place=False)
    agent.context_compressor._last_compress_aborted = True
    agent.context_compressor._last_summary_error = "timed out"
    agent._compress_context.return_value = (history, "")
    with (patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key":"example"}),
          patch("gateway.run._resolve_gateway_model", return_value="local-27b"),
          patch("run_agent.AIAgent", return_value=agent)):
        reply = await runner._handle_compress_command(_make_event())
    assert "no summary saved" in reply.lower()
    assert "timed out" in reply and "Compressed:" not in reply
    runner.session_store.rewrite_transcript.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("manual_running", [False, True])
async def test_auto_compaction_never_drops_the_turn(monkeypatch, tmp_path, manual_running):
    """Sub-85% model: a crash, or a /compress already running, still runs the turn."""
    import sys
    import types
    from datetime import datetime
    from types import SimpleNamespace

    import gateway.run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.platforms.base import MessageEvent
    from gateway.session import SessionEntry, SessionSource
    from tests.gateway.test_session_hygiene import HygieneCaptureAdapter, _make_history as big

    attempts = []

    class BrokenAgent:
        def __init__(self, **kwargs):
            attempts.append(1)
            raise RuntimeError("summary setup failed")

    fake = types.ModuleType("run_agent")
    fake.AIAgent = BrokenAgent
    monkeypatch.setitem(sys.modules, "run_agent", fake)
    (tmp_path / "config.yaml").write_text(
        "model: local-27b\ncompression:\n  enabled: true\n"
        "  model_thresholds:\n    local-27b: 0.75\n")
    key = "agent:main:telegram:dm:12345"
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config = GatewayConfig(
        platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")})
    runner.adapters = {Platform.TELEGRAM: HygieneCaptureAdapter()}
    runner._voice_mode = {}
    runner.hooks = SimpleNamespace(emit=AsyncMock(), loaded_hooks=False)
    runner.session_store = MagicMock()
    runner.session_store.get_or_create_session.return_value = SessionEntry(
        session_key=key, session_id="s1", created_at=datetime.now(),
        updated_at=datetime.now(), platform=Platform.TELEGRAM, chat_type="dm")
    runner.session_store.load_transcript.return_value = big(6, content_size=400)
    runner.session_store.has_any_sessions.return_value = True
    runner._running_agents, runner._pending_messages, runner._pending_approvals = {}, {}, {}
    runner._session_db = None
    runner._is_user_authorized = lambda _s: True
    runner._set_session_env = lambda _c: None
    runner._run_agent = AsyncMock(return_value={
        "final_response": "ok", "messages": [], "tools": [],
        "history_offset": 0, "last_prompt_tokens": 0})
    monkeypatch.setattr(gateway_run, "_hermes_home", tmp_path)
    monkeypatch.setattr(gateway_run, "_resolve_runtime_agent_kwargs", lambda: {"api_key": "x"})
    monkeypatch.setattr("agent.model_metadata.get_model_context_length", lambda *a, **k: 100)
    if manual_running:
        runner._compressing_keys = {key}

    event = MessageEvent(text="hi", message_id="1", source=SessionSource(
        platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm", user_id="12345"))
    assert await runner._handle_message(event) == "ok"
    assert runner._run_agent.await_count == 1
    assert len(attempts) == (0 if manual_running else 1)
    # The automatic path releases only a slot it claimed itself.
    assert (key in getattr(runner, "_compressing_keys", set())) is manual_running
