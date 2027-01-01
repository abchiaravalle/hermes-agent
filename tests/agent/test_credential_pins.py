"""A conversation pinned to one credential uses only that credential."""

import contextvars
import json

import pytest
import yaml

PINNED_THREAD = "111222333"


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat01-env-other")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("CLAUDE_CODE_OAUTH_TOKEN", raising=False)
    monkeypatch.setattr("agent.anthropic_adapter.read_claude_code_credentials", lambda: None)
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [
        {"id": f"id-{n}", "label": n, "auth_type": "oauth", "priority": i, "source": "manual",
         "access_token": f"sk-ant-oat01-{n}", "base_url": "https://api.anthropic.com"}
        for i, n in enumerate(("main", "spare", "approved"))]}}))
    _pin(home, "approved")
    return home


def _pin(home, label):
    (home / "config.yaml").write_text(yaml.safe_dump({
        "model": {"provider": "anthropic", "default": "claude-opus-5-6"},
        "credential_pins": {"anthropic": {int(PINNED_THREAD): label}}}))


def _in(fn, **ids):
    """Run fn in a fresh context with the given session variables."""
    from gateway.session_context import _VAR_MAP, set_session_vars

    def run():
        set_session_vars(platform="discord")
        for name, value in ids.items():
            _VAR_MAP[name].set(value)
        return fn()
    return contextvars.copy_context().run(run)


def _resolve():
    from hermes_cli.runtime_provider import resolve_runtime_provider
    return resolve_runtime_provider(requested="anthropic")["api_key"]


@pytest.mark.parametrize("name", [
    "HERMES_SESSION_THREAD_ID", "HERMES_SESSION_CHAT_ID",
    "HERMES_CRON_AUTO_DELIVER_THREAD_ID", "HERMES_CRON_AUTO_DELIVER_CHAT_ID"])
def test_pinned_chat_and_cron_use_only_the_pinned_credential(home, name):
    from agent.anthropic_adapter import resolve_anthropic_token
    assert _in(_resolve, **{name: PINNED_THREAD}) == "sk-ant-oat01-approved"
    assert _in(resolve_anthropic_token, **{name: PINNED_THREAD}) == "sk-ant-oat01-approved"


def test_other_threads_keep_normal_selection(home):
    assert _in(_resolve, HERMES_SESSION_THREAD_ID="999") != "sk-ant-oat01-approved"


def test_subprocess_env_does_not_pin(home, monkeypatch):
    from agent.credential_pool import load_pool
    monkeypatch.setenv("HERMES_SESSION_THREAD_ID", PINNED_THREAD)
    labels = contextvars.Context().run(lambda: {e.label for e in load_pool("anthropic").entries()})
    assert {"main", "spare", "approved"} <= labels


def test_rate_limited_pin_never_rotates_and_keeps_other_accounts_on_disk(home):
    from agent.anthropic_adapter import resolve_anthropic_token
    from agent.credential_pool import load_pool

    def run():
        pool = load_pool("anthropic")
        entry = pool.select()
        rotated = pool.mark_exhausted_and_rotate(status_code=429, credential_id=entry.id,
                                                 api_key_hint=entry.runtime_api_key)
        return rotated, resolve_anthropic_token()
    assert _in(run, HERMES_SESSION_THREAD_ID=PINNED_THREAD) == (None, None)
    with pytest.raises(Exception):
        _in(_resolve, HERMES_SESSION_THREAD_ID=PINNED_THREAD)
    on_disk = json.loads((home / "auth.json").read_text())["credential_pool"]["anthropic"]
    assert {"main", "spare", "approved"} <= {e["label"] for e in on_disk}


def test_unknown_label_fails_closed(home):
    from agent.anthropic_adapter import resolve_anthropic_token
    _pin(home, "typo")
    assert _in(resolve_anthropic_token, HERMES_SESSION_THREAD_ID=PINNED_THREAD) is None
    with pytest.raises(Exception):
        _in(_resolve, HERMES_SESSION_THREAD_ID=PINNED_THREAD)
