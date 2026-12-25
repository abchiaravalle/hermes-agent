"""Empty summary from a config-defined aux model retries on the main model."""
from types import SimpleNamespace
from unittest.mock import patch

from agent.context_compressor import ContextCompressor

MSGS = [
    {"role": "user", "content": "rename a.txt to b.txt"},
    {"role": "assistant", "content": "done"},
    {"role": "user", "content": "now c.txt"},
    {"role": "assistant", "content": "done too"},
]


def _resp(text, finish="stop"):
    return SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=text), finish_reason=finish)])


def _run(side_effect, aux=("anthropic", "aux-model")):
    with patch("agent.context_compressor.get_model_context_length", return_value=100000):
        c = ContextCompressor(model="main-model", provider="custom:max", quiet_mode=True)

    def resolve(task=None, provider=None, model=None, *a, **k):
        return (provider or aux[0], model or aux[1], None, None, None)

    with patch("agent.auxiliary_client._resolve_task_provider_model", side_effect=resolve), \
         patch("agent.context_compressor.call_llm", side_effect=side_effect) as call:
        return c, c._generate_summary(MSGS), call


def test_empty_config_aux_retries_on_main_model():
    c, result, call = _run([_resp("", "content_filter"), _resp("main summary body")])
    assert "main summary body" in result
    assert call.call_count == 2
    assert "provider" not in call.call_args_list[0].kwargs
    assert call.call_args_list[1].kwargs["provider"] == "custom:max"
    assert call.call_args_list[1].kwargs["model"] == "main-model"


def test_both_empty_stops_after_one_retry_and_names_failing_model():
    c, result, call = _run([_resp("", "content_filter"), _resp("", "length")])
    assert result is None
    assert call.call_count == 2
    assert "model=main-model" in c._last_summary_error
    assert "finish_reason=length" in c._last_summary_error


def test_no_retry_when_aux_is_main_model():
    c, result, call = _run([_resp("")], aux=("custom:max", "main-model"))
    assert result is None
    assert call.call_count == 1
