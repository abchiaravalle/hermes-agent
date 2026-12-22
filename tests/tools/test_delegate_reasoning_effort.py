"""Per-task reasoning_effort on delegate_task: raises a child, never lowers it."""

from unittest.mock import MagicMock, patch

import pytest

from tools import delegate_tool as dt

HIGH = {"enabled": True, "effort": "high"}


@pytest.mark.parametrize(
    "inherited,requested,expected",
    [
        (HIGH, None, "high"),
        (HIGH, "xhigh", "xhigh"),
        (HIGH, "MAX", "max"),
        ({"enabled": True, "effort": "max"}, "xhigh", "max"),
        (HIGH, "low", "high"),
        (HIGH, "banana", "high"),
        (None, "xhigh", "xhigh"),
    ],
)
def test_raise_only(inherited, requested, expected):
    assert dt._raise_child_reasoning(inherited, requested)["effort"] == expected


def test_schema_offers_only_higher_levels():
    props = dt._build_dynamic_schema_overrides()["parameters"]["properties"]
    assert props["reasoning_effort"]["enum"] == ["xhigh", "max"]
    task_props = props["tasks"]["items"]["properties"]
    assert task_props["reasoning_effort"]["enum"] == ["xhigh", "max"]


def _spawned_efforts(**call):
    seen = []

    def fake_build(**kwargs):
        seen.append(kwargs.get("reasoning_effort"))
        raise ValueError("stop before running a real child")

    parent = MagicMock()
    parent._delegate_depth = 0
    creds = dict.fromkeys(("model", "provider", "base_url", "api_key", "api_mode"))
    with patch.object(dt, "_build_child_preserving_parent_tools", fake_build), patch.object(
        dt, "_resolve_delegation_credentials", return_value=creds
    ):
        dt.delegate_task(parent_agent=parent, **call)
    return seen


def test_top_level_effort_reaches_child():
    assert _spawned_efforts(goal="Audit the module", reasoning_effort="xhigh") == ["xhigh"]


def test_per_task_effort_beats_top_level():
    tasks = [
        {"goal": "Audit the parser module for bugs", "reasoning_effort": "max"},
        {"goal": "List every public function in utils"},
    ]
    assert _spawned_efforts(tasks=tasks, reasoning_effort="xhigh") == ["max"]


def test_agent_dispatch_forwards_effort():
    from run_agent import AIAgent

    agent = MagicMock()
    agent._delegate_depth = 0
    with patch("tools.delegate_tool.delegate_task", return_value="{}") as spawn:
        AIAgent._dispatch_delegate_task(agent, {"goal": "x", "reasoning_effort": "xhigh"})
    assert spawn.call_args.kwargs["reasoning_effort"] == "xhigh"
