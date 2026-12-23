"""One post in a Slack Connect channel must produce exactly one turn.

``event["team"]`` is the sender's workspace there, and the ``message`` and
``app_mention`` copies of a post do not both carry it.
"""

import itertools

import pytest
from unittest.mock import AsyncMock, MagicMock

from tests.gateway.test_slack import SlackAdapter, PlatformConfig

HOME, GUEST = "T_HOME", "T_GUEST"
BODY = {"team_id": HOME, "authorizations": [{"team_id": HOME}]}


def _adapter(teams=(HOME,)):
    a = SlackAdapter(PlatformConfig(enabled=True, token="x"))
    a._app = MagicMock()
    a._app.client = AsyncMock()
    a._bot_user_id = "U_BOT"
    a._team_clients = {t: AsyncMock() for t in teams}
    a._team_bot_user_ids = {t: "U_BOT" for t in teams}
    a._running = True
    a._resolve_user_name = AsyncMock(return_value="guest")
    a._fetch_thread_context = AsyncMock(return_value="")
    a._fetch_thread_parent_text = AsyncMock(return_value="")
    a.handle_message = AsyncMock()
    return a


def _post(kind, team, ts="100.1", text="<@U_BOT> make a page"):
    e = {"type": kind, "user": "U_GUEST", "client_msg_id": "c1", "text": text,
         "channel": "C1", "channel_type": "group", "ts": ts}
    if team:
        e["team"] = team
    return e


@pytest.mark.asyncio
@pytest.mark.parametrize("teams", list(itertools.permutations([GUEST, HOME, None], 2)))
async def test_message_and_app_mention_copies_make_one_turn(teams):
    a = _adapter()
    await a._handle_slack_message(_post("message", teams[0]), BODY)
    await a._handle_slack_message(_post("app_mention", teams[1]), BODY)
    assert a.handle_message.await_count == 1
    assert a._channel_team == {"C1": HOME}


@pytest.mark.asyncio
@pytest.mark.parametrize("outer", [HOME, GUEST])
async def test_sender_workspace_in_outer_payload(outer):
    a = _adapter()
    body = {"team_id": outer, "authorizations": [{"team_id": HOME}]}
    await a._handle_slack_message(_post("message", GUEST), body)
    await a._handle_slack_message(_post("app_mention", HOME), BODY)
    assert a.handle_message.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("edit_first", [True, False])
async def test_mention_added_by_edit_makes_one_turn(edit_first):
    a = _adapter()
    edit = {"type": "message", "subtype": "message_changed", "channel": "C1", "channel_type": "group",
            "ts": "100.5", "event_ts": "100.5",
            "message": {**_post("message", GUEST), "edited": {"user": "U_GUEST", "ts": "100.4"}}}
    events = [edit, _post("app_mention", HOME)]
    for e in events if edit_first else reversed(events):
        await a._handle_slack_message(e, BODY)
    assert a.handle_message.await_count == 1


@pytest.mark.asyncio
async def test_two_installed_workspaces_stay_separate():
    a = _adapter((HOME, GUEST))
    for team in (HOME, GUEST):
        await a._handle_slack_message(
            _post("message", team), {"team_id": team, "authorizations": [{"team_id": team}]})
    assert a.handle_message.await_count == 2


@pytest.mark.asyncio
async def test_different_posts_both_run():
    a = _adapter()
    await a._handle_slack_message(_post("message", GUEST), BODY)
    await a._handle_slack_message(_post("message", GUEST, ts="200.1"), BODY)
    assert a.handle_message.await_count == 2
