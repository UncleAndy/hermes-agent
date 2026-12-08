"""A compaction's phases must reach a local viewer as an execution event, and a chat route not.

``agent/conversation_compression._announce_compression_start`` is where the compression engine says
it is starting: it prints the status line every surface has always shown and, through
``agent.compaction_callback``, reports the phase as a fact. The gateway binds that callback per turn
(``TurnRunner._wire_turn_agent_callbacks`` -> ``ctx._compaction_callback_sync``), which publishes
``compaction.update`` for a local viewer — and only there: a messaging route is told by the status
line, and its compaction chatter is a config choice (``compression.progress_notices``).

These tests drive the real engine function against the real gateway callback, so the join that broke
a whole release (a callback read off a context that never carried it) is covered end to end, not
just at either end.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from agent.conversation_compression import (
    COMPACTION_DONE_STATUS,
    COMPACTION_STATUS,
    _announce_compression_start,
    _emit_compaction_done,
)
from gateway.config import Platform
from gateway.run_turn_runner import TurnRunner


def _turn(platform, published):
    """A TurnRunner whose only live parts are the context, the approval owner and the publish sink."""
    turn = object.__new__(TurnRunner)
    turn._ctx = SimpleNamespace(
        source=SimpleNamespace(platform=platform, chat_id="chat", user_id="u"), session_id="s",
    )
    turn._runner = SimpleNamespace(config=None)
    turn._approval_owner = (SimpleNamespace(sessions={"s": SimpleNamespace()}), "s", 1)
    turn._publish_execution = lambda kind, payload: published.append((kind, payload)) or True
    return turn


class _Agent:
    """An agent with no LLM behind it: the two callbacks the engine reaches for are the real ones."""

    session_id = "s"
    model = "test-model"

    def __init__(self, turn):
        self.compaction_callback = turn._compaction_callback_sync
        self.statuses = []

    def _emit_status(self, text):
        self.statuses.append(text)


def test_the_engine_announces_the_start_to_a_local_viewer():
    published = []
    agent = _Agent(_turn(Platform.LOCAL, published))

    _announce_compression_start(agent, message_count=10, approx_tokens=1_000, focus_topic=None, force=True)

    assert published == [("compaction.update", {"phase": "started", "text": COMPACTION_STATUS})]
    # The sentence a chat surface reads is still produced: the viewer gets the same words as a fact.
    assert agent.statuses == [COMPACTION_STATUS]


def test_the_end_of_a_compaction_retires_the_row_it_opened():
    published = []
    agent = _Agent(_turn(Platform.LOCAL, published))

    _emit_compaction_done(agent)

    assert published == [("compaction.update", {"phase": "done", "text": COMPACTION_DONE_STATUS})]


def test_a_chat_route_is_told_by_the_status_line_and_publishes_no_event():
    published = []
    agent = _Agent(_turn(Platform.TELEGRAM, published))

    _announce_compression_start(agent, message_count=10, approx_tokens=1_000, focus_topic=None, force=True)

    assert published == []
    assert agent.statuses == [COMPACTION_STATUS]


def test_the_engine_reports_nothing_when_no_callback_is_wired():
    """A CLI or a surface that asked for nothing keeps behaving exactly as before."""
    statuses = []

    class _CliAgent:
        session_id = "s"
        model = "test-model"
        compaction_callback = None

        def _emit_status(self, text):
            statuses.append(text)

    _announce_compression_start(
        _CliAgent(), message_count=1, approx_tokens=10, focus_topic=None, force=True
    )

    assert statuses == [COMPACTION_STATUS]
