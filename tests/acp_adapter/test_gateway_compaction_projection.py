"""The compaction phases an editor watches for reach it as one keyed ``_meta.hermes`` row.

``gateway/run_turn_progress._compaction_callback_sync`` publishes ``compaction.update`` for a local
viewer, and the ACP child projects it (``GatewayReplyMixin._project_compaction``) as
``_meta.hermes.compaction = {id, status, text}`` on a ``session_info_update`` — the additive wrapper
``sessionProvenance`` already uses, because the protocol's own ``compaction_update`` is still a draft
this SDK (agent-client-protocol 0.9.0) carries no type for. A client that knows the key writes a row
and holds its input while ``in_progress``; every other client ignores it and sees the session info
update it has always seen. The id is the contract: one per compaction, so a heartbeat is not read as
a new one, and the end of one is not confused with the start of the next.
"""

from __future__ import annotations

import pytest

from acp_adapter.gateway_server import GatewayACPAgent


class _Conn:
    """The editor connection, recording what the projection sends it."""

    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update):
        self.updates.append((session_id, update))


def _agent():
    agent = object.__new__(GatewayACPAgent)
    agent._compactions = {}
    agent._conn = _Conn()
    return agent


async def _project(agent, phase, text=""):
    await GatewayACPAgent._project_compaction(
        agent, "hermes-1", "acp-1", {"phase": phase, "text": text}
    )


def _rows(agent):
    return [(sid, update.field_meta["hermes"]["compaction"]) for sid, update in agent._conn.updates]


@pytest.mark.asyncio
async def test_a_compaction_goes_out_as_one_id_from_start_to_finish():
    agent = _agent()
    await _project(agent, "started", "summarizing earlier conversation")
    await _project(agent, "still", "summarizing earlier conversation")
    await _project(agent, "done")
    rows = _rows(agent)
    assert [row["status"] for _, row in rows] == ["in_progress", "in_progress", "completed"]
    assert len({row["id"] for _, row in rows}) == 1
    assert rows[0][1]["text"] == "summarizing earlier conversation"
    assert all(sid == "acp-1" for sid, _ in rows)


@pytest.mark.asyncio
async def test_an_abort_retires_the_phase_and_the_next_compaction_gets_a_new_id():
    agent = _agent()
    await _project(agent, "started")
    await _project(agent, "aborted")
    first_id = _rows(agent)[0][1]["id"]
    await _project(agent, "started")
    rows = _rows(agent)
    assert [row["status"] for _, row in rows] == ["in_progress", "cancelled", "in_progress"]
    assert rows[-1][1]["id"] != first_id


@pytest.mark.asyncio
async def test_an_end_without_a_start_is_not_projected():
    agent = _agent()
    await _project(agent, "done")
    await _project(agent, "aborted")
    assert _rows(agent) == []


@pytest.mark.asyncio
async def test_an_unknown_phase_is_not_projected():
    agent = _agent()
    await _project(agent, "halfway")
    assert _rows(agent) == []
