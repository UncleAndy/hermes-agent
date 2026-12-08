"""The compaction phase bridge the turn wiring reads is one the context actually carries.

``agent.compaction_callback`` — the compression lifecycle as a fact a local viewer holds its input
on — is wired from ``ctx._compaction_callback_sync`` in ``TurnRunner._wire_turn_agent_callbacks``.
The change that introduced it defined ``GatewayTurnProgressMixin._compaction_callback_sync`` and read
it off the context, but never bound it onto the ``TurnContext`` a real turn carries: every gateway
turn then died on ``AttributeError: 'TurnContext' object has no attribute
'_compaction_callback_sync'`` (once per inbound message in the gateway log). A bridge left unbound is
the same defect with the crash removed — an agent whose ``compaction_callback`` is ``None``, so the
editor holds its input and never sees a phase.

Both edges are checked against the real classes, so a fifth bridge added the same way (defined on
the mixin, read off the context, bound nowhere) fails here instead of in production.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext

# Every sync→async bridge the per-turn wiring reads off the context, as the bind sets them.
CONTEXT_BRIDGES = (
    "_step_callback_sync",
    "_event_callback_sync",
    "_status_callback_sync",
    "_compaction_callback_sync",
)


def _bare_gateway():
    """The three collaborators the turn wiring reads off the runner — and nothing else."""
    gateway = object.__new__(GatewayRunner)
    gateway._service_tier = None
    gateway.hooks = SimpleNamespace(loaded_hooks=[])
    gateway._run_agent_progress_threading = (
        lambda source, event_message_id, native_task_cards: (None, None, None)
    )
    gateway._delivery_adapter_for = lambda source: None
    return gateway


def _bound_turn():
    """A real turn context with the real per-turn wiring applied to it."""
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="chat", user_id="user")
    gateway = _bare_gateway()
    ctx = TurnContext(source=source, user_config={}, session_key="", run_generation=0)
    runner = TurnRunner(gateway, ctx)
    GatewayRunner._run_agent_bind_turn_wiring(gateway, ctx, runner, source, None, False)
    return ctx, runner


@pytest.mark.asyncio
async def test_turn_wiring_binds_every_sync_bridge_onto_the_context():
    ctx, runner = _bound_turn()
    # One rule for all of them: the per-turn wiring reads each bridge off the context, so the turn's
    # context has to carry each one. A missing bridge is not a quieter feature, it is a dead turn —
    # the compaction one killed every inbound message in the gateway log.
    for name in CONTEXT_BRIDGES:
        assert getattr(ctx, name) == getattr(runner, name), name


@pytest.mark.asyncio
async def test_per_turn_wiring_hands_the_compaction_bridge_to_the_agent():
    _ctx, runner = _bound_turn()
    agent = SimpleNamespace(tools=None)
    TurnRunner._wire_turn_agent_callbacks(runner, agent, {}, None, None, None, False)
    assert agent.compaction_callback is not None
    assert agent.compaction_callback == runner._compaction_callback_sync
