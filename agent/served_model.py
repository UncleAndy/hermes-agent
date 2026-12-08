"""Per-response *served model* capture for routing proxies (#54864).

A LiteLLM-style proxy answers with the configured alias in the body's ``model`` field and puts
the deployment it really routed to in a response header (``x-litellm-model-id``, else the
upstream ``x-litellm-model-api-base``). The OpenAI SDK's parsed objects drop headers, so the
capture rides an ``httpx`` response hook on the client Hermes builds for the agent; it stores
the header onto ``agent.last_served_model`` (``None`` when the response carried none, so a
value never outlives the request that produced it). Consumers: ``agent/turn_finalizer.py``
(result ``served_model`` / ``requested_model``) and the opt-in gateway footer field
``served_model`` (``gateway/runtime_footer.py``). Fail-open everywhere.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

SERVED_MODEL_HEADERS: tuple[str, ...] = ("x-litellm-model-id", "x-litellm-model-api-base")
_HOOK_MARK = "_hermes_served_model_hook"


def served_model_from_headers(headers: Any) -> Optional[str]:
    """First non-empty served-model header, or ``None``."""
    if headers is None or not hasattr(headers, "get"):
        return None
    for name in SERVED_MODEL_HEADERS:
        value = headers.get(name)
        if value not in (None, ""):
            return str(value).strip()
    return None


# Diagnostic, once per process: what the credits hook actually saw. A balance that never reaches a
# client is otherwise invisible - the hook swallows its own misses on purpose.
_credits_capture_reported = False


def install_served_model_capture(agent: Any, client: Any) -> None:
    """Register the response hook on *client*'s ``httpx`` transport (idempotent per client)."""
    http_client = getattr(client, "_client", None)
    hooks = getattr(http_client, "event_hooks", None)
    if not isinstance(hooks, dict):
        return
    if any(getattr(h, _HOOK_MARK, False) for h in hooks.get("response", ())):
        return

    def _on_response(response: Any) -> None:
        try:
            if 200 <= int(getattr(response, "status_code", 0)) < 300:
                headers = getattr(response, "headers", None)
                agent.last_served_model = served_model_from_headers(headers)
                # The account is reported in these same headers and nowhere else a surface can reach,
                # and every money surface reads it from the credits state. Captured here, on the one
                # hook every primary client passes through, so no call path has to remember to: a
                # non-streaming turn, a stream, a recovery - the balance lands either way.
                global _credits_capture_reported

                try:
                    from agent.credits_tracker import parse_credits_headers

                    names = [str(k) for k in (headers or {}) if str(k).lower().startswith("x-nous-credits")]
                    state = parse_credits_headers(headers, provider=str(getattr(agent, "provider", "") or ""))
                    if state is not None:
                        agent._credits_state = state
                        agent._credits_provider = str(getattr(agent, "provider", "") or "").strip().lower()
                        from agent.credits_tracker import remember_response_credits

                        # The provider is kept beside the accounting: the numbers are the money of
                        # whoever answered, and a turn on another provider must not wear them.
                        remember_response_credits(
                            state, provider=str(getattr(agent, "provider", "") or "")
                        )
                    if not _credits_capture_reported:
                        _credits_capture_reported = True
                        if state is not None:
                            logger.warning("credits ▸ capture ok: purchased_usd=%s (%d nous headers, agent=%s)",
                                           state.purchased_usd, len(names), id(agent))
                        elif names:
                            logger.warning("credits ▸ %d nous headers on the response, none parsed: %s",
                                           len(names), names[:4])
                        else:
                            logger.warning("credits ▸ a response arrived with no x-nous-credits-* headers")
                except Exception:
                    logger.warning("credits ▸ header capture raised", exc_info=True)
        except Exception:
            logger.debug("served-model header capture skipped", exc_info=True)

    setattr(_on_response, _HOOK_MARK, True)
    if http_client is None:
        return
    try:
        # httpx copies on assignment; rebuild the mapping instead of mutating the live list.
        http_client.event_hooks = {**hooks, "response": [*hooks.get("response", ()), _on_response]}
    except Exception:
        logger.debug("served-model hook install skipped", exc_info=True)


def result_model_fields(agent: Any) -> dict[str, Optional[str]]:
    """``requested_model`` / ``served_model`` for the turn result: the proxy header when the
    last response carried one, else Hermes' own fallback route (primary → active model)."""
    served = getattr(agent, "last_served_model", None)
    requested = agent.model
    if not served and getattr(agent, "_fallback_activated", False):
        primary = str((getattr(agent, "_primary_runtime", None) or {}).get("model") or "").strip()
        if primary and primary != agent.model:
            requested, served = primary, agent.model
    return {"requested_model": requested, "served_model": served or None}
