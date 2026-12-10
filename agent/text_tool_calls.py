"""Recover tool calls a model printed as text instead of filling ``tool_calls``.

Measured on a local Qwen4-class server behind Basalt: roughly once in a dozen turns a model
writes the call into ``content``, ``finish_reason`` comes back as ``stop``, the tool never runs
and the turn reads as a deliberate answer while the work is silently lost. Two shapes exist in
the wild: the JSON form some ACP clients emit
(``<tool_call>{"name": ..., "arguments": {...}}</tool_call>``) and the Qwen-style XML form
(``<tool_call><function=name><parameter=k>v</parameter></function></tool_call>``). The ACP path
recovers the first one only; this module covers both and is shared by the streaming assembly and
the non-streaming normalization so a streamed turn is covered too.

Switched off with ``HERMES_TEXT_TOOL_CALL_RECOVERY=0``.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

_log = logging.getLogger(__name__)

TEXT_TOOL_CALL_MARKERS = ("<tool_call", "<function=")

_QWEN_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z_][\w.\-]*)>(.*?)(?:</function>\s*)?(?:</tool_call>|\Z)",
    re.DOTALL,
)
_QWEN_PARAM_RE = re.compile(
    r"<parameter=([A-Za-z_][\w.\-]*)>(.*?)(?:</parameter>|(?=<parameter=)|(?=</function)|\Z)",
    re.DOTALL,
)


def qwen_text_tool_calls(text: str) -> list[tuple[str, str, str, tuple[int, int]]]:
    """``[(call_id, name, arguments_json, span)]`` for every Qwen-style block in ``text``.

    Tolerates a block left unterminated by output truncation: the call closes at ``</function>``,
    at the next ``<parameter=``, or at the end of the text.
    """
    found: list[tuple[str, str, str, tuple[int, int]]] = []
    for index, match in enumerate(_QWEN_CALL_RE.finditer(text)):
        name, body = match.group(1), match.group(2)
        arguments = {
            param.group(1): param.group(2).rstrip("\n")
            for param in _QWEN_PARAM_RE.finditer(body)
        }
        found.append((f"textcall_{index}", name, json.dumps(arguments, ensure_ascii=False), match.span()))
    return found


def recover_tool_calls_from_text(content: Any, tool_calls: Any, finish_reason: Any):
    """Promote a text-form tool call into real tool calls.

    Returns ``(content, tool_calls, finish_reason)``, unchanged when nothing is recoverable. The
    parsed block is stripped from the visible content so the raw XML never reaches the transcript.
    """
    if tool_calls or not isinstance(content, str):
        return content, tool_calls, finish_reason
    if not any(marker in content for marker in TEXT_TOOL_CALL_MARKERS):
        return content, tool_calls, finish_reason
    if os.environ.get("HERMES_TEXT_TOOL_CALL_RECOVERY", "1").strip().lower() in ("0", "false", "no", "off"):
        return content, tool_calls, finish_reason

    from agent.transports.types import ToolCall

    recovered: list[Any] = []
    cleaned = content
    for call_id, name, arguments, span in reversed(qwen_text_tool_calls(content)):
        recovered.insert(0, ToolCall(id=call_id, name=name, arguments=arguments))
        cleaned = cleaned[: span[0]] + cleaned[span[1]:]
    if not recovered:
        # JSON-form leak: the ACP bridge parser owns that shape.
        try:
            from agent.acp_openai_bridge import extract_tool_calls_from_text

            parsed, cleaned_text = extract_tool_calls_from_text(content)
        except Exception:  # pragma: no cover - import cycle or a trimmed install
            return content, tool_calls, finish_reason
        recovered = [
            ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments or "{}")
            for call in parsed
            if getattr(getattr(call, "function", None), "name", None)
        ]
        cleaned = cleaned_text
    if not recovered:
        return content, tool_calls, finish_reason
    _log.warning(
        "recovered %d text-form tool call(s) from assistant content: %s",
        len(recovered), ", ".join(call.name for call in recovered),
    )
    return (cleaned.strip() or None), recovered, "tool_calls"


def recover_stream_result(content: Any, tool_calls: Any, finish_reason: Any):
    """Streaming assembly calls this with an accumulated list (``[]`` when no calls) and a possibly
    ``None`` finish reason."""
    return recover_tool_calls_from_text(content, tool_calls or None, finish_reason)
