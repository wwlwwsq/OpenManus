"""Context compaction: shrink the effective conversation when it grows past a budget.

Deterministic (no LLM call): the first message (the goal) is pinned; everything between
it and the last ``keep_last_messages`` messages is replaced by one system summary.
The cut is moved back to the assistant message whenever it would land inside a block of
tool replies, so tool_calls/tool pairs stay valid for the next LLM request.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from typing import List

from app.schema import Message


@dataclass
class CompactionPolicy:
    enabled: bool = True
    token_threshold: int = 8000  # estimated tokens (chars // 4)
    keep_last_messages: int = 12
    max_messages: int = 0  # if > 0, also compact when the message count exceeds this


def _role(msg: Message) -> str:
    return msg.role.value if hasattr(msg.role, "value") else str(msg.role)


def estimate_tokens(messages: List[Message]) -> int:
    size = 0
    for m in messages:
        size += len(m.content or "") + len(m.name or "")
        if m.tool_calls:
            size += len(
                json.dumps([tc.model_dump() for tc in m.tool_calls], ensure_ascii=False)
            )
    return size // 4 + 1


def validate_pairs(messages: List[Message]) -> bool:
    """True when every assistant tool_calls block is answered right after it, in order,
    and no tool reply is left without the assistant call that produced it."""
    i = 0
    while i < len(messages):
        msg = messages[i]
        role = _role(msg)
        if role == "tool":
            return False
        if role == "assistant" and msg.tool_calls:
            wanted = [c.id for c in msg.tool_calls]
            replies = []
            j = i + 1
            while j < len(messages) and _role(messages[j]) == "tool":
                replies.append(messages[j].tool_call_id)
                j += 1
            if replies != wanted:
                return False
            i = j
        else:
            i += 1
    return True


def _summarize(elided: List[Message]) -> str:
    tools: Counter = Counter()
    last_text = ""
    for m in elided:
        role = _role(m)
        if role == "assistant" and m.tool_calls:
            for tc in m.tool_calls:
                tools[tc.function.name] += 1
        if role == "assistant" and m.content:
            last_text = m.content
    tool_part = "、".join(f"{name}×{n}" for name, n in tools.most_common()) or "无"
    text_part = last_text.strip().replace("\n", " ")[:200]
    return (
        f"[记忆压缩] 较早的 {len(elided)} 条消息已省略；期间工具调用：{tool_part}；"
        f"此前最后一次助手输出：{text_part or '（无）'}"
    )


def compact_messages(
    messages: List[Message], policy: CompactionPolicy
) -> List[Message]:
    """Return a shorter message list: goal + one system summary + recent tail."""
    keep = max(1, policy.keep_last_messages)
    if len(messages) <= keep + 2:
        return messages

    cut = len(messages) - keep
    # never start the tail inside a block of tool replies: include the assistant that
    # asked for them as well, otherwise the kept history has orphan tool messages.
    while cut > 1 and _role(messages[cut]) == "tool":
        cut -= 1

    elided = messages[1:cut]
    if len(elided) < 2:
        return messages

    summary = Message.system_message(_summarize(elided))
    return [messages[0], summary] + messages[cut:]
