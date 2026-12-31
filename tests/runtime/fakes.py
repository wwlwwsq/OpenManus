"""Deterministic fakes for runtime tests: no network, no real LLM, no real tools."""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from typing import Callable, List, Optional, Tuple

from app.agent.toolcall import ToolCallAgent
from app.llm import LLM
from app.schema import ToolCall
from app.tool.base import BaseTool, ToolResult


class ScriptedLLM(LLM):
    """An LLM stand-in whose reply is computed from the message list.

    Subclasses app.llm.LLM only to pass BaseAgent's isinstance check
    (app/agent/base.py:53-54); __new__/__init__ skip LLM's singleton and OpenAI client.
    """

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(
        self,
        reply: Callable[[list, object], Tuple[Optional[str], Optional[list]]],
        *,
        log_path: Optional[str] = None,
        prompt_tokens: int = 100,
        completion_tokens: int = 20,
    ):
        self.reply = reply
        self.log_path = log_path
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.calls: List[list] = []
        self.total_input_tokens = 0
        self.total_completion_tokens = 0

    async def ask_tool(
        self,
        messages,
        system_msgs=None,
        timeout=300,
        tools=None,
        tool_choice=None,
        **kwargs,
    ):
        self.calls.append([str(getattr(m.role, "value", m.role)) for m in messages])
        if self.log_path:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write("think\n")
        content, calls = self.reply(messages, system_msgs)
        self.total_input_tokens += self.prompt_tokens
        self.total_completion_tokens += self.completion_tokens
        tool_calls = [
            ToolCall(
                id=c["id"],
                type="function",
                function={
                    "name": c["name"],
                    "arguments": json.dumps(
                        c.get("arguments", {}), ensure_ascii=False
                    ),
                },
            )
            for c in (calls or [])
        ] or None
        return SimpleNamespace(content=content or "", tool_calls=tool_calls)


def role_of(message) -> str:
    return str(getattr(message.role, "value", message.role))


def tool_count(messages) -> int:
    return sum(1 for m in messages if role_of(m) == "tool")


def call(value: str, call_id: str) -> dict:
    return {"id": call_id, "name": "append_log", "arguments": {"value": value}}


def tool_reply(plan: list, final_text: str = "done") -> Callable:
    """Reply by counting tool results already in the conversation.

    tool results seen == 0 -> plan[0], == 1 -> plan[1], ...; after the plan is
    exhausted answer with ``final_text`` and no tool calls.
    """

    def reply(messages, system_msgs=None):
        n = tool_count(messages)
        if n < len(plan):
            return None, plan[n]
        return final_text, None

    return reply


class AppendLogTool(BaseTool):
    """Appends one line to a file so tests can count real executions.

    die_on: when the value matches, os._exit(9) *before* writing - simulates SIGKILL
    in the middle of a tool call (leaves a pending attempt row behind).
    """

    name: str = "append_log"
    description: str = "Append a line to the test log."
    parameters: dict = {
        "type": "object",
        "properties": {"value": {"type": "string"}},
        "required": ["value"],
    }
    log_path: str = ""
    die_on: Optional[str] = None

    async def execute(self, value: str = "") -> ToolResult:
        if self.die_on is not None and value == self.die_on:
            os._exit(9)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{value}\n")
        return ToolResult(output=f"logged {value}")


class AskHumanTool(BaseTool):
    """ask_human stand-in: the engine must turn the call into an input wait, never run this."""

    name: str = "ask_human"
    description: str = "Ask human for help."
    parameters: dict = {
        "type": "object",
        "properties": {"inquire": {"type": "string"}},
        "required": ["inquire"],
    }

    async def execute(self, inquire: str = "") -> ToolResult:
        raise AssertionError("ask_human must become an input wait, not be executed")


class TestAgent(ToolCallAgent):
    name: str = "TestAgent"
    system_prompt: str = "You are a test agent."
    next_step_prompt: Optional[str] = None
    max_steps: int = 100


def make_factory(llm, *tools, **agent_kwargs):
    def make_agent(run, memory):
        from app.tool.tool_collection import ToolCollection

        return TestAgent(
            llm=llm,
            memory=memory,
            available_tools=ToolCollection(*tools),
            **agent_kwargs,
        )

    return make_agent
