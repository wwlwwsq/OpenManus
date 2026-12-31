"""Offline end-to-end demo of the durable runtime.

One run goes through: submit -> daemon step hits the approval policy on
``python_execute`` -> waiting_approval -> human approves -> daemon resumes the
paused tool call -> LLM answers -> finished -> trace rendered to Markdown.

No API key, no network, no real shell: the ``python_execute`` stand-in only records
the code text into a notes file. Run it with::

    python -m app.runtime.demo [--db PATH] [--out TRACE.md]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

from app.agent.toolcall import ToolCallAgent
from app.llm import LLM
from app.runtime import actions, store as st
from app.runtime.daemon import run_daemon
from app.runtime.store import RunStore
from app.runtime.trace import render_trace
from app.schema import ToolCall
from app.tool.base import BaseTool, ToolResult
from app.tool.tool_collection import ToolCollection

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "workspace" / "runtime" / "demo.db"
DEFAULT_OUT = REPO_ROOT / "workspace" / "runtime" / "demo_trace.md"
DEMO_CODE = "print('hello from the runtime demo')"


class ScriptedLLM(LLM):
    """Two-turn deterministic LLM: ask for the tool once, then answer in text.

    Subclasses app.llm.LLM only to satisfy BaseAgent's ``isinstance`` check;
    __new__/__init__ skip LLM's singleton and OpenAI client.
    """

    def __new__(cls, *args, **kwargs):
        return object.__new__(cls)

    def __init__(self):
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
        self.total_input_tokens += 120
        self.total_completion_tokens += 30
        has_tool_result = any(
            str(getattr(m.role, "value", m.role)) == "tool" for m in messages
        )
        if not has_tool_result:
            call = ToolCall(
                id="demo-call-1",
                type="function",
                function={
                    "name": "python_execute",
                    "arguments": json.dumps({"code": DEMO_CODE}, ensure_ascii=False),
                },
            )
            return SimpleNamespace(content="", tool_calls=[call])
        return SimpleNamespace(
            content="已完成：demo 记录已写入 notes 文件。", tool_calls=None
        )


class DemoPythonExecute(BaseTool):
    """Stand-in for python_execute: records the code instead of running it."""

    name: str = "python_execute"
    description: str = "Demo stand-in for python_execute; records code, never runs it."
    parameters: dict = {
        "type": "object",
        "properties": {"code": {"type": "string", "description": "python code"}},
        "required": ["code"],
    }
    log_path: str = ""

    async def execute(self, code: str = "") -> ToolResult:
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(f"{code}\n")
        return ToolResult(output=f"[demo] recorded {len(code)} chars of code")


class DemoAgent(ToolCallAgent):
    name: str = "DemoAgent"
    system_prompt: str = "You are a deterministic offline demo agent."
    next_step_prompt: Optional[str] = None
    max_steps: int = 10


def make_factory(llm, tool):
    def make_agent(run, memory):
        return DemoAgent(
            llm=llm, memory=memory, available_tools=ToolCollection(tool)
        )

    return make_agent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.runtime.demo",
        description="Offline end-to-end demo of the durable runtime",
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite store path")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="trace markdown path")
    return parser


def run_demo(db_path: str, trace_out: str) -> int:
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    notes_file = db_file.with_name("demo_notes.txt")
    trace_file = Path(trace_out)
    trace_file.parent.mkdir(parents=True, exist_ok=True)

    store = RunStore(str(db_file))
    try:
        run_id = actions.create_run_with_due(
            store,
            "离线演示：记录一条笔记（python_execute 需要人工审批）",
            max_steps=5,
        )
        print(f"[1/5] submit -> run {run_id}")

        llm = ScriptedLLM()
        factory = make_factory(llm, DemoPythonExecute(log_path=str(notes_file)))

        asyncio.run(run_daemon(store, factory, max_steps=1))
        run = store.get_run(run_id)
        waits = store.pending_waits(run_id, st.WAIT_APPROVAL)
        if run is None or run["status"] != st.WAITING_APPROVAL or not waits:
            got = run["status"] if run is not None else None
            print(f"demo: expected waiting_approval, got {got!r}", file=sys.stderr)
            return 1
        wait_id = waits[0]["id"]
        payload = json.loads(waits[0]["payload"]) if waits[0]["payload"] else {}
        print(
            f"[2/5] daemon step 1 -> {run['status']} "
            f"(wait #{wait_id}, tool={payload.get('name')}, args={payload.get('args')})"
        )

        actions.approve(store, wait_id, True)
        print(f"[3/5] approve wait #{wait_id} yes -> run queued")

        executed = asyncio.run(run_daemon(store, factory, max_steps=2))
        run = store.get_run(run_id)
        status = run["status"] if run is not None else None
        tokens = run["tokens_used"] if run is not None else 0
        print(f"[4/5] daemon {executed} step(s) -> {status} (tokens={tokens})")
        if status != st.FINISHED:
            print(f"demo: expected finished, got {status!r}", file=sys.stderr)
            return 1

        text = render_trace(store, run_id)
        trace_file.write_text(text, encoding="utf-8")
        print(f"[5/5] trace -> {trace_file}")
    finally:
        store.close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return run_demo(args.db, args.out)


if __name__ == "__main__":
    sys.exit(main())
