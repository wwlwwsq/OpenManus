"""Subprocess helper for test_resume.py: dies mid-run with os._exit(9).

Usage: python _child.py <db_path> <run_id> <mode> <log_path>

modes:
  crash_in_act   think commits the assistant tool_calls, then the process dies before act
  crash_in_tool  first tool completes; second tool kills the process mid-execution
                 (leaves a pending tool_attempt row behind)
"""
import asyncio
import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
for p in (str(REPO_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from fakes import AppendLogTool, ScriptedLLM, TestAgent, call, tool_reply

from app.runtime import engine
from app.runtime.store import RunStore
from app.tool.tool_collection import ToolCollection


async def main() -> int:
    db_path, run_id, mode, log_path = sys.argv[1:5]
    store = RunStore(db_path)
    llm = ScriptedLLM(
        tool_reply([[call("A", "c1"), call("B", "c2")]]),
        log_path=log_path + ".think",
    )
    tool = AppendLogTool(
        log_path=log_path, die_on="B" if mode == "crash_in_tool" else None
    )

    def make_agent(run, memory):
        return TestAgent(llm=llm, memory=memory, available_tools=ToolCollection(tool))

    if mode == "crash_in_act":

        async def die(*args, **kwargs):
            os._exit(9)

        engine.durable_act = (
            die  # die right after think() committed the assistant message
        )

    await engine.run_step(store, run_id, make_agent)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
