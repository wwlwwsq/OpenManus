import json

import pytest

from app.runtime import store as st
from app.runtime.compactor import CompactionPolicy, validate_pairs
from app.runtime.daemon import run_daemon
from app.runtime.engine import load_context
from app.runtime.store import RunStore
from app.schema import Message

from fakes import AppendLogTool, ScriptedLLM, call, make_factory


def _counter_reply():
    """Each think emits one new tool call with a unique id and a puffy argument."""
    state = {"n": 0}

    def reply(messages, system_msgs=None):
        state["n"] += 1
        return None, [call("x" * 120, f"c{state['n']}")]

    return reply


def test_validate_pairs_detects_orphan_tool_reply():
    orphan = Message.tool_message(content="r", name="append_log", tool_call_id="c1")
    plain = Message.assistant_message("hi")
    assert validate_pairs([plain, Message.user_message("x")])
    assert not validate_pairs([plain, orphan])


@pytest.mark.asyncio
async def test_compaction_pins_goal_keeps_pairs_and_shrinks_context(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("long goal", max_steps=4)
    tool = AppendLogTool(log_path=str(tmp_path / "tool.log"))
    llm = ScriptedLLM(_counter_reply())
    policy = CompactionPolicy(token_threshold=100, keep_last_messages=2)

    executed = await run_daemon(
        store, make_factory(llm, tool), max_steps=10, compaction=policy
    )
    assert store.get_run(run_id)["status"] == st.FINISHED
    assert executed == 4

    # the raw event log is untouched: goal + 4 x (assistant + tool)
    assert len(store.list_steps(run_id)) == 9

    messages, last_seq = load_context(store, run_id)
    assert last_seq == 9
    assert messages[0].content == "long goal"  # goal pinned
    assert messages[1].role == "system" and "记忆压缩" in messages[1].content
    assert len(messages) < 9
    assert validate_pairs(messages)

    checkpoint = store.latest_checkpoint(run_id)
    assert checkpoint is not None
    assert len(json.loads(checkpoint["data"])) < 9
    assert any(e["type"] == "compacted" for e in store.list_events(run_id))


@pytest.mark.asyncio
async def test_run_continues_after_compaction(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("keep going", max_steps=6)
    tool = AppendLogTool(log_path=str(tmp_path / "tool.log"))
    llm = ScriptedLLM(_counter_reply())
    policy = CompactionPolicy(token_threshold=100, keep_last_messages=2)

    await run_daemon(store, make_factory(llm, tool), max_steps=2, compaction=policy)
    assert store.latest_checkpoint(run_id) is not None
    assert store.get_run(run_id)["status"] == st.QUEUED

    await run_daemon(store, make_factory(llm, tool), max_steps=10, compaction=policy)
    assert store.get_run(run_id)["status"] == st.FINISHED

    messages, _ = load_context(store, run_id)
    assert validate_pairs(messages)
    assert messages[0].content == "keep going"
    assert len(messages) < len(store.list_steps(run_id))


@pytest.mark.asyncio
async def test_default_compaction_leaves_small_runs_alone(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("tiny", max_steps=2)
    tool = AppendLogTool(log_path=str(tmp_path / "tool.log"))
    llm = ScriptedLLM(_counter_reply())

    await run_daemon(store, make_factory(llm, tool), max_steps=10)  # default policy

    assert store.get_run(run_id)["status"] == st.FINISHED
    assert store.latest_checkpoint(run_id) is None
    assert not any(e["type"] == "compacted" for e in store.list_events(run_id))
