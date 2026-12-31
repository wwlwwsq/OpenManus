import json

import pytest
from fakes import AppendLogTool, ScriptedLLM, call, make_factory, tool_count, tool_reply

from app.runtime import store as st
from app.runtime.daemon import run_daemon
from app.runtime.engine import run_step
from app.runtime.store import RunStore


@pytest.fixture()
def env(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    tool_log = tmp_path / "tool.log"
    yield store, tool_log, AppendLogTool(log_path=str(tool_log))
    store.close()


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


@pytest.mark.asyncio
async def test_one_step_persists_messages_and_tool_attempt(env):
    store, tool_log, tool = env
    run_id = store.create_run("say hello", max_steps=5)
    llm = ScriptedLLM(tool_reply([[call("A", "c1")]]))

    status = await run_step(store, run_id, make_factory(llm, tool))

    assert status == st.QUEUED
    steps = store.list_steps(run_id)
    assert [s["role"] for s in steps] == ["user", "assistant", "tool"]
    assert steps[0]["content"] == "say hello"
    assert json.loads(steps[1]["tool_calls"])[0]["id"] == "c1"
    assert steps[2]["tool_call_id"] == "c1"
    assert "logged A" in steps[2]["content"]

    attempt = store.get_attempt(run_id, "c1")
    assert attempt["status"] == st.ATTEMPT_DONE
    assert "logged A" in attempt["result"]

    run = store.get_run(run_id)
    assert run["step_count"] == 1
    assert (
        run["tokens_used"] == 120
    )  # ScriptedLLM: 100 prompt + 20 completion per think
    assert run["phase"] is None
    assert _lines(tool_log) == ["A"]


@pytest.mark.asyncio
async def test_next_step_prompt_injection_is_persisted(env):
    store, tool_log, tool = env
    run_id = store.create_run("say hello", max_steps=5)
    llm = ScriptedLLM(tool_reply([[call("A", "c1")]]))

    await run_step(
        store, run_id, make_factory(llm, tool, next_step_prompt="Next step.")
    )

    steps = store.list_steps(run_id)
    assert [s["role"] for s in steps] == ["user", "user", "assistant", "tool"]
    assert steps[0]["content"] == "say hello"
    assert steps[1]["content"] == "Next step."
    assert _lines(tool_log) == ["A"]


@pytest.mark.asyncio
async def test_text_reply_without_tools_finishes_run(env):
    store, _, tool = env
    run_id = store.create_run("just answer", max_steps=5)
    llm = ScriptedLLM(tool_reply([], final_text="all done"))

    status = await run_step(store, run_id, make_factory(llm, tool))

    assert status == st.FINISHED
    assert store.get_run(run_id)["status"] == st.FINISHED
    assert [s["role"] for s in store.list_steps(run_id)] == ["user", "assistant"]
    assert any(e["type"] == "run_finished" for e in store.list_events(run_id))


def _counting_reply(messages, system_msgs=None):
    n = tool_count(messages)
    return None, [call(f"v{n + 1}", f"c{n + 1}")]


@pytest.mark.asyncio
async def test_daemon_drains_until_max_steps(env):
    store, tool_log, tool = env
    run_id = store.create_run("loop", max_steps=2)
    llm = ScriptedLLM(_counting_reply)

    executed = await run_daemon(store, make_factory(llm, tool), max_steps=10)

    run = store.get_run(run_id)
    assert run["status"] == st.FINISHED
    assert run["step_count"] == 2
    assert executed == 2
    assert _lines(tool_log) == ["v1", "v2"]
    finished = [e for e in store.list_events(run_id) if e["type"] == "run_finished"]
    assert finished and "max_steps" in finished[-1]["payload"]


@pytest.mark.asyncio
async def test_token_budget_pauses_run(env):
    store, tool_log, tool = env
    run_id = store.create_run("spend", max_steps=10, token_budget=150)
    llm = ScriptedLLM(_counting_reply)  # 120 tokens per think

    executed = await run_daemon(store, make_factory(llm, tool), max_steps=10)

    run = store.get_run(run_id)
    assert run["status"] == st.PAUSED_BUDGET
    assert run["tokens_used"] == 240
    assert executed == 2
    assert _lines(tool_log) == ["v1", "v2"]
