import json

import pytest
from fakes import (
    AppendLogTool,
    AskHumanTool,
    ScriptedLLM,
    call,
    make_factory,
    tool_reply,
)

from app.runtime import actions
from app.runtime import store as st
from app.runtime.daemon import run_daemon
from app.runtime.engine import run_step
from app.runtime.policy import Policy
from app.runtime.store import RunStore


@pytest.fixture()
def env(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    tool_log = tmp_path / "tool.log"
    yield store, tool_log, AppendLogTool(log_path=str(tool_log))
    store.close()


def _lines(path):
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


ASK_LOG = Policy(ask={"append_log"})


@pytest.mark.asyncio
async def test_ask_policy_waits_then_executes_once(env):
    store, tool_log, tool = env
    run_id = store.create_run("approval flow", max_steps=10)
    llm = ScriptedLLM(tool_reply([[call("A", "c1"), call("B", "c2")]]))
    factory = make_factory(llm, tool)

    status = await run_step(store, run_id, factory, policy=ASK_LOG)
    assert status == st.WAITING_APPROVAL
    assert _lines(tool_log) == []  # nothing ran before the human OK
    wait = store.pending_waits(run_id, st.WAIT_APPROVAL)[0]
    payload = json.loads(wait["payload"])
    assert payload["tool_call_id"] == "c1" and payload["name"] == "append_log"
    assert store.get_attempt(run_id, "c1")["status"] == st.ATTEMPT_PENDING_APPROVAL

    actions.approve(store, wait["id"], True)
    status = await run_step(store, run_id, factory, policy=ASK_LOG)
    assert status == st.WAITING_APPROVAL  # c1 ran, c2 now waits for its own OK
    assert _lines(tool_log) == ["A"]
    second = store.pending_waits(run_id, st.WAIT_APPROVAL)[0]
    assert json.loads(second["payload"])["tool_call_id"] == "c2"

    actions.approve(store, second["id"], True)
    executed = await run_daemon(store, factory, max_steps=10, policy=ASK_LOG)

    assert store.get_run(run_id)["status"] == st.FINISHED
    assert _lines(tool_log) == ["A", "B"]  # each tool executed exactly once
    assert executed == 2  # resume act after the last OK + the final think
    assert (
        len(llm.calls) == 2
    )  # first think + final think; waits never re-asked the LLM


@pytest.mark.asyncio
async def test_human_denial_feeds_refusal_back_without_running(env):
    store, tool_log, tool = env
    run_id = store.create_run("deny flow", max_steps=10)
    llm = ScriptedLLM(tool_reply([[call("A", "c1")]]))
    factory = make_factory(llm, tool)

    await run_step(store, run_id, factory, policy=ASK_LOG)
    wait = store.pending_waits(run_id, st.WAIT_APPROVAL)[0]
    actions.approve(store, wait["id"], False, reason="too risky")

    executed = await run_daemon(store, factory, max_steps=10, policy=ASK_LOG)

    assert _lines(tool_log) == []  # denied tool never ran
    steps = store.list_steps(run_id)
    assert [s["role"] for s in steps] == ["user", "assistant", "tool", "assistant"]
    assert "审批拒绝" in steps[2]["content"] and "too risky" in steps[2]["content"]
    assert store.get_run(run_id)["status"] == st.FINISHED
    assert executed == 2  # resume act (refusal fed back) + final think


@pytest.mark.asyncio
async def test_policy_deny_writes_refusal_without_asking(env):
    store, tool_log, tool = env
    run_id = store.create_run("policy deny", max_steps=10)
    llm = ScriptedLLM(tool_reply([[call("A", "c1")]]))
    policy = Policy(deny={"append_log"})

    status = await run_step(store, run_id, make_factory(llm, tool), policy=policy)

    assert status == st.QUEUED  # acted and moved on, no wait created
    assert store.pending_waits(run_id) == []
    assert _lines(tool_log) == []
    steps = store.list_steps(run_id)
    assert "策略拒绝" in steps[2]["content"]
    assert store.get_attempt(run_id, "c1")["status"] == st.ATTEMPT_DENIED


@pytest.mark.asyncio
async def test_ask_human_becomes_input_wait_and_accepts_answer(env):
    store, tool_log, _ = env
    run_id = store.create_run("ask flow", max_steps=10)
    plan = [[{"id": "q1", "name": "ask_human", "arguments": {"inquire": "你的名字？"}}]]
    llm = ScriptedLLM(tool_reply(plan))
    factory = make_factory(llm, AskHumanTool())

    status = await run_step(store, run_id, factory)
    assert status == st.WAITING_INPUT
    wait = store.pending_waits(run_id, st.WAIT_INPUT)[0]
    assert json.loads(wait["payload"])["question"] == "你的名字？"

    actions.answer(store, wait["id"], "Ada")
    executed = await run_daemon(store, factory, max_steps=10)

    assert store.get_run(run_id)["status"] == st.FINISHED
    assert executed == 2  # resume act (answer fed back) + final think
    tool_msgs = [s for s in store.list_steps(run_id) if s["role"] == "tool"]
    assert tool_msgs[0]["content"] == "Ada"  # the answer becomes the tool result
    assert store.get_attempt(run_id, "q1")["status"] == st.ATTEMPT_DONE


def test_policy_toml_override(tmp_path):
    path = tmp_path / "runtime.toml"
    path.write_text('ask = ["only_me"]\ndeny = ["rm_rf"]\n', encoding="utf-8")
    policy = Policy.from_toml(path)
    assert policy.decide("only_me") == "ask"
    assert policy.decide("rm_rf") == "deny"
    assert policy.decide("other") == "allow"
    # built-in defaults need confirmation for shell/code-editing tools
    assert Policy().decide("python_execute") == "ask"
    assert Policy().decide("terminate") == "allow"
