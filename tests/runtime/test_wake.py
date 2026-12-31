import asyncio
import time

import pytest
from fakes import AppendLogTool, ScriptedLLM, make_factory, tool_reply

from app.runtime import actions
from app.runtime import store as st
from app.runtime.daemon import run_daemon
from app.runtime.store import RunStore


@pytest.fixture()
def env(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    yield store, tmp_path / "tool.log"
    store.close()


def _idle_llm():
    return ScriptedLLM(tool_reply([], final_text="ok"))


@pytest.mark.asyncio
async def test_timer_not_due_means_no_llm_calls(env):
    store, tool_log = env
    run_id = actions.create_run_with_due(
        store, "later", max_steps=5, due_at=time.time() + 3600
    )
    llm = _idle_llm()

    executed = await run_daemon(
        store, make_factory(llm, AppendLogTool(log_path=str(tool_log))), max_steps=10
    )

    assert executed == 0
    assert llm.calls == []
    assert store.get_run(run_id)["status"] == st.WAITING_TIMER
    assert store.list_steps(run_id) == []


@pytest.mark.asyncio
async def test_due_timer_fires_and_run_completes(env):
    store, tool_log = env
    run_id = actions.create_run_with_due(
        store, "now", max_steps=5, due_at=time.time() - 1
    )
    llm = _idle_llm()

    executed = await run_daemon(
        store, make_factory(llm, AppendLogTool(log_path=str(tool_log))), max_steps=10
    )

    assert executed == 1
    assert store.get_run(run_id)["status"] == st.FINISHED
    assert store.list_waits(run_id)[0]["status"] == st.WAIT_FIRED
    assert len(llm.calls) == 1


@pytest.mark.asyncio
async def test_daemon_sleeps_until_due_then_wakes(env):
    store, tool_log = env
    run_id = actions.create_run_with_due(
        store, "wake me", max_steps=5, due_at=time.time() + 0.5
    )
    llm = _idle_llm()
    factory = make_factory(llm, AppendLogTool(log_path=str(tool_log)))

    daemon = asyncio.create_task(run_daemon(store, factory, poll_interval=0.05))
    try:
        await asyncio.sleep(0.2)
        assert llm.calls == []  # sleeping before due: zero LLM calls
        assert store.get_run(run_id)["status"] == st.WAITING_TIMER

        deadline = time.time() + 5
        while time.time() < deadline and store.get_run(run_id)["status"] != st.FINISHED:
            await asyncio.sleep(0.05)
        assert store.get_run(run_id)["status"] == st.FINISHED
        assert len(llm.calls) == 1
    finally:
        daemon.cancel()
        try:
            await daemon
        except asyncio.CancelledError:
            pass


@pytest.mark.asyncio
async def test_send_wakes_a_timer_run_early(env):
    store, tool_log = env
    run_id = actions.create_run_with_due(
        store, "waiting", max_steps=5, due_at=time.time() + 3600
    )
    actions.send(store, run_id, "never mind, do it now")

    assert store.get_run(run_id)["status"] == st.QUEUED
    assert [w["status"] for w in store.list_waits(run_id)] == [st.WAIT_CANCELLED]

    llm = _idle_llm()
    executed = await run_daemon(
        store, make_factory(llm, AppendLogTool(log_path=str(tool_log))), max_steps=10
    )

    assert executed == 1
    steps = store.list_steps(run_id)
    assert [s["content"] for s in steps[:2]] == ["waiting", "never mind, do it now"]
    assert store.get_run(run_id)["status"] == st.FINISHED


def test_send_rejects_run_waiting_for_a_human(env):
    store, _ = env
    run_id = store.create_run("x")
    store.set_status(run_id, st.WAITING_APPROVAL)
    with pytest.raises(actions.ActionError):
        actions.send(store, run_id, "hi")


def test_cancel_marks_run_and_cancels_pending_waits(env):
    store, _ = env
    run_id = actions.create_run_with_due(store, "later", due_at=time.time() + 3600)
    actions.cancel(store, run_id)
    assert store.get_run(run_id)["status"] == st.CANCELLED
    assert [w["status"] for w in store.list_waits(run_id)] == [st.WAIT_CANCELLED]
    with pytest.raises(actions.ActionError):
        actions.cancel(store, run_id)
