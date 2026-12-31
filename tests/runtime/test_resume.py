import os
import subprocess
import sys
from pathlib import Path

import pytest
from fakes import AppendLogTool, ScriptedLLM, call, make_factory, tool_reply

from app.runtime import actions
from app.runtime import store as st
from app.runtime.daemon import run_daemon
from app.runtime.engine import run_step
from app.runtime.store import RunStore


REPO_ROOT = Path(__file__).resolve().parents[2]
CHILD = Path(__file__).resolve().parent / "_child.py"
PLAN = [[call("A", "c1"), call("B", "c2")]]


def _run_child(db_path, run_id, mode, log_path):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, str(CHILD), str(db_path), run_id, mode, str(log_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )
    assert proc.returncode == 9, (
        proc.returncode,
        proc.stdout[-2000:],
        proc.stderr[-3000:],
    )
    return proc


def _lines(path):
    return (
        Path(path).read_text(encoding="utf-8").splitlines()
        if Path(path).exists()
        else []
    )


@pytest.mark.asyncio
async def test_crash_between_think_and_act_resumes_without_rethink(tmp_path):
    db = tmp_path / "runs.db"
    tool_log = tmp_path / "tool.log"
    store = RunStore(db)
    run_id = store.create_run("crash in act", max_steps=10)

    _run_child(db, run_id, "crash_in_act", tool_log)

    # the dead process left the run 'running' with the assistant message committed
    assert store.get_run(run_id)["status"] == st.RUNNING
    steps = store.list_steps(run_id)
    assert [s["role"] for s in steps] == ["user", "assistant"]
    assert store.list_attempts(run_id) == []
    assert _lines(tool_log) == []

    llm = ScriptedLLM(tool_reply(PLAN), log_path=str(tool_log) + ".think")
    tool = AppendLogTool(log_path=str(tool_log))
    executed = await run_daemon(store, make_factory(llm, tool), max_steps=10)

    # restart: recovery requeues the run; act runs from the persisted assistant message
    assert executed == 2  # resume_act + final think; the first think is NOT repeated
    run = store.get_run(run_id)
    assert run["status"] == st.FINISHED
    assert [s["role"] for s in store.list_steps(run_id)] == [
        "user",
        "assistant",
        "tool",
        "tool",
        "assistant",
    ]
    assert _lines(tool_log) == ["A", "B"]  # each tool executed exactly once
    # 1 think in the dead child + 1 think in this process (the final answer)
    assert _lines(str(tool_log) + ".think") == ["think", "think"]
    assert {a["tool_call_id"] for a in store.list_attempts(run_id)} == {"c1", "c2"}
    assert all(a["status"] == st.ATTEMPT_DONE for a in store.list_attempts(run_id))


@pytest.mark.asyncio
async def test_crash_inside_tool_parks_run_and_never_replays_it(tmp_path):
    db = tmp_path / "runs.db"
    tool_log = tmp_path / "tool.log"
    store = RunStore(db)
    run_id = store.create_run("crash in tool", max_steps=10)

    _run_child(db, run_id, "crash_in_tool", tool_log)

    # died while c2 was executing: c1 done, c2 left 'pending'
    assert _lines(tool_log) == ["A"]
    assert store.get_run(run_id)["status"] == st.RUNNING
    assert [a["tool_call_id"] for a in store.pending_attempts(run_id)] == ["c2"]
    assert store.get_attempt(run_id, "c1")["status"] == st.ATTEMPT_DONE

    llm = ScriptedLLM(tool_reply(PLAN), log_path=str(tool_log) + ".think")
    tool = AppendLogTool(log_path=str(tool_log))
    executed = await run_daemon(store, make_factory(llm, tool), max_steps=10)

    assert executed == 0  # nothing claimable: the run is parked, not requeued
    assert store.get_run(run_id)["status"] == st.PAUSED_INTERRUPTED
    assert _lines(tool_log) == ["A"]  # c2 was NOT silently re-run
    assert llm.calls == []

    # even a direct run_step refuses to touch the pending call
    status = await run_step(store, run_id, make_factory(llm, tool))
    assert status == st.PAUSED_INTERRUPTED
    assert _lines(tool_log) == ["A"]
    assert llm.calls == []
    assert _lines(str(tool_log) + ".think") == ["think"]  # only the dead child's think


@pytest.mark.asyncio
async def test_resume_retry_pending_executes_the_tool_once(tmp_path):
    db = tmp_path / "runs.db"
    tool_log = tmp_path / "tool.log"
    store = RunStore(db)
    run_id = store.create_run("retry pending", max_steps=10)
    _run_child(db, run_id, "crash_in_tool", tool_log)
    assert _lines(tool_log) == ["A"]

    actions.resume(store, run_id, "retry-pending")
    assert store.get_run(run_id)["status"] == st.QUEUED

    llm = ScriptedLLM(tool_reply(PLAN), log_path=str(tool_log) + ".think")
    executed = await run_daemon(
        store, make_factory(llm, AppendLogTool(log_path=str(tool_log))), max_steps=10
    )

    assert store.get_run(run_id)["status"] == st.FINISHED
    assert _lines(tool_log) == ["A", "B"]  # c1 replayed, c2 ran once on retry
    assert executed == 2  # resume act + final think


@pytest.mark.asyncio
async def test_resume_skip_pending_marks_the_result_unknown(tmp_path):
    db = tmp_path / "runs.db"
    tool_log = tmp_path / "tool.log"
    store = RunStore(db)
    run_id = store.create_run("skip pending", max_steps=10)
    _run_child(db, run_id, "crash_in_tool", tool_log)

    actions.resume(store, run_id, "skip-pending")
    llm = ScriptedLLM(tool_reply(PLAN))
    executed = await run_daemon(
        store, make_factory(llm, AppendLogTool(log_path=str(tool_log))), max_steps=10
    )

    assert store.get_run(run_id)["status"] == st.FINISHED
    assert _lines(tool_log) == ["A"]  # c2 stayed un-executed
    assert executed == 2
    tools = [s for s in store.list_steps(run_id) if s["role"] == "tool"]
    assert [t["tool_call_id"] for t in tools] == ["c1", "c2"]
    assert "已跳过" in tools[1]["content"] and "未知" in tools[1]["content"]
    assert store.get_attempt(run_id, "c2")["status"] == st.ATTEMPT_SKIPPED


def test_resume_requires_a_paused_interrupted_run(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("x")
    with pytest.raises(actions.ActionError):
        actions.resume(store, run_id, "retry-pending")
