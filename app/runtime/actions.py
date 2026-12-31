"""Human-in-the-loop actions on the run store: approve, answer, resume, send, cancel.

Each action is one SQLite transaction, so a CLI process dying halfway cannot leave a
wait resolved while the run is still parked (or the other way round).
"""
from __future__ import annotations

import json
import time
from typing import Optional

from app.runtime import store as st
from app.runtime.store import RunStore
from app.schema import Message


class ActionError(Exception):
    """The requested action does not apply to the current state."""


def _payload(wait) -> dict:
    return json.loads(wait["payload"]) if wait["payload"] else {}


def _event(conn, run_id: str, type_: str, payload: dict, now: float) -> None:
    conn.execute(
        "INSERT INTO events (run_id, type, payload, created_at) VALUES (?,?,?,?)",
        (run_id, type_, json.dumps(payload, ensure_ascii=False), now),
    )


def create_run_with_due(
    store: RunStore,
    goal: str,
    *,
    max_steps: int = 20,
    token_budget: Optional[int] = None,
    due_at: Optional[float] = None,
) -> str:
    """Create a run; optionally start it only at ``due_at`` (a timer wait)."""
    run_id = store.create_run(goal, max_steps=max_steps, token_budget=token_budget)
    if due_at is not None:
        now = time.time()
        with store.transaction() as conn:
            conn.execute(
                "INSERT INTO waits (run_id, kind, payload, due_at, status, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (run_id, "timer", None, float(due_at), "pending", now),
            )
            conn.execute(
                "UPDATE runs SET status=?, updated_at=? WHERE id=?",
                (st.WAITING_TIMER, now, run_id),
            )
            _event(conn, run_id, "timer_scheduled", {"due_at": float(due_at)}, now)
    return run_id


def approve(
    store: RunStore, wait_id: int, approved: bool, reason: Optional[str] = None
) -> str:
    """Answer an approval wait. Returns the run id so the caller can wake the daemon."""
    wait = store.get_wait(wait_id)
    if wait is None or wait["kind"] != "approval":
        raise ActionError(f"wait #{wait_id} is not an approval wait")
    if wait["status"] != "pending":
        raise ActionError(f"wait #{wait_id} is already {wait['status']}")
    data = _payload(wait)
    run_id, call_id = wait["run_id"], data["tool_call_id"]
    name = data.get("name", "?")
    now = time.time()

    with store.transaction() as conn:
        if approved:
            conn.execute(
                "UPDATE waits SET status='resolved', resolution='approved', resolved_at=? WHERE id=?",
                (now, wait_id),
            )
            conn.execute(
                "UPDATE tool_attempts SET status=? WHERE run_id=? AND tool_call_id=?",
                (st.ATTEMPT_APPROVED, run_id, call_id),
            )
        else:
            text = f"[审批拒绝] 用户拒绝了工具 {name} 的调用" + (f"：{reason}" if reason else "")
            conn.execute(
                "UPDATE waits SET status='resolved', resolution='denied', resolved_at=? WHERE id=?",
                (now, wait_id),
            )
            conn.execute(
                "UPDATE tool_attempts SET status=?, result=?, finished_at=?"
                " WHERE run_id=? AND tool_call_id=?",
                (st.ATTEMPT_DENIED, text, now, run_id, call_id),
            )
        conn.execute(
            "UPDATE runs SET status=?, updated_at=? WHERE id=?",
            (st.QUEUED, now, run_id),
        )
        _event(
            conn,
            run_id,
            "approval_resolved",
            {"wait_id": wait_id, "approved": approved, "reason": reason},
            now,
        )
    return run_id


def answer(store: RunStore, wait_id: int, text: str) -> str:
    """Answer an input wait (an ask_human call). Returns the run id."""
    wait = store.get_wait(wait_id)
    if wait is None or wait["kind"] != "input":
        raise ActionError(f"wait #{wait_id} is not an input wait")
    if wait["status"] != "pending":
        raise ActionError(f"wait #{wait_id} is already {wait['status']}")
    data = _payload(wait)
    run_id, call_id = wait["run_id"], data["tool_call_id"]
    now = time.time()

    with store.transaction() as conn:
        conn.execute(
            "UPDATE waits SET status='resolved', resolution=?, resolved_at=? WHERE id=?",
            (text, now, wait_id),
        )
        conn.execute(
            "UPDATE tool_attempts SET status=?, result=?, finished_at=?"
            " WHERE run_id=? AND tool_call_id=?",
            (st.ATTEMPT_DONE, text, now, run_id, call_id),
        )
        conn.execute(
            "UPDATE runs SET status=?, updated_at=? WHERE id=?",
            (st.QUEUED, now, run_id),
        )
        _event(conn, run_id, "input_answered", {"wait_id": wait_id}, now)
    return run_id


def resume(store: RunStore, run_id: str, mode: str) -> None:
    """Unblock a paused_interrupted run: retry the unknown tool call, or skip it."""
    if mode not in ("retry-pending", "skip-pending"):
        raise ActionError(f"unknown resume mode: {mode}")
    run = store.get_run(run_id)
    if run is None:
        raise ActionError(f"unknown run: {run_id}")
    pending = store.pending_attempts(run_id)
    # either a daemon already swept the crashed run, or it is still 'running' with a
    # pending attempt (crash not swept yet) - both are the same situation in practice.
    crashed_and_unrecovered = run["status"] == st.RUNNING and bool(pending)
    if run["status"] != st.PAUSED_INTERRUPTED and not crashed_and_unrecovered:
        raise ActionError(
            f"run {run_id} is {run['status']}, not {st.PAUSED_INTERRUPTED}"
        )
    now = time.time()

    with store.transaction() as conn:
        for a in pending:
            if mode == "retry-pending":
                conn.execute(
                    "UPDATE tool_attempts SET status=? WHERE run_id=? AND tool_call_id=?",
                    (st.ATTEMPT_APPROVED, run_id, a["tool_call_id"]),
                )
            else:
                conn.execute(
                    "UPDATE tool_attempts SET status=?, result=?, finished_at=?"
                    " WHERE run_id=? AND tool_call_id=?",
                    (
                        st.ATTEMPT_SKIPPED,
                        "[已跳过] 工具执行结果未知（进程在执行中被中断），按人工选择跳过",
                        now,
                        run_id,
                        a["tool_call_id"],
                    ),
                )
        conn.execute(
            "UPDATE runs SET status=?, phase=NULL, updated_at=? WHERE id=?",
            (st.QUEUED, now, run_id),
        )
        _event(
            conn,
            run_id,
            "manual_resume",
            {"mode": mode, "tool_call_ids": [a["tool_call_id"] for a in pending]},
            now,
        )


def send(store: RunStore, run_id: str, text: str) -> None:
    """Queue a user message for a queued run, or wake a timer-waiting run early."""
    run = store.get_run(run_id)
    if run is None:
        raise ActionError(f"unknown run: {run_id}")
    status = run["status"]
    if status in (
        st.RUNNING,
        st.WAITING_APPROVAL,
        st.WAITING_INPUT,
        st.PAUSED_INTERRUPTED,
    ):
        raise ActionError(
            f"run {run_id} is {status}; resolve its pending wait first, then send"
        )
    if status not in (st.QUEUED, st.WAITING_TIMER, st.PAUSED_BUDGET):
        raise ActionError(f"run {run_id} is {status}; cannot accept more input")

    if not store.list_steps(run_id):
        # a run that was created with a timer wait has no messages yet; keep the goal
        # first so the agent still sees what it was asked to do
        store.append_message(run_id, Message.user_message(run["goal"]))
    store.append_message(run_id, Message.user_message(text))
    now = time.time()
    with store.transaction() as conn:
        if status == st.WAITING_TIMER:
            conn.execute(
                "UPDATE waits SET status='cancelled', resolved_at=?"
                " WHERE run_id=? AND kind='timer' AND status='pending'",
                (now, run_id),
            )
            conn.execute(
                "UPDATE runs SET status=?, updated_at=? WHERE id=?",
                (st.QUEUED, now, run_id),
            )
        _event(conn, run_id, "user_message_sent", {"text": text[:200]}, now)


def cancel(store: RunStore, run_id: str) -> None:
    run = store.get_run(run_id)
    if run is None:
        raise ActionError(f"unknown run: {run_id}")
    if run["status"] in (st.FINISHED, st.FAILED, st.CANCELLED):
        raise ActionError(f"run {run_id} is already {run['status']}")
    now = time.time()
    with store.transaction() as conn:
        conn.execute(
            "UPDATE runs SET status=?, phase=NULL, updated_at=? WHERE id=?",
            (st.CANCELLED, now, run_id),
        )
        conn.execute(
            "UPDATE waits SET status='cancelled', resolved_at=?"
            " WHERE run_id=? AND status='pending'",
            (now, run_id),
        )
        _event(conn, run_id, "run_cancelled", {}, now)
