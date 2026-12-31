"""Durable single-step engine on top of OpenManus' ToolCallAgent.

OpenManus keeps the whole loop in memory (app/agent/base.py:137-153) and ends when the
process dies. Here the loop lives in the RunStore: run_step() does one think() plus
the tool calls it produced, writing messages, tool attempts, waits and token usage as
it goes, so a killed process can resume from the last committed point.

Human gates:
    * policy ask (python_execute, str_replace_editor by default) -> wait(kind=approval)
    * ask_human tool -> wait(kind=input) instead of blocking on input()
    * both park the run (waiting_approval / waiting_input) with no process blocked.
"""
from __future__ import annotations

import json
from typing import Any, Callable, List, Optional, Tuple

from app.logger import logger
from app.runtime import store as st
from app.runtime.compactor import CompactionPolicy, compact_messages, estimate_tokens
from app.runtime.policy import Policy
from app.runtime.store import RunStore
from app.schema import AgentState, Memory, Message, ToolCall

# OpenManus caps Memory at 100 messages and drops the oldest in add_message()
# (app/schema.py:175-181). The runtime keeps history in SQLite and rebuilds memory
# for each step, so the in-memory cap is widened; compaction manages the size.
UNLIMITED_MESSAGES = 10**9
ASK_HUMAN_TOOL = "ask_human"


class StepInterrupted(Exception):
    """A tool call needs a human: approval (kind='approval') or an answer (kind='input')."""

    def __init__(self, wait_id: Optional[int], tool_call_id: str, kind: str):
        self.wait_id = wait_id
        self.tool_call_id = tool_call_id
        self.kind = kind
        super().__init__(f"{kind} wait #{wait_id} for tool call {tool_call_id}")


def token_total(llm: Any) -> int:
    """Cumulative token counter exposed by app.llm.LLM (app/llm.py:201-202)."""
    return int(getattr(llm, "total_input_tokens", 0) or 0) + int(
        getattr(llm, "total_completion_tokens", 0) or 0
    )


def _role(message: Message) -> str:
    return message.role.value if hasattr(message.role, "value") else str(message.role)


def row_to_message(row: Any) -> Message:
    tool_calls = json.loads(row["tool_calls"]) if row["tool_calls"] else None
    return Message(
        role=row["role"],
        content=row["content"],
        tool_calls=tool_calls,
        tool_call_id=row["tool_call_id"],
        name=row["name"],
    )


def load_context(store: RunStore, run_id: str) -> Tuple[List[Message], int]:
    """Effective conversation: latest checkpoint (compacted) + steps after it.

    Returns ``(messages, last_seq)`` where last_seq is the highest step seq covered.
    """
    cp = store.latest_checkpoint(run_id)
    if cp is not None:
        messages = [Message(**d) for d in json.loads(cp["data"])]
        upto = int(cp["upto_seq"])
    else:
        messages, upto = [], 0
    rows = [r for r in store.list_steps(run_id) if int(r["seq"]) > upto]
    messages.extend(row_to_message(r) for r in rows)
    last_seq = max([upto] + [int(r["seq"]) for r in rows])
    return messages, last_seq


def find_inflight_act(messages: List[Message]) -> Optional[Tuple[int, List[ToolCall]]]:
    """Find an assistant message whose tool replies were cut short by a crash or a wait.

    Returns ``(index in messages, tool_calls)`` or None. When found, run_step resumes
    the tool loop without calling the LLM again.
    """
    for index in range(len(messages) - 1, -1, -1):
        msg = messages[index]
        if _role(msg) != "assistant" or not msg.tool_calls:
            continue
        wanted = {c.id for c in msg.tool_calls}
        answered = {
            m.tool_call_id
            for m in messages[index + 1 :]
            if _role(m) == "tool"
        }
        if wanted.issubset(answered):
            return None
        return index, list(msg.tool_calls)
    return None


def _ask_human_question(arguments: str) -> str:
    try:
        data = json.loads(arguments or "{}")
        return str(data.get("inquire", "")) or arguments
    except (ValueError, TypeError):
        return arguments


def _begin_human_wait(store: RunStore, run_id: str, command: Any, kind: str) -> int:
    payload = {
        "tool_call_id": command.id,
        "name": command.function.name,
        "args": command.function.arguments,
    }
    if kind == "input":
        payload["question"] = _ask_human_question(command.function.arguments)
    attempt_status = (
        st.ATTEMPT_PENDING_APPROVAL if kind == "approval" else st.ATTEMPT_PENDING_INPUT
    )
    return store.begin_wait(
        run_id,
        command.id,
        command.function.name,
        command.function.arguments,
        kind=kind,
        attempt_status=attempt_status,
        payload=payload,
    )


async def _execute_once(
    agent: Any, store: RunStore, run_id: str, command: Any, *, fresh: bool
) -> str:
    if fresh:
        store.begin_attempt(
            run_id,
            command.id,
            command.function.name,
            command.function.arguments,
            status=st.ATTEMPT_PENDING,
        )
    else:
        # attempt row exists (status approved after a wait); mark the start of execution
        store.set_attempt_status(run_id, command.id, st.ATTEMPT_PENDING)
    result = await agent.execute_tool(command)
    if agent.max_observe:
        result = result[: agent.max_observe]
    store.finish_attempt(run_id, command.id, result)
    return result


async def durable_act(
    agent: Any, store: RunStore, run_id: str, policy: Optional[Policy] = None
) -> None:
    """The tool loop of ToolCallAgent.act() (app/agent/toolcall.py:131-172), made durable.

    * A tool call whose attempt row is already final (done/denied/skipped) is replayed
      from the store instead of being executed a second time.
    * The attempt row is written *before* the tool runs, so a crash mid-call leaves a
      ``pending`` row; recover_stale_runs() turns that into paused_interrupted and the
      call is never silently replayed.
    * A tool with policy ask, or ``ask_human``, never executes here: it writes a wait and
      raises StepInterrupted so the run parks instead of blocking the process.

    Images (base64 follow-up messages in act()) are not persisted yet.
    """
    policy = policy if policy is not None else Policy()

    for command in agent.tool_calls:
        name = command.function.name
        attempt = store.get_attempt(run_id, command.id)
        status = attempt["status"] if attempt is not None else None

        if status in st.FINAL_ATTEMPT_STATUSES:
            result = attempt["result"] or ""
        elif status == st.ATTEMPT_APPROVED:
            result = await _execute_once(agent, store, run_id, command, fresh=False)
        elif status == st.ATTEMPT_PENDING_APPROVAL:
            wait = store.pending_wait_for(run_id, command.id, st.WAIT_APPROVAL)
            raise StepInterrupted(wait["id"] if wait else None, command.id, "approval")
        elif status == st.ATTEMPT_PENDING_INPUT:
            wait = store.pending_wait_for(run_id, command.id, st.WAIT_INPUT)
            raise StepInterrupted(wait["id"] if wait else None, command.id, "input")
        elif status is not None:
            raise RuntimeError(
                f"tool attempt {command.id} is in status {status!r}; refusing to replay"
            )
        elif name == ASK_HUMAN_TOOL:
            wait_id = _begin_human_wait(store, run_id, command, "input")
            raise StepInterrupted(wait_id, command.id, "input")
        elif policy.decide(name) == "ask":
            wait_id = _begin_human_wait(store, run_id, command, "approval")
            raise StepInterrupted(wait_id, command.id, "approval")
        elif policy.decide(name) == "deny":
            text = f"[策略拒绝] 工具 {name} 被策略禁止调用"
            store.begin_attempt(
                run_id,
                command.id,
                name,
                command.function.arguments,
                status=st.ATTEMPT_DENIED,
            )
            store.finish_attempt(run_id, command.id, text, status=st.ATTEMPT_DENIED)
            result = text
        else:
            result = await _execute_once(agent, store, run_id, command, fresh=True)

        message = Message.tool_message(
            content=result,
            tool_call_id=command.id,
            name=name,
        )
        agent.memory.add_message(message)
        store.append_message(run_id, message)


async def run_step(
    store: RunStore,
    run_id: str,
    make_agent: Callable[[Any, Memory], Any],
    *,
    policy: Optional[Policy] = None,
    compaction: Optional[CompactionPolicy] = None,
) -> str:
    """Run one step (one LLM call plus the tools it asked for). Returns the new status."""
    policy = policy if policy is not None else Policy()
    compaction = compaction if compaction is not None else CompactionPolicy()

    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"unknown run: {run_id}")

    store.set_status(run_id, st.RUNNING)

    pending = store.pending_attempts(run_id)
    if pending:
        store.set_status(run_id, st.PAUSED_INTERRUPTED)
        store.set_phase(run_id, None)
        store.add_event(
            run_id,
            "paused_interrupted",
            {"tool_call_ids": [p["tool_call_id"] for p in pending]},
        )
        return st.PAUSED_INTERRUPTED

    messages, _ = load_context(store, run_id)
    if not messages:
        # the goal is the first user message (BaseAgent.run does this in update_memory,
        # app/agent/base.py:132-133); persist it so a resumed run rebuilds the same memory
        store.append_message(run_id, Message.user_message(run["goal"]))
        messages, _ = load_context(store, run_id)

    inflight = find_inflight_act(messages)
    if inflight is not None:
        index, calls = inflight
        # rebuild only up to the assistant message: durable_act replays the already
        # stored tool replies, so they must not be in memory twice.
        memory = Memory(
            messages=list(messages[: index + 1]), max_messages=UNLIMITED_MESSAGES
        )
        agent = make_agent(run, memory)
        agent.tool_calls = calls
        store.add_event(run_id, "resume_act", {"tool_call_ids": [c.id for c in calls]})
        return await _run_act(
            store, run_id, agent, run, policy=policy, compaction=compaction
        )

    memory = Memory(messages=list(messages), max_messages=UNLIMITED_MESSAGES)
    agent = make_agent(run, memory)

    started = len(agent.memory.messages)
    tokens_before = token_total(agent.llm)
    store.set_phase(run_id, "thinking")
    try:
        should_act = await agent.think()
    except Exception as exc:  # network error, bad response, ...
        logger.error(f"[runtime] run {run_id}: think failed: {exc!r}")
        store.add_event(run_id, "think_error", {"error": repr(exc)})
        store.set_status(run_id, st.FAILED)
        store.set_phase(run_id, None)
        return st.FAILED

    store.add_tokens(run_id, max(0, token_total(agent.llm) - tokens_before))
    # think() may append more than the assistant message: next_step_prompt is injected
    # as a user message first (app/agent/toolcall.py:41-43). Persist the whole delta.
    for message in agent.memory.messages[started:]:
        store.append_message(run_id, message)
    step_count = store.bump_step_count(run_id)

    if agent.state == AgentState.FINISHED:
        return _finish(store, run_id, "agent_finished")
    if not should_act or not agent.tool_calls:
        return _finish(store, run_id, "no_action")

    run = store.get_run(run_id)
    return await _run_act(
        store,
        run_id,
        agent,
        run,
        step_count=step_count,
        policy=policy,
        compaction=compaction,
    )


async def _run_act(
    store: RunStore,
    run_id: str,
    agent: Any,
    run: Any,
    step_count: Optional[int] = None,
    *,
    policy: Optional[Policy] = None,
    compaction: Optional[CompactionPolicy] = None,
) -> str:
    if step_count is None:
        step_count = int(run["step_count"])
    store.set_phase(run_id, "acting")
    tokens_before = token_total(agent.llm)
    try:
        await durable_act(agent, store, run_id, policy)
    except StepInterrupted as interrupted:
        status = (
            st.WAITING_APPROVAL
            if interrupted.kind == "approval"
            else st.WAITING_INPUT
        )
        store.set_phase(run_id, None)
        store.set_status(run_id, status)
        store.add_event(
            run_id,
            f"waiting_{interrupted.kind}",
            {
                "wait_id": interrupted.wait_id,
                "tool_call_id": interrupted.tool_call_id,
            },
        )
        return status
    store.add_tokens(run_id, max(0, token_total(agent.llm) - tokens_before))

    if agent.state == AgentState.FINISHED:  # Terminate tool, see toolcall.py:218-226
        return _finish(store, run_id, "terminate")

    run = store.get_run(run_id)
    if step_count >= int(run["max_steps"]):
        return _finish(store, run_id, "max_steps")
    if run["token_budget"] is not None and run["tokens_used"] >= run["token_budget"]:
        store.set_status(run_id, st.PAUSED_BUDGET)
        store.set_phase(run_id, None)
        store.add_event(run_id, "paused_budget", {"tokens_used": run["tokens_used"]})
        return st.PAUSED_BUDGET

    maybe_compact(store, run_id, compaction)
    store.set_status(run_id, st.QUEUED)
    store.set_phase(run_id, None)
    store.add_event(run_id, "step_completed", {"step_count": step_count})
    return st.QUEUED


def maybe_compact(
    store: RunStore, run_id: str, compaction: Optional[CompactionPolicy]
) -> Optional[int]:
    """Write a compacted checkpoint when the effective context is over budget."""
    if compaction is None or not compaction.enabled:
        return None
    messages, last_seq = load_context(store, run_id)
    over_tokens = estimate_tokens(messages) >= compaction.token_threshold
    over_count = compaction.max_messages > 0 and len(messages) > compaction.max_messages
    if not over_tokens and not over_count:
        return None
    compacted = compact_messages(messages, compaction)
    if len(compacted) >= len(messages):
        return None
    cp_id = store.add_checkpoint(
        run_id, last_seq, [m.model_dump() for m in compacted]
    )
    store.add_event(
        run_id,
        "compacted",
        {"before": len(messages), "after": len(compacted), "upto_seq": last_seq},
    )
    return cp_id


def _finish(store: RunStore, run_id: str, reason: str) -> str:
    store.finish_run(run_id, reason)
    return st.FINISHED
