"""Single-machine daemon loop: claim a queued run, run exactly one step, repeat.

Timers live in the wait table: each pass first fires due timer waits (queuing their
runs), then claims one runnable run. When idle it sleeps at most ``poll_interval``,
or less if the next timer is due sooner - idle means no LLM calls at all.
"""
from __future__ import annotations

import asyncio
from typing import Any, Awaitable, Callable, Optional

from app.logger import logger
from app.runtime.compactor import CompactionPolicy
from app.runtime.engine import run_step
from app.runtime.policy import Policy
from app.runtime.store import FAILED, QUEUED, RunStore


async def run_daemon(
    store: RunStore,
    make_agent: Callable[[Any, Any], Any],
    *,
    poll_interval: float = 1.0,
    max_steps: Optional[int] = None,
    policy: Optional[Policy] = None,
    compaction: Optional[CompactionPolicy] = None,
    release_agent: Optional[Callable[[str], Awaitable[None]]] = None,
) -> int:
    """Recover stale runs, then drain queued runs step by step.

    With ``max_steps`` set, stops after that many engine steps (or as soon as nothing is
    claimable, before any timer is due) and returns how many steps were executed - used
    by tests and ``daemon --once``. Without it, runs until cancelled; sleeps between
    checks and wakes early for a due timer.

    ``release_agent(run_id)`` is awaited whenever a step leaves the run in any state
    other than ``queued`` (parked on a wait, finished, failed), so factories that cache
    per-run resources such as MCP connections can drop them.
    """
    policy = policy if policy is not None else Policy()
    compaction = compaction if compaction is not None else CompactionPolicy()

    store.recover_stale_runs()
    executed = 0
    while max_steps is None or executed < max_steps:
        store.fire_due_waits()
        run = store.claim_next_queued()
        if run is None:
            if max_steps is not None:
                break
            delay = store.seconds_until_next_due()
            await asyncio.sleep(
                min(poll_interval, delay) if delay is not None else poll_interval
            )
            continue
        run_id = run["id"]
        try:
            status = await run_step(
                store, run_id, make_agent, policy=policy, compaction=compaction
            )
        except (
            Exception
        ) as exc:  # engine/store bug: park the run, keep the daemon alive
            logger.exception(f"[runtime] run {run_id}: step crashed: {exc!r}")
            store.add_event(run_id, "engine_error", {"error": repr(exc)})
            store.set_status(run_id, FAILED)
            store.set_phase(run_id, None)
            status = FAILED
        executed += 1
        if release_agent is not None and status != QUEUED:
            try:
                await release_agent(run_id)
            except Exception as exc:
                logger.warning(f"[runtime] release {run_id} failed: {exc!r}")
        logger.info(f"[runtime] run {run_id} -> {status}")
    return executed
