"""CLI for the durable runtime.

    python -m app.runtime.cli --db <path> submit "goal" [--max-steps N] [--token-budget N]
                                           [--at "YYYY-MM-DD HH:MM" | --in SECONDS]
    python -m app.runtime.cli --db <path> daemon [--poll SECONDS] [--once] [--mcp]
    python -m app.runtime.cli --db <path> list
    python -m app.runtime.cli --db <path> status <run_id>
    python -m app.runtime.cli --db <path> waits [<run_id>]
    python -m app.runtime.cli --db <path> approve <wait_id> {yes|no} [--reason TEXT]
    python -m app.runtime.cli --db <path> answer <wait_id> TEXT
    python -m app.runtime.cli --db <path> send <run_id> TEXT
    python -m app.runtime.cli --db <path> resume <run_id> {--retry-pending|--skip-pending}
    python -m app.runtime.cli --db <path> trace <run_id> [--out FILE]
    python -m app.runtime.cli --db <path> cancel <run_id>

Default db: <repo>/workspace/runtime/runs.db (workspace/ is gitignored).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.runtime import actions
from app.runtime.actions import ActionError
from app.runtime.agents import ManusFactory
from app.runtime.compactor import CompactionPolicy
from app.runtime.daemon import run_daemon
from app.runtime.policy import load_policy
from app.runtime.store import RunStore


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = REPO_ROOT / "workspace" / "runtime" / "runs.db"


def default_agent_factory(run, memory):
    """Single Manus without MCP (kept for callers that imported this function).

    The daemon goes through ``ManusFactory``; pass ``--mcp`` to let
    Manus.think() connect the browser-use / config MCP servers.
    """
    return ManusFactory()(run, memory)


def _parse_when(text: str) -> float:
    text = text.strip()
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        dt = datetime.strptime(text, "%Y-%m-%d %H:%M")
    return dt.timestamp()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m app.runtime.cli", description="Durable runtime CLI"
    )
    parser.add_argument("--db", default=str(DEFAULT_DB), help="SQLite store path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("submit", help="enqueue a new run")
    p.add_argument("goal")
    p.add_argument("--max-steps", type=int, default=20)
    p.add_argument("--token-budget", type=int, default=None)
    when = p.add_mutually_exclusive_group()
    when.add_argument(
        "--at", default=None, help='start no earlier than e.g. "2027-01-01 09:00"'
    )
    when.add_argument(
        "--in", dest="ins", type=float, default=None, help="start after N seconds"
    )

    p = sub.add_parser("daemon", help="run queued steps in a loop")
    p.add_argument(
        "--poll", type=float, default=1.0, help="max seconds to sleep when idle"
    )
    p.add_argument(
        "--once", action="store_true", help="run at most one step, then exit"
    )
    p.add_argument(
        "--mcp",
        action="store_true",
        help="let Manus connect MCP servers (browser-use + config/mcp.json)",
    )

    sub.add_parser("list", help="list runs")

    p = sub.add_parser("status", help="show one run")
    p.add_argument("run_id")

    p = sub.add_parser("waits", help="list pending waits")
    p.add_argument("run_id", nargs="?", default=None)

    p = sub.add_parser("approve", help="answer an approval wait")
    p.add_argument("wait_id", type=int)
    p.add_argument("decision", choices=["yes", "no"])
    p.add_argument("--reason", default=None)

    p = sub.add_parser("answer", help="answer an input wait (ask_human)")
    p.add_argument("wait_id", type=int)
    p.add_argument("text")

    p = sub.add_parser("send", help="queue a user message for a run")
    p.add_argument("run_id")
    p.add_argument("text")

    p = sub.add_parser("resume", help="unblock a paused_interrupted run")
    p.add_argument("run_id")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--retry-pending", action="store_true", help="run the unknown tool again"
    )
    mode.add_argument(
        "--skip-pending",
        action="store_true",
        help="feed back 'outcome unknown' and continue",
    )

    p = sub.add_parser("trace", help="render a Markdown timeline")
    p.add_argument("run_id")
    p.add_argument("--out", default=None, help="write markdown to this file")

    p = sub.add_parser("cancel", help="cancel a run")
    p.add_argument("run_id")
    return parser


def _cmd_daemon(args, store: RunStore) -> int:
    async def _run() -> int:
        factory = ManusFactory(enable_mcp=args.mcp)
        try:
            return await run_daemon(
                store,
                factory,
                poll_interval=args.poll,
                max_steps=1 if args.once else None,
                policy=load_policy(),
                compaction=CompactionPolicy(),
                release_agent=factory.release,
            )
        finally:
            await factory.aclose()

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        print("daemon stopped")
    return 0


def _cmd_list(store: RunStore) -> int:
    runs = store.list_runs()
    if not runs:
        print("no runs")
        return 0
    for r in runs:
        print(
            f"{r['id']}  {r['status']:<18} steps={r['step_count']:<3}"
            f" tokens={r['tokens_used']:<6} {r['goal'][:50]}"
        )
    return 0


def _cmd_status(store: RunStore, run_id: str) -> int:
    run = store.get_run(run_id)
    if run is None:
        print(f"unknown run: {run_id}")
        return 1
    print(f"run {run['id']}  status={run['status']}  phase={run['phase']}")
    print(f"  goal: {run['goal']}")
    print(
        f"  steps: {run['step_count']}/{run['max_steps']}"
        f"  tokens: {run['tokens_used']}/{run['token_budget']}"
    )
    print("  messages:")
    for s in store.list_steps(run_id):
        text = (s["content"] or "").replace("\n", " ")[:80]
        print(f"    #{s['seq']} {s['role']:<9} {s['name'] or '':<12} {text}")
    print("  attempts:")
    for a in store.list_attempts(run_id):
        print(f"    {a['tool_call_id']} {a['name']} {a['status']}")
    print("  waits:")
    for w in store.list_waits(run_id):
        print(f"    #{w['id']} {w['kind']} {w['status']}")
    print("  events:")
    for e in store.list_events(run_id):
        print(f"    [{e['type']}] {e['payload'] or ''}")
    return 0


def _cmd_waits(store: RunStore, run_id: Optional[str]) -> int:
    waits = store.pending_waits(run_id)
    if not waits:
        print("no pending waits")
        return 0
    for w in waits:
        payload = json.loads(w["payload"]) if w["payload"] else {}
        if w["kind"] == "approval":
            detail = f"tool={payload.get('name')} call={payload.get('tool_call_id')} args={payload.get('args')}"
        elif w["kind"] == "input":
            detail = f"question={payload.get('question')}"
        else:
            detail = f"due_at={w['due_at']}"
        print(f"#{w['id']}  {w['kind']:<8} run={w['run_id']}  {detail}")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    store = RunStore(args.db)
    try:
        if args.cmd == "submit":
            due = None
            if args.at:
                due = _parse_when(args.at)
            elif args.ins is not None:
                due = time.time() + args.ins
            print(
                actions.create_run_with_due(
                    store,
                    args.goal,
                    max_steps=args.max_steps,
                    token_budget=args.token_budget,
                    due_at=due,
                )
            )
            return 0
        if args.cmd == "daemon":
            return _cmd_daemon(args, store)
        if args.cmd == "list":
            return _cmd_list(store)
        if args.cmd == "status":
            return _cmd_status(store, args.run_id)
        if args.cmd == "waits":
            return _cmd_waits(store, args.run_id)
        if args.cmd == "approve":
            run_id = actions.approve(
                store, args.wait_id, args.decision == "yes", reason=args.reason
            )
            print(f"approved={args.decision == 'yes'} run={run_id}")
            return 0
        if args.cmd == "answer":
            run_id = actions.answer(store, args.wait_id, args.text)
            print(f"answered run={run_id}")
            return 0
        if args.cmd == "send":
            actions.send(store, args.run_id, args.text)
            print(f"sent run={args.run_id}")
            return 0
        if args.cmd == "resume":
            mode = "retry-pending" if args.retry_pending else "skip-pending"
            actions.resume(store, args.run_id, mode)
            print(f"resumed run={args.run_id} mode={mode}")
            return 0
        if args.cmd == "trace":
            from app.runtime.trace import render_trace

            text = render_trace(store, args.run_id)
            if args.out:
                Path(args.out).write_text(text, encoding="utf-8")
                print(f"wrote {args.out}")
            else:
                print(text)
            return 0
        if args.cmd == "cancel":
            actions.cancel(store, args.run_id)
            print(f"cancelled run={args.run_id}")
            return 0
    except (ActionError, KeyError) as exc:
        print(f"error: {exc}")
        return 1
    finally:
        store.close()
    return 2


if __name__ == "__main__":
    sys.exit(main())
