"""Render one run as a Markdown timeline (``om trace``)."""
from __future__ import annotations

import json
from datetime import datetime
from typing import List

from app.runtime.store import RunStore


def _ts(value) -> str:
    if value is None:
        return "-"
    return datetime.fromtimestamp(float(value)).strftime("%Y-%m-%d %H:%M:%S")


def _cut(text: str, n: int = 120) -> str:
    text = (text or "").replace("\n", " ").strip()
    return text if len(text) <= n else text[: n - 1] + "…"


def render_trace(store: RunStore, run_id: str) -> str:
    run = store.get_run(run_id)
    if run is None:
        raise KeyError(f"unknown run: {run_id}")

    out: List[str] = [f"# Run `{run['id']}`", ""]
    out.append(f"- goal: {run['goal']}")
    out.append(f"- status: **{run['status']}** (phase: {run['phase']})")
    out.append(f"- steps: {run['step_count']}/{run['max_steps']}")
    budget = "" if run["token_budget"] is None else f"/{run['token_budget']}"
    out.append(f"- tokens: {run['tokens_used']}{budget}")
    out.append(
        f"- created: {_ts(run['created_at'])}  updated: {_ts(run['updated_at'])}"
    )
    out.append("")

    out.append("## Messages")
    for s in store.list_steps(run_id):
        if s["tool_calls"]:
            calls = json.loads(s["tool_calls"])
            calls_text = ", ".join(
                f"{c['function']['name']}({_cut(c['function'].get('arguments', ''), 80)})"
                for c in calls
            )
            out.append(f"- `#{s['seq']}` assistant -> {calls_text}")
        else:
            name = f" `{s['name']}`" if s["name"] else ""
            out.append(
                f"- `#{s['seq']}` {s['role']}{name} — {_cut(s['content'] or '', 160)}"
            )
    out.append("")

    out.append("## Tool attempts")
    attempts = store.list_attempts(run_id)
    if not attempts:
        out.append("- (none)")
    for a in attempts:
        out.append(
            f"- `{a['tool_call_id']}` {a['name']} → **{a['status']}** —"
            f" {_cut(a['result'] or '', 120)}"
        )
    out.append("")

    out.append("## Waits")
    waits = store.list_waits(run_id)
    if not waits:
        out.append("- (none)")
    for w in waits:
        due = f" (due {_ts(w['due_at'])})" if w["due_at"] is not None else ""
        resolution = f" → {w['resolution']}" if w["resolution"] else ""
        out.append(f"- #{w['id']} {w['kind']} → {w['status']}{due}{resolution}")
    out.append("")

    out.append("## Events")
    for e in store.list_events(run_id):
        out.append(
            f"- {_ts(e['created_at'])} `{e['type']}` {_cut(e['payload'] or '', 140)}"
        )
    out.append("")
    return "\n".join(out)
