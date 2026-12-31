"""Durable single-machine runtime built on top of OpenManus' ToolCallAgent.

Layout (W1):
    store.py   SQLite state: runs, steps, tool_attempts, waits, events, checkpoints
    engine.py  one durable step: rebuild memory -> think() -> durable_act() -> persist
    daemon.py  claim queued runs, run steps, recover runs left by a dead process
    cli.py     submit / daemon / list / status

Not here yet (next milestones): approval waits, timers/external wakeups, token budget
enforcement is minimal (paused_budget), trace rendering, context compaction.
"""
