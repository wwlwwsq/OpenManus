"""SQLite-backed run store for the durable runtime.

One file in WAL mode. This module knows nothing about OpenAI or OpenManus:
plain tables plus short transactions, so another process (``status``) can read
while the daemon writes.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, List, Optional, Tuple

from app.schema import Message


# runs.status
QUEUED = "queued"
RUNNING = "running"
WAITING_APPROVAL = "waiting_approval"
WAITING_INPUT = "waiting_input"
WAITING_TIMER = "waiting_timer"
PAUSED_INTERRUPTED = "paused_interrupted"
PAUSED_BUDGET = "paused_budget"
FINISHED = "finished"
FAILED = "failed"
CANCELLED = "cancelled"

# tool_attempts.status
ATTEMPT_PENDING = "pending"  # intent row written, outcome unknown
ATTEMPT_DONE = "done"
ATTEMPT_DENIED = "denied"  # refused by policy or by a human
ATTEMPT_SKIPPED = "skipped"  # pending call skipped by a human after a crash
ATTEMPT_PENDING_APPROVAL = "pending_approval"
ATTEMPT_APPROVED = "approved"
ATTEMPT_PENDING_INPUT = "pending_input"
FINAL_ATTEMPT_STATUSES = (ATTEMPT_DONE, ATTEMPT_DENIED, ATTEMPT_SKIPPED)

# waits.kind / waits.status
WAIT_APPROVAL = "approval"
WAIT_INPUT = "input"
WAIT_TIMER = "timer"
WAIT_PENDING = "pending"
WAIT_RESOLVED = "resolved"
WAIT_FIRED = "fired"
WAIT_CANCELLED = "cancelled"

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id           TEXT PRIMARY KEY,
    goal         TEXT NOT NULL,
    status       TEXT NOT NULL,
    phase        TEXT,
    tokens_used  INTEGER NOT NULL DEFAULT 0,
    token_budget INTEGER,
    max_steps    INTEGER NOT NULL DEFAULT 20,
    step_count   INTEGER NOT NULL DEFAULT 0,
    created_at   REAL NOT NULL,
    updated_at   REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    run_id       TEXT NOT NULL,
    seq          INTEGER NOT NULL,
    role         TEXT NOT NULL,
    content      TEXT,
    tool_calls   TEXT,
    tool_call_id TEXT,
    name         TEXT,
    created_at   REAL NOT NULL,
    PRIMARY KEY (run_id, seq)
);

CREATE TABLE IF NOT EXISTS tool_attempts (
    run_id       TEXT NOT NULL,
    tool_call_id TEXT NOT NULL,
    name         TEXT NOT NULL,
    args         TEXT NOT NULL,
    status       TEXT NOT NULL,
    result       TEXT,
    created_at   REAL NOT NULL,
    finished_at  REAL,
    PRIMARY KEY (run_id, tool_call_id)
);

CREATE TABLE IF NOT EXISTS waits (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id      TEXT NOT NULL,
    kind        TEXT NOT NULL,
    payload     TEXT,
    due_at      REAL,
    status      TEXT NOT NULL DEFAULT 'pending',
    resolution  TEXT,
    created_at  REAL NOT NULL,
    resolved_at REAL
);

CREATE TABLE IF NOT EXISTS events (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT,
    type       TEXT NOT NULL,
    payload    TEXT,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS checkpoints (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id     TEXT NOT NULL,
    upto_seq   INTEGER NOT NULL,
    data       TEXT NOT NULL,
    created_at REAL NOT NULL
);
"""


def _now() -> float:
    return time.time()


class RunStore:
    """Single-file SQLite store. Every public method commits before returning."""

    def __init__(self, path: "str | Path"):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, isolation_level=None, timeout=30)
        self.conn.row_factory = sqlite3.Row
        # durability: WAL lets readers run during writes; FULL fsyncs every commit.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=FULL")
        self.conn.execute("PRAGMA busy_timeout=30000")
        self.conn.executescript(SCHEMA)

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Connection]:
        self.conn.execute("BEGIN IMMEDIATE")
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")

    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Public explicit transaction: ``with store.transaction() as conn: ...``."""
        return self._tx()

    # ------------------------------------------------------------------ runs

    def create_run(
        self,
        goal: str,
        *,
        max_steps: int = 20,
        token_budget: Optional[int] = None,
        run_id: Optional[str] = None,
    ) -> str:
        run_id = run_id or uuid.uuid4().hex[:12]
        now = _now()
        self.conn.execute(
            "INSERT INTO runs (id, goal, status, phase, token_budget, max_steps, created_at, updated_at)"
            " VALUES (?,?,?,?,?,?,?,?)",
            (run_id, goal, QUEUED, None, token_budget, max_steps, now, now),
        )
        self.add_event(run_id, "run_created", {"goal": goal})
        return run_id

    def get_run(self, run_id: str) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()

    def list_runs(self, limit: int = 50) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()

    def claim_next_queued(self) -> Optional[sqlite3.Row]:
        """Atomically move the oldest queued run to running and return it."""
        with self._tx() as conn:
            row = conn.execute(
                "SELECT id FROM runs WHERE status=? ORDER BY created_at, id LIMIT 1",
                (QUEUED,),
            ).fetchone()
            if row is None:
                return None
            conn.execute(
                "UPDATE runs SET status=?, updated_at=? WHERE id=?",
                (RUNNING, _now(), row["id"]),
            )
            run_id = row["id"]
        return self.get_run(run_id)

    def set_status(self, run_id: str, status: str) -> None:
        self.conn.execute(
            "UPDATE runs SET status=?, updated_at=? WHERE id=?",
            (status, _now(), run_id),
        )

    def set_phase(self, run_id: str, phase: Optional[str]) -> None:
        self.conn.execute(
            "UPDATE runs SET phase=?, updated_at=? WHERE id=?",
            (phase, _now(), run_id),
        )

    def add_tokens(self, run_id: str, tokens: int) -> None:
        if tokens:
            self.conn.execute(
                "UPDATE runs SET tokens_used = tokens_used + ?, updated_at=? WHERE id=?",
                (tokens, _now(), run_id),
            )

    def bump_step_count(self, run_id: str) -> int:
        row = self.conn.execute(
            "UPDATE runs SET step_count = step_count + 1, updated_at=? WHERE id=?"
            " RETURNING step_count",
            (_now(), run_id),
        ).fetchone()
        return int(row["step_count"])

    def finish_run(self, run_id: str, reason: str) -> None:
        self.conn.execute(
            "UPDATE runs SET status=?, phase=NULL, updated_at=? WHERE id=?",
            (FINISHED, _now(), run_id),
        )
        self.add_event(run_id, "run_finished", {"reason": reason})

    def recover_stale_runs(self) -> List[Tuple[str, str]]:
        """A run left in ``running`` belongs to a dead process.

        If a tool attempt is still ``pending`` the tool may have had a side effect we
        cannot prove either way, so the run parks as paused_interrupted and waits for a
        human (``om resume --retry-pending | --skip-pending``). Otherwise it goes back
        to the queue and is simply redone.
        """
        stale = self.conn.execute(
            "SELECT id FROM runs WHERE status=?", (RUNNING,)
        ).fetchall()
        recovered: List[Tuple[str, str]] = []
        for row in stale:
            run_id = row["id"]
            if self.pending_attempts(run_id):
                self.set_status(run_id, PAUSED_INTERRUPTED)
                self.set_phase(run_id, None)
                self.add_event(run_id, "recovered_paused_interrupted")
                recovered.append((run_id, PAUSED_INTERRUPTED))
            else:
                self.set_status(run_id, QUEUED)
                self.set_phase(run_id, None)
                self.add_event(run_id, "recovered_requeued")
                recovered.append((run_id, QUEUED))
        return recovered

    # ----------------------------------------------------------------- steps

    def append_message(self, run_id: str, message: Message) -> Optional[int]:
        """Append one message to the run's event history.

        Tool messages are deduplicated by tool_call_id: a replayed tool call (whose
        attempt was already done before a crash) must not add its reply twice.
        """
        role = (
            message.role.value if hasattr(message.role, "value") else str(message.role)
        )
        tool_calls = None
        if message.tool_calls:
            tool_calls = json.dumps(
                [tc.model_dump() for tc in message.tool_calls], ensure_ascii=False
            )
        with self._tx() as conn:
            if role == "tool" and message.tool_call_id:
                exists = conn.execute(
                    "SELECT 1 FROM steps WHERE run_id=? AND role='tool' AND tool_call_id=?",
                    (run_id, message.tool_call_id),
                ).fetchone()
                if exists:
                    return None
            seq = int(
                conn.execute(
                    "SELECT COALESCE(MAX(seq), 0) + 1 FROM steps WHERE run_id=?",
                    (run_id,),
                ).fetchone()[0]
            )
            conn.execute(
                "INSERT INTO steps (run_id, seq, role, content, tool_calls, tool_call_id, name, created_at)"
                " VALUES (?,?,?,?,?,?,?,?)",
                (
                    run_id,
                    seq,
                    role,
                    message.content,
                    tool_calls,
                    message.tool_call_id,
                    message.name,
                    _now(),
                ),
            )
            return seq

    def list_steps(self, run_id: str) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM steps WHERE run_id=? ORDER BY seq", (run_id,)
        ).fetchall()

    # ---------------------------------------------------------- tool attempts

    def get_attempt(self, run_id: str, tool_call_id: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tool_attempts WHERE run_id=? AND tool_call_id=?",
            (run_id, tool_call_id),
        ).fetchone()

    def begin_attempt(
        self,
        run_id: str,
        tool_call_id: str,
        name: str,
        args: Any,
        *,
        status: str = ATTEMPT_PENDING,
    ) -> None:
        """Write the intent row *before* running the tool (crash marker)."""
        payload = (
            args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        )
        self.conn.execute(
            "INSERT INTO tool_attempts (run_id, tool_call_id, name, args, status, created_at)"
            " VALUES (?,?,?,?,?,?)",
            (run_id, tool_call_id, name, payload, status, _now()),
        )

    def begin_wait(
        self,
        run_id: str,
        tool_call_id: str,
        name: str,
        args: Any,
        *,
        kind: str,
        attempt_status: str,
        payload: dict,
    ) -> int:
        """Atomically record a pending attempt plus the wait that blocks it."""
        now = _now()
        raw_args = (
            args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        )
        with self._tx() as conn:
            conn.execute(
                "INSERT INTO tool_attempts (run_id, tool_call_id, name, args, status, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (run_id, tool_call_id, name, raw_args, attempt_status, now),
            )
            cur = conn.execute(
                "INSERT INTO waits (run_id, kind, payload, due_at, status, created_at)"
                " VALUES (?,?,?,?,?,?)",
                (
                    run_id,
                    kind,
                    json.dumps(payload, ensure_ascii=False),
                    None,
                    WAIT_PENDING,
                    now,
                ),
            )
            wait_id = int(cur.lastrowid)
        return wait_id

    def set_attempt_status(self, run_id: str, tool_call_id: str, status: str) -> None:
        self.conn.execute(
            "UPDATE tool_attempts SET status=? WHERE run_id=? AND tool_call_id=?",
            (status, run_id, tool_call_id),
        )

    def finish_attempt(
        self, run_id: str, tool_call_id: str, result: str, status: str = ATTEMPT_DONE
    ) -> None:
        self.conn.execute(
            "UPDATE tool_attempts SET status=?, result=?, finished_at=?"
            " WHERE run_id=? AND tool_call_id=?",
            (status, result, _now(), run_id, tool_call_id),
        )

    def pending_attempts(self, run_id: str) -> List[sqlite3.Row]:
        """Attempts whose tool may have run but whose outcome is unknown."""
        return self.conn.execute(
            "SELECT * FROM tool_attempts WHERE run_id=? AND status=?",
            (run_id, ATTEMPT_PENDING),
        ).fetchall()

    def list_attempts(self, run_id: str) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM tool_attempts WHERE run_id=? ORDER BY created_at, tool_call_id",
            (run_id,),
        ).fetchall()

    # ----------------------------------------------------------------- waits

    def get_wait(self, wait_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM waits WHERE id=?", (wait_id,)
        ).fetchone()

    def list_waits(self, run_id: str) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM waits WHERE run_id=? ORDER BY id", (run_id,)
        ).fetchall()

    def pending_waits(
        self, run_id: Optional[str] = None, kind: Optional[str] = None
    ) -> List[sqlite3.Row]:
        sql = "SELECT * FROM waits WHERE status=?"
        params: List[Any] = [WAIT_PENDING]
        if run_id is not None:
            sql += " AND run_id=?"
            params.append(run_id)
        if kind is not None:
            sql += " AND kind=?"
            params.append(kind)
        sql += " ORDER BY id"
        return self.conn.execute(sql, params).fetchall()

    def pending_wait_for(
        self, run_id: str, tool_call_id: str, kind: str
    ) -> Optional[sqlite3.Row]:
        for w in self.pending_waits(run_id, kind):
            payload = json.loads(w["payload"] or "{}")
            if payload.get("tool_call_id") == tool_call_id:
                return w
        return None

    def fire_due_waits(self, now: Optional[float] = None) -> List[sqlite3.Row]:
        """Timers whose due_at passed: mark them fired and queue their waiting runs."""
        now = _now() if now is None else now
        with self._tx() as conn:
            rows = conn.execute(
                "SELECT * FROM waits WHERE kind=? AND status=? AND due_at IS NOT NULL AND due_at <= ?",
                (WAIT_TIMER, WAIT_PENDING, now),
            ).fetchall()
            for w in rows:
                conn.execute(
                    "UPDATE waits SET status=?, resolved_at=? WHERE id=?",
                    (WAIT_FIRED, now, w["id"]),
                )
                conn.execute(
                    "UPDATE runs SET status=?, updated_at=? WHERE id=? AND status=?",
                    (QUEUED, now, w["run_id"], WAITING_TIMER),
                )
        for w in rows:
            self.add_event(w["run_id"], "timer_fired", {"wait_id": w["id"]})
        return rows

    def seconds_until_next_due(self) -> Optional[float]:
        row = self.conn.execute(
            "SELECT MIN(due_at) AS d FROM waits WHERE kind=? AND status=?",
            (WAIT_TIMER, WAIT_PENDING),
        ).fetchone()
        if row is None or row["d"] is None:
            return None
        return max(0.0, float(row["d"]) - _now())

    # ------------------------------------------------------------ checkpoints

    def add_checkpoint(self, run_id: str, upto_seq: int, messages: List[dict]) -> int:
        cur = self.conn.execute(
            "INSERT INTO checkpoints (run_id, upto_seq, data, created_at) VALUES (?,?,?,?)",
            (run_id, upto_seq, json.dumps(messages, ensure_ascii=False), _now()),
        )
        return int(cur.lastrowid)

    def latest_checkpoint(self, run_id: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM checkpoints WHERE run_id=? ORDER BY id DESC LIMIT 1",
            (run_id,),
        ).fetchone()

    # ---------------------------------------------------------------- events

    def add_event(
        self, run_id: Optional[str], type_: str, payload: Optional[dict] = None
    ) -> None:
        self.conn.execute(
            "INSERT INTO events (run_id, type, payload, created_at) VALUES (?,?,?,?)",
            (
                run_id,
                type_,
                json.dumps(payload, ensure_ascii=False)
                if payload is not None
                else None,
                _now(),
            ),
        )

    def list_events(self, run_id: str) -> List[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM events WHERE run_id=? ORDER BY id", (run_id,)
        ).fetchall()
