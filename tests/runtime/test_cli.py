from app.runtime import store as st
from app.runtime.cli import main
from app.runtime.store import RunStore


def test_cli_submit_list_status(tmp_path, capsys):
    db = str(tmp_path / "runs.db")

    assert main(["--db", db, "submit", "hello world", "--max-steps", "3"]) == 0
    run_id = capsys.readouterr().out.strip()
    assert run_id

    assert main(["--db", db, "list"]) == 0
    out = capsys.readouterr().out
    assert run_id in out and "queued" in out

    assert main(["--db", db, "status", run_id]) == 0
    out = capsys.readouterr().out
    assert "hello world" in out
    assert "status=queued" in out
    assert "steps: 0/3" in out


def test_cli_submit_in_creates_timer_wait(tmp_path, capsys):
    db = str(tmp_path / "runs.db")
    assert main(["--db", db, "submit", "later", "--in", "3600"]) == 0
    run_id = capsys.readouterr().out.strip()

    store = RunStore(db)
    assert store.get_run(run_id)["status"] == st.WAITING_TIMER
    assert store.pending_waits(run_id, st.WAIT_TIMER)
    store.close()

    assert main(["--db", db, "waits"]) == 0
    out = capsys.readouterr().out
    assert "timer" in out and run_id in out


def test_cli_approve_no_resolves_wait(tmp_path, capsys):
    db = str(tmp_path / "runs.db")
    store = RunStore(db)
    run_id = store.create_run("needs approval")
    wait_id = store.begin_wait(
        run_id,
        "c1",
        "python_execute",
        "{}",
        kind=st.WAIT_APPROVAL,
        attempt_status=st.ATTEMPT_PENDING_APPROVAL,
        payload={"tool_call_id": "c1", "name": "python_execute", "args": "{}"},
    )
    store.set_status(run_id, st.WAITING_APPROVAL)
    store.close()

    assert main(["--db", db, "approve", str(wait_id), "no", "--reason", "nope"]) == 0
    assert "approved=False" in capsys.readouterr().out

    store = RunStore(db)
    attempt = store.get_attempt(run_id, "c1")
    assert attempt["status"] == st.ATTEMPT_DENIED and "nope" in attempt["result"]
    assert store.get_run(run_id)["status"] == st.QUEUED
    store.close()


def test_cli_trace_writes_markdown(tmp_path, capsys):
    db = str(tmp_path / "runs.db")
    store = RunStore(db)
    run_id = store.create_run("trace via cli")
    store.close()

    out_file = tmp_path / "trace.md"
    assert main(["--db", db, "trace", run_id, "--out", str(out_file)]) == 0
    assert "wrote" in capsys.readouterr().out
    text = out_file.read_text(encoding="utf-8")
    assert f"# Run `{run_id}`" in text and "trace via cli" in text
