from app.runtime import store as st
from app.runtime.store import RunStore
from app.schema import Message


def test_create_claim_and_recover(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("goal", max_steps=3)
    assert store.get_run(run_id)["status"] == st.QUEUED

    claimed = store.claim_next_queued()
    assert claimed["id"] == run_id and claimed["status"] == st.RUNNING
    assert store.claim_next_queued() is None

    assert store.recover_stale_runs() == [(run_id, st.QUEUED)]
    assert store.get_run(run_id)["status"] == st.QUEUED
    assert store.list_runs()[0]["id"] == run_id
    store.close()


def test_recover_with_pending_attempt_parks_run(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("goal")
    store.claim_next_queued()
    store.begin_attempt(run_id, "c1", "append_log", '{"value": "A"}')

    assert store.recover_stale_runs() == [(run_id, st.PAUSED_INTERRUPTED)]
    assert store.pending_attempts(run_id)[0]["tool_call_id"] == "c1"
    assert store.claim_next_queued() is None
    store.close()


def test_append_message_dedupes_tool_replies(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("goal")
    assert store.append_message(run_id, Message.user_message("hi")) == 1
    tool = Message.tool_message(content="result", name="append_log", tool_call_id="c1")
    assert store.append_message(run_id, tool) == 2
    assert (
        store.append_message(run_id, tool) is None
    )  # replay of the same call is a no-op

    rows = store.list_steps(run_id)
    assert [r["seq"] for r in rows] == [1, 2]
    assert rows[1]["tool_call_id"] == "c1"
    store.close()


def test_events_are_appended_in_order(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("goal")
    store.add_event(run_id, "custom", {"a": 1})
    types = [e["type"] for e in store.list_events(run_id)]
    assert types == ["run_created", "custom"]
    store.close()
