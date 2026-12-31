import pytest

from app.runtime.daemon import run_daemon
from app.runtime.store import RunStore
from app.runtime.trace import render_trace

from fakes import AppendLogTool, ScriptedLLM, call, make_factory, tool_reply


@pytest.mark.asyncio
async def test_render_trace_contains_timeline(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    run_id = store.create_run("trace me", max_steps=5)
    llm = ScriptedLLM(
        tool_reply([[call("A", "c1")]], final_text="all done")
    )
    tool = AppendLogTool(log_path=str(tmp_path / "tool.log"))

    await run_daemon(store, make_factory(llm, tool), max_steps=10)

    text = render_trace(store, run_id)
    assert text.startswith(f"# Run `{run_id}`")
    assert "trace me" in text
    assert "status: **finished**" in text
    assert "## Messages" in text and "append_log" in text
    assert "## Tool attempts" in text and "**done**" in text
    assert "## Events" in text and "run_finished" in text
    assert "## Waits" in text


def test_render_trace_unknown_run(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    with pytest.raises(KeyError):
        render_trace(store, "nope")
