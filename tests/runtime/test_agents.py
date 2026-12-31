import pytest
from fakes import AppendLogTool, ScriptedLLM, call, make_factory, tool_reply

from app.runtime import store as st
from app.runtime.agents import ManusFactory
from app.runtime.daemon import run_daemon
from app.runtime.store import RunStore


class FakeAgent:
    def __init__(self, memory):
        self.memory = memory
        self._initialized = False
        self.cleaned = 0

    async def cleanup(self):
        self.cleaned += 1


def test_factory_without_mcp_builds_fresh_disabled_agents():
    factory = ManusFactory(agent_cls=FakeAgent)
    a1 = factory({"id": "r1"}, "m1")
    a2 = factory({"id": "r1"}, "m2")
    assert a1 is not a2
    assert a1._initialized is True and a1.memory == "m1"
    assert a2._initialized is True and a2.memory == "m2"


@pytest.mark.asyncio
async def test_factory_with_mcp_caches_swaps_memory_and_cleans_up():
    factory = ManusFactory(enable_mcp=True, agent_cls=FakeAgent)
    a1 = factory({"id": "r1"}, "m1")
    a2 = factory({"id": "r1"}, "m2")
    assert a1 is a2
    assert a1._initialized is False  # Manus.think() will connect MCP lazily
    assert a1.memory == "m2"

    await factory.release("r1")
    assert a1.cleaned == 1
    await factory.release("r1")  # idempotent
    assert a1.cleaned == 1

    b = factory({"id": "r2"}, "m3")
    c = factory({"id": "r3"}, "m4")
    await factory.aclose()
    assert b.cleaned == 1 and c.cleaned == 1


@pytest.mark.asyncio
async def test_daemon_releases_agent_once_run_leaves_queued(tmp_path):
    store = RunStore(tmp_path / "runs.db")
    try:
        run_id = store.create_run("release hook", max_steps=5)
        llm = ScriptedLLM(tool_reply([[call("A", "c1")]], final_text="done"))
        tool = AppendLogTool(log_path=str(tmp_path / "tool.log"))
        factory = make_factory(llm, tool)
        released = []

        async def release(rid):
            released.append(rid)

        executed = await run_daemon(store, factory, max_steps=3, release_agent=release)
        assert executed == 2
        assert store.get_run(run_id)["status"] == st.FINISHED
        # the queued step after the tool call does not release; the final one does
        assert released == [run_id]
    finally:
        store.close()
