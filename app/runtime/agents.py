"""Agent factory for the runtime daemon, with opt-in MCP support.

The runtime rebuilds the message list from SQLite for every step. A fresh Manus
per step is fine when MCP is off (it only wires the built-in tools), but with MCP
on, Manus.think() would connect every configured server on *every* step and never
run cleanup. ManusFactory caches one Manus per run while the run keeps making
progress; run_daemon calls ``release`` once the run parks or ends and ``aclose``
on shutdown, so MCP servers (e.g. the browser-use stdio process) are disconnected.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from app.logger import logger


class ManusFactory:
    """Build Manus agents for ``run_daemon``; pass as ``make_agent``."""

    def __init__(
        self,
        *,
        enable_mcp: bool = False,
        agent_cls: Optional[Callable[..., Any]] = None,
    ):
        self.enable_mcp = enable_mcp
        self._agent_cls = agent_cls  # tests inject a fake agent class
        self._agents: Dict[str, Any] = {}

    def _new_agent(self, memory: Any) -> Any:
        cls = self._agent_cls
        if cls is None:
            from app.agent.manus import Manus

            cls = Manus
        return cls(memory=memory)

    def __call__(self, run: Any, memory: Any) -> Any:
        if not self.enable_mcp:
            agent = self._new_agent(memory)
            # skip Manus.think()'s lazy initialize_mcp_servers() (manus.py:197-203)
            agent._initialized = True
            return agent

        run_id = run["id"]
        agent = self._agents.get(run_id)
        if agent is None:
            agent = self._new_agent(memory)
            self._agents[run_id] = agent
        else:
            agent.memory = memory
        return agent

    async def release(self, run_id: str) -> None:
        """Disconnect and drop the cached agent of a parked/finished run."""
        agent = self._agents.pop(run_id, None)
        if agent is None:
            return
        try:
            await agent.cleanup()
        except Exception as exc:  # cleanup must never break the daemon loop
            logger.warning(f"[runtime] cleanup failed for run {run_id}: {exc!r}")

    async def aclose(self) -> None:
        """Release every cached agent (daemon shutdown)."""
        for run_id in list(self._agents):
            await self.release(run_id)
