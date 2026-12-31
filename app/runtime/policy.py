"""Tool approval policy: allow / ask / deny per tool name.

Defaults (from the project plan): shell/code-editing tools need a human OK; everything
else is allowed. ``ask_human`` is not decided here - the engine always turns it into an
input wait so the daemon never blocks on input().

Override by creating config/runtime.toml:

    ask  = ["python_execute", "str_replace_editor"]
    deny = []
    # allow = [...]  # if present, any tool not listed here is denied
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Set


ALLOW = "allow"
ASK = "ask"
DENY = "deny"

DEFAULT_ASK = frozenset({"python_execute", "str_replace_editor"})
DEFAULT_DENY = frozenset()

POLICY_PATH = Path(__file__).resolve().parents[2] / "config" / "runtime.toml"


@dataclass
class Policy:
    ask: Set[str] = field(default_factory=lambda: set(DEFAULT_ASK))
    deny: Set[str] = field(default_factory=lambda: set(DEFAULT_DENY))
    allow: Optional[Set[str]] = None  # whitelist mode when set

    def decide(self, tool_name: str) -> str:
        if tool_name in self.deny:
            return DENY
        if tool_name in self.ask:
            return ASK
        if self.allow is not None and tool_name not in self.allow:
            return DENY
        return ALLOW

    @classmethod
    def from_toml(cls, path: "str | Path") -> "Policy":
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            ask=set(data.get("ask", DEFAULT_ASK)),
            deny=set(data.get("deny", DEFAULT_DENY)),
            allow=set(data["allow"]) if "allow" in data else None,
        )


def load_policy(path: Optional["str | Path"] = None) -> Policy:
    """Load config/runtime.toml when present, else the built-in defaults."""
    target = Path(path) if path is not None else POLICY_PATH
    if target.exists():
        return Policy.from_toml(target)
    return Policy()
