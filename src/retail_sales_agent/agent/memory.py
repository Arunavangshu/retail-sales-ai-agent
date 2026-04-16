from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class AgentMemoryStore:
    path: Path

    def append(self, payload: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def recent(self, n: int = 5) -> list[dict[str, Any]]:
        rows = self.read_all()
        return rows[-n:]


def summarize_memory(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"count": 0, "most_common_actions": []}

    actions: dict[str, int] = {}
    for row in records:
        for rec in row.get("recommendations", []):
            action = str(rec)
            actions[action] = actions.get(action, 0) + 1

    top_actions = sorted(actions.items(), key=lambda kv: kv[1], reverse=True)[:5]
    return {"count": len(records), "most_common_actions": top_actions}
