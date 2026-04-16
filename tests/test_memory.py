from pathlib import Path

from retail_sales_agent.agent.memory import AgentMemoryStore, summarize_memory


def test_memory_append_and_read(tmp_path: Path) -> None:
    path = tmp_path / "agent_memory.jsonl"
    store = AgentMemoryStore(path)
    store.append({"recommendations": ["Action A"]})

    rows = store.read_all()
    assert len(rows) == 1
    assert rows[0]["recommendations"] == ["Action A"]


def test_memory_summary(tmp_path: Path) -> None:
    path = tmp_path / "agent_memory.jsonl"
    store = AgentMemoryStore(path)
    store.append({"recommendations": ["Action A", "Action B"]})
    store.append({"recommendations": ["Action A"]})

    summary = summarize_memory(store.read_all())
    assert summary["count"] == 2
    assert summary["most_common_actions"][0][0] == "Action A"
