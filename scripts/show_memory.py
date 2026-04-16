"""Inspect and summarize persisted agent memory records."""

from retail_sales_agent.agent.memory import AgentMemoryStore, summarize_memory
from retail_sales_agent.config import load_config


if __name__ == "__main__":
    cfg = load_config()
    store = AgentMemoryStore(cfg.memory_path)
    records = store.read_all()

    if not records:
        print("No memory records found yet. Run explain_and_recommend first.")
        raise SystemExit(0)

    summary = summarize_memory(records)

    print("Total memory records:", summary["count"])
    print("Most common actions:")
    for action, count in summary["most_common_actions"]:
        print(f"- {count}x {action}")
