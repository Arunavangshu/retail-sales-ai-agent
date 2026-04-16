from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import typer
from rich import print

from retail_sales_agent.agent.memory import AgentMemoryStore, summarize_memory
from retail_sales_agent.agent.recommender import build_agent_report
from retail_sales_agent.analysis.eda import run_full_eda
from retail_sales_agent.config import load_config
from retail_sales_agent.pipeline.predict import run_inference
from retail_sales_agent.pipeline.train import run_training

app = typer.Typer(help="Retail sales forecasting and recommendation CLI")


@app.command()
def train(config: str = "configs/base.yaml") -> None:
    metrics = run_training(config)
    print("[green]Training complete[/green]")
    print(json.dumps(metrics, indent=2))


@app.command()
def predict(config: str = "configs/base.yaml") -> None:
    out_path = run_inference(config)
    print(f"[green]Submission generated:[/green] {out_path}")


@app.command()
def explain(config: str = "configs/base.yaml") -> None:
    cfg = load_config(config)

    pred_path = cfg.artifacts_dir / "test_predictions_detailed.csv"
    fi_path = cfg.artifacts_dir / "feature_importance.csv"

    if not pred_path.exists() or not fi_path.exists():
        raise typer.BadParameter("Run training and prediction before explanation.")

    pred_df = pd.read_csv(pred_path)
    fi_df = pd.read_csv(fi_path)

    report = build_agent_report(pred_df, fi_df)

    memory = AgentMemoryStore(cfg.memory_path)
    memory.append(report)

    print("[cyan]Explanations[/cyan]")
    for line in report["explanations"]:
        print(f"- {line}")

    print("[cyan]Recommendations[/cyan]")
    for line in report["recommendations"]:
        print(f"- {line}")


@app.command("memory")
def show_memory(config: str = "configs/base.yaml", recent: int = 10) -> None:
    cfg = load_config(config)
    store = AgentMemoryStore(cfg.memory_path)
    rows = store.recent(recent)
    summary = summarize_memory(rows)

    print(f"[green]Memory records:[/green] {summary['count']}")
    for action, count in summary["most_common_actions"]:
        print(f"- {count}x {action}")


@app.command()
def eda(config: str = "configs/base.yaml") -> None:
    outputs = run_full_eda(config)
    print("[green]EDA complete[/green]")
    for key, value in outputs.items():
        print(f"- {key}: {value}")


if __name__ == "__main__":
    app()
