from __future__ import annotations

from pathlib import Path

import pandas as pd

from retail_sales_agent.agent.simple_agent import RetailSalesAgent


def _write_min_config(path: Path, artifacts_dir: Path, memory_path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "project:",
                "  name: retail-sales-ai-agent",
                "  random_state: 42",
                "paths:",
                f"  raw_data_dir: {artifacts_dir}",
                f"  processed_data_dir: {artifacts_dir}",
                f"  artifacts_dir: {artifacts_dir}",
                f"  memory_path: {memory_path}",
                "training:",
                "  validation_days: 30",
            ]
        ),
        encoding="utf-8",
    )


def test_apply_event_adjustments_writes_adjusted_submission(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)

    config_path = tmp_path / "config.yaml"
    memory_path = tmp_path / "memory" / "agent_memory.jsonl"
    _write_min_config(config_path, artifacts_dir, memory_path)

    pd.DataFrame(
        [
            {
                "id": 1,
                "sales_pred": 100.0,
                "onpromotion": 1,
                "is_holiday": 1,
                "is_event_day": 0,
                "is_makeup_workday": 0,
                "is_weekend": 1,
            },
            {
                "id": 2,
                "sales_pred": 100.0,
                "onpromotion": 0,
                "is_holiday": 0,
                "is_event_day": 1,
                "is_makeup_workday": 0,
                "is_weekend": 0,
            },
        ]
    ).to_csv(artifacts_dir / "test_predictions_detailed.csv", index=False)

    pd.DataFrame([{"id": 1, "sales": 0.0}, {"id": 2, "sales": 0.0}]).to_csv(
        artifacts_dir / "submission.csv", index=False
    )

    agent = RetailSalesAgent(config_path)
    out = agent.apply_event_adjustments(
        {
            "holiday": 1.10,
            "event_day": 1.20,
            "makeup_workday": 1.0,
            "promo_weekend": 1.05,
        }
    )

    adjusted = pd.read_csv(out["adjusted_submission_path"])

    # id=1: 100 * 1.10 * 1.05 = 115.5
    # id=2: 100 * 1.20 = 120.0
    assert adjusted.loc[adjusted["id"] == 1, "sales"].iloc[0] == 115.5
    assert adjusted.loc[adjusted["id"] == 2, "sales"].iloc[0] == 120.0


def test_run_supports_disabling_event_adjustments(tmp_path: Path, monkeypatch) -> None:
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True)

    config_path = tmp_path / "config.yaml"
    memory_path = tmp_path / "memory" / "agent_memory.jsonl"
    _write_min_config(config_path, artifacts_dir, memory_path)

    agent = RetailSalesAgent(config_path)

    monkeypatch.setattr(
        agent,
        "forecast_sales",
        lambda train_first=False: {
            "trained": train_first,
            "training_metrics": None,
            "submission_path": str(artifacts_dir / "submission.csv"),
        },
    )
    monkeypatch.setattr(
        agent,
        "explain_trends",
        lambda: {
            "explanations": ["x"],
            "recommendations": ["y"],
            "summary": {"forecast_rows": 1, "avg_forecast": 1.0},
        },
    )

    called = {"value": False}

    def _mark_called(*args, **kwargs):
        called["value"] = True
        return {"adjusted_submission_path": "dummy"}

    monkeypatch.setattr(agent, "apply_event_adjustments", _mark_called)

    result = agent.run(enable_event_adjustments=False)

    assert called["value"] is False
    assert result["event_adjustments"] is None
    assert result["memory_summary"]["count"] == 1
