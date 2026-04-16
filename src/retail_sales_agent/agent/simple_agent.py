from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from retail_sales_agent.agent.memory import AgentMemoryStore, summarize_memory
from retail_sales_agent.agent.recommender import build_agent_report
from retail_sales_agent.config import load_config
from retail_sales_agent.pipeline.predict import run_inference
from retail_sales_agent.pipeline.train import run_training


class RetailSalesAgent:
    """Minimal orchestrator for forecasting, explanation, recommendation, and memory."""

    def __init__(self, config_path: str | Path = "configs/base.yaml") -> None:
        self.config_path = str(config_path)
        self.cfg = load_config(config_path)
        self.memory = AgentMemoryStore(self.cfg.memory_path)

    def forecast_sales(self, train_first: bool = False) -> dict[str, Any]:
        training_metrics: dict[str, float | str] | None = None
        if train_first:
            training_metrics = run_training(self.config_path)

        submission_path = run_inference(self.config_path)

        return {
            "trained": train_first,
            "training_metrics": training_metrics,
            "submission_path": str(submission_path),
        }

    def apply_event_adjustments(
        self,
        rules: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        """Apply simple business-event multipliers to forecasted sales.

        This is a lightweight policy layer for learning purposes.
        """
        pred_path = self.cfg.artifacts_dir / "test_predictions_detailed.csv"
        submission_path = self.cfg.artifacts_dir / "submission.csv"

        if not pred_path.exists() or not submission_path.exists():
            missing = [str(p) for p in [pred_path, submission_path] if not p.exists()]
            raise FileNotFoundError(
                "Missing required artifacts for event adjustment. "
                "Run forecasting first. Missing: "
                f"{missing}"
            )

        multipliers = {
            "holiday": 1.08,
            "event_day": 1.05,
            "makeup_workday": 0.98,
            "promo_weekend": 1.03,
        }
        if rules:
            multipliers.update(rules)

        pred_df = pd.read_csv(pred_path)
        pred_df["sales_pred_adjusted"] = pred_df["sales_pred"].astype(float)

        if "is_holiday" in pred_df.columns:
            pred_df.loc[pred_df["is_holiday"] == 1, "sales_pred_adjusted"] *= multipliers["holiday"]
        if "is_event_day" in pred_df.columns:
            pred_df.loc[pred_df["is_event_day"] == 1, "sales_pred_adjusted"] *= multipliers["event_day"]
        if "is_makeup_workday" in pred_df.columns:
            pred_df.loc[pred_df["is_makeup_workday"] == 1, "sales_pred_adjusted"] *= multipliers["makeup_workday"]
        if {"onpromotion", "is_weekend"}.issubset(pred_df.columns):
            mask = (pred_df["onpromotion"] > 0) & (pred_df["is_weekend"] == 1)
            pred_df.loc[mask, "sales_pred_adjusted"] *= multipliers["promo_weekend"]

        pred_df["sales_pred_adjusted"] = pred_df["sales_pred_adjusted"].clip(lower=0)

        adjusted_detail_path = self.cfg.artifacts_dir / "test_predictions_adjusted_detailed.csv"
        pred_df.to_csv(adjusted_detail_path, index=False)

        submission = pd.read_csv(submission_path)
        adjusted_map = pred_df[["id", "sales_pred_adjusted"]].rename(columns={"sales_pred_adjusted": "sales"})
        adjusted_submission = submission.drop(columns=["sales"], errors="ignore").merge(adjusted_map, on="id", how="left")
        adjusted_submission["sales"] = adjusted_submission["sales"].fillna(0.0)

        adjusted_submission_path = self.cfg.artifacts_dir / "submission_event_adjusted.csv"
        adjusted_submission.to_csv(adjusted_submission_path, index=False)

        adjustment_ratio = float(
            pred_df["sales_pred_adjusted"].mean() / pred_df["sales_pred"].mean()
        ) if float(pred_df["sales_pred"].mean()) > 0 else 1.0

        return {
            "adjusted_submission_path": str(adjusted_submission_path),
            "adjusted_detail_path": str(adjusted_detail_path),
            "avg_adjustment_ratio": adjustment_ratio,
            "rules": multipliers,
        }

    def explain_trends(self) -> dict[str, Any]:
        pred_path = self.cfg.artifacts_dir / "test_predictions_detailed.csv"
        fi_path = self.cfg.artifacts_dir / "feature_importance.csv"

        if not pred_path.exists() or not fi_path.exists():
            missing = [str(p) for p in [pred_path, fi_path] if not p.exists()]
            raise FileNotFoundError(
                "Missing required artifacts for explanation. "
                "Run forecasting first. Missing: "
                f"{missing}"
            )

        pred_df = pd.read_csv(pred_path)
        fi_df = pd.read_csv(fi_path)
        return build_agent_report(pred_df, fi_df)

    def learn_from_run(self, report: dict[str, Any]) -> dict[str, Any]:
        self.memory.append(report)
        return summarize_memory(self.memory.recent(20))

    def run(self, train_first: bool = False, enable_event_adjustments: bool = True) -> dict[str, Any]:
        forecast_output = self.forecast_sales(train_first=train_first)
        adjustment_output: dict[str, Any] | None = None
        if enable_event_adjustments:
            adjustment_output = self.apply_event_adjustments()

        report = self.explain_trends()
        memory_payload = {**report, "event_adjustments": adjustment_output}
        memory_summary = self.learn_from_run(memory_payload)

        return {
            "forecast": forecast_output,
            "event_adjustments": adjustment_output,
            "explanations": report.get("explanations", []),
            "recommendations": report.get("recommendations", []),
            "memory_summary": memory_summary,
        }
