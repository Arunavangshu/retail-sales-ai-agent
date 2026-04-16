from __future__ import annotations

from pathlib import Path

import pandas as pd

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features
from retail_sales_agent.features.engineering import build_inference_frame
from retail_sales_agent.models.forecaster import SalesForecaster


def run_inference(config_path: str | Path = "configs/base.yaml") -> Path:
    cfg = load_config(config_path)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(cfg.raw_data_dir)

    train = merge_common_features(tables["train"], tables)
    test = merge_common_features(tables["test"], tables)

    test_features = build_inference_frame(test, train)

    model_path = cfg.artifacts_dir / "sales_forecaster.joblib"
    model = SalesForecaster.load(model_path)

    preds = model.predict(test_features)

    submission = tables["sample_submission"].copy()
    submission["sales"] = preds

    submission_path = cfg.artifacts_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)

    detail_cols = [
        "id",
        "date",
        "store_nbr",
        "family",
        "onpromotion",
        "is_holiday",
        "is_event_day",
        "is_makeup_workday",
        "is_weekend",
    ]
    available_cols = [c for c in detail_cols if c in test_features.columns]
    detail = test_features[available_cols].copy()
    detail["sales_pred"] = preds
    detail.to_csv(cfg.artifacts_dir / "test_predictions_detailed.csv", index=False)

    return submission_path
