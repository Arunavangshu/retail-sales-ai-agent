from __future__ import annotations

"""Run targeted feature ablation experiments against a fixed validation split."""

import argparse
from datetime import timedelta
from pathlib import Path

import pandas as pd

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features
from retail_sales_agent.evaluation.metrics import rmsle
from retail_sales_agent.features.engineering import build_training_frame, get_feature_columns
from retail_sales_agent.models.forecaster import SalesForecaster


def _run_single_experiment(
    name: str,
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    cfg,
    n_estimators: int,
) -> dict[str, float | str]:
    """Train one ablation variant and return headline metrics."""
    model = SalesForecaster(
        categorical_features=cat_cols,
        numeric_features=num_cols,
        random_state=cfg.random_state,
        n_estimators=n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
    )
    model.fit(train_df)
    preds = model.predict(valid_df)
    score = rmsle(valid_df["sales"].values, preds)

    return {
        "experiment": name,
        "rmsle": float(score),
        "n_features": float(len(cat_cols) + len(num_cols)),
    }


def run_ablation(
    config_path: str | Path = "configs/base.yaml",
    sample_frac: float = 1.0,
    n_estimators_override: int | None = None,
) -> pd.DataFrame:
    """Execute all ablation variants and persist a ranked results table."""
    cfg = load_config(config_path)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)

    tables = load_raw_tables(cfg.raw_data_dir)
    train = merge_common_features(tables["train"], tables)
    train = build_training_frame(train)

    cutoff = train["date"].max() - timedelta(days=cfg.validation_days)
    train_df = train[train["date"] <= cutoff].copy()
    valid_df = train[train["date"] > cutoff].copy()

    if sample_frac < 1.0:
        # Keep experiments fast and reproducible for local iteration.
        train_df = train_df.sample(frac=sample_frac, random_state=cfg.random_state)
        valid_df = valid_df.sample(frac=sample_frac, random_state=cfg.random_state)

    cat_cols, num_cols = get_feature_columns()

    n_estimators = int(n_estimators_override) if n_estimators_override is not None else int(cfg.n_estimators)

    experiments = {
        "full_model": list(num_cols),
        "without_is_1st_jan": [c for c in num_cols if c != "is_1st_jan"],
        "without_store_footprint": [
            c for c in num_cols if c not in {"stores_in_state", "stores_in_city", "stores_in_cluster"}
        ],
        "without_store_age_days": [c for c in num_cols if c != "store_age_days"],
        "without_new_features": [
            c
            for c in num_cols
            if c not in {"is_1st_jan", "stores_in_state", "stores_in_city", "stores_in_cluster", "store_age_days"}
        ],
    }

    rows: list[dict[str, float | str]] = []
    for name, exp_num_cols in experiments.items():
        rows.append(_run_single_experiment(name, train_df, valid_df, cat_cols, exp_num_cols, cfg, n_estimators))

    result = pd.DataFrame(rows).sort_values("rmsle", ascending=True).reset_index(drop=True)
    best = float(result.loc[0, "rmsle"])
    result["delta_vs_best"] = result["rmsle"] - best

    out_path = cfg.artifacts_dir / "ablation_rmsle.csv"
    result.to_csv(out_path, index=False)

    print(f"ablation_results: {out_path}")
    print(f"sample_frac: {sample_frac}")
    print(f"n_estimators: {n_estimators}")
    print(f"train_rows: {len(train_df)}")
    print(f"valid_rows: {len(valid_df)}")
    print(result.to_string(index=False))

    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run feature ablation experiments.")
    parser.add_argument("--config", default="configs/base.yaml", help="Path to config file")
    parser.add_argument("--sample-frac", type=float, default=1.0, help="Sample fraction for train/valid, e.g. 0.2")
    parser.add_argument("--n-estimators", type=int, default=None, help="Override number of trees for faster experiments")
    args = parser.parse_args()

    run_ablation(
        config_path=args.config,
        sample_frac=args.sample_frac,
        n_estimators_override=args.n_estimators,
    )
