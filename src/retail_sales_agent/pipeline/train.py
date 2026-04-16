from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import re
import time

import pandas as pd

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features
from retail_sales_agent.evaluation.metrics import r_squared, rmsle
from retail_sales_agent.features.engineering import (
    build_training_frame,
    get_feature_columns,
)
from retail_sales_agent.models.forecaster import SalesForecaster


def _run_single_model(
    train_df: pd.DataFrame,
    valid_df: pd.DataFrame,
    cat_cols: list[str],
    num_cols: list[str],
    model_type: str,
    cfg,
) -> tuple[SalesForecaster, float, pd.Series]:
    model = SalesForecaster(
        categorical_features=cat_cols,
        numeric_features=num_cols,
        model_type=model_type,
        random_state=cfg.random_state,
        n_estimators=cfg.n_estimators,
        max_depth=cfg.max_depth,
        min_samples_leaf=cfg.min_samples_leaf,
        verbose=1,
        lgbm_objective=cfg.lgbm_objective,
        lgbm_tweedie_variance_power=cfg.lgbm_tweedie_variance_power,
        enable_zero_correction=cfg.enable_zero_correction,
        zero_prob_threshold=cfg.zero_prob_threshold,
        zero_shrink_factor=cfg.zero_shrink_factor,
    )
    model.fit(train_df)
    valid_preds = model.predict(valid_df)
    score = rmsle(valid_df["sales"].values, valid_preds)
    return model, float(score), valid_preds


def _base_feature_from_ohe_name(feature_name: str, cat_cols: list[str]) -> str:
    if feature_name.startswith("num__"):
        return feature_name.replace("num__", "", 1)

    if feature_name.startswith("cat__"):
        raw = feature_name.replace("cat__", "", 1)
        for col in cat_cols:
            if raw == col or raw.startswith(f"{col}_"):
                return col
        return re.split(r"_", raw, maxsplit=1)[0]

    return feature_name


def _aggregate_feature_importance(fi: pd.DataFrame, cat_cols: list[str]) -> pd.DataFrame:
    out = fi.copy()
    out["base_feature"] = out["feature"].map(lambda f: _base_feature_from_ohe_name(str(f), cat_cols))
    agg = out.groupby("base_feature", as_index=False)["importance"].sum().sort_values("importance", ascending=False)
    total = float(agg["importance"].sum())
    agg["importance_share"] = agg["importance"] / total if total > 0 else 0.0
    return agg.reset_index(drop=True)


def _select_relevant_features(agg_importance: pd.DataFrame, cat_cols: list[str], num_cols: list[str]) -> tuple[list[str], list[str]]:
    selected = agg_importance.loc[agg_importance["importance_share"] >= 0.02, "base_feature"].tolist()
    if len(selected) < 8:
        selected = agg_importance.head(min(8, len(agg_importance)))["base_feature"].tolist()

    selected_set = set(selected)
    selected_cat = [c for c in cat_cols if c in selected_set]
    selected_num = [n for n in num_cols if n in selected_set]

    # Preserve model robustness if selection is too aggressive.
    if not selected_cat:
        selected_cat = cat_cols.copy()
    if not selected_num:
        selected_num = num_cols.copy()

    return selected_cat, selected_num


def run_training(config_path: str | Path = "configs/base.yaml") -> dict[str, float | str]:
    run_t0 = time.perf_counter()
    print(f"[train] Starting training with config: {config_path}", flush=True)
    cfg = load_config(config_path)
    cfg.artifacts_dir.mkdir(parents=True, exist_ok=True)
    print(
        "[train] Loaded config "
        f"(validation_days={cfg.validation_days}, n_estimators={cfg.n_estimators}, "
        f"max_depth={cfg.max_depth}, min_samples_leaf={cfg.min_samples_leaf})",
        flush=True,
    )

    t0 = time.perf_counter()
    tables = load_raw_tables(cfg.raw_data_dir)
    print(f"[train] Loaded raw tables in {time.perf_counter() - t0:.2f}s", flush=True)

    if cfg.max_train_rows and len(tables["train"]) > cfg.max_train_rows:
        print(
            f"[train] Applying raw train cap before merge: {len(tables['train'])} -> {cfg.max_train_rows}",
            flush=True,
        )
        tables["train"] = tables["train"].sample(cfg.max_train_rows, random_state=cfg.random_state).reset_index(drop=True)

    t0 = time.perf_counter()
    print("[train] Starting merge_common_features...", flush=True)
    train = merge_common_features(tables["train"], tables)
    print(f"[train] Merged common features in {time.perf_counter() - t0:.2f}s (rows={len(train)})", flush=True)

    t0 = time.perf_counter()
    print("[train] Starting build_training_frame...", flush=True)
    train = build_training_frame(train)
    print(f"[train] Built training frame in {time.perf_counter() - t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    print("[train] Creating time-based train/validation split...", flush=True)
    cutoff = train["date"].max() - timedelta(days=cfg.validation_days)
    train_df = train[train["date"] <= cutoff].copy()
    valid_df = train[train["date"] > cutoff].copy()

    if cfg.max_train_rows and len(train_df) > cfg.max_train_rows:
        train_df = train_df.sample(cfg.max_train_rows, random_state=cfg.random_state).reset_index(drop=True)
    print(
        "[train] Split data in "
        f"{time.perf_counter() - t0:.2f}s (train_rows={len(train_df)}, valid_rows={len(valid_df)})",
        flush=True,
    )

    cat_cols, num_cols = get_feature_columns(
        exclude_categorical=cfg.exclude_categorical_features,
        exclude_numeric=cfg.exclude_numeric_features,
    )
    print(
        f"[train] Using features: {len(cat_cols)} categorical, {len(num_cols)} numeric",
        flush=True,
    )
    if cfg.exclude_categorical_features or cfg.exclude_numeric_features:
        print(
            f"[train] Excluding categorical={list(cfg.exclude_categorical_features)} "
            f"numeric={list(cfg.exclude_numeric_features)}",
            flush=True,
        )

    model_type = cfg.model_type
    print(f"[train] Fitting model: {model_type}", flush=True)
    print(
        f"[train] Zero correction enabled={cfg.enable_zero_correction}, "
        f"threshold={cfg.zero_prob_threshold}, shrink={cfg.zero_shrink_factor}",
        flush=True,
    )
    if model_type == "lightgbm":
        print(
            f"[train] LightGBM objective={cfg.lgbm_objective}, "
            f"tweedie_variance_power={cfg.lgbm_tweedie_variance_power}",
            flush=True,
        )
    t0 = time.perf_counter()
    model, score, valid_preds = _run_single_model(train_df, valid_df, cat_cols, num_cols, model_type, cfg)
    print(f"[train] Finished model fit+predict in {time.perf_counter() - t0:.2f}s", flush=True)

    winner_score = rmsle(valid_df["sales"].values, valid_preds)
    winner_r2 = r_squared(valid_df["sales"].values, valid_preds)
    print(f"[train] Validation RMSLE: {winner_score:.6f}", flush=True)
    print(f"[train] Validation R-squared: {winner_r2:.6f}", flush=True)

    model_path = cfg.artifacts_dir / "sales_forecaster.joblib"
    t0 = time.perf_counter()
    model.save(model_path)
    print(f"[train] Saved model to {model_path} in {time.perf_counter() - t0:.2f}s", flush=True)

    t0 = time.perf_counter()
    winner_fi = model.feature_importance()
    winner_fi.to_csv(cfg.artifacts_dir / "feature_importance.csv", index=False)
    print(f"[train] Wrote feature_importance.csv in {time.perf_counter() - t0:.2f}s", flush=True)

    grouped_fi = _aggregate_feature_importance(winner_fi, cat_cols)
    grouped_fi.to_csv(cfg.artifacts_dir / "feature_importance_grouped.csv", index=False)

    selected_cat, selected_num = _select_relevant_features(grouped_fi, cat_cols, num_cols)
    selected_features_df = pd.DataFrame(
        {
            "feature": selected_cat + selected_num,
            "feature_type": ["categorical"] * len(selected_cat) + ["numeric"] * len(selected_num),
        }
    )
    selected_features_df.to_csv(cfg.artifacts_dir / "selected_features.csv", index=False)
    print("[train] Wrote grouped and selected feature artifacts", flush=True)

    pd.DataFrame(
        [
            {
                "candidate": model_type,
                "model_type": model_type,
                "rmsle": float(score),
                "r_squared": float(winner_r2),
                "num_categorical_features": float(len(cat_cols)),
                "num_numeric_features": float(len(num_cols)),
            }
        ]
    ).to_csv(cfg.artifacts_dir / "model_comparison.csv", index=False)
    print("[train] Wrote model_comparison.csv", flush=True)

    valid_out = valid_df[["date", "store_nbr", "family", "sales"]].copy()
    valid_out["prediction"] = valid_preds
    valid_out.to_csv(cfg.artifacts_dir / "validation_predictions.csv", index=False)
    print("[train] Wrote validation_predictions.csv", flush=True)

    metrics = {
        "rmsle": float(winner_score),
        "r_squared": float(winner_r2),
        "train_rows": float(len(train_df)),
        "valid_rows": float(len(valid_df)),
        "best_model": model_type,
    }
    pd.DataFrame([metrics]).to_csv(cfg.artifacts_dir / "metrics.csv", index=False)
    print(f"[train] Wrote metrics.csv (total runtime={time.perf_counter() - run_t0:.2f}s)", flush=True)

    return metrics
