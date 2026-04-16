from __future__ import annotations

"""Objective sweep plus post-hoc diagnostics for model quality and stability.

Outputs include objective benchmarking, high-error segmentation, fold stability
checks, and a consolidated markdown report.
"""

import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features
from retail_sales_agent.evaluation.metrics import r_squared, rmsle
from retail_sales_agent.features.engineering import build_training_frame, get_feature_columns
from retail_sales_agent.models.forecaster import SalesForecaster
from retail_sales_agent.pipeline.train import run_training


ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs"
ART_DIR = ROOT / "artifacts"
EDA_CORR_PATH = ART_DIR / "eda" / "sales_driver_correlations.csv"


def _write_config(path: Path, payload: dict) -> None:
    """Persist a temporary experiment config file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


def _copy_if_exists(src: Path, dst: Path) -> None:
    """Copy an artifact if present, without failing on missing files."""
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)


def _eda_top_features(path: Path, top_k: int = 8) -> list[str]:
    """Extract positively correlated top features from EDA correlation output."""
    corr = pd.read_csv(path)
    first = corr.columns[0]
    if first != "feature":
        corr = corr.rename(columns={first: "feature"})
    corr = corr[corr["feature"] != "sales"].copy()
    corr = corr[corr["sales"] > 0].sort_values("sales", ascending=False)
    return corr.head(top_k)["feature"].tolist()


def _alignment_from_grouped_fi(fi_path: Path, eda_top: list[str], top_k: int = 8) -> tuple[int, float, list[str], list[str]]:
    """Measure overlap between model top features and EDA top features."""
    fi = pd.read_csv(fi_path)
    top_features = fi.head(top_k)["base_feature"].tolist()
    overlap = sorted(set(top_features).intersection(set(eda_top)))
    score = len(overlap) / max(len(set(eda_top)), 1)
    return len(overlap), score, overlap, top_features


def _run_sweep() -> tuple[pd.DataFrame, dict, Path]:
    """Run objective/hyperparameter sweep and return best experiment details."""
    sweep_specs = [
        {
            "name": "lgbm_tweedie_p110_e260_d16_l2",
            "training": {
                "model_type": "lightgbm",
                "lgbm_objective": "tweedie",
                "lgbm_tweedie_variance_power": 1.10,
                  "enable_zero_correction": True,
                  "zero_prob_threshold": 0.62,
                  "zero_shrink_factor": 0.12,
                "validation_days": 30,
                "n_estimators": 260,
                "max_depth": 16,
                "min_samples_leaf": 2,
            },
        },
        {
            "name": "lgbm_tweedie_p120_e260_d16_l2",
            "training": {
                "model_type": "lightgbm",
                "lgbm_objective": "tweedie",
                "lgbm_tweedie_variance_power": 1.20,
                  "enable_zero_correction": True,
                  "zero_prob_threshold": 0.62,
                  "zero_shrink_factor": 0.12,
                "validation_days": 30,
                "n_estimators": 260,
                "max_depth": 16,
                "min_samples_leaf": 2,
            },
        },
        {
            "name": "lgbm_tweedie_p125_e320_d18_l2",
            "training": {
                "model_type": "lightgbm",
                "lgbm_objective": "tweedie",
                "lgbm_tweedie_variance_power": 1.25,
                  "enable_zero_correction": True,
                  "zero_prob_threshold": 0.62,
                  "zero_shrink_factor": 0.12,
                "validation_days": 30,
                "n_estimators": 320,
                "max_depth": 18,
                "min_samples_leaf": 2,
            },
        },
        {
            "name": "lgbm_tweedie_p130_e320_d14_l3",
            "training": {
                "model_type": "lightgbm",
                "lgbm_objective": "tweedie",
                "lgbm_tweedie_variance_power": 1.30,
                  "enable_zero_correction": True,
                  "zero_prob_threshold": 0.62,
                  "zero_shrink_factor": 0.12,
                "validation_days": 30,
                "n_estimators": 320,
                "max_depth": 14,
                "min_samples_leaf": 3,
            },
        },
        {
            "name": "lgbm_poisson_e260_d16_l2",
            "training": {
                "model_type": "lightgbm",
                "lgbm_objective": "poisson",
                "lgbm_tweedie_variance_power": 1.20,
                  "enable_zero_correction": True,
                  "zero_prob_threshold": 0.62,
                  "zero_shrink_factor": 0.12,
                "validation_days": 30,
                "n_estimators": 260,
                "max_depth": 16,
                "min_samples_leaf": 2,
            },
        },
    ]

    base_payload = {
        "project": {"name": "retail-sales-ai-agent", "random_state": 42},
        "paths": {
            "raw_data_dir": "./data/raw",
            "processed_data_dir": "./data/processed",
            "artifacts_dir": "./artifacts",
            "memory_path": "./memory/agent_memory.jsonl",
        },
    }

    eda_top = _eda_top_features(EDA_CORR_PATH, top_k=8)
    rows: list[dict] = []

    for spec in sweep_specs:
        cfg_payload = {**base_payload, "training": spec["training"]}
        cfg_path = CONFIG_DIR / f"{spec['name']}.yaml"
        _write_config(cfg_path, cfg_payload)

        t0 = time.perf_counter()
        metrics = run_training(cfg_path)
        runtime = time.perf_counter() - t0

        fi_grouped_src = ART_DIR / "feature_importance_grouped.csv"
        fi_grouped_dst = ART_DIR / f"feature_importance_grouped_{spec['name']}.csv"
        _copy_if_exists(fi_grouped_src, fi_grouped_dst)
        _copy_if_exists(ART_DIR / "metrics.csv", ART_DIR / f"metrics_{spec['name']}.csv")

        overlap_count, align_score, overlap_feats, model_top = _alignment_from_grouped_fi(fi_grouped_dst, eda_top, top_k=8)

        rows.append(
            {
                "experiment": spec["name"],
                "rmsle": float(metrics["rmsle"]),
                "r_squared": float(metrics["r_squared"]),
                "runtime_sec": float(runtime),
                "eda_alignment_score": float(align_score),
                "eda_overlap_count": int(overlap_count),
                "eda_overlap_features": ";".join(overlap_feats),
                "eda_top_features": ";".join(eda_top),
                "model_top_features": ";".join(model_top),
                "config_path": str(cfg_path.relative_to(ROOT)),
            }
        )

    out = pd.DataFrame(rows).sort_values(["rmsle", "eda_alignment_score"], ascending=[True, False]).reset_index(drop=True)
    out_path = ART_DIR / "tweedie_objective_sweep.csv"
    out.to_csv(out_path, index=False)

    best_row = out.iloc[0].to_dict()
    best_cfg = ROOT / best_row["config_path"]

    # Re-run winner to ensure final artifacts/model correspond to selected config.
    run_training(best_cfg)

    return out, best_row, best_cfg


def _build_train_valid_frame(cfg_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build deterministic train/validation split used for diagnostics."""
    cfg = load_config(cfg_path)
    tables = load_raw_tables(cfg.raw_data_dir)
    frame = merge_common_features(tables["train"], tables)
    frame = build_training_frame(frame)
    cutoff = frame["date"].max() - pd.Timedelta(days=cfg.validation_days)
    train_df = frame[frame["date"] <= cutoff].copy()
    valid_df = frame[frame["date"] > cutoff].copy()
    return train_df, valid_df, {"cfg": cfg, "cutoff": cutoff}


def _error_analysis(best_cfg_path: Path) -> Path:
    """Generate high-error observation and segment-level diagnostics."""
    train_df, valid_df, _ = _build_train_valid_frame(best_cfg_path)
    model = SalesForecaster.load(ART_DIR / "sales_forecaster.joblib")

    preds = model.predict(valid_df)
    valid = valid_df[["date", "store_nbr", "family", "sales", "onpromotion", "transactions", "transactions_missing", "dcoilwtico", "is_holiday", "is_event_day", "is_makeup_workday", "is_1st_jan", "store_age_days"]].copy()
    valid["prediction"] = preds
    valid["abs_error"] = (valid["prediction"] - valid["sales"]).abs()
    valid["signed_error"] = valid["prediction"] - valid["sales"]
    valid["squared_log_error"] = (np.log1p(valid["prediction"]) - np.log1p(valid["sales"])) ** 2
    valid["ape_denom_plus1"] = valid["abs_error"] / (valid["sales"] + 1.0)

    top_n = min(500, len(valid))
    top_err = valid.sort_values("squared_log_error", ascending=False).head(top_n).copy()
    top_path = ART_DIR / "error_analysis_top_observations.csv"
    top_err.to_csv(top_path, index=False)

    global_sle = float(valid["squared_log_error"].mean())

    segments = []
    for col in ["is_1st_jan", "is_holiday", "is_event_day", "is_makeup_workday", "transactions_missing"]:
        grp = valid.groupby(col, as_index=False)["squared_log_error"].mean()
        grp["segment"] = col
        grp = grp.rename(columns={col: "value", "squared_log_error": "mean_squared_log_error"})
        grp["error_uplift_vs_global"] = grp["mean_squared_log_error"] / global_sle
        segments.append(grp)

    promo_grp = valid.assign(promo_flag=(valid["onpromotion"] > 0).astype(int)).groupby("promo_flag", as_index=False)["squared_log_error"].mean()
    promo_grp["segment"] = "promo_flag"
    promo_grp = promo_grp.rename(columns={"promo_flag": "value", "squared_log_error": "mean_squared_log_error"})
    promo_grp["error_uplift_vs_global"] = promo_grp["mean_squared_log_error"] / global_sle
    segments.append(promo_grp)

    seg_df = pd.concat(segments, ignore_index=True)
    seg_path = ART_DIR / "error_analysis_segments.csv"
    seg_df.to_csv(seg_path, index=False)

    family_top = (
        top_err.groupby("family", as_index=False)
        .agg(top_error_rows=("family", "count"), top_error_avg_sle=("squared_log_error", "mean"))
        .sort_values(["top_error_rows", "top_error_avg_sle"], ascending=[False, False])
    )
    family_top.to_csv(ART_DIR / "error_analysis_top_families.csv", index=False)

    store_top = (
        top_err.groupby("store_nbr", as_index=False)
        .agg(top_error_rows=("store_nbr", "count"), top_error_avg_sle=("squared_log_error", "mean"))
        .sort_values(["top_error_rows", "top_error_avg_sle"], ascending=[False, False])
    )
    store_top.to_csv(ART_DIR / "error_analysis_top_stores.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "valid_rows": int(len(valid)),
                "top_error_rows": int(top_n),
                "global_mean_squared_log_error": global_sle,
                "top_error_mean_squared_log_error": float(top_err["squared_log_error"].mean()),
                "top_error_mean_abs_error": float(top_err["abs_error"].mean()),
                "top_error_mean_sales": float(top_err["sales"].mean()),
                "top_error_mean_prediction": float(top_err["prediction"].mean()),
                "underprediction_rate_in_top_errors": float((top_err["signed_error"] < 0).mean()),
                "overprediction_rate_in_top_errors": float((top_err["signed_error"] > 0).mean()),
            }
        ]
    )
    summary.to_csv(ART_DIR / "error_analysis_summary.csv", index=False)

    return top_path


def _stability_check(best_cfg_path: Path) -> Path:
    """Run rolling fold checks to estimate overfitting and feature stability."""
    cfg = load_config(best_cfg_path)
    tables = load_raw_tables(cfg.raw_data_dir)
    frame = merge_common_features(tables["train"], tables)
    frame = build_training_frame(frame)

    cat_cols, num_cols = get_feature_columns()

    max_date = frame["date"].max()
    fold_specs = [
        ("fold_1", max_date - pd.Timedelta(days=89), max_date - pd.Timedelta(days=60)),
        ("fold_2", max_date - pd.Timedelta(days=59), max_date - pd.Timedelta(days=30)),
        ("fold_3", max_date - pd.Timedelta(days=29), max_date),
    ]

    rows = []
    fold_top_features = {}

    for fold_name, start_date, end_date in fold_specs:
        train_df = frame[frame["date"] < start_date].copy()
        valid_df = frame[(frame["date"] >= start_date) & (frame["date"] <= end_date)].copy()

        # Keep runtime practical but consistent across folds.
        if len(train_df) > 1200000:
            train_df = train_df.sample(1200000, random_state=cfg.random_state).reset_index(drop=True)

        model = SalesForecaster(
            categorical_features=cat_cols,
            numeric_features=num_cols,
            model_type=cfg.model_type,
            random_state=cfg.random_state,
            n_estimators=cfg.n_estimators,
            max_depth=cfg.max_depth,
            min_samples_leaf=cfg.min_samples_leaf,
            verbose=0,
            lgbm_objective=cfg.lgbm_objective,
            lgbm_tweedie_variance_power=cfg.lgbm_tweedie_variance_power,
            enable_zero_correction=cfg.enable_zero_correction,
            zero_prob_threshold=cfg.zero_prob_threshold,
            zero_shrink_factor=cfg.zero_shrink_factor,
        )
        t0 = time.perf_counter()
        model.fit(train_df)
        fit_sec = time.perf_counter() - t0

        train_eval = train_df.sample(min(200000, len(train_df)), random_state=cfg.random_state).copy()
        train_preds = model.predict(train_eval)
        valid_preds = model.predict(valid_df)

        train_rmsle = rmsle(train_eval["sales"].values, train_preds)
        valid_rmsle = rmsle(valid_df["sales"].values, valid_preds)
        train_r2 = r_squared(train_eval["sales"].values, train_preds)
        valid_r2 = r_squared(valid_df["sales"].values, valid_preds)

        fi = model.feature_importance()
        fi["base_feature"] = fi["feature"].astype(str).str.replace("^num__", "", regex=True)
        fi["base_feature"] = fi["base_feature"].str.replace("^cat__", "", regex=True).str.split("_").str[0]
        top_base = (
            fi.groupby("base_feature", as_index=False)["importance"]
            .sum()
            .sort_values("importance", ascending=False)
            .head(8)["base_feature"]
            .tolist()
        )
        fold_top_features[fold_name] = set(top_base)

        rows.append(
            {
                "fold": fold_name,
                "train_start": str(train_df["date"].min().date()) if len(train_df) else "NA",
                "train_end": str(train_df["date"].max().date()) if len(train_df) else "NA",
                "valid_start": str(start_date.date()),
                "valid_end": str(end_date.date()),
                "train_rows": int(len(train_df)),
                "valid_rows": int(len(valid_df)),
                "fit_runtime_sec": float(fit_sec),
                "train_rmsle": float(train_rmsle),
                "valid_rmsle": float(valid_rmsle),
                "rmsle_gap_valid_minus_train": float(valid_rmsle - train_rmsle),
                "train_r_squared": float(train_r2),
                "valid_r_squared": float(valid_r2),
                "overfit_flag_gap_gt_0_08": int((valid_rmsle - train_rmsle) > 0.08),
            }
        )

    st = pd.DataFrame(rows)

    # Feature stability summary: pairwise Jaccard over fold top-8 feature sets.
    pairs = [("fold_1", "fold_2"), ("fold_2", "fold_3"), ("fold_1", "fold_3")]
    jaccards = []
    for a, b in pairs:
        inter = len(fold_top_features[a].intersection(fold_top_features[b]))
        union = len(fold_top_features[a].union(fold_top_features[b]))
        jaccards.append(inter / union if union else 0.0)

    summary = pd.DataFrame(
        [
            {
                "avg_valid_rmsle": float(st["valid_rmsle"].mean()),
                "std_valid_rmsle": float(st["valid_rmsle"].std(ddof=0)),
                "avg_rmsle_gap_valid_minus_train": float(st["rmsle_gap_valid_minus_train"].mean()),
                "max_rmsle_gap_valid_minus_train": float(st["rmsle_gap_valid_minus_train"].max()),
                "avg_feature_top8_jaccard": float(sum(jaccards) / len(jaccards)),
                "overfit_flag_any_fold": int((st["overfit_flag_gap_gt_0_08"] == 1).any()),
            }
        ]
    )

    st.to_csv(ART_DIR / "stability_check_folds.csv", index=False)
    summary.to_csv(ART_DIR / "stability_check_summary.csv", index=False)

    return ART_DIR / "stability_check_summary.csv"


def _write_report(best_row: dict, best_cfg_path: Path) -> Path:
    """Write a compact markdown report consolidating all diagnostic outputs."""
    sweep = pd.read_csv(ART_DIR / "tweedie_objective_sweep.csv")
    err_summary = pd.read_csv(ART_DIR / "error_analysis_summary.csv")
    seg = pd.read_csv(ART_DIR / "error_analysis_segments.csv")
    st_summary = pd.read_csv(ART_DIR / "stability_check_summary.csv")

    top_seg = seg.sort_values("error_uplift_vs_global", ascending=False).head(8)

    out = ART_DIR / "model_diagnostics_report.md"

    def _table_csv(df: pd.DataFrame) -> str:
        return "```csv\n" + df.to_csv(index=False) + "```\n"

    with out.open("w", encoding="utf-8") as f:
        f.write("# Model Diagnostics Report\n\n")
        f.write("## 1) Objective Sweep Result\n")
        f.write(_table_csv(sweep[["experiment", "rmsle", "r_squared", "eda_alignment_score", "runtime_sec"]]))
        f.write("\n")
        f.write(f"Selected winner: **{best_row['experiment']}** using config `{best_cfg_path.relative_to(ROOT)}`.\n\n")

        f.write("## 2) High-Error Observation Analysis\n")
        f.write(_table_csv(err_summary))
        f.write("\n")
        f.write("Top high-error segments by uplift vs global mean squared log error:\n\n")
        f.write(_table_csv(top_seg))
        f.write("\n")

        f.write("## 3) Stability & Overfitting Check\n")
        f.write(_table_csv(pd.read_csv(ART_DIR / "stability_check_folds.csv")))
        f.write("\n")
        f.write(_table_csv(st_summary))
        f.write("\n")

    return out


def main() -> None:
    """Execute the full tune + diagnose workflow."""
    _sweep_df, best_row, best_cfg = _run_sweep()
    _error_analysis(best_cfg)
    _stability_check(best_cfg)
    report_path = _write_report(best_row, best_cfg)

    print("\n=== Completed ===")
    print("Best experiment:", best_row["experiment"])
    print("Best RMSLE:", best_row["rmsle"])
    print("Best R-squared:", best_row["r_squared"])
    print("Sweep:", ART_DIR / "tweedie_objective_sweep.csv")
    print("Error summary:", ART_DIR / "error_analysis_summary.csv")
    print("Stability summary:", ART_DIR / "stability_check_summary.csv")
    print("Diagnostics report:", report_path)


if __name__ == "__main__":
    main()
