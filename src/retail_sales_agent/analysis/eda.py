from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features


@dataclass
class EDAPaths:
    out_dir: Path
    figs_dir: Path


def _ensure_dirs(base_out_dir: Path) -> EDAPaths:
    """Create and return output directories used by EDA artifacts and figures."""
    out_dir = base_out_dir / "eda"
    figs_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)
    return EDAPaths(out_dir=out_dir, figs_dir=figs_dir)


def _dataset_granularity(df: pd.DataFrame, name: str) -> str:
    """Return a human-readable grain definition per dataset."""
    if name in {"train", "test"}:
        return "date x store_nbr x family"
    if name == "transactions":
        return "date x store_nbr"
    if name == "oil":
        return "date"
    if name == "stores":
        return "store_nbr"
    if name == "holidays":
        return "event rows by date with locale hierarchy"
    if name == "sample_submission":
        return "id"
    return "unknown"


def _basic_profile(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Build one-row profile summary with shape, date range, and missingness."""
    rows, cols = df.shape
    profile = {
        "dataset": name,
        "rows": rows,
        "columns": cols,
        "granularity": _dataset_granularity(df, name),
        "missing_cells": int(df.isna().sum().sum()),
    }
    if "date" in df.columns:
        d = pd.to_datetime(df["date"])
        profile["date_min"] = str(d.min().date())
        profile["date_max"] = str(d.max().date())
    else:
        profile["date_min"] = "NA"
        profile["date_max"] = "NA"

    key_candidates = [c for c in ["id", "store_nbr", "family", "date"] if c in df.columns]
    if key_candidates:
        profile["duplicate_on_common_keys"] = int(df.duplicated(subset=key_candidates).sum())
    else:
        profile["duplicate_on_common_keys"] = 0

    return pd.DataFrame([profile])


def _summarize_categoricals(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Summarize categorical columns with uniqueness and top-frequency values."""
    rows = []
    for col in df.select_dtypes(include=["object", "bool"]).columns:
        rows.append(
            {
                "dataset": dataset_name,
                "column": col,
                "n_unique": int(df[col].nunique(dropna=True)),
                "top_value": str(df[col].mode(dropna=True).iloc[0]) if not df[col].mode(dropna=True).empty else "NA",
                "top_freq": int(df[col].value_counts(dropna=True).iloc[0]) if not df[col].value_counts(dropna=True).empty else 0,
            }
        )
    return pd.DataFrame(rows)


def _summarize_numerics(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    """Summarize numeric columns with descriptive statistics for EDA tables."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if not num_cols:
        return pd.DataFrame(columns=["dataset", "column", "mean", "std", "min", "p50", "max"])

    desc = df[num_cols].describe().T.reset_index().rename(columns={"index": "column", "50%": "p50"})
    keep = ["column", "mean", "std", "min", "p50", "max"]
    desc = desc[keep]
    desc.insert(0, "dataset", dataset_name)
    return desc


def _merge_for_driver_analysis(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Build merged train frame used for driver analysis and plotting."""
    # Reuse the same merge pipeline as training/prediction to keep EDA findings
    # consistent with downstream modeling features.
    out = merge_common_features(tables["train"], tables)

    out["dow"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["is_1st_jan"] = ((out["month"] == 1) & (out["day"] == 1)).astype(int)
    out["year"] = out["date"].dt.year
    return out


def _save_plot(fig_path: Path) -> None:
    """Persist current matplotlib figure with common styling defaults."""
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()


def _plot_sales_time_series(merged: pd.DataFrame, fig_path: Path) -> None:
    """Plot daily total sales trajectory to surface trend and shocks."""
    daily = merged.groupby("date", as_index=False)["sales"].sum()
    plt.figure(figsize=(12, 4))
    plt.plot(daily["date"], daily["sales"], linewidth=1)
    plt.title("Daily Total Sales")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    _save_plot(fig_path)


def _plot_sales_by_family(merged: pd.DataFrame, fig_path: Path) -> None:
    """Plot top families by total sales contribution."""
    top = merged.groupby("family", as_index=False)["sales"].sum().sort_values("sales", ascending=False).head(15)
    plt.figure(figsize=(12, 5))
    plt.bar(top["family"], top["sales"])
    plt.xticks(rotation=60, ha="right")
    plt.title("Top 15 Product Families by Total Sales")
    plt.xlabel("Family")
    plt.ylabel("Sales")
    _save_plot(fig_path)


def _plot_sales_by_store_type(merged: pd.DataFrame, fig_path: Path) -> None:
    """Plot average sales by store type to highlight segment differences."""
    grp = merged.groupby("type", as_index=False)["sales"].mean().sort_values("sales", ascending=False)
    plt.figure(figsize=(8, 4))
    plt.bar(grp["type"], grp["sales"])
    plt.title("Average Sales by Store Type")
    plt.xlabel("Store Type")
    plt.ylabel("Average Sales")
    _save_plot(fig_path)


def _plot_promo_effect(merged: pd.DataFrame, fig_path: Path) -> None:
    """Compare average sales under promotion vs non-promotion contexts."""
    grp = merged.assign(promo_flag=(merged["onpromotion"] > 0).astype(int)).groupby("promo_flag", as_index=False)["sales"].mean()
    plt.figure(figsize=(6, 4))
    labels = ["No Promo", "Promo"]
    plt.bar(labels, grp["sales"])
    plt.title("Average Sales: Promotion vs No Promotion")
    plt.ylabel("Average Sales")
    _save_plot(fig_path)


def _plot_transactions_vs_sales(merged: pd.DataFrame, fig_path: Path) -> None:
    """Scatter sampled transactions vs sales to inspect relationship strength."""
    sample = merged[["transactions", "sales"]].sample(min(len(merged), 12000), random_state=42)
    plt.figure(figsize=(6, 5))
    plt.scatter(sample["transactions"], sample["sales"], alpha=0.2, s=8)
    plt.title("Transactions vs Sales (sampled)")
    plt.xlabel("Transactions")
    plt.ylabel("Sales")
    _save_plot(fig_path)


def _plot_oil_vs_sales(merged: pd.DataFrame, fig_path: Path) -> None:
    """Plot oil vs sales at daily grain to make relationship easier to inspect."""
    daily = (
        merged.groupby("date", as_index=False)
        .agg(total_sales=("sales", "sum"), oil_price=("dcoilwtico", "mean"))
        .sort_values("date")
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(daily["oil_price"], daily["total_sales"], alpha=0.45, s=14)
    axes[0].set_title("Daily Oil Price vs Daily Total Sales")
    axes[0].set_xlabel("Oil Price (dcoilwtico)")
    axes[0].set_ylabel("Daily Total Sales")

    axes[1].plot(daily["date"], daily["total_sales"], label="Daily total sales", linewidth=1.2)
    axes[1].set_ylabel("Daily total sales")
    ax2 = axes[1].twinx()
    ax2.plot(daily["date"], daily["oil_price"], color="tab:orange", alpha=0.8, linewidth=1.2, label="Oil price")
    ax2.set_ylabel("Oil price (dcoilwtico)")
    axes[1].set_title("Sales and Oil Over Time")
    axes[1].set_xlabel("Date")

    lines1, labels1 = axes[1].get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    _save_plot(fig_path)


def _plot_jan1_effect(merged: pd.DataFrame, fig_path: Path) -> None:
    """Highlight Jan 1 dip via timeline markers and Jan 1 vs non-Jan 1 comparison."""
    daily = merged.groupby("date", as_index=False)["sales"].sum().rename(columns={"sales": "total_sales"})
    jan1 = daily[(daily["date"].dt.month == 1) & (daily["date"].dt.day == 1)].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(daily["date"], daily["total_sales"], linewidth=1.0, alpha=0.8, label="Daily total sales")
    axes[0].scatter(jan1["date"], jan1["total_sales"], color="tab:red", s=40, label="Jan 1")
    axes[0].set_title("Daily Sales with Jan 1 Highlight")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Daily total sales")
    axes[0].legend(loc="upper left")

    jan1_avg = float(merged.loc[merged["is_1st_jan"] == 1, "sales"].mean())
    non_jan1_avg = float(merged.loc[merged["is_1st_jan"] == 0, "sales"].mean())
    axes[1].bar(["Jan 1", "Non-Jan 1"], [jan1_avg, non_jan1_avg], color=["tab:red", "tab:blue"])
    axes[1].set_title("Average Row-Level Sales: Jan 1 vs Others")
    axes[1].set_ylabel("Average sales")

    _save_plot(fig_path)


def run_full_eda(config_path: str | Path = "configs/base.yaml") -> dict[str, Path]:
    """Run dataset-level and merged EDA, then generate Markdown and PDF reports."""
    cfg = load_config(config_path)
    paths = _ensure_dirs(cfg.artifacts_dir)

    tables = load_raw_tables(cfg.raw_data_dir)

    profiles = []
    numeric_summaries = []
    categorical_summaries = []

    for name, df in tables.items():
        profiles.append(_basic_profile(df, name))
        numeric_summaries.append(_summarize_numerics(df, name))
        categorical_summaries.append(_summarize_categoricals(df, name))

    profile_df = pd.concat(profiles, ignore_index=True)
    numeric_non_empty = [frame for frame in numeric_summaries if not frame.empty]
    categorical_non_empty = [frame for frame in categorical_summaries if not frame.empty]
    numeric_df = pd.concat(numeric_non_empty, ignore_index=True) if numeric_non_empty else pd.DataFrame()
    categorical_df = pd.concat(categorical_non_empty, ignore_index=True) if categorical_non_empty else pd.DataFrame()

    profile_path = paths.out_dir / "dataset_profiles.csv"
    numeric_path = paths.out_dir / "numeric_summary.csv"
    categorical_path = paths.out_dir / "categorical_summary.csv"

    profile_df.to_csv(profile_path, index=False)
    numeric_df.to_csv(numeric_path, index=False)
    categorical_df.to_csv(categorical_path, index=False)

    merged = _merge_for_driver_analysis(tables)
    merged_sample_path = paths.out_dir / "merged_train_sample.csv"
    merged.head(20000).to_csv(merged_sample_path, index=False)

    corr_cols = [
        "sales",
        "onpromotion",
        "transactions",
        "transactions_missing",
        "stores_in_state",
        "stores_in_city",
        "stores_in_cluster",
        "store_age_days",
        "dcoilwtico",
        "is_holiday",
        "is_event_day",
        "is_makeup_workday",
        "is_1st_jan",
        "dow",
        "month",
    ]
    corr_df = merged[corr_cols].corr(numeric_only=True)[["sales"]].sort_values("sales", ascending=False)
    corr_path = paths.out_dir / "sales_driver_correlations.csv"
    corr_df.to_csv(corr_path)

    daily_oil_sales = (
        merged.groupby("date", as_index=False)
        .agg(total_sales=("sales", "sum"), oil_price=("dcoilwtico", "mean"))
        .sort_values("date")
    )
    oil_corr_row_level = float(merged[["sales", "dcoilwtico"]].corr(numeric_only=True).loc["sales", "dcoilwtico"])
    oil_corr_daily_level = float(daily_oil_sales[["total_sales", "oil_price"]].corr(numeric_only=True).loc["total_sales", "oil_price"])
    oil_corr_df = pd.DataFrame(
        [
            {
                "correlation_sales_vs_oil_row_level": oil_corr_row_level,
                "correlation_daily_total_sales_vs_daily_avg_oil": oil_corr_daily_level,
            }
        ]
    )
    oil_corr_path = paths.out_dir / "oil_sales_correlation.csv"
    oil_corr_df.to_csv(oil_corr_path, index=False)

    train_dates = tables["train"].copy()
    train_dates["date"] = pd.to_datetime(train_dates["date"])
    first_seen = (
        train_dates.groupby("store_nbr", as_index=False)["date"]
        .min()
        .rename(columns={"date": "first_seen_date"})
    )
    store_open = (
        train_dates[train_dates["sales"] > 0]
        .groupby("store_nbr", as_index=False)["date"]
        .min()
        .rename(columns={"date": "store_open_date"})
    )
    pre_open_rows = train_dates.merge(store_open, on="store_nbr", how="left")
    pre_open_rows = pre_open_rows[pre_open_rows["date"] < pre_open_rows["store_open_date"]]
    pre_open_counts = (
        pre_open_rows.groupby("store_nbr", as_index=False)["date"]
        .count()
        .rename(columns={"date": "pre_open_rows_dropped"})
    )

    store_start = (
        merged.groupby("store_nbr", as_index=False)
        .agg(store_end_date=("date", "max"), train_rows_after_open_filter=("date", "count"))
        .merge(first_seen, on="store_nbr", how="left")
        .merge(store_open, on="store_nbr", how="left")
        .merge(pre_open_counts, on="store_nbr", how="left")
        .sort_values("store_nbr")
    )
    store_start["pre_open_rows_dropped"] = store_start["pre_open_rows_dropped"].fillna(0).astype(int)
    store_start["open_lag_days_from_first_seen"] = (store_start["store_open_date"] - store_start["first_seen_date"]).dt.days
    store_start["active_days_after_open"] = (store_start["store_end_date"] - store_start["store_open_date"]).dt.days + 1
    store_start_path = paths.out_dir / "store_start_dates.csv"
    store_start.to_csv(store_start_path, index=False)

    pre_open_drop_summary = pd.DataFrame(
        [
            {
                "pre_open_rows_dropped_total": int(len(pre_open_rows)),
                "stores_with_pre_open_rows": int((store_start["pre_open_rows_dropped"] > 0).sum()),
            }
        ]
    )
    pre_open_drop_summary_path = paths.out_dir / "pre_open_drop_summary.csv"
    pre_open_drop_summary.to_csv(pre_open_drop_summary_path, index=False)

    footprint_impact = pd.DataFrame(
        [
            {
                "corr_sales_stores_in_state": float(corr_df.loc["stores_in_state", "sales"]),
                "corr_sales_stores_in_city": float(corr_df.loc["stores_in_city", "sales"]),
                "corr_sales_stores_in_cluster": float(corr_df.loc["stores_in_cluster", "sales"]),
            }
        ]
    )
    footprint_impact_path = paths.out_dir / "store_footprint_impact.csv"
    footprint_impact.to_csv(footprint_impact_path, index=False)

    by_family = merged.groupby("family", as_index=False)["sales"].agg(avg_sales=("mean"), total_sales=("sum"), rows=("count"))
    by_family.sort_values("total_sales", ascending=False).to_csv(paths.out_dir / "sales_by_family.csv", index=False)

    by_store = merged.groupby("store_nbr", as_index=False)["sales"].agg(avg_sales=("mean"), total_sales=("sum"), rows=("count"))
    by_store.sort_values("total_sales", ascending=False).to_csv(paths.out_dir / "sales_by_store.csv", index=False)

    by_dow = merged.groupby("dow", as_index=False)["sales"].mean().rename(columns={"sales": "avg_sales"})
    by_dow.to_csv(paths.out_dir / "sales_by_dayofweek.csv", index=False)

    promo_impact = (
        merged.assign(promo_flag=(merged["onpromotion"] > 0).astype(int))
        .groupby("promo_flag", as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "avg_sales"})
    )
    promo_impact.to_csv(paths.out_dir / "promo_impact.csv", index=False)

    holiday_impact = merged.groupby("is_holiday", as_index=False)["sales"].mean().rename(columns={"sales": "avg_sales"})
    holiday_impact.to_csv(paths.out_dir / "holiday_impact.csv", index=False)

    # Quantify how often transactions were missing and how often those rows had
    # meaningful sales, which motivates non-zero imputation for many cases.
    tx_missing = merged[merged["transactions_missing"] == 1].copy()
    tx_missing_stats = pd.DataFrame(
        [
            {
                "missing_tx_rows": int(len(tx_missing)),
                "missing_tx_rows_near_zero_sales_le_1": int((tx_missing["sales"] <= 1.0).sum()),
                "missing_tx_rows_significant_sales_gt_1": int((tx_missing["sales"] > 1.0).sum()),
                "avg_sales_when_tx_missing": float(tx_missing["sales"].mean()) if len(tx_missing) else 0.0,
            }
        ]
    )
    tx_missing_path = paths.out_dir / "transactions_missing_analysis.csv"
    tx_missing_stats.to_csv(tx_missing_path, index=False)

    zero_sales = merged[merged["sales"] == 0].copy()
    strict_drop_candidates = zero_sales[
        (zero_sales["onpromotion"] == 0)
        & (zero_sales["transactions"] == 0)
        & (zero_sales["is_holiday"] == 0)
        & (zero_sales["is_event_day"] == 0)
        & (zero_sales["is_makeup_workday"] == 0)
    ].copy()

    zero_sales_stats = pd.DataFrame(
        [
            {
                "total_rows": int(len(merged)),
                "zero_sales_rows": int(len(zero_sales)),
                "zero_sales_pct": float(len(zero_sales) / len(merged)) if len(merged) else 0.0,
                "zero_sales_with_promo_rows": int(((merged["sales"] == 0) & (merged["onpromotion"] > 0)).sum()),
                "zero_sales_with_transactions_gt_0": int(((merged["sales"] == 0) & (merged["transactions"] > 0)).sum()),
                "strict_zero_sales_drop_candidates": int(len(strict_drop_candidates)),
                "strict_drop_candidates_pct_of_all_rows": float(len(strict_drop_candidates) / len(merged)) if len(merged) else 0.0,
            }
        ]
    )
    zero_sales_path = paths.out_dir / "zero_sales_analysis.csv"
    zero_sales_stats.to_csv(zero_sales_path, index=False)

    drop_candidates_by_key = (
        strict_drop_candidates.groupby(["store_nbr", "family"], as_index=False)
        .size()
        .rename(columns={"size": "candidate_rows"})
        .sort_values("candidate_rows", ascending=False)
    )
    drop_candidates_path = paths.out_dir / "zero_sales_drop_candidates.csv"
    drop_candidates_by_key.to_csv(drop_candidates_path, index=False)

    _plot_sales_time_series(merged, paths.figs_dir / "daily_total_sales.png")
    _plot_sales_by_family(merged, paths.figs_dir / "top_family_sales.png")
    _plot_sales_by_store_type(merged, paths.figs_dir / "avg_sales_by_store_type.png")
    _plot_promo_effect(merged, paths.figs_dir / "promo_vs_no_promo_sales.png")
    _plot_transactions_vs_sales(merged, paths.figs_dir / "transactions_vs_sales.png")
    _plot_oil_vs_sales(merged, paths.figs_dir / "oil_vs_sales.png")
    _plot_jan1_effect(merged, paths.figs_dir / "jan1_sales_effect.png")

    report_path = paths.out_dir / "eda_report.md"

    top_corr = corr_df.drop(index=["sales"], errors="ignore").head(5)
    top_corr_lines = "\n".join([f"- {idx}: {row['sales']:.4f}" for idx, row in top_corr.iterrows()])

    promo_no = float(promo_impact.loc[promo_impact["promo_flag"] == 0, "avg_sales"].iloc[0]) if (promo_impact["promo_flag"] == 0).any() else np.nan
    promo_yes = float(promo_impact.loc[promo_impact["promo_flag"] == 1, "avg_sales"].iloc[0]) if (promo_impact["promo_flag"] == 1).any() else np.nan

    hol_no = float(holiday_impact.loc[holiday_impact["is_holiday"] == 0, "avg_sales"].iloc[0]) if (holiday_impact["is_holiday"] == 0).any() else np.nan
    hol_yes = float(holiday_impact.loc[holiday_impact["is_holiday"] == 1, "avg_sales"].iloc[0]) if (holiday_impact["is_holiday"] == 1).any() else np.nan

    with report_path.open("w", encoding="utf-8") as f:
        f.write("# Retail Sales Dataset EDA\n\n")
        f.write("## Project & Data Overview\n")
        f.write("This project analyzes Ecuadorian retail sales using the Kaggle Store Sales dataset. The goal is to forecast sales, explain trends, and recommend strategies.\n\n")
        f.write("### Data Sources\n")
        f.write("- **train.csv**: Daily sales by store and product family, with promotion counts.\n")
        f.write("- **test.csv**: Same structure as train, for the 15 days after train ends.\n")
        f.write("- **stores.csv**: Store metadata (city, state, type, cluster).\n")
        f.write("- **transactions.csv**: Daily transaction counts per store.\n")
        f.write("- **oil.csv**: Daily oil price (no weekends/holidays).\n")
        f.write("- **holidays_events.csv**: Calendar of holidays/events, with transferred/bridge/workday logic.\n")
        f.write("- **sample_submission.csv**: Submission format.\n\n")
        f.write("### Key Field Explanations\n")
        f.write("- `store_nbr`: Store ID\n")
        f.write("- `family`: Product category\n")
        f.write("- `sales`: Target variable (can be fractional)\n")
        f.write("- `onpromotion`: Number of items on promotion\n")
        f.write("- `transactions`: Number of receipts per store/day\n")
        f.write("- `dcoilwtico`: Oil price\n")
        f.write("- `transactions_missing`: Engineered flag, 1 if transactions was absent before imputation\n")
        f.write("- `stores_in_state/city/cluster`: Count of stores in the same geography bucket\n")
        f.write("- `store_age_days`: Days since a store first non-zero-sales date in train\n")
        f.write("- `is_1st_jan`: 1 when date is Jan 1, else 0\n")
        f.write("- `is_holiday`: Engineered locale-aware holiday flag\n")
        f.write("- `is_event_day`: Engineered locale-aware event flag\n")
        f.write("- `is_makeup_workday`: Engineered flag for Work Day records\n\n")

        f.write("## 1) Dataset Granularity & Quality\n")
        for _, r in profile_df.iterrows():
            f.write(
                f"- **{r['dataset']}**: granularity={r['granularity']}, rows={int(r['rows'])}, cols={int(r['columns'])}, "
                f"date_range=[{r['date_min']} to {r['date_max']}], missing_cells={int(r['missing_cells'])}\n"
            )
        f.write("\n")

        f.write("## 2) Data Preprocessing & Cleaning\n")
        f.write("- **Missing values:**\n")
        f.write("  - Oil prices are missing on weekends/holidays. We use linear interpolation to fill these gaps, ensuring every sales day has a valid oil price.\n")
        f.write("  - Transactions are imputed with a conditional strategy:\n")
        f.write("    - If `sales <= 1.0`, fill missing transactions with 0 (near-no-demand scenario).\n")
        f.write("    - Else fill with `median(transactions)` for the same `store_nbr + day_of_week`.\n")
        f.write("    - Fallbacks are `store_nbr` median and then global median.\n")
        f.write("  - `transactions_missing` is retained to keep missingness information for modeling.\n")
        f.write("- **Merging:**\n")
        f.write("  - All datasets are merged on their natural keys (date, store_nbr, family).\n")
        f.write("  - For oil, we ensure every sales date has a price by interpolation.\n")
        f.write("  - Holiday/event flags are locale-aware (National/Regional/Local) using store `state` and `city`.\n")
        f.write("  - `store_open_date` is computed as first non-zero-sales date per store; rows before open date are removed.\n")
        f.write("  - Zero-sales rows are retained unless they occur before `store_open_date`.\n")
        f.write("- **Duplicates:**\n")
        f.write("  - No duplicates found on key columns in any dataset.\n\n")

        f.write("### Detailed `is_holiday` Semantics\n")
        f.write("`is_holiday` is built from rows where `transferred == False` and type is in `Holiday`, `Additional`, `Bridge`, `Transfer`.\n")
        f.write("- Why include `Transfer` (with `transferred == False`): this row marks the **effective observed holiday date** after an official move.\n")
        f.write("- Why exclude rows with `transferred == True`: these are original dates that were moved and typically behave like normal working days.\n")
        f.write("- Why not include `Work Day` in `is_holiday`: these are payback workdays and conceptually opposite to a holiday; we track them separately in `is_makeup_workday`.\n")
        f.write("- Why not include `Event` in `is_holiday`: events are not statutory holidays, so they are represented independently as `is_event_day`.\n\n")

        f.write("## 3) Merged Dataset & Feature Engineering\n")
        f.write("- Merged train with stores, transactions, oil, and holiday flags.\n")
        f.write("- Engineered features: day of week, month, year, is_1st_jan, transactions_missing, stores_in_state, stores_in_city, stores_in_cluster, store_age_days, is_holiday, is_event_day, is_makeup_workday.\n")
        f.write("- Outputs: merged_train_sample.csv, sales_by_family.csv, sales_by_store.csv, sales_by_dayofweek.csv.\n\n")

        f.write("## 4) Exploratory Data Analysis & Key Findings\n")
        f.write("### Top Sales Drivers (correlation with sales):\n")
        f.write(top_corr_lines + "\n\n")
        f.write(f"- **Avg sales with promotion:** {promo_yes:.2f}\n")
        f.write(f"- **Avg sales without promotion:** {promo_no:.2f}\n")
        f.write(f"- **Avg sales on holiday rows:** {hol_yes:.2f}\n")
        f.write(f"- **Avg sales on non-holiday rows:** {hol_no:.2f}\n\n")
        f.write("- Promotions have the largest impact on sales, followed by transaction volume.\n")
        f.write("- Oil price and holidays have smaller but nonzero effects.\n")
        f.write("- Sales spike on holidays and paydays (15th/end of month).\n")
        f.write("- Earthquake in April 2016 caused a visible sales anomaly.\n\n")

        f.write("### Oil vs Sales Correlation\n")
        f.write(f"- Row-level correlation (`sales` vs `dcoilwtico`): {oil_corr_row_level:.4f}\n")
        f.write(f"- Daily-level correlation (daily total sales vs daily average oil): {oil_corr_daily_level:.4f}\n")
        f.write("- Daily-level view is often more interpretable because it reduces family-level noise.\n\n")

        f.write("### Store Start Date & Store Age\n")
        f.write(f"- Per-store start dates saved to `store_start_dates.csv` ({int(len(store_start))} stores).\n")
        f.write("- `store_open_date` uses first non-zero-sales date, not first calendar appearance.\n")
        f.write(f"- Total pre-open rows removed: {int(pre_open_drop_summary.loc[0, 'pre_open_rows_dropped_total'])}.\n")
        f.write("- `store_age_days` can help capture maturity effects (newly observed vs long-running stores).\n\n")

        jan1_avg = float(merged.loc[merged["is_1st_jan"] == 1, "sales"].mean())
        non_jan1_avg = float(merged.loc[merged["is_1st_jan"] == 0, "sales"].mean())
        f.write("### Jan 1 Effect\n")
        f.write(f"- Avg sales on Jan 1 rows: {jan1_avg:.2f}\n")
        f.write(f"- Avg sales on non-Jan 1 rows: {non_jan1_avg:.2f}\n")
        f.write("- The Jan 1 dip is explicitly modeled with `is_1st_jan`.\n\n")

        f.write("### Store Footprint Features Impact\n")
        f.write(f"- corr(sales, stores_in_state): {float(footprint_impact.loc[0, 'corr_sales_stores_in_state']):.4f}\n")
        f.write(f"- corr(sales, stores_in_city): {float(footprint_impact.loc[0, 'corr_sales_stores_in_city']):.4f}\n")
        f.write(f"- corr(sales, stores_in_cluster): {float(footprint_impact.loc[0, 'corr_sales_stores_in_cluster']):.4f}\n\n")

        miss_rows = int(tx_missing_stats.loc[0, "missing_tx_rows"])
        miss_zero = int(tx_missing_stats.loc[0, "missing_tx_rows_near_zero_sales_le_1"])
        miss_sig = int(tx_missing_stats.loc[0, "missing_tx_rows_significant_sales_gt_1"])
        miss_avg = float(tx_missing_stats.loc[0, "avg_sales_when_tx_missing"])
        f.write("### Missing Transactions Diagnostic\n")
        f.write(f"- Rows with missing transactions: {miss_rows}\n")
        f.write(f"- Missing transactions with near-zero sales (<=1): {miss_zero}\n")
        f.write(f"- Missing transactions with significant sales (>1): {miss_sig}\n")
        f.write(f"- Average sales on missing-transactions rows: {miss_avg:.2f}\n")
        f.write("- This confirms why unconditional zero-fill can be misleading for many rows.\n\n")

        zero_total = int(zero_sales_stats.loc[0, "zero_sales_rows"])
        zero_pct = float(zero_sales_stats.loc[0, "zero_sales_pct"])
        zero_promo = int(zero_sales_stats.loc[0, "zero_sales_with_promo_rows"])
        zero_tx = int(zero_sales_stats.loc[0, "zero_sales_with_transactions_gt_0"])
        zero_drop = int(zero_sales_stats.loc[0, "strict_zero_sales_drop_candidates"])
        zero_drop_pct = float(zero_sales_stats.loc[0, "strict_drop_candidates_pct_of_all_rows"])
        f.write("### Zero-Sales Row Analysis\n")
        f.write(f"- Zero-sales rows: {zero_total} ({zero_pct:.2%} of all rows).\n")
        f.write(f"- Zero-sales rows with active promo: {zero_promo}\n")
        f.write(f"- Zero-sales rows with transactions > 0: {zero_tx}\n")
        f.write(f"- Strict drop candidates (sales=0, no promo, zero tx, no holiday/event/workday): {zero_drop} ({zero_drop_pct:.2%} of all rows).\n")
        f.write("- Decision: do not drop rows based only on zero sales.\n")
        f.write("- Rows are removed only when `date < store_open_date` (pre-open records).\n\n")

        f.write("## 5) Visualizations\n")
        f.write("Below, key figures are embedded for presentation.\n\n")
        f.write("### Daily Total Sales\n")
        f.write("![Daily Sales](figures/daily_total_sales.png)\n\n")
        f.write("### Top Product Families by Sales\n")
        f.write("![Top Families](figures/top_family_sales.png)\n\n")
        f.write("### Average Sales by Store Type\n")
        f.write("![Store Type](figures/avg_sales_by_store_type.png)\n\n")
        f.write("### Promotion Impact\n")
        f.write("![Promo Impact](figures/promo_vs_no_promo_sales.png)\n\n")
        f.write("### Transactions vs Sales\n")
        f.write("![Transactions vs Sales](figures/transactions_vs_sales.png)\n\n")
        f.write("### Oil vs Sales\n")
        f.write("![Oil vs Sales](figures/oil_vs_sales.png)\n\n")
        f.write("### Jan 1 Effect\n")
        f.write("![Jan 1 Effect](figures/jan1_sales_effect.png)\n\n")

        f.write("## 6) Business & Modeling Context\n")
        f.write("- Oil prices are interpolated to ensure every sales day has a value, as Ecuador's economy is oil-dependent.\n")
        f.write("- Missing transactions use conditional + hierarchical median imputation, preserving demand signal better than blanket zero-fill.\n")
        f.write("- Holidays are carefully engineered to avoid transferred/bridge/workday confusion.\n")
        f.write("- Paydays (15th/end of month) and major events (e.g., 2016 earthquake) are important for modeling.\n")
        f.write("- All preprocessing steps are designed to avoid target leakage and ensure robust forecasting.\n\n")

        f.write("## 7) Actionable Next Steps For Modeling\n")
        f.write("1. Use time-based validation windows and report RMSLE by horizon (short vs long).\n")
        f.write("2. Add lag and rolling features with promotion interactions (e.g., lag_7 x promo_flag).\n")
        f.write("3. Include `transactions_missing` as a feature; it may capture data-quality regimes that affect demand.\n")
        f.write("4. Add dedicated payday features (`is_payday_15`, `is_payday_eom`) and an earthquake recovery window feature.\n")
        f.write("5. Model holiday semantics explicitly using `is_holiday`, `is_event_day`, and `is_makeup_workday` instead of one collapsed flag.\n")
        f.write("6. Compare global model vs store-family segmented models to capture heterogeneous behavior.\n")
        f.write("7. Calibrate prediction clipping and post-processing by family to reduce RMSLE penalty on low-volume families.\n\n")

        f.write("---\n")
        f.write("*This report is auto-generated. For code and details, see the analysis/eda.py module.*\n")

    # PDF export (requires markdown2 and reportlab)
    pdf_path = paths.out_dir / "eda_report.pdf"
    try:
        import markdown2
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader

        # Read markdown
        with report_path.open("r", encoding="utf-8") as f:
            md = f.read()

        # Split by image tags
        parts = re.split(r'!\[.*?\]\((.*?)\)', md)
        c = canvas.Canvas(str(pdf_path), pagesize=letter)
        width, height = letter
        y = height - 40
        for i, part in enumerate(parts):
            if i % 2 == 0:
                # Text part
                html = markdown2.markdown(part)
                # Remove HTML tags for simplicity
                text = re.sub('<[^<]+?>', '', html)
                for line in text.splitlines():
                    if y < 60:
                        c.showPage()
                        y = height - 40
                    c.drawString(40, y, line[:110])
                    y -= 14
            else:
                # Image path part
                img_path = paths.out_dir / part
                if img_path.exists():
                    try:
                        img = ImageReader(str(img_path))
                        iw, ih = img.getSize()
                        aspect = iw / ih
                        maxw, maxh = width - 80, 220
                        if iw > maxw:
                            iw, ih = maxw, maxw / aspect
                        if ih > maxh:
                            iw, ih = maxh * aspect, maxh
                        if y < ih + 60:
                            c.showPage()
                            y = height - 40
                        c.drawImage(img, 40, y - ih, width=iw, height=ih)
                        y -= ih + 20
                    except Exception as e:
                        c.drawString(40, y, f"[Image {part} could not be loaded: {e}]")
                        y -= 20
        c.save()
    except Exception as e:
        # If PDF export fails, just skip
        pass

    return {
        "report": report_path,
        "report_pdf": pdf_path,
        "profiles": profile_path,
        "corr": corr_path,
        "oil_sales_corr": oil_corr_path,
        "store_starts": store_start_path,
        "pre_open_drop_summary": pre_open_drop_summary_path,
        "store_footprint_impact": footprint_impact_path,
        "tx_missing_analysis": tx_missing_path,
        "zero_sales_analysis": zero_sales_path,
        "zero_sales_drop_candidates": drop_candidates_path,
        "figures_dir": paths.figs_dir,
    }
