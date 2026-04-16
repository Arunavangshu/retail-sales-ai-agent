from __future__ import annotations

"""Quick sanity checks for newly engineered features.

This script runs a capped sample merge and writes compact diagnostics so feature
ranges and missingness can be inspected before full training runs.
"""

from pathlib import Path

import pandas as pd

from retail_sales_agent.config import load_config
from retail_sales_agent.data.loader import load_raw_tables, merge_common_features


def main() -> None:
    cfg = load_config("configs/base.yaml")
    tables = load_raw_tables(cfg.raw_data_dir)

    # Use a capped sample for sanity checks to avoid OOM on full train merge.
    tables["train"] = tables["train"].sample(n=min(450000, len(tables["train"])), random_state=42)

    merged = merge_common_features(tables["train"], tables)

    cols = [
        "oil_roll_7",
        "oil_trend_7",
        "days_since_last_payday",
        "days_to_next_payday",
        "days_since_earthquake",
        "is_earthquake_day",
        "is_earthquake_recovery_30d",
        "is_earthquake_recovery_90d",
    ]

    summary_rows = []
    for c in cols:
        s = merged[c]
        summary_rows.append(
            {
                "feature": c,
                "dtype": str(s.dtype),
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": float(s.mean()),
                "missing_count": int(s.isna().sum()),
            }
        )

    summary = pd.DataFrame(summary_rows)
    out_path = Path("artifacts/feature_sanity_new_features.csv")
    summary.to_csv(out_path, index=False)

    # Snapshot early rows to manually verify payday-distance progression.
    payday_check = (
        merged.loc[:, ["date", "days_since_last_payday", "days_to_next_payday"]]
        .drop_duplicates()
        .sort_values("date")
        .head(40)
    )
    payday_check.to_csv("artifacts/feature_sanity_payday_head.csv", index=False)

    # Focused earthquake window for quick plausibility checks.
    quake_window = merged.loc[
        merged["date"].between(pd.Timestamp("2016-04-10"), pd.Timestamp("2016-04-25")),
        ["date", "days_since_earthquake", "is_earthquake_day", "is_earthquake_recovery_30d", "is_earthquake_recovery_90d"],
    ].drop_duplicates().sort_values("date")
    quake_window.to_csv("artifacts/feature_sanity_earthquake_window.csv", index=False)

    print("saved:", out_path)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
