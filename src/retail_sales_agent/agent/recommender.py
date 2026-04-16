from __future__ import annotations

from typing import Any

import pandas as pd


def explain_trends(pred_df: pd.DataFrame, feature_importance: pd.DataFrame) -> list[str]:
    avg_pred = float(pred_df["sales_pred"].mean())
    promo_share = float((pred_df["onpromotion"] > 0).mean())

    top_features = feature_importance.head(6)["feature"].tolist() if not feature_importance.empty else []

    explanation = [
        f"Average predicted sales across forecast horizon: {avg_pred:.2f}.",
        f"Promotion coverage in prediction window: {promo_share * 100:.1f}% of rows.",
    ]

    if top_features:
        explanation.append("Top model drivers: " + ", ".join(top_features) + ".")

    if promo_share < 0.15:
        explanation.append("Promotion intensity is low, so baseline demand and calendar effects dominate.")
    elif promo_share > 0.5:
        explanation.append("High promotion intensity likely amplifies short-term demand spikes.")

    return explanation


def recommend_pricing_and_promotions(pred_df: pd.DataFrame) -> list[str]:
    recs: list[str] = []

    avg_sales = float(pred_df["sales_pred"].mean())
    median_sales = float(pred_df["sales_pred"].median())
    promo_share = float((pred_df["onpromotion"] > 0).mean())

    if avg_sales > median_sales * 1.15:
        recs.append("For high-demand segments, test a 2-4% price lift with tight monitoring of volume elasticity.")
    else:
        recs.append("Keep base pricing stable and use selective discounts on lagging categories.")

    if promo_share < 0.2:
        recs.append("Increase targeted promotions on weekends and holidays to capture incremental demand.")
    elif promo_share > 0.55:
        recs.append("Reduce blanket promotions; shift budget to the top families with strongest forecast uplift.")
    else:
        recs.append("Current promotion intensity is balanced; optimize by store-family pair performance.")

    recs.append("Track post-promotion lift and feed outcomes back to memory before next planning cycle.")

    return recs


def build_agent_report(pred_df: pd.DataFrame, feature_importance: pd.DataFrame) -> dict[str, Any]:
    return {
        "explanations": explain_trends(pred_df, feature_importance),
        "recommendations": recommend_pricing_and_promotions(pred_df),
        "summary": {
            "forecast_rows": int(len(pred_df)),
            "avg_forecast": float(pred_df["sales_pred"].mean()),
        },
    }
