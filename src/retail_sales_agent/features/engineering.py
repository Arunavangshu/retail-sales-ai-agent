from __future__ import annotations

import pandas as pd


CATEGORICAL_FEATURES = ["store_nbr", "family", "city", "state", "type", "cluster"]
NUMERIC_FEATURES = [
    "onpromotion",
    "transactions",
    "transactions_missing",
    "stores_in_state",
    "stores_in_city",
    "stores_in_cluster",
    "store_age_days",
    "dcoilwtico",
    "oil_roll_7",
    "oil_trend_7",
    "days_since_last_payday",
    "days_to_next_payday",
    "days_since_earthquake",
    "is_earthquake_day",
    "is_earthquake_recovery_30d",
    "is_earthquake_recovery_90d",
    "is_holiday",
    "is_event_day",
    "is_makeup_workday",
    "is_1st_jan",
    "dow",
    "month",
    "day",
    "weekofyear",
    "is_weekend",
    "hist_last_sales",
    "hist_mean_7",
    "hist_mean_28",
    "hist_trend_7_28",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["dow"] = out["date"].dt.dayofweek
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["is_1st_jan"] = ((out["month"] == 1) & (out["day"] == 1)).astype(int)
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    return out


def build_training_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = add_calendar_features(df)
    out = out.sort_values(["store_nbr", "family", "date"]).reset_index(drop=True)

    grp = out.groupby(["store_nbr", "family"])["sales"]
    out["hist_last_sales"] = grp.shift(1)
    out["hist_mean_7"] = grp.shift(1).rolling(7, min_periods=1).mean()
    out["hist_mean_28"] = grp.shift(1).rolling(28, min_periods=1).mean()
    out["hist_trend_7_28"] = out["hist_mean_7"] - out["hist_mean_28"]

    out["hist_last_sales"] = out["hist_last_sales"].fillna(0)
    out["hist_mean_7"] = out["hist_mean_7"].fillna(out["hist_last_sales"])
    out["hist_mean_28"] = out["hist_mean_28"].fillna(out["hist_mean_7"])
    out["hist_trend_7_28"] = out["hist_trend_7_28"].fillna(0)

    return out


def build_inference_frame(test_df: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    out = add_calendar_features(test_df)

    history = train_df.sort_values(["store_nbr", "family", "date"]).copy()

    hist_last = history.groupby(["store_nbr", "family"], as_index=False).tail(1)
    hist_last = hist_last[["store_nbr", "family", "sales"]].rename(columns={"sales": "hist_last_sales"})

    hist_mean_7 = (
        history.groupby(["store_nbr", "family"], as_index=False)
        .tail(7)
        .groupby(["store_nbr", "family"], as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "hist_mean_7"})
    )

    hist_mean_28 = (
        history.groupby(["store_nbr", "family"], as_index=False)
        .tail(28)
        .groupby(["store_nbr", "family"], as_index=False)["sales"]
        .mean()
        .rename(columns={"sales": "hist_mean_28"})
    )

    out = out.merge(hist_last, on=["store_nbr", "family"], how="left")
    out = out.merge(hist_mean_7, on=["store_nbr", "family"], how="left")
    out = out.merge(hist_mean_28, on=["store_nbr", "family"], how="left")

    out["hist_last_sales"] = out["hist_last_sales"].fillna(0)
    out["hist_mean_7"] = out["hist_mean_7"].fillna(out["hist_last_sales"])
    out["hist_mean_28"] = out["hist_mean_28"].fillna(out["hist_mean_7"])
    out["hist_trend_7_28"] = out["hist_mean_7"] - out["hist_mean_28"]

    return out


def get_feature_columns(
    exclude_categorical: list[str] | tuple[str, ...] | None = None,
    exclude_numeric: list[str] | tuple[str, ...] | None = None,
) -> tuple[list[str], list[str]]:
    exclude_categorical = set(exclude_categorical or [])
    exclude_numeric = set(exclude_numeric or [])

    categorical = [feature for feature in CATEGORICAL_FEATURES if feature not in exclude_categorical]
    numeric = [feature for feature in NUMERIC_FEATURES if feature not in exclude_numeric]
    return categorical, numeric
