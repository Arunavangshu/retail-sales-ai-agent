from __future__ import annotations

"""Data loading and merge utilities for retail sales forecasting.

This module centralizes how raw Kaggle tables are combined and cleaned so that
training, inference, and EDA all use exactly the same preprocessing behavior.
"""

from pathlib import Path
from typing import Dict

import pandas as pd


RawTables = Dict[str, pd.DataFrame]


def load_raw_tables(raw_dir: str | Path) -> RawTables:
    """Load all raw Kaggle files from the configured directory."""
    raw_dir = Path(raw_dir)
    tables: RawTables = {
        "train": pd.read_csv(raw_dir / "train.csv", parse_dates=["date"]),
        "test": pd.read_csv(raw_dir / "test.csv", parse_dates=["date"]),
        "stores": pd.read_csv(raw_dir / "stores.csv"),
        "transactions": pd.read_csv(raw_dir / "transactions.csv", parse_dates=["date"]),
        "oil": pd.read_csv(raw_dir / "oil.csv", parse_dates=["date"]),
        "holidays": pd.read_csv(raw_dir / "holidays_events.csv", parse_dates=["date"]),
        "sample_submission": pd.read_csv(raw_dir / "sample_submission.csv"),
    }
    return tables


def _prepare_auxiliary_tables(tables: RawTables) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Prepare immutable copies of auxiliary tables used during feature merges."""
    stores = tables["stores"].copy()

    transactions = tables["transactions"].copy()
    transactions["date"] = pd.to_datetime(transactions["date"])

    oil = tables["oil"].copy()
    oil["date"] = pd.to_datetime(oil["date"])
    # Oil is not quoted on weekends/holidays. Interpolate so every sales date has
    # a usable price signal during train and test horizons.
    oil["dcoilwtico"] = oil["dcoilwtico"].interpolate(limit_direction="both")

    holidays = tables["holidays"].copy()
    holidays["date"] = pd.to_datetime(holidays["date"])

    return stores, transactions, oil, holidays


def _locale_aware_flag(base: pd.DataFrame, holiday_rows: pd.DataFrame) -> pd.Series:
    """Create a store-aware holiday/event flag from holidays_events metadata.

    The Kaggle holiday table contains multiple scopes:
    - National: applies to all stores on that date
    - Regional: applies only to stores in matching state
    - Local: applies only to stores in matching city
    """
    if holiday_rows.empty:
        return pd.Series(0, index=base.index, dtype="int64")

    flag = pd.Series(False, index=base.index)

    national_dates = holiday_rows.loc[holiday_rows["locale"] == "National", "date"].drop_duplicates()
    if not national_dates.empty:
        flag = flag | base["date"].isin(national_dates)

    regional = holiday_rows.loc[holiday_rows["locale"] == "Regional", ["date", "locale_name"]].drop_duplicates()
    if not regional.empty:
        regional = regional.rename(columns={"locale_name": "state"})
        regional_idx = pd.MultiIndex.from_frame(regional[["date", "state"]])
        base_reg_idx = pd.MultiIndex.from_arrays([base["date"], base["state"]])
        flag = flag | pd.Series(base_reg_idx.isin(regional_idx), index=base.index)

    local = holiday_rows.loc[holiday_rows["locale"] == "Local", ["date", "locale_name"]].drop_duplicates()
    if not local.empty:
        local = local.rename(columns={"locale_name": "city"})
        local_idx = pd.MultiIndex.from_frame(local[["date", "city"]])
        base_loc_idx = pd.MultiIndex.from_arrays([base["date"], base["city"]])
        flag = flag | pd.Series(base_loc_idx.isin(local_idx), index=base.index)

    return flag.astype(int)


def _impute_transactions(out: pd.DataFrame, transactions: pd.DataFrame) -> pd.DataFrame:
    """Impute missing transactions with context-sensitive logic.

    Rule set:
    - If sales is near-zero (<= 1.0) and transactions are missing, impute 0.
    - Otherwise impute using store+day-of-week median transactions.
    - Fallbacks: store median, then global median.

    For test data (no sales column), only median-based imputation is applied.
    """
    out = out.copy()
    out["transactions_missing"] = out["transactions"].isna().astype(int)
    out["dow"] = out["date"].dt.dayofweek

    tx = transactions.copy()
    tx["dow"] = tx["date"].dt.dayofweek

    tx_store_dow = (
        tx.groupby(["store_nbr", "dow"], as_index=False)["transactions"]
        .median()
        .rename(columns={"transactions": "tx_store_dow_median"})
    )
    tx_store = (
        tx.groupby("store_nbr", as_index=False)["transactions"]
        .median()
        .rename(columns={"transactions": "tx_store_median"})
    )
    tx_global = float(tx["transactions"].median())

    out = out.merge(tx_store_dow, on=["store_nbr", "dow"], how="left")
    out = out.merge(tx_store, on="store_nbr", how="left")

    missing_mask = out["transactions"].isna()
    if "sales" in out.columns:
        near_zero_sales_mask = missing_mask & (out["sales"] <= 1.0)
        out.loc[near_zero_sales_mask, "transactions"] = 0

    missing_mask = out["transactions"].isna()
    out.loc[missing_mask, "transactions"] = out.loc[missing_mask, "tx_store_dow_median"]

    missing_mask = out["transactions"].isna()
    out.loc[missing_mask, "transactions"] = out.loc[missing_mask, "tx_store_median"]

    out["transactions"] = out["transactions"].fillna(tx_global)

    return out.drop(columns=["tx_store_dow_median", "tx_store_median", "dow"])


def _add_store_footprint_features(out: pd.DataFrame, stores: pd.DataFrame) -> pd.DataFrame:
    """Add location footprint features based on store metadata density."""
    out = out.copy()

    state_counts = stores.groupby("state", as_index=False)["store_nbr"].nunique().rename(columns={"store_nbr": "stores_in_state"})
    city_counts = stores.groupby("city", as_index=False)["store_nbr"].nunique().rename(columns={"store_nbr": "stores_in_city"})
    cluster_counts = stores.groupby("cluster", as_index=False)["store_nbr"].nunique().rename(columns={"store_nbr": "stores_in_cluster"})

    out = out.merge(state_counts, on="state", how="left")
    out = out.merge(city_counts, on="city", how="left")
    out = out.merge(cluster_counts, on="cluster", how="left")

    out["stores_in_state"] = out["stores_in_state"].fillna(0).astype(int)
    out["stores_in_city"] = out["stores_in_city"].fillna(0).astype(int)
    out["stores_in_cluster"] = out["stores_in_cluster"].fillna(0).astype(int)

    return out


def _add_store_age_feature(out: pd.DataFrame, train_df: pd.DataFrame) -> pd.DataFrame:
    """Add store age in days using each store's first non-zero-sales date.

    `store_age_days` measures how many days have elapsed since a store's first
    observed non-zero sales day in train. This better approximates when the
    store starts generating demand. Rows before this date are removed.
    """
    out = out.copy()

    train_dates = train_df.assign(date=pd.to_datetime(train_df["date"]))

    fallback_start = (
        train_dates.groupby("store_nbr", as_index=False)["date"]
        .min()
        .rename(columns={"date": "fallback_start_date"})
    )

    non_zero_start = (
        train_dates[train_dates["sales"] > 0]
        .groupby("store_nbr", as_index=False)["date"]
        .min()
        .rename(columns={"date": "store_open_date"})
    )

    store_open = fallback_start.merge(non_zero_start, on="store_nbr", how="left")
    store_open["store_open_date"] = store_open["store_open_date"].fillna(store_open["fallback_start_date"])
    store_open = store_open.drop(columns=["fallback_start_date"])

    out = out.merge(store_open, on="store_nbr", how="left")

    pre_open_mask = out["date"] < out["store_open_date"]
    out = out.loc[~pre_open_mask].copy()

    out["store_age_days"] = (out["date"] - out["store_open_date"]).dt.days
    out["store_age_days"] = out["store_age_days"].clip(lower=0).fillna(0).astype(int)

    return out.drop(columns=["store_open_date"])


def _add_oil_context_features(out: pd.DataFrame) -> pd.DataFrame:
    """Add smoothed oil level and short-horizon trend features at date grain."""
    out = out.copy()

    oil_daily = (
        out.groupby("date", as_index=False)["dcoilwtico"]
        .mean()
        .sort_values("date")
    )
    oil_daily["oil_roll_7"] = oil_daily["dcoilwtico"].rolling(7, min_periods=1).mean()
    oil_daily["oil_trend_7"] = oil_daily["dcoilwtico"] - oil_daily["dcoilwtico"].shift(7)
    oil_daily["oil_trend_7"] = oil_daily["oil_trend_7"].fillna(0)

    out = out.merge(oil_daily[["date", "oil_roll_7", "oil_trend_7"]], on="date", how="left")
    return out


def _add_payday_distance_features(out: pd.DataFrame) -> pd.DataFrame:
    """Add distance-to-payday features for 15th and end-of-month salary cycles."""
    out = out.copy()

    date = pd.to_datetime(out["date"])
    month_start = date.dt.to_period("M").dt.to_timestamp()
    current_month_15 = month_start + pd.Timedelta(days=14)
    current_month_end = date.dt.to_period("M").dt.to_timestamp("M")
    prev_month_end = month_start - pd.Timedelta(days=1)

    day = date.dt.day
    last_payday = current_month_15.where(day >= 15, prev_month_end)
    next_payday = current_month_15.where(day < 15, current_month_end)

    out["days_since_last_payday"] = (date - last_payday).dt.days.astype(int)
    out["days_to_next_payday"] = (next_payday - date).dt.days.astype(int)

    return out


def _add_earthquake_features(out: pd.DataFrame) -> pd.DataFrame:
    """Add explicit features for the April 2016 earthquake shock/recovery regime."""
    out = out.copy()

    quake_date = pd.Timestamp("2016-04-16")
    out["days_since_earthquake"] = (out["date"] - quake_date).dt.days
    out["is_earthquake_day"] = (out["days_since_earthquake"] == 0).astype(int)
    out["is_earthquake_recovery_30d"] = out["days_since_earthquake"].between(0, 30).astype(int)
    out["is_earthquake_recovery_90d"] = out["days_since_earthquake"].between(0, 90).astype(int)

    return out


def merge_common_features(df: pd.DataFrame, tables: RawTables) -> pd.DataFrame:
    """Merge sales rows with stores, transactions, oil, and holiday/event features."""
    stores, transactions, oil, holidays = _prepare_auxiliary_tables(tables)

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.merge(stores, on="store_nbr", how="left")
    out = out.merge(transactions, on=["date", "store_nbr"], how="left")
    out = out.merge(oil[["date", "dcoilwtico"]], on="date", how="left")

    out = _impute_transactions(out, transactions)
    out = _add_store_footprint_features(out, stores)
    out["dcoilwtico"] = out["dcoilwtico"].interpolate(limit_direction="both").fillna(0)
    out = _add_oil_context_features(out)
    out = _add_payday_distance_features(out)
    out = _add_earthquake_features(out)
    out = _add_store_age_feature(out, tables["train"])

    # Holiday semantics:
    # - Exclude transferred=True rows because those are original dates that were
    #   officially moved and should behave more like regular days.
    # - Include type=Transfer rows (with transferred=False) since these represent
    #   the *effective celebration dates* after transfer.
    holiday_rows = holidays[holidays["transferred"] == False].copy()

    holiday_types = ["Holiday", "Additional", "Bridge", "Transfer"]
    event_types = ["Event"]
    workday_types = ["Work Day"]

    out["is_holiday"] = _locale_aware_flag(out, holiday_rows[holiday_rows["type"].isin(holiday_types)])
    out["is_event_day"] = _locale_aware_flag(out, holiday_rows[holiday_rows["type"].isin(event_types)])

    # Work Day rows in the Kaggle calendar represent compensation workdays:
    # a day that would normally be off (after a transferred/bridge holiday)
    # but is explicitly designated as a working day. This is not a holiday,
    # so we keep it in a dedicated feature instead of mixing with is_holiday.
    out["is_makeup_workday"] = _locale_aware_flag(out, holiday_rows[holiday_rows["type"].isin(workday_types)])

    return out
