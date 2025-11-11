from __future__ import annotations

import pandas as pd

FACTOR_SUFFIXES = {
    "momentum_252": ("adj close", 252),
    "momentum_126": ("adj close", 126),
    "momentum_21": ("adj close", 21),
    "momentum_5": ("adj close", 5),
}


def compute_momentum(df: pd.DataFrame, column: str, window: int) -> pd.Series:
    return df.groupby("symbol")[column].pct_change(periods=window)


def compute_volatility(df: pd.DataFrame, column: str, window: int) -> pd.Series:
    return df.groupby("symbol")[column].pct_change().rolling(window).std() * (252**0.5)


def compute_beta(df: pd.DataFrame, window: int) -> pd.Series:
    rolling_cov = (
        df.groupby("symbol")["excess_return"].rolling(window).cov(df["mkt_rf"]).droplevel(0)
    )
    rolling_var = df["mkt_rf"].rolling(window).var()
    beta = rolling_cov / rolling_var
    return beta.reset_index(level=0, drop=True)


def compute_classical_factors(panel: pd.DataFrame) -> pd.DataFrame:
    panel = panel.copy()
    for name, (column, window) in FACTOR_SUFFIXES.items():
        panel[name] = compute_momentum(panel, column, window)
    panel["volatility_idio"] = compute_volatility(panel, "adj close", 60)
    panel["beta_mkt"] = compute_beta(panel, 252)
    panel = panel.groupby("date").apply(_cross_sectional_standardize).reset_index(drop=True)
    return panel


def _cross_sectional_standardize(df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = df.select_dtypes(include="number").columns
    for col in numeric_cols:
        if col in {"date"}:
            continue
        series = df[col]
        if series.isna().all():
            continue
        df[col] = (series - series.mean()) / (series.std() + 1e-9)
    return df
