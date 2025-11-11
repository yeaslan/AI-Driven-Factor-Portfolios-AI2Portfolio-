from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class CAPMResult:
    alpha: float
    beta_mkt: float
    r2: float
    tstat_alpha: float


def fit_capm(asset_returns: pd.Series, market_excess: pd.Series) -> CAPMResult:
    df = pd.DataFrame({"asset": asset_returns, "market": market_excess}).dropna()
    if len(df) < 30:
        return CAPMResult(alpha=np.nan, beta_mkt=np.nan, r2=np.nan, tstat_alpha=np.nan)
    X = sm.add_constant(df["market"])
    model = sm.OLS(df["asset"], X).fit()
    alpha = model.params["const"]
    beta = model.params["market"]
    return CAPMResult(alpha=alpha, beta_mkt=beta, r2=model.rsquared, tstat_alpha=model.tvalues["const"])


def run_capm(panel: pd.DataFrame, window: int = 756) -> pd.DataFrame:
    results = []
    grouped = panel.groupby("symbol")
    for symbol, df in grouped:
        rolling = df.rolling(window=window, min_periods=252, on="date")
        for _, window_df in rolling:
            if window_df.empty:
                continue
            res = fit_capm(window_df["excess_return"], window_df["mkt_rf"])
            results.append(
                {
                    "symbol": symbol,
                    "date": window_df["date"].max(),
                    "alpha": res.alpha,
                    "beta_mkt": res.beta_mkt,
                    "r2": res.r2,
                    "tstat_alpha": res.tstat_alpha,
                }
            )
    return pd.DataFrame(results)
