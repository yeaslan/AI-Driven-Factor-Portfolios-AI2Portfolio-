from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import statsmodels.api as sm


@dataclass
class FF5Result:
    params: pd.Series
    rsquared: float
    resid_std: float


def fit_ff5(asset_excess: pd.Series, factors: pd.DataFrame, columns: Sequence[str]) -> FF5Result:
    df = pd.concat([asset_excess, factors[columns]], axis=1).dropna()
    if len(df) < 30:
        return FF5Result(params=pd.Series(dtype=float), rsquared=np.nan, resid_std=np.nan)
    X = sm.add_constant(df[columns])
    model = sm.OLS(df[asset_excess.name], X).fit()
    return FF5Result(params=model.params, rsquared=model.rsquared, resid_std=model.resid.std())


def run_ff5(panel: pd.DataFrame, columns: Sequence[str] | None = None, window: int = 756) -> pd.DataFrame:
    cols = columns or ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    results = []
    for symbol, df in panel.groupby("symbol"):
        rolling = df.rolling(window=window, min_periods=252, on="date")
        for _, window_df in rolling:
            res = fit_ff5(window_df["excess_return"], window_df, cols)
            if res.params.empty:
                continue
            row = {"symbol": symbol, "date": window_df["date"].max(), "rsquared": res.rsquared}
            row.update(res.params.to_dict())
            results.append(row)
    return pd.DataFrame(results)
