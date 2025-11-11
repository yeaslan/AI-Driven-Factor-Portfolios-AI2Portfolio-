from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


def ledoit_wolf_covariance(returns: pd.DataFrame) -> pd.DataFrame:
    model = LedoitWolf()
    model.fit(returns)
    cov = model.covariance_
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def ewma_covariance(returns: pd.DataFrame, decay: float = 0.94) -> pd.DataFrame:
    mean = returns.mean()
    cov = np.zeros((returns.shape[1], returns.shape[1]))
    weights = np.power(decay, np.arange(len(returns))[::-1])
    weights /= weights.sum()
    demeaned = returns - mean
    for w, row in zip(weights, demeaned.values):
        cov += w * np.outer(row, row)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def compute_covariance(returns: pd.DataFrame, method: str = "ledoit_wolf") -> pd.DataFrame:
    if method == "ledoit_wolf":
        return ledoit_wolf_covariance(returns)
    if method == "ewma":
        return ewma_covariance(returns)
    raise ValueError(f"Unknown covariance method: {method}")
