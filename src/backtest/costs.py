from __future__ import annotations

import numpy as np
import pandas as pd


def square_root_impact(trade: np.ndarray, adv: float, a_bps: float, b_bps: float) -> float:
    linear_cost = np.sum(np.abs(trade)) * a_bps / 1e4
    nonlinear_cost = np.sum(np.abs(trade)) * np.sqrt(np.abs(trade) / (adv + 1e-9)) * b_bps / 1e4
    return float(linear_cost + nonlinear_cost)


def compute_transaction_costs(weights: pd.DataFrame, adv: pd.Series, a_bps: float, b_bps: float) -> pd.Series:
    costs = []
    prev = weights.shift(1).fillna(0)
    trades = weights - prev
    for date, row in trades.iterrows():
        trade = row.values
        adv_val = adv.loc[row.index].mean() if isinstance(adv, pd.Series) else adv
        costs.append(square_root_impact(trade, adv_val, a_bps, b_bps))
    return pd.Series(costs, index=weights.index, name="transaction_cost")
