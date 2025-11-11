from __future__ import annotations

import cvxpy as cp
import numpy as np
import pandas as pd

from src.portfolio.constraints import PortfolioConstraints, apply_leverage, enforce_bounds


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, constraints: PortfolioConstraints) -> pd.Series:
    n = len(mu)
    w = cp.Variable(n)
    objective = cp.Maximize(mu.values @ w / cp.sqrt(cp.quad_form(w, cov.values) + 1e-8))
    cons = [cp.sum(w) == 1, w >= constraints.weight_min, w <= constraints.weight_max]
    problem = cp.Problem(objective, cons)
    problem.solve(solver=cp.OSQP)
    if w.value is None:
        raise RuntimeError("Optimization failed")
    weights = enforce_bounds(w.value, constraints.weight_min, constraints.weight_max)
    weights = apply_leverage(weights, constraints.leverage)
    return pd.Series(weights, index=mu.index, name="weight")


def run_allocation(expected_returns: pd.Series, covariance: pd.DataFrame, constraints: PortfolioConstraints) -> pd.Series:
    return max_sharpe(expected_returns, covariance, constraints)
