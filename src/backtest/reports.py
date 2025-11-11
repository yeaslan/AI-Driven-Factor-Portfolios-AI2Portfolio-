from __future__ import annotations

import pandas as pd


def performance_summary(equity_curve: pd.Series) -> dict[str, float]:
    daily_returns = equity_curve.pct_change().dropna()
    ann_return = (1 + daily_returns.mean()) ** 252 - 1
    ann_vol = daily_returns.std() * (252**0.5)
    sharpe = ann_return / (ann_vol + 1e-9)
    cumulative = (1 + daily_returns).cumprod()
    max_dd = (cumulative / cumulative.cummax() - 1).min()
    return {
        "annual_return": ann_return,
        "annual_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "turnover": daily_returns.abs().mean(),
    }


def factor_regression(portfolio_returns: pd.Series, factors: pd.DataFrame) -> pd.Series:
    import statsmodels.api as sm

    aligned = pd.concat([portfolio_returns, factors], axis=1).dropna()
    y = aligned.iloc[:, 0]
    X = sm.add_constant(aligned.iloc[:, 1:])
    model = sm.OLS(y, X).fit()
    return model.params
