from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger

from src.backtest.reports import performance_summary
from src.portfolio.constraints import PortfolioConstraints
from src.portfolio.meanvar import run_allocation
from src.portfolio.risk import compute_covariance
from src.utils.io import read_parquet, write_parquet
from src.utils.timer import timeblock


def run_backtest(cfg) -> dict[str, float]:
    expected_returns = read_parquet(cfg.inputs.expected_returns)
    covariance = read_parquet(cfg.inputs.covariance)
    constraints = PortfolioConstraints(
        leverage=cfg.constraints.leverage,
        weight_max=cfg.constraints.weight_max,
        weight_min=cfg.constraints.weight_min,
        sector_cap=cfg.constraints.sector_cap,
        turnover_max=cfg.constraints.turnover_max,
        cash_buffer=cfg.constraints.cash_buffer,
    )
    weights = []
    dates = sorted(expected_returns["date"].unique())
    for date in dates:
        mu = expected_returns[expected_returns["date"] == date].set_index("symbol")["prediction"]
        cov = covariance[covariance["date"] == date]
        if cov.empty:
            returns_slice = expected_returns[expected_returns["date"] <= date].pivot_table(
                index="date", columns="symbol", values="prediction"
            ).pct_change().dropna()
            cov_matrix = compute_covariance(returns_slice, cfg.risk_model.type)
        else:
            cov_matrix = cov.pivot(index="symbol", columns="symbol_2", values="value")
        weights.append(run_allocation(mu, cov_matrix, constraints))
    weights_df = pd.concat(weights, axis=1).T
    weights_df.index = dates
    weights_df.index.name = "date"
    write_parquet(weights_df.reset_index(), cfg.outputs.weights)
    preds_matrix = expected_returns.pivot_table(index="date", columns="symbol", values="prediction")
    portfolio_returns = (weights_df.shift(1).fillna(0) * preds_matrix).sum(axis=1)
    turnover = (weights_df.diff().abs().sum(axis=1) / 2).fillna(0)
    costs = turnover * (cfg.optimizer.transaction_cost_a_bps + cfg.optimizer.transaction_cost_b_bps) / 1e4
    portfolio_returns = portfolio_returns - costs
    equity_curve = (1 + portfolio_returns).cumprod()
    metrics = performance_summary(equity_curve)
    logger.info("Backtest metrics {}", metrics)
    write_parquet(pd.DataFrame([metrics]), cfg.outputs.attribution)
    return metrics


def build_config(config_name: str, overrides):
    config_dir = Path(__file__).resolve().parents[2] / "configs/portfolio"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, overrides=overrides)
    return cfg


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.config_name, args.overrides or [])
    with timeblock("backtest"):
        run_backtest(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run portfolio backtest.")
    parser.add_argument("--config-name", default="meanvar")
    parser.add_argument("--overrides", nargs="*", default=[])
    main(parser.parse_args())
