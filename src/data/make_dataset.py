from __future__ import annotations

import argparse
from dataclasses import dataclass

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger

from src.features.classical import compute_classical_factors
from src.features.finbert import build_finbert_features
from src.features.llm_embeddings import build_llm_embeddings
from src.features.themes import build_theme_scores
from src.utils.io import read_parquet, write_parquet
from src.utils.ptit import PITJoiner, lag_by_reporting_delay
from src.utils.timer import timeblock


@dataclass
class DatasetConfig:
    prices_path: str
    factors_path: str
    fundamentals_path: str | None
    texts_path: str | None
    output_path: str
    lag_days: int


def assemble_panel(cfg: DatasetConfig) -> pd.DataFrame:
    prices = read_parquet(cfg.prices_path)
    factors = read_parquet(cfg.factors_path)
    prices["excess_return"] = prices.groupby("symbol")["adj close"].pct_change().fillna(0)
    prices["date"] = pd.to_datetime(prices["date"])

    panel = prices.merge(factors, on="date", how="left")

    if cfg.fundamentals_path:
        fundamentals = read_parquet(cfg.fundamentals_path)
        fundamentals = lag_by_reporting_delay(fundamentals, "source_ts", cfg.lag_days)
        pit_joiner = PITJoiner(asof_col="date", availability_col="source_ts")
        panel = pit_joiner.join(panel, fundamentals, on=["symbol"])

    panel = compute_classical_factors(panel)

    if cfg.texts_path:
        texts = read_parquet(cfg.texts_path)
        sentiment = build_finbert_features(texts)
        panel = panel.merge(sentiment, on=["symbol", "date"], how="left")

    panel = panel.sort_values(["symbol", "date"])
    panel["excess_return_fwd_1d"] = panel.groupby("symbol")["excess_return"].shift(-1)
    panel = panel.dropna(subset=["excess_return_fwd_1d"])

    if cfg.texts_path:
        embeddings = build_llm_embeddings(texts)
        themes = build_theme_scores(embeddings)
        panel = panel.merge(themes, on=["symbol", "date"], how="left")

    return panel


def run(cfg: DatasetConfig) -> pd.DataFrame:
    with timeblock("dataset_assembly"):
        panel = assemble_panel(cfg)
        write_parquet(panel, cfg.output_path, partition_cols=["date"])
    return panel


def build_config(overrides: list[str]) -> DatasetConfig:
    with initialize_config_dir(version_base=None, config_dir="../configs"):
        config = compose(config_name="data", overrides=overrides)
    return DatasetConfig(
        prices_path=f"{config.storage.raw}/prices.parquet",
        factors_path=f"{config.storage.raw}/factors_ff.parquet",
        fundamentals_path=f"{config.storage.raw}/fundamentals.parquet",
        texts_path=f"{config.storage.raw}/texts.parquet",
        output_path=f"{config.storage.processed}/feature_panel.parquet",
        lag_days=config.fundamentals.lag_days,
    )


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.overrides or [])
    df = run(cfg)
    logger.info("Assembled panel with {} rows and {} columns", *df.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build point-in-time feature dataset.")
    parser.add_argument("--overrides", nargs="*", default=[])
    main(parser.parse_args())
