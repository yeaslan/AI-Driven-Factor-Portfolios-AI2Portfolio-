from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import pandas as pd
import yfinance as yf
from hydra import compose, initialize_config_dir
from loguru import logger

from src.utils.io import write_parquet
from src.utils.timer import timeblock


@dataclass
class PriceIngestionConfig:
    tickers: list[str]
    start: str
    end: str | None
    interval: str
    output_path: str


def download_prices(tickers: Iterable[str], start: str, end: str | None, interval: str) -> pd.DataFrame:
    logger.info("Downloading prices for {} tickers from {} to {}", len(list(tickers)), start, end or "latest")
    data = yf.download(" ".join(tickers), start=start, end=end, interval=interval, auto_adjust=False, progress=False)
    if isinstance(data.columns, pd.MultiIndex):
        data = data.stack(level=1).rename_axis(["date", "symbol"]).reset_index()
    else:
        data = data.reset_index().assign(symbol=list(tickers)[0])
    data = data.rename(columns=str.lower)
    data["date"] = pd.to_datetime(data["date"])
    data = data.sort_values(["symbol", "date"])
    return data


def run(cfg: PriceIngestionConfig) -> pd.DataFrame:
    with timeblock("price_ingestion"):
        df = download_prices(cfg.tickers, cfg.start, cfg.end, cfg.interval)
        write_parquet(df, cfg.output_path, partition_cols=["symbol"])
    return df


def build_config(overrides: list[str]) -> PriceIngestionConfig:
    with initialize_config_dir(version_base=None, config_dir="../configs"):
        cfg = compose(config_name="data", overrides=overrides)
    storage_root = cfg.storage.raw
    output_path = f"{storage_root}/prices.parquet"
    return PriceIngestionConfig(
        tickers=list(cfg.market.tickers),
        start=cfg.market.start,
        end=cfg.market.end,
        interval=cfg.market.interval,
        output_path=output_path,
    )


def main(args: argparse.Namespace) -> None:
    overrides = args.overrides or []
    cfg = build_config(overrides)
    df = run(cfg)
    logger.info("Completed ingestion: {} rows covering {} to {}", len(df), df.date.min(), df.date.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest market prices into the data lake.")
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=[],
        help="Hydra style overrides, e.g. market.tickers='[AAPL,MSFT]' market.start=2019-01-01",
    )
    args = parser.parse_args()
    main(args)
