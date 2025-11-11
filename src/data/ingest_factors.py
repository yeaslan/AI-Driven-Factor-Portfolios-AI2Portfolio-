from __future__ import annotations

import argparse
import io
import zipfile
from dataclasses import dataclass
from urllib.request import urlopen

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger

from src.utils.io import write_parquet
from src.utils.timer import timeblock


@dataclass
class FactorIngestionConfig:
    download_url: str
    output_path: str
    reload: bool


def download_ff_factors(url: str) -> pd.DataFrame:
    logger.info("Downloading Fama-French factors from {}", url)
    with urlopen(url) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as zf:
            csv_name = [name for name in zf.namelist() if name.endswith(".CSV")][0]
            with zf.open(csv_name) as f:
                df = pd.read_csv(f, skiprows=3)
    df = df.rename(columns={df.columns[0]: "date"})
    df = df[df.date != "Annual Factors: 1963-2023"].copy()
    df["date"] = pd.to_datetime(df["date"], format="%Y%m")
    df = df.melt(id_vars="date", var_name="factor", value_name="value")
    df["value"] = df["value"].astype(float) / 100.0
    pivot = df.pivot(index="date", columns="factor", values="value").reset_index()
    pivot.columns = [col.lower() for col in pivot.columns]
    return pivot


def run(cfg: FactorIngestionConfig) -> pd.DataFrame:
    with timeblock("factor_ingestion"):
        df = download_ff_factors(cfg.download_url)
        write_parquet(df, cfg.output_path)
    return df


def build_config(overrides: list[str]) -> FactorIngestionConfig:
    with initialize_config_dir(version_base=None, config_dir="../configs"):
        cfg = compose(config_name="data", overrides=overrides)
    output_path = f"{cfg.storage.raw}/factors_ff.parquet"
    return FactorIngestionConfig(
        download_url=cfg.factors.download_url,
        output_path=output_path,
        reload=cfg.factors.reload,
    )


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.overrides or [])
    df = run(cfg)
    logger.info("Fetched {} factor observations", len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download and persist factor datasets.")
    parser.add_argument("--overrides", nargs="*", default=[], help="Hydra overrides")
    main(parser.parse_args())
