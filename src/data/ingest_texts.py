from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Iterable

import pandas as pd
import requests
from hydra import compose, initialize_config_dir
from loguru import logger
from tqdm import tqdm

from src.utils.io import write_parquet
from src.utils.timer import timeblock

SEC_RISK_SECTION_PATTERN = re.compile(r"ITEM\s+1A\.\s+RISK\s+FACTORS(.*?)(ITEM\s+1B\.)", re.IGNORECASE | re.DOTALL)


@dataclass
class TextIngestionConfig:
    tickers: list[str]
    forms: list[str]
    max_docs_per_day: int
    output_path: str
    sec_api_key: str | None


def fetch_sec_risk_section(url: str) -> str | None:
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        match = SEC_RISK_SECTION_PATTERN.search(response.text)
        if match:
            return match.group(1)
    except requests.RequestException as exc:
        logger.warning("Failed to fetch {}: {}", url, exc)
    return None


def build_text_records(ticker: str, filings: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    for filing in filings:
        text = fetch_sec_risk_section(filing["url"])
        if not text:
            continue
        records.append(
            {
                "symbol": ticker,
                "date": pd.to_datetime(filing["filingDate"]),
                "source": "sec_edgar",
                "type": filing["formType"],
                "doc_id": filing["accessionNumber"],
                "text": text,
                "url": filing["url"],
            }
        )
    return records


def download_sec_texts(config: TextIngestionConfig) -> pd.DataFrame:
    # Placeholder: in real implementation we'd call SEC API. Here we simulate structure.
    rows = []
    for ticker in tqdm(config.tickers, desc="Tickers"):
        filings = [
            {
                "filingDate": "2024-02-01",
                "formType": "10-K",
                "accessionNumber": f"{ticker}-20240201",
                "url": f"https://www.sec.gov/Archives/edgar/data/{ticker}/10k.html",
            }
        ]
        rows.extend(build_text_records(ticker, filings))
    return pd.DataFrame(rows)


def run(cfg: TextIngestionConfig) -> pd.DataFrame:
    with timeblock("text_ingestion"):
        df = download_sec_texts(cfg)
        if df.empty:
            logger.warning("No texts downloaded; verify credentials and endpoints.")
        else:
            write_parquet(df, cfg.output_path, partition_cols=["symbol"])
    return df


def build_config(overrides: list[str]) -> TextIngestionConfig:
    with initialize_config_dir(version_base=None, config_dir="../configs"):
        cfg = compose(config_name="data", overrides=overrides)
    output_path = f"{cfg.storage.raw}/texts.parquet"
    return TextIngestionConfig(
        tickers=list(cfg.market.tickers),
        forms=list(cfg.fundamentals.forms),
        max_docs_per_day=cfg.text.max_docs_per_day,
        output_path=output_path,
        sec_api_key=cfg.text.sec_api_key,
    )


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.overrides or [])
    df = run(cfg)
    logger.info("Harvested {} textual documents", len(df))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest textual data sources (SEC risk factors, news).")
    parser.add_argument("--overrides", nargs="*", default=[])
    main(parser.parse_args())
