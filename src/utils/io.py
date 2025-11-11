from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from loguru import logger


def ensure_directory(path: Path | str) -> Path:
    """Create parent directory if it does not exist and return the path."""
    path_obj = Path(path)
    if path_obj.suffix:
        directory = path_obj.parent
    else:
        directory = path_obj
    if not directory.exists():
        logger.debug("Creating directory {}", directory)
        directory.mkdir(parents=True, exist_ok=True)
    return path_obj


def read_parquet(path: Path | str, columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Consistent parquet reader with logging."""
    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Parquet file not found: {path_obj}")
    logger.info("Loading parquet {}", path_obj)
    return pd.read_parquet(path_obj, columns=list(columns) if columns else None)


def write_parquet(df: pd.DataFrame, path: Path | str, *, partition_cols: list[str] | None = None) -> None:
    """Write a dataframe to parquet with metadata logging."""
    path_obj = ensure_directory(path)
    kwargs: dict[str, Any] = {}
    if partition_cols:
        kwargs["partition_cols"] = partition_cols
    logger.info("Writing {} rows to parquet {}", len(df), path_obj)
    df.to_parquet(path_obj, index=False, **kwargs)


def read_json(path: Path | str) -> dict[str, Any]:
    path_obj = Path(path)
    with path_obj.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: dict[str, Any], path: Path | str, *, indent: int = 2) -> None:
    path_obj = ensure_directory(path)
    with path_obj.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent, sort_keys=True)
    logger.info("Wrote JSON {}", path_obj)
