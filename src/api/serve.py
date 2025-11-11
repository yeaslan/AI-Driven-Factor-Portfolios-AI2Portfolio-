from __future__ import annotations

from pathlib import Path
from typing import List

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.security import APIKeyHeader

from src.utils.io import read_parquet

API_KEY_NAME = "X-API-Key"
API_KEY = Path(".api-key").read_text().strip() if Path(".api-key").exists() else "demo-key"

app = FastAPI(title="AI Factor Portfolio Signals")
api_key_header = APIKeyHeader(name=API_KEY_NAME, auto_error=False)


def validate_key(api_key: str = Depends(api_key_header)) -> str:
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key


@app.get("/signals")
def get_signals(date: str = Query(..., description="As-of date YYYY-MM-DD"), _: str = Depends(validate_key)):
    path = Path("data/processed/unified_alpha_predictions.parquet")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Predictions not ready")
    df = read_parquet(path)
    filtered = df[df["date"] == pd.to_datetime(date)]
    return filtered.to_dict(orient="records")


@app.get("/themes")
def get_themes(_: str = Depends(validate_key)):
    path = Path("data/processed/themes.parquet")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Themes not available")
    df = read_parquet(path)
    return df.to_dict(orient="records")


@app.get("/peers")
def get_peers(ticker: str, k: int = 5, _: str = Depends(validate_key)):
    path = Path("data/processed/simnet_embeddings.parquet")
    if not path.exists():
        raise HTTPException(status_code=404, detail="Embeddings not available")
    df = read_parquet(path)
    pivot = df.pivot(index="symbol", columns="embedding_dim", values="value")
    if ticker not in pivot.index:
        raise HTTPException(status_code=404, detail=f"{ticker} not found")
    target = pivot.loc[ticker].values
    distances = ((pivot.values - target) ** 2).sum(axis=1) ** 0.5
    pivot["distance"] = distances
    neighbors = pivot.sort_values("distance").iloc[1 : k + 1]
    return [{"symbol": idx, "distance": float(row["distance"])} for idx, row in neighbors.iterrows()]
