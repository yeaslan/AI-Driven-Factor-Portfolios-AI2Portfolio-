from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.utils.seeds import set_global_seed


@dataclass
class FinBERTConfig:
    model_name: str = "ProsusAI/finbert"
    batch_size: int = 16
    max_length: int = 256
    device: str = "cpu"


@functools.cache
def _load_models(config: FinBERTConfig) -> tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    tokenizer = AutoTokenizer.from_pretrained(config.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(config.model_name)
    model.to(config.device)
    model.eval()
    return tokenizer, model


def infer_sentiment(texts: Iterable[str], config: FinBERTConfig) -> np.ndarray:
    tokenizer, model = _load_models(config)
    outputs = []
    with torch.no_grad():
        for i in range(0, len(texts), config.batch_size):
            batch_texts = texts[i : i + config.batch_size]
            tokens = tokenizer(
                list(batch_texts), truncation=True, padding=True, max_length=config.max_length, return_tensors="pt"
            ).to(config.device)
            logits = model(**tokens).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            outputs.append(probs)
    return np.vstack(outputs)


def aggregate_sentiment(df: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    columns = ["finbert_neg", "finbert_neu", "finbert_pos"]
    enriched = df.copy()
    enriched[columns] = scores
    enriched["finbert_delta_pos"] = enriched.groupby("symbol")["finbert_pos"].diff()
    enriched["finbert_vol_pos"] = enriched.groupby("symbol")["finbert_pos"].rolling(5).std().reset_index(level=0, drop=True)
    daily = (
        enriched.groupby(["symbol", pd.Grouper(key="date", freq="D")])[columns + ["finbert_delta_pos", "finbert_vol_pos"]]
        .mean()
        .reset_index()
    )
    return daily


def build_finbert_features(df_texts: pd.DataFrame, config: FinBERTConfig | None = None) -> pd.DataFrame:
    if df_texts.empty:
        return pd.DataFrame(columns=["symbol", "date", "finbert_pos", "finbert_neg", "finbert_neu", "finbert_delta_pos", "finbert_vol_pos"])
    cfg = config or FinBERTConfig()
    set_global_seed(42)
    df_texts = df_texts.sort_values(["symbol", "date"])
    scores = infer_sentiment(df_texts["text"].tolist(), cfg)
    features = aggregate_sentiment(df_texts, scores)
    return features
