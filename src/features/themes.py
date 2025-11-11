from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import umap
from hdbscan import HDBSCAN
from loguru import logger


@dataclass
class ThemeConfig:
    n_neighbors: int = 15
    min_dist: float = 0.1
    cluster_min_size: int = 20
    cluster_min_samples: int = 5


def reduce_dimensionality(embeddings: np.ndarray, cfg: ThemeConfig) -> np.ndarray:
    reducer = umap.UMAP(n_neighbors=cfg.n_neighbors, min_dist=cfg.min_dist, metric="cosine", random_state=42)
    return reducer.fit_transform(embeddings)


def cluster_embeddings(embedding_2d: np.ndarray, cfg: ThemeConfig) -> np.ndarray:
    clusterer = HDBSCAN(min_cluster_size=cfg.cluster_min_size, min_samples=cfg.cluster_min_samples, metric="euclidean")
    labels = clusterer.fit_predict(embedding_2d)
    return labels


def build_theme_scores(df_embeddings: pd.DataFrame, cfg: ThemeConfig | None = None) -> pd.DataFrame:
    if df_embeddings.empty:
        return pd.DataFrame()
    config = cfg or ThemeConfig()
    numeric_cols = [col for col in df_embeddings.columns if col.startswith("embedding_pc")]
    embeddings = df_embeddings[numeric_cols].values
    reduced = reduce_dimensionality(embeddings, config)
    labels = cluster_embeddings(reduced, config)
    df = df_embeddings[["symbol", "date"]].copy()
    df["theme_cluster"] = labels
    theme_counts = df.groupby("theme_cluster").size().sort_values(ascending=False)
    logger.info("Theme distribution: {}", theme_counts.to_dict())
    dummies = pd.get_dummies(df["theme_cluster"], prefix="theme")
    df = pd.concat([df, dummies], axis=1)
    return df
