from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA

from src.utils.seeds import set_global_seed


@dataclass
class EmbeddingConfig:
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    batch_size: int = 64
    normalize: bool = True
    n_components: int = 10


def load_model(cfg: EmbeddingConfig) -> SentenceTransformer:
    model = SentenceTransformer(cfg.model_name)
    return model


def compute_embeddings(df_texts: pd.DataFrame, cfg: EmbeddingConfig) -> np.ndarray:
    model = load_model(cfg)
    return model.encode(
        df_texts["text"].tolist(),
        batch_size=cfg.batch_size,
        normalize_embeddings=cfg.normalize,
        convert_to_numpy=True,
        show_progress_bar=True,
    )


def reduce_embeddings(embeddings: np.ndarray, cfg: EmbeddingConfig) -> pd.DataFrame:
    set_global_seed(42)
    pca = PCA(n_components=min(cfg.n_components, embeddings.shape[1]))
    reduced = pca.fit_transform(embeddings)
    columns = [f"embedding_pc{i+1}" for i in range(reduced.shape[1])]
    return pd.DataFrame(reduced, columns=columns)


def build_llm_embeddings(df_texts: pd.DataFrame, cfg: EmbeddingConfig | None = None) -> pd.DataFrame:
    if df_texts.empty:
        return pd.DataFrame()
    config = cfg or EmbeddingConfig()
    embeddings = compute_embeddings(df_texts, config)
    reduced = reduce_embeddings(embeddings, config)
    reduced["symbol"] = df_texts["symbol"].values
    reduced["date"] = pd.to_datetime(df_texts["date"]).dt.floor("D")
    return reduced
