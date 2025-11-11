from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class SimNetSample:
    anchor: torch.Tensor
    positive: torch.Tensor
    negative: torch.Tensor


class SimNetDataset(Dataset):
    def __init__(self, features: pd.DataFrame, positives: dict[str, set[str]], negatives: dict[str, set[str]]):
        self.symbols = features["symbol"].unique()
        self.features = features.set_index(["symbol", "date"])
        self.feature_cols = [col for col in features.columns if col not in {"symbol", "date"}]
        self.positives = positives
        self.negatives = negatives

    def __len__(self) -> int:
        return len(self.symbols)

    def _get_vector(self, symbol: str) -> torch.Tensor:
        latest = self.features.loc[(symbol, slice(None)), self.feature_cols].dropna().tail(1)
        if latest.empty:
            latest = np.zeros(len(self.feature_cols))
        else:
            latest = latest.values[0]
        return torch.tensor(latest, dtype=torch.float32)

    def __getitem__(self, idx: int) -> SimNetSample:
        anchor_symbol = self.symbols[idx]
        pos_symbol = next(iter(self.positives.get(anchor_symbol, {anchor_symbol})))
        neg_symbol = next(iter(self.negatives.get(anchor_symbol, {anchor_symbol})))
        return SimNetSample(
            anchor=self._get_vector(anchor_symbol),
            positive=self._get_vector(pos_symbol),
            negative=self._get_vector(neg_symbol),
        )
