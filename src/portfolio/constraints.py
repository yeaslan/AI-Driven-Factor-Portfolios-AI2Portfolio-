from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class PortfolioConstraints:
    leverage: float = 1.0
    weight_max: float = 0.05
    weight_min: float = -0.05
    sector_cap: float = 0.25
    turnover_max: float = 0.4
    cash_buffer: float = 0.01
    beta_target: float | None = None
    exposures: Dict[str, float] | None = None


def apply_leverage(weights: np.ndarray, leverage: float) -> np.ndarray:
    return weights * leverage / (np.sum(np.abs(weights)) + 1e-8)


def enforce_bounds(weights: np.ndarray, weight_min: float, weight_max: float) -> np.ndarray:
    return np.clip(weights, weight_min, weight_max)
