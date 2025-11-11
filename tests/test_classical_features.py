import numpy as np
import pandas as pd

from src.features.classical import compute_classical_factors


def test_compute_classical_factors_produces_columns():
    dates = pd.date_range("2024-01-01", periods=300, freq="D")
    rng = np.random.default_rng(0)
    data = {
        "symbol": ["AAPL"] * len(dates),
        "date": dates,
        "adj close": np.linspace(100, 150, len(dates)),
        "excess_return": rng.normal(0, 0.01, len(dates)),
        "mkt_rf": rng.normal(0, 0.01, len(dates)),
    }
    panel = pd.DataFrame(data)
    enriched = compute_classical_factors(panel)
    expected_cols = {"momentum_252", "momentum_126", "momentum_21", "momentum_5", "volatility_idio", "beta_mkt"}
    assert expected_cols.issubset(set(enriched.columns))
