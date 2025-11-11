import pandas as pd

from src.utils.ptit import PITJoiner, lag_by_reporting_delay


def test_pit_joiner_enforces_availability():
    left = pd.DataFrame({"symbol": ["AAPL"], "date": pd.to_datetime(["2024-01-10"]), "value": [1.0]})
    right = pd.DataFrame(
        {
            "symbol": ["AAPL"],
            "source_ts": pd.to_datetime(["2024-01-09"]),
            "metric": [2.0],
        }
    )
    joiner = PITJoiner(asof_col="date", availability_col="source_ts")
    merged = joiner.join(left, right, on=["symbol"])
    assert merged["metric"].iloc[0] == 2.0


def test_lag_by_reporting_delay():
    df = pd.DataFrame({"source_ts": pd.to_datetime(["2024-01-01"])})
    lagged = lag_by_reporting_delay(df, "source_ts", 60)
    assert lagged["source_ts"].iloc[0] == pd.Timestamp("2024-03-01")
