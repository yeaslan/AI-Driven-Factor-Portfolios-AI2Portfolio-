from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import pandas as pd


@dataclass
class PITJoiner:
    """Point-in-time join helper enforcing availability timestamp <= as-of date."""

    asof_col: str = "date"
    availability_col: str = "source_ts"

    def validate(self, df: pd.DataFrame) -> None:
        mask = df[self.availability_col] > df[self.asof_col]
        if mask.any():
            offenders = df.loc[mask, [self.asof_col, self.availability_col]].head()
            raise ValueError(f"Point-in-time violation detected:\n{offenders}")

    def join(self, left: pd.DataFrame, right: pd.DataFrame, on: Iterable[str]) -> pd.DataFrame:
        merged = pd.merge_asof(
            left.sort_values(self.asof_col),
            right.sort_values(self.availability_col),
            left_on=self.asof_col,
            right_on=self.availability_col,
            by=list(on),
            direction="backward",
        )
        self.validate(merged)
        return merged


def lag_by_reporting_delay(df: pd.DataFrame, date_col: str, delay_days: int) -> pd.DataFrame:
    shifted = df.copy()
    shifted[date_col] = shifted[date_col] + pd.offsets.Day(delay_days)
    return shifted
