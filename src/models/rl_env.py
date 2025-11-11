from __future__ import annotations

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces


class PortfolioEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": ["human"]}

    def __init__(self, features: pd.DataFrame, returns: pd.DataFrame, config: dict):
        super().__init__()
        self.features = features.sort_index()
        self.returns = returns.sort_index()
        self.config = config
        self.lookback = config.get("lookback_window", 60)
        self.transaction_cost = config.get("transaction_cost_bps", 5) / 1e4
        self.slippage = config.get("slippage_bps", 3) / 1e4
        self.risk_aversion = config.get("risk_aversion", 5.0)
        self.max_leverage = config.get("max_leverage", 1.5)
        self.columns = returns.columns
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(len(self.columns),), dtype=np.float32)
        obs_shape = (self.lookback, len(self.columns),)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=obs_shape, dtype=np.float32)
        self._t = self.lookback
        self._weights = np.zeros(len(self.columns), dtype=np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):  # type: ignore[override]
        super().reset(seed=seed)
        self._t = self.lookback
        self._weights = np.zeros(len(self.columns), dtype=np.float32)
        return self._get_observation(), {}

    def _get_observation(self) -> np.ndarray:
        window_features = self.features.iloc[self._t - self.lookback : self._t].values
        return window_features

    def step(self, action: np.ndarray):  # type: ignore[override]
        action = np.clip(action, -self.max_leverage, self.max_leverage)
        prev_weights = self._weights
        self._weights = action / (np.sum(np.abs(action)) + 1e-8)
        ret = self.returns.iloc[self._t].values
        gross_return = float(np.dot(self._weights, ret))
        turnover = np.sum(np.abs(self._weights - prev_weights))
        costs = turnover * (self.transaction_cost + self.slippage)
        reward = gross_return - self.risk_aversion * np.var(ret) - costs
        self._t += 1
        terminated = self._t >= len(self.returns)
        truncated = False
        info = {"portfolio_return": gross_return, "turnover": turnover, "costs": costs}
        return self._get_observation(), reward, terminated, truncated, info

    def render(self):  # type: ignore[override]
        pass
