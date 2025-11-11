from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback

from src.models.rl_env import PortfolioEnv
from src.utils.io import read_parquet
from src.utils.timer import timeblock


def build_env(cfg) -> PortfolioEnv:
    features = read_parquet(cfg.env.features_path)
    returns = read_parquet(cfg.env.returns_path)
    features = features.set_index("date").pivot(columns="symbol", values=cfg.env.feature_column).fillna(0)
    returns = returns.set_index("date").pivot(columns="symbol", values="excess_return").fillna(0)
    env = PortfolioEnv(features, returns, dict(cfg.env))
    return env


def train(cfg) -> None:
    env = build_env(cfg)
    model = PPO(cfg.agent.policy, env, verbose=1, learning_rate=cfg.agent.learning_rate, batch_size=cfg.agent.batch_size)
    eval_env = build_env(cfg)
    checkpoint_dir = Path(cfg.outputs.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    callback = EvalCallback(eval_env, best_model_save_path=str(checkpoint_dir), eval_freq=cfg.training.eval_freq)
    model.learn(total_timesteps=cfg.training.timesteps, callback=callback)
    model.save(str(checkpoint_dir / "final_model.zip"))
    logger.info("RL model trained and saved to {}", checkpoint_dir)


def build_config(overrides):
    config_dir = Path(__file__).resolve().parents[2] / "configs/portfolio"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name="rl_ppo", overrides=overrides)
    cfg.env["features_path"] = "data/processed/unified_alpha_predictions.parquet"
    cfg.env["returns_path"] = "data/processed/feature_panel.parquet"
    cfg.env["feature_column"] = "prediction"
    return cfg


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.overrides or [])
    with timeblock("rl_training"):
        train(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL allocator.")
    parser.add_argument("--overrides", nargs="*", default=[])
    main(parser.parse_args())
