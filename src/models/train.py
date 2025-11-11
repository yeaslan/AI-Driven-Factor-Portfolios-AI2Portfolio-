from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import mlflow
import pandas as pd
from hydra import compose, initialize_config_dir
from loguru import logger
from omegaconf import DictConfig
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import spearmanr

from src.utils.io import read_parquet, write_parquet
from src.utils.seeds import set_global_seed
from src.utils.timer import timeblock


@dataclass
class TrainArtifacts:
    model: lgb.Booster
    predictions: pd.DataFrame
    feature_importance: pd.DataFrame


def build_dataset(panel: pd.DataFrame, feature_cols: Sequence[str], target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    X = panel[list(feature_cols)].fillna(0.0)
    y = panel[target_col]
    return X, y


def time_series_cv(X: pd.DataFrame, y: pd.Series, params: dict, splits: int = 5) -> tuple[lgb.Booster, pd.Series]:
    tscv = TimeSeriesSplit(n_splits=splits)
    oof = pd.Series(index=y.index, dtype=float)
    best_model: lgb.Booster | None = None
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
        train_ds = lgb.Dataset(X_train, label=y_train)
        val_ds = lgb.Dataset(X_val, label=y_val, reference=train_ds)
        model = lgb.train(
            params,
            train_ds,
            valid_sets=[val_ds],
            num_boost_round=params.get("n_estimators", 1000),
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        )
        preds = model.predict(X_val)
        oof.iloc[val_idx] = preds
        best_model = model
        logger.info("Fold {} RMSE {:.4f}", fold, mean_squared_error(y_val, preds, squared=False))
    if best_model is None:
        raise RuntimeError("Training failed, no model produced.")
    return best_model, oof


def evaluate(preds: pd.Series, y_true: pd.Series) -> dict[str, float]:
    ic, _ = spearmanr(preds, y_true)
    return {
        "rmse": mean_squared_error(y_true, preds, squared=False),
        "r2": r2_score(y_true, preds),
        "ic": ic,
    }


def train(cfg: DictConfig) -> TrainArtifacts:
    set_global_seed(cfg.general.seed)

    panel = read_parquet(cfg.data.panel_path if "panel_path" in cfg.data else "data/processed/feature_panel.parquet")
    feature_cols = []
    for section in cfg.featureset.values():
        feature_cols.extend(section.get("include", []))
    target_col = cfg.general.label

    X, y = build_dataset(panel, feature_cols, target_col)
    params = dict(cfg.model.params)
    params["verbose"] = -1

    with mlflow.start_run(run_name=cfg.general.get("run_name", "unified_alpha")):
        mlflow.log_params(params)
        logger.info("Training LightGBM with {} features", len(feature_cols))
        model, oof = time_series_cv(X, y, params)
        metrics = evaluate(oof, y)
        mlflow.log_metrics(metrics)
        importance = pd.DataFrame({"feature": feature_cols, "importance": model.feature_importance()})
        predictions = pd.DataFrame({"date": panel["date"], "symbol": panel["symbol"], "prediction": oof})
        output_dir = Path(cfg.outputs.model_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_model(str(output_dir / "model.txt"))
        write_parquet(predictions, cfg.outputs.predictions_path)
        write_parquet(importance, cfg.outputs.feature_importance_path)
        logger.info("Metrics {}", metrics)
    return TrainArtifacts(model=model, predictions=predictions, feature_importance=importance)


def build_config(config_name: str, overrides: list[str]) -> DictConfig:
    config_dir = Path(__file__).resolve().parents[2] / "configs/models"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = compose(config_name=config_name, overrides=overrides)
    cfg.data = {"panel_path": "data/processed/feature_panel.parquet"}
    return cfg


def main(args: argparse.Namespace) -> None:
    cfg = build_config(args.config_name, args.overrides or [])
    with timeblock("unified_alpha_training"):
        train(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train unified alpha model.")
    parser.add_argument("--config-name", default="unified_alpha")
    parser.add_argument("--overrides", nargs="*", default=[])
    main(parser.parse_args())
