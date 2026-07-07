"""LightGBM training under purged CV, with cross-sectional ranking and MLflow logging.

The model predicts the within-date z-score of the forward return (a rank-friendly,
regime-stable target). Predictions are ranked cross-sectionally each day to form the
signal consumed by the backtest and the API.

Validation is purged + embargoed (see cv.py): every reported rank-IC is out-of-sample.
MLflow logging is optional and degrades gracefully if mlflow is unavailable.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from idx_alpha.config import load_config
from idx_alpha.cv import PurgedTimeSeriesSplit
from idx_alpha.features.build import compute_rank_ic, feature_columns
from idx_alpha.labels import label_col


@dataclass
class TrainResult:
    oos_predictions: pd.DataFrame  # date, ticker, pred, label
    fold_ics: list[float]
    mean_oos_rank_ic: float
    feature_importance: pd.DataFrame
    final_model: object
    features: list[str] = field(default_factory=list)


def _within_date_zscore(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby("date", sort=False)[col]
    mean = g.transform("mean")
    std = g.transform("std").replace(0.0, np.nan)
    return (df[col] - mean) / std


def _make_estimator(cfg: dict):
    import lightgbm as lgb

    m = cfg["model"]
    return lgb.LGBMRegressor(
        objective=m["objective"],
        n_estimators=int(m["n_estimators"]),
        learning_rate=float(m["learning_rate"]),
        num_leaves=int(m["num_leaves"]),
        max_depth=int(m["max_depth"]),
        min_child_samples=int(m["min_child_samples"]),
        subsample=float(m["subsample"]),
        subsample_freq=int(m["subsample_freq"]),
        colsample_bytree=float(m["colsample_bytree"]),
        reg_lambda=float(m["reg_lambda"]),
        random_state=int(m["random_state"]),
        n_jobs=-1,
        verbosity=-1,
    )


def train(
    feats: pd.DataFrame,
    cfg: dict | None = None,
    feature_cols: list[str] | None = None,
    use_mlflow: bool = True,
) -> TrainResult:
    """Train LightGBM under purged CV; return OOS predictions, ICs, and a final model."""
    if cfg is None:
        cfg = load_config()
    if feature_cols is None:
        feature_cols = feature_columns()

    lc = label_col(cfg)
    min_names = int(cfg["model"]["min_names_per_day"])

    df = feats.dropna(subset=[lc]).copy()
    df["target_z"] = _within_date_zscore(df, lc)
    df = df.dropna(subset=["target_z"]).reset_index(drop=True)

    X = df[feature_cols]
    y = df["target_z"].to_numpy()

    splitter = PurgedTimeSeriesSplit.from_config(cfg)
    oos_parts: list[pd.DataFrame] = []
    fold_ics: list[float] = []

    for train_pos, val_pos in splitter.split(df["date"]):
        est = _make_estimator(cfg)
        est.fit(X.iloc[train_pos], y[train_pos])
        preds = est.predict(X.iloc[val_pos])
        part = df.iloc[val_pos][["date", "ticker", lc]].copy()
        part["pred"] = preds
        oos_parts.append(part)
        ic, _ = compute_rank_ic(
            part.rename(columns={lc: "label"}), "pred", "label", min_names=min_names
        )
        fold_ics.append(ic)

    oos = pd.concat(oos_parts, ignore_index=True).rename(columns={lc: "label"})
    mean_ic, _ = compute_rank_ic(oos, "pred", "label", min_names=min_names)

    # Final model on all usable data (for serving).
    final = _make_estimator(cfg)
    final.fit(X, y)
    importance = pd.DataFrame(
        {"feature": feature_cols, "importance": final.feature_importances_}
    ).sort_values("importance", ascending=False, ignore_index=True)

    result = TrainResult(
        oos_predictions=oos,
        fold_ics=[float(x) for x in fold_ics],
        mean_oos_rank_ic=float(mean_ic),
        feature_importance=importance,
        final_model=final,
        features=list(feature_cols),
    )

    if use_mlflow:
        _log_mlflow(result, cfg)
    return result


def _log_mlflow(result: TrainResult, cfg: dict) -> None:
    """Log params, metrics, and file artifacts to MLflow. Never raises."""
    try:
        # MLflow 3.x keeps the local file store behind this opt-in flag.
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        import mlflow

        mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
        mlflow.set_experiment(cfg["mlflow"]["experiment_name"])
        with mlflow.start_run():
            mlflow.log_params({f"model_{k}": v for k, v in cfg["model"].items()})
            mlflow.log_param("horizon_k", cfg["labels"]["horizon_k"])
            mlflow.log_param("features", ",".join(result.features))
            mlflow.log_param("cv_n_splits", cfg["cv"]["n_splits"])
            mlflow.log_param("cv_embargo_days", cfg["cv"]["embargo_days"])
            mlflow.log_metric("mean_oos_rank_ic", result.mean_oos_rank_ic)
            for i, ic in enumerate(result.fold_ics):
                mlflow.log_metric("fold_rank_ic", ic, step=i)
            for _, row in result.feature_importance.iterrows():
                mlflow.log_metric(f"imp_{row['feature']}", float(row["importance"]))
            # Model + importance as plain file artifacts (avoids the model registry,
            # which is unsupported on a sqlite tracking backend).
            with tempfile.TemporaryDirectory() as td:
                fi_path = os.path.join(td, "feature_importance.csv")
                result.feature_importance.to_csv(fi_path, index=False)
                mlflow.log_artifact(fi_path)
                try:
                    model_path = os.path.join(td, "model.txt")
                    result.final_model.booster_.save_model(model_path)
                    mlflow.log_artifact(model_path)
                except Exception:
                    pass
    except Exception:
        return
