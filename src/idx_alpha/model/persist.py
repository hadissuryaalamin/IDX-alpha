"""Persist and load a trained model bundle for serving.

A bundle is a directory containing:
- ``model.txt``   : the LightGBM booster.
- ``meta.json``   : feature list, label horizon, train-end date, and the frozen
                    drift reference (raw-feature reference distributions).
- ``metrics.json``: OOS rank-IC, fold ICs, and headline backtest metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

from idx_alpha.config import load_config, resolve_data_path


def save_bundle(
    result,
    cfg: dict,
    raw_features: list[str],
    reference: dict,
    metrics: dict,
    model_dir: str | Path | None = None,
) -> Path:
    if model_dir is None:
        model_dir = cfg["serving"]["model_dir"]
    path = resolve_data_path(model_dir)
    path.mkdir(parents=True, exist_ok=True)

    result.final_model.booster_.save_model(str(path / "model.txt"))
    meta = {
        "features": result.features,
        "raw_features": raw_features,
        "horizon_k": int(cfg["labels"]["horizon_k"]),
        "label_col": f"fwd_ret_{int(cfg['labels']['horizon_k'])}",
        "train_end_date": str(result.oos_predictions["date"].max().date())
        if len(result.oos_predictions)
        else None,
        "drift_reference": reference,
    }
    (path / "meta.json").write_text(json.dumps(meta, indent=2))
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))
    result.feature_importance.to_csv(path / "feature_importance.csv", index=False)
    return path


def load_bundle(model_dir: str | Path | None = None, cfg: dict | None = None) -> dict:
    if cfg is None:
        cfg = load_config()
    if model_dir is None:
        model_dir = cfg["serving"]["model_dir"]
    path = resolve_data_path(model_dir)
    if not (path / "model.txt").exists():
        raise FileNotFoundError(f"No trained model at {path}. Run `idx-alpha train` first.")
    import lightgbm as lgb

    booster = lgb.Booster(model_file=str(path / "model.txt"))
    meta = json.loads((path / "meta.json").read_text())
    metrics_path = path / "metrics.json"
    metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    return {"booster": booster, "meta": meta, "metrics": metrics}
