"""FastAPI service exposing today's IDX ranking.

Endpoints:
- GET /health            : liveness + whether a model is loaded.
- GET /model/info        : model metadata and headline metrics.
- GET /rankings/latest   : today's ranked list (top N) from the latest cleaned data.
- GET /drift             : feature-drift (PSI) for the latest cross-section.

The model bundle and cleaned panel are loaded once at startup. Rebuild them by
retraining (`idx-alpha train`) and restarting the service.
"""

from __future__ import annotations

import math
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException

from idx_alpha.config import load_config, resolve_data_path
from idx_alpha.model.persist import load_bundle
from idx_alpha.pipeline import run_clean
from idx_alpha.serving.ranking import generate_rankings

app = FastAPI(title="IDX Cross-Sectional Alpha", version="0.1.0")


def _json_safe(obj):
    """Recursively replace non-finite floats (NaN/inf) with None for JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    return obj


@lru_cache(maxsize=1)
def _state():
    cfg = load_config()
    bundle = load_bundle(cfg=cfg)
    cleaned_path = resolve_data_path(cfg["data"]["cleaned_path"])
    cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else run_clean(cfg)
    return {"cfg": cfg, "bundle": bundle, "cleaned": cleaned}


@app.get("/health")
def health():
    try:
        _ = _state()["bundle"]
        return {"status": "ok", "model_loaded": True}
    except Exception as exc:  # noqa: BLE001
        return {"status": "degraded", "model_loaded": False, "detail": str(exc)}


@app.get("/model/info")
def model_info():
    s = _state()
    meta = {k: v for k, v in s["bundle"]["meta"].items() if k != "drift_reference"}
    return _json_safe({"meta": meta, "metrics": s["bundle"]["metrics"]})


@app.get("/rankings/latest")
def rankings_latest(top_n: int | None = None):
    s = _state()
    try:
        res = generate_rankings(s["cleaned"], s["bundle"], s["cfg"], top_n=top_n)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    res = dict(res)
    res["rankings"] = res["rankings"].to_dict(orient="records")
    return _json_safe(res)


@app.get("/drift")
def drift():
    s = _state()
    res = generate_rankings(s["cleaned"], s["bundle"], s["cfg"])
    return _json_safe({"as_of": res["as_of"], "drift": res["drift"]})
