"""Tests for model persistence, ranking generation, drift, and the API."""

from __future__ import annotations

import copy

from idx_alpha.config import load_config
from idx_alpha.data.clean import clean_panel
from idx_alpha.features.build import ALL_FEATURES, build_features, feature_columns
from idx_alpha.model.persist import load_bundle, save_bundle
from idx_alpha.model.train import train
from idx_alpha.monitoring import build_reference, drift_status, psi_for_frame
from idx_alpha.serving.ranking import generate_rankings


def _cfg(tmp_path):
    cfg = copy.deepcopy(load_config())
    cfg["cv"]["n_splits"] = 3
    cfg["cv"]["min_train_days"] = 150
    cfg["model"]["n_estimators"] = 60
    cfg["model"]["min_names_per_day"] = 10
    cfg["universe"]["min_median_value_idr"] = 1.0  # keep synthetic names tradeable
    cfg["serving"]["model_dir"] = str(tmp_path / "model")
    cfg["serving"]["top_n"] = 5
    return cfg


def _train_and_save(wide_panel, cfg):
    cleaned = clean_panel(wide_panel)
    feats = build_features(cleaned, cfg, raw_features=ALL_FEATURES)
    res = train(feats, cfg, feature_cols=feature_columns(ALL_FEATURES), use_mlflow=False)
    ref = build_reference(feats, ALL_FEATURES)
    path = save_bundle(res, cfg, ALL_FEATURES, ref, {"mean_oos_rank_ic": res.mean_oos_rank_ic})
    return cleaned, path


def test_bundle_roundtrip(wide_panel, tmp_path):
    cfg = _cfg(tmp_path)
    _, path = _train_and_save(wide_panel, cfg)
    bundle = load_bundle(path)
    assert bundle["meta"]["raw_features"] == ALL_FEATURES
    assert bundle["meta"]["horizon_k"] == cfg["labels"]["horizon_k"]
    assert bundle["booster"] is not None


def test_generate_rankings_structure(wide_panel, tmp_path):
    cfg = _cfg(tmp_path)
    cleaned, path = _train_and_save(wide_panel, cfg)
    bundle = load_bundle(path)
    res = generate_rankings(cleaned, bundle, cfg, top_n=5)
    r = res["rankings"]
    assert len(r) <= 5 and len(r) > 0
    assert list(r["rank"]) == sorted(r["rank"])  # ranked ascending by rank number
    assert r["pred"].is_monotonic_decreasing  # rank 1 has highest pred


def test_psi_detects_shift(wide_panel):
    cfg = load_config()
    feats = build_features(clean_panel(wide_panel), cfg, raw_features=ALL_FEATURES)
    ref = build_reference(feats, ALL_FEATURES)
    same = psi_for_frame(ref, feats, ALL_FEATURES)
    shifted = feats.copy()
    for f in ALL_FEATURES:
        shifted[f] = shifted[f] + 5.0  # large distribution shift
    moved = psi_for_frame(ref, shifted, ALL_FEATURES)
    # Shifted distribution has clearly higher PSI on at least one feature.
    assert max(moved.values()) > max(same.values())
    assert drift_status(1.0) == "significant"
    assert drift_status(0.01) == "stable"


def test_api_endpoints(wide_panel, tmp_path, monkeypatch):
    import pytest

    # Starlette's TestClient needs httpx (some versions probe httpx2 first). If the
    # HTTP client stack is unavailable for any reason, skip rather than hard-fail CI.
    try:
        from fastapi.testclient import TestClient
    except (ImportError, RuntimeError) as exc:  # pragma: no cover - env-dependent
        pytest.skip(f"TestClient unavailable: {exc}")

    cfg = _cfg(tmp_path)
    cleaned, path = _train_and_save(wide_panel, cfg)

    import idx_alpha.serving.api as api

    api._state.cache_clear()
    monkeypatch.setattr(api, "load_config", lambda *a, **k: cfg)
    monkeypatch.setattr(api, "load_bundle", lambda *a, **k: load_bundle(path))
    monkeypatch.setattr(api, "run_clean", lambda *a, **k: cleaned)
    monkeypatch.setattr(api, "resolve_data_path", lambda p: tmp_path / "does_not_exist.parquet")

    client = TestClient(api.app)
    assert client.get("/health").json()["model_loaded"] is True
    latest = client.get("/rankings/latest").json()
    assert "rankings" in latest and len(latest["rankings"]) > 0
    assert "drift" in client.get("/drift").json()
    api._state.cache_clear()
