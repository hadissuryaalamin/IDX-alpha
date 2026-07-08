"""Command-line entrypoint: reproduce the whole pipeline with one tool.

idx-alpha clean       # raw -> cleaned (validated) parquet
idx-alpha features    # cleaned -> feature matrix parquet
idx-alpha evaluate    # out-of-sample rank-IC per feature (honesty gate)
idx-alpha train       # train under purged CV, backtest, persist model bundle
idx-alpha backtest    # net-of-cost metrics from the last training's OOS predictions
idx-alpha rank        # print today's ranking from the persisted model
idx-alpha serve       # launch the FastAPI service
"""

from __future__ import annotations

import argparse

import pandas as pd

from idx_alpha.backtest.engine import backtest as run_backtest
from idx_alpha.config import load_config, resolve_data_path
from idx_alpha.evaluate import evaluate_feature_ic
from idx_alpha.features.build import active_raw_features, feature_columns
from idx_alpha.model.persist import load_bundle, save_bundle
from idx_alpha.model.train import train
from idx_alpha.monitoring import build_reference
from idx_alpha.pipeline import run_clean, run_features
from idx_alpha.serving.ranking import generate_rankings
from idx_alpha.universe import add_tradeable_flag


def _cmd_clean(cfg):
    cleaned = run_clean(cfg)
    print(f"cleaned panel: {cleaned.shape} -> {cfg['data']['cleaned_path']}")


def _cmd_features(cfg):
    feats = run_features(cfg=cfg)
    print(f"feature matrix: {feats.shape} -> {cfg['data']['features_path']}")


def _cmd_evaluate(cfg):
    feats = run_features(cfg=cfg, persist=False)
    table = evaluate_feature_ic(feats, cfg, feature_cols=feature_columns(active_raw_features(cfg)))
    print(table.to_string(index=False))


def _cmd_train(cfg):
    cleaned = run_clean(cfg)
    raw_features = active_raw_features(cfg)
    feats = run_features(cleaned=cleaned, cfg=cfg, raw_features=raw_features)
    res = train(feats, cfg, feature_cols=feature_columns(raw_features), use_mlflow=True)

    tr = add_tradeable_flag(cleaned, cfg)[["date", "ticker", "tradeable"]]
    bt = run_backtest(res.oos_predictions, cfg, tradeable=tr)
    reference = build_reference(feats, raw_features)
    metrics = {
        "mean_oos_rank_ic": res.mean_oos_rank_ic,
        "fold_ics": res.fold_ics,
        "backtest": bt.metrics,
    }
    path = save_bundle(res, cfg, raw_features, reference, metrics)
    res.oos_predictions.to_parquet(path / "oos_predictions.parquet", index=False)
    print(f"mean OOS rank-IC: {res.mean_oos_rank_ic:.4f}")
    print(
        "backtest (net):", {k: round(v, 4) for k, v in bt.metrics.items() if isinstance(v, float)}
    )
    print(f"model bundle -> {path}")


def _cmd_backtest(cfg):
    path = resolve_data_path(cfg["serving"]["model_dir"])
    oos_path = path / "oos_predictions.parquet"
    if not oos_path.exists():
        raise SystemExit("No OOS predictions found. Run `idx-alpha train` first.")
    oos = pd.read_parquet(oos_path)
    cleaned = run_clean(cfg, persist=False)
    tr = add_tradeable_flag(cleaned, cfg)[["date", "ticker", "tradeable"]]
    for c in [0, 25, 50, 100]:
        m = run_backtest(oos, cfg, tradeable=tr, cost_bps=float(c)).metrics
        print(
            f"{c:4d}bps: netSharpe={m['net_sharpe']:.2f} annRet={m['annualized_return']:+.1%} "
            f"maxDD={m['max_drawdown']:+.1%} turn={m['avg_turnover']:.2f} IC={m['mean_rank_ic']:.4f}"
        )


def _cmd_rank(cfg, top_n=None):
    bundle = load_bundle(cfg=cfg)
    cleaned_path = resolve_data_path(cfg["data"]["cleaned_path"])
    cleaned = pd.read_parquet(cleaned_path) if cleaned_path.exists() else run_clean(cfg)
    res = generate_rankings(cleaned, bundle, cfg, top_n=top_n)
    print(f"as of {res['as_of']} | tradeable names: {res['n_tradeable']}")
    print(res["rankings"].to_string(index=False))


def _cmd_daily(cfg, date, start, end, top_n, no_scrape, no_train):
    from idx_alpha.daily import run_daily

    res = run_daily(
        date=date,
        start=start,
        end=end,
        top_n=top_n,
        do_scrape=not no_scrape,
        do_train=not no_train,
        cfg=cfg,
    )
    print(f"\n=== TOP {top_n} - as of {res['as_of']} (tradeable: {res['n_tradeable']}) ===")
    print(res["rankings"].to_string(index=False))
    sig = [f for f, v in res["drift"].items() if v.get("status") == "significant"]
    if sig:
        print("\n[drift] significant shift on:", ", ".join(sig), "-> consider reviewing.")


def _cmd_serve(cfg, host, port):
    import uvicorn

    uvicorn.run("idx_alpha.serving.api:app", host=host, port=port, reload=False)


def main(argv=None):
    p = argparse.ArgumentParser(prog="idx-alpha", description="IDX cross-sectional alpha system")
    p.add_argument("--config", default="config/config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ["clean", "features", "evaluate", "train", "backtest"]:
        sub.add_parser(name)
    pr = sub.add_parser("rank")
    pr.add_argument("--top-n", type=int, default=None)
    pd_ = sub.add_parser("daily")
    pd_.add_argument("--date", default=None, help="scrape a single day YYYY-MM-DD")
    pd_.add_argument("--start", default=None, help="backfill from YYYY-MM-DD")
    pd_.add_argument("--end", default=None, help="backfill until YYYY-MM-DD (default today)")
    pd_.add_argument("--top-n", type=int, default=10)
    pd_.add_argument("--no-scrape", action="store_true", help="skip scraping/append")
    pd_.add_argument("--no-train", action="store_true", help="skip retraining")
    ps = sub.add_parser("serve")
    ps.add_argument("--host", default="127.0.0.1")
    ps.add_argument("--port", type=int, default=8000)

    args = p.parse_args(argv)
    cfg = load_config(args.config)

    if args.cmd == "clean":
        _cmd_clean(cfg)
    elif args.cmd == "features":
        _cmd_features(cfg)
    elif args.cmd == "evaluate":
        _cmd_evaluate(cfg)
    elif args.cmd == "train":
        _cmd_train(cfg)
    elif args.cmd == "backtest":
        _cmd_backtest(cfg)
    elif args.cmd == "rank":
        _cmd_rank(cfg, top_n=args.top_n)
    elif args.cmd == "daily":
        _cmd_daily(cfg, args.date, args.start, args.end, args.top_n, args.no_scrape, args.no_train)
    elif args.cmd == "serve":
        _cmd_serve(cfg, args.host, args.port)


if __name__ == "__main__":
    main()
