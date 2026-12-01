"""Run the single-market research protocol on public Binance Spot archives."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import polars as pl

from quantfalcon.binance import extract_spot_archive, scan_spot_trades
from quantfalcon.research import (
    ResearchConfig, ResearchFeatureImportance, ResearchResult, research_feature_importance, run_research,
)


def write_plots(
    result: ResearchResult, config: ResearchConfig, output: Path,
    importance: ResearchFeatureImportance | None = None,
) -> None:
    """Export research diagnostics and optional chapter 8 figures as local HTML."""
    from quantfalcon.frac_diff import frac_diff_ffd, get_weights_ffd
    from quantfalcon.stats import drawdown_time_under_water
    from quantfalcon.structural_breaks import adf_stat
    from quantfalcon.visualization import (
        bar_frequency_plot,
        cpcv_path_plot,
        drawdown_histograms,
        equity_drawdown_plot,
        fractional_order_plot,
        mda_plot,
        mdi_plot,
        sfi_plot,
        triple_barrier_plot,
    )

    drawdowns, time_under_water = drawdown_time_under_water(result.holdout_equity, pnl_col="equity")
    first = result.holdout_events.head(1).drop("timestamp").rename({"entry_time": "timestamp"})
    levels = result.bars.filter(pl.col("timestamp") < config.holdout_start)["close"].log().rename("level")
    diagnostics = []
    for order in sorted({0.0, 0.2, 0.4, 0.6, 0.8, 1.0, config.frac_d}):
        width = len(get_weights_ffd(order, config.frac_cutoff))
        if len(levels) - width < 10:
            diagnostics.append((order, None, None))
            continue
        transformed = frac_diff_ffd(levels, order, config.frac_cutoff).rename("ffd")
        pairs = pl.DataFrame([levels, transformed]).filter(pl.col("ffd").is_finite())
        if min(pairs["level"].n_unique(), pairs["ffd"].n_unique()) < 2:
            diagnostics.append((order, None, None))
            continue
        diagnostics.append((order, adf_stat(pairs["ffd"], 1), pairs.select(pl.corr("level", "ffd")).item()))
    diagnostic_frame = pl.DataFrame(diagnostics, schema=["d", "adf_tau", "corr"], orient="row")
    figures = {
        "bar-frequency": bar_frequency_plot(result.bars),
        "first-holdout-event": triple_barrier_plot(
            result.bars, first, (config.profit_take, config.stop_loss), vertical_time=first["vertical_barrier_time"].item(),
        ),
        "ffd-diagnostics": fractional_order_plot(diagnostic_frame, adf_col="adf_tau"),
        "cpcv-paths": cpcv_path_plot(result.path_map),
        "equity-drawdown": equity_drawdown_plot(result.holdout_equity),
        "drawdown-distributions": drawdown_histograms(drawdowns, time_under_water),
    }
    if importance is not None:
        scores = importance.baselines["sfi_neg_log_loss"]
        baseline = scores.filter(scores.is_finite()).mean()
        figures.update({
            "mdi": mdi_plot(importance.mdi),
            "mda": mda_plot(importance.mda, relative=True, title="Relative MDA (weighted log loss)"),
            "sfi": sfi_plot(importance.sfi, baseline=baseline, title="SFI (weighted negative log loss)"),
        })
    for name, figure in figures.items():
        figure.write_html(output / f"{name}.html", include_plotlyjs="directory")


def main() -> None:
    """Read archive paths and frozen settings, then run and write the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+", help="Spot .csv or .zip archives for one symbol")
    parser.add_argument("--kind", choices=("aggTrades", "trades"), default="aggTrades")
    parser.add_argument("--holdout-start", type=lambda text: datetime.fromisoformat(text.replace("Z", "+00:00")), required=True)
    parser.add_argument("--output", type=Path, default=Path("results/binance"))
    parser.add_argument("--calibration-days", type=int, default=7)
    parser.add_argument("--bars-per-day", type=int, default=50)
    parser.add_argument("--cusum-threshold", type=float, default=0.003)
    parser.add_argument("--horizon-days", type=float, default=1.0)
    parser.add_argument("--frac-d", type=float, default=0.4)
    parser.add_argument("--frac-cutoff", type=float, default=1e-3)
    parser.add_argument("--fee-bps", type=float, default=10.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--importance", action="store_true", help="export chapter 8 feature importance on development folds")
    parser.add_argument("--importance-splits", type=int, default=4)
    parser.add_argument("--importance-repeats", type=int, default=5)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    config = ResearchConfig(
        args.holdout_start, calibration_days=args.calibration_days, bars_per_day=args.bars_per_day,
        cusum_threshold=args.cusum_threshold, horizon_days=args.horizon_days, frac_d=args.frac_d,
        frac_cutoff=args.frac_cutoff, fee_bps=args.fee_bps, slippage_bps=args.slippage_bps, jobs=args.jobs,
        criterion="entropy", max_features=1,
    )
    inputs = []
    for path in args.inputs:
        if path.suffix.lower() == ".zip":
            checksum = path.with_suffix(".zip.CHECKSUM")
            path = extract_spot_archive(path, args.output / "csv", checksum=checksum if checksum.exists() else None)
        inputs.append(path)

    result = run_research(scan_spot_trades(inputs, kind=args.kind), config)
    importance = None
    if args.importance:
        importance = research_feature_importance(
            result, config, n_splits=args.importance_splits, n_repeats=args.importance_repeats,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    for name in (
        "bars", "train_events", "holdout_events", "cpcv_probabilities", "cpcv_equity",
        "holdout_equity", "holdout_trades",
    ):
        getattr(result, name).write_parquet(args.output / f"{name}.parquet")
    result.metrics.write_csv(args.output / "metrics.csv")
    pl.DataFrame(result.path_map.path_folds, schema=result.cpcv_probabilities.columns[1:], orient="row").write_csv(
        args.output / "cpcv_path_folds.csv"
    )
    metadata = {
        "config": asdict(config), "inputs": [str(path) for path in args.inputs], "kind": args.kind,
        "bar_threshold": result.bar_threshold, "calibration_end": result.calibration_end,
    }
    if importance is not None:
        for name in ("mdi", "mda", "sfi"):
            getattr(importance, name).write_csv(args.output / f"{name}.csv")
        importance.baselines.write_csv(args.output / "importance_baselines.csv")
        metadata["feature_importance"] = {"n_splits": args.importance_splits, "n_repeats": args.importance_repeats}
    (args.output / "experiment.json").write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    if args.plots:
        write_plots(result, config, args.output, importance)
    print(result.metrics.write_csv(), end="")


if __name__ == "__main__":
    main()
