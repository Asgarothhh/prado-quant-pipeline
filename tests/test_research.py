from dataclasses import replace
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from quantfalcon.binance import extract_spot_archive, scan_spot_trades
from quantfalcon.research import ResearchConfig, _backtest, _market_bars, research_feature_importance, run_research


@pytest.mark.parametrize("kind, rows", [
    ("aggTrades", "9,101,2,90,91,1735689599999,True,True\n10,102,3,92,95,1735689600000123,False,True\n"),
    ("trades", "9,101,2,202,1735689599999,True,True\n10,102,3,306,1735689600000123,False,True\n"),
])
def test_spot_schema_and_unit_transition(tmp_path, kind, rows):
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as contents:
        contents.writestr("nested/data.csv", rows)
    checksum = tmp_path / "data.zip.CHECKSUM"
    checksum.write_text(f"{sha256(archive.read_bytes()).hexdigest()}  data.zip\n", encoding="ascii")
    csv = extract_spot_archive(archive, tmp_path / "csv", checksum=checksum)
    frame = scan_spot_trades(csv, kind=kind).collect()
    assert frame.schema["timestamp"] == pl.Datetime("us", "UTC")
    assert frame["timestamp"].cast(pl.Int64).to_list() == [1735689599999000, 1735689600000123]
    assert frame["trade_id"].to_list() == [9, 10]
    assert frame["is_buyer_maker"].to_list() == [True, False]
    assert frame["volume"].to_list() == [2.0, 3.0]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        extract_spot_archive(archive, tmp_path / "csv", checksum="0" * 64)
    assert csv.read_text() == rows


def test_reject_zip_with_multiple_members(tmp_path):
    archive = tmp_path / "multiple.zip"
    with ZipFile(archive, "w") as contents:
        contents.writestr("first.csv", "123")
        contents.writestr("second.csv", "456")
    with pytest.raises(ValueError, match="one CSV"):
        extract_spot_archive(archive, tmp_path / "out")
    assert not list((tmp_path / "out").iterdir())


@pytest.fixture(scope="module")
def market():
    start = datetime(2025, 1, 1, tzinfo=timezone.utc)
    n = 16 * 144
    generator = np.random.default_rng(42)
    price = 100 * np.exp(np.cumsum(generator.normal(0, 0.006, n)))
    trades = pl.DataFrame({
        "timestamp": [start + timedelta(minutes=10 * i) for i in range(n)],
        "trade_id": np.arange(n), "price": price, "volume": np.full(n, 2.0),
    })
    config = ResearchConfig(
        start + timedelta(days=12), calibration_days=2, bars_per_day=70,
        horizon_days=0.25, cusum_threshold=0.002, frac_cutoff=0.02,
    )
    return trades, config


def test_full_research_is_causal_at_the_holdout_boundary(market):
    trades, config = market
    result = run_research(trades.reverse().lazy(), config)
    calibration = trades.filter(pl.col("timestamp") < result.calibration_end)
    assert result.bar_threshold == pytest.approx((calibration["price"] * calibration["volume"]).sum() / 140)
    assert result.train_events["t1"].max() < config.holdout_start
    assert result.holdout_events["timestamp"].min() >= config.holdout_start
    assert result.holdout_events.select((pl.col("timestamp") < pl.col("entry_time")).all()).item()
    assert result.holdout_trades.height > 0
    assert result.path_map.n_sims == 6 and result.path_map.n_paths == 3
    assert np.isfinite(result.cpcv_probabilities.select(pl.exclude("timestamp")).to_numpy()).all()
    assert result.metrics["scope"].to_list() == ["path_0", "path_1", "path_2", "holdout", "primary_baseline"]

    changed = trades.with_columns(pl.when(pl.col("timestamp") >= config.holdout_start).then(
        pl.col("price") * 1.01
    ).otherwise(pl.col("price")).alias("price"))
    future_variant = run_research(changed, config)
    assert result.bar_threshold == future_variant.bar_threshold
    assert_frame_equal(result.train_events, future_variant.train_events)
    assert_frame_equal(result.cpcv_probabilities, future_variant.cpcv_probabilities)


def test_reject_overlapping_archives(market):
    trades, config = market
    with pytest.raises(ValueError, match="trade_id must be unique"):
        run_research(pl.concat([trades, trades.head(1)]), config)


def test_feature_importance_reads_only_development_data(market):
    trades, config = market
    config = replace(config, criterion="entropy", max_features=1)
    result = run_research(trades, config)
    first = research_feature_importance(result, config, n_splits=3, n_repeats=2)
    changed = replace(
        result,
        bars=result.bars.with_columns(pl.when(pl.col("timestamp") >= config.holdout_start).then(
            pl.col("close") * 2
        ).otherwise(pl.col("close")).alias("close")),
        holdout_events=result.holdout_events.clear(),
    )
    second = research_feature_importance(changed, config, n_splits=3, n_repeats=2)
    for name in ("mdi", "mda", "sfi", "baselines"):
        assert_frame_equal(getattr(first, name), getattr(second, name))
    assert first.mdi["feature"].to_list() == ["log_return", "momentum", "daily_vol", "ffd"]
    assert first.mdi["mean"].sum() == pytest.approx(1.0)
    assert first.baselines["test_size"].sum() == result.train_events.height
    retained = first.baselines["train_size"] + first.baselines["test_size"]
    assert (retained <= result.train_events.height).all()
    assert (retained < result.train_events.height).any()
    np.testing.assert_allclose(first.baselines["mda_neg_log_loss"], first.baselines["sfi_neg_log_loss"])


def test_binance_example_exports_importance_tables_and_html(market, tmp_path, monkeypatch):
    trades, config = market
    csv = tmp_path / "trades.csv"
    csv_rows = trades.select(
        "trade_id", "price", "volume", pl.col("trade_id").alias("first_id"),
        pl.col("trade_id").alias("last_id"), pl.col("timestamp").cast(pl.Int64),
        pl.lit("True").alias("maker"), pl.lit("True").alias("match"),
    )
    csv_rows.write_csv(csv, include_header=False)
    script = Path(__file__).resolve().parents[1] / "examples" / "binance_research.py"
    output = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        str(script), str(csv), "--output", str(output), "--holdout-start", config.holdout_start.isoformat(),
        "--calibration-days", "2", "--bars-per-day", "70", "--horizon-days", "0.25", "--cusum-threshold", "0.002",
        "--frac-cutoff", "0.02", "--importance", "--importance-splits", "3", "--importance-repeats", "1", "--plots",
    ])
    runpy.run_path(str(script), run_name="__main__")
    for name in ("mdi", "mda", "sfi"):
        assert pl.read_csv(output / f"{name}.csv")["feature"].to_list() == ["log_return", "momentum", "daily_vol", "ffd"]
        assert "Plotly.newPlot" in (output / f"{name}.html").read_text(encoding="utf-8")
    assert pl.read_csv(output / "importance_baselines.csv")["fold"].to_list() == [0, 1, 2]


def test_simultaneous_bar_closes_preserve_exchange_order_and_volume():
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    t1 = t0 + timedelta(days=1)
    trades = pl.DataFrame({
        "timestamp": [t0, t1, t1, t0 + timedelta(days=3)],
        "trade_id": [0, 2, 1, 3], "price": [100.0, 120.0, 110.0, 100.0], "volume": [1.0] * 4,
    })
    config = ResearchConfig(t0 + timedelta(days=2), calibration_days=1, bars_per_day=1)
    bars, threshold, _ = _market_bars(trades, config)
    row = bars.filter(pl.col("timestamp") == t1).row(0, named=True)
    assert threshold == 100
    assert (row["open"], row["high"], row["low"], row["close"]) == (110, 120, 110, 120)
    assert (row["volume"], row["dollar_value"], row["ticks"]) == (2, 230, 2)


def test_nanosecond_trade_timeline_preserves_final_bar(market):
    trades, config = market
    trades = trades.with_columns(pl.col("timestamp").cast(pl.Datetime("ns", "UTC")) + pl.duration(nanoseconds=123))
    result = run_research(trades, config)
    train_timestamps = result.bars.filter(pl.col("timestamp") < config.holdout_start)["timestamp"].cast(pl.Int64)
    assert result.cpcv_equity.filter(pl.col("path") == "path_0")["timestamp"].cast(pl.Int64)[-1] == train_timestamps[-1]
    assert result.holdout_equity["timestamp"].cast(pl.Int64)[-1] == result.bars["timestamp"].cast(pl.Int64)[-1]
    assert result.holdout_equity["timestamp"].cast(pl.Int64)[-1] % 1000 == 123


def test_holdout_costs_and_overlap():
    t0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    times = [t0 + timedelta(hours=i) for i in range(6)]
    bars = pl.DataFrame({"timestamp": times, "close": [90.0, 100.0, 105.0, 110.0, 90.0, 99.0]})
    events = pl.DataFrame({
        "timestamp": [times[0], times[1], times[3]], "entry_time": [times[1], times[2], times[4]],
        "t1": [times[3], times[4], times[5]], "probability": [1.0, 1.0, 1.0],
    })
    config = ResearchConfig(t0, fee_bps=100, slippage_bps=50)
    curve, executed = _backtest(bars, events, config, times[0])
    full_cost = (1 - 0.01) * (1 - 0.005) / ((1 + 0.01) * (1 + 0.005))
    assert executed["entry_time"].to_list() == [times[1], times[4]]
    assert executed["net_return"].to_list() == pytest.approx([1.1 * full_cost - 1] * 2)
    assert curve["position"].to_list() == [0, 1, 1, 0, 1, 0]
    assert curve["equity"][-1] == pytest.approx((1.1 * full_cost) ** 2)
    assert curve["drawdown"][1] > 0
