from dataclasses import asdict
from pathlib import Path
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from bars import Trade, dollar_bars


TRADES_PATH = Path("data/raw/ES_Trades.csv")
OUTPUT_DIR = Path("data/bars")
CHART_DIR = Path("results/charts")

MULTIPLIER = 50.0
TARGET_BARS_PER_DAY = 50
DOLLARS_PER_BAR = None
INCLUDE_PARTIAL = False

SCHEMAS = {
    5: [
        "date", "time", "price", "volume", "market_flag"
    ],
    6: [
        "symbol", "date", "time", "price", "volume", "market_flag"
    ],
    8: [
        "date", "time", "price", "volume", "market_flag",
        "sales_condition", "exclude_record_flag", "unfiltered_price"
    ],
    9: [
        "symbol", "date", "time", "price", "volume", "market_flag",
        "sales_condition", "exclude_record_flag", "unfiltered_price"
    ],
    12: [
        "date", "time", "price", "volume", "market_flag",
        "sales_condition", "exclude_record_flag", "unfiltered_price",
        "trade_period", "book_type", "aggressor_side", "omd_sequence"
    ],
    13: [
        "symbol", "date", "time", "price", "volume", "market_flag",
        "sales_condition", "exclude_record_flag", "unfiltered_price",
        "trade_period", "book_type", "aggressor_side", "omd_sequence"
    ],
}

SYMBOL = "ESU13" 

raw = pd.read_csv(
    TRADES_PATH,
    header=None,
    dtype="string",
    skipinitialspace=True,
)

first_row = (
    raw.iloc[0]
    .astype(str)
    .str.strip()
    .str.lower()
    .tolist()
)

if "date" in first_row and "time" in first_row:
    raw = raw.iloc[1:].reset_index(drop=True)

if raw.shape[1] not in SCHEMAS:
    raise ValueError(
        f"Unsupported schema: {raw.shape[1]} columns"
    )

raw.columns = SCHEMAS[raw.shape[1]]

if "symbol" in raw.columns:
    symbols = raw["symbol"].dropna().unique().tolist()

    print("Available contracts:", symbols)

    if SYMBOL is not None:
        raw = raw[raw["symbol"] == SYMBOL].copy()

        if raw.empty:
            raise ValueError(f"Contract {SYMBOL} not found")

    elif len(symbols) > 1:
        raise ValueError(
            f"Multiple contracts found: {symbols}. "
            "Specify SYMBOL explicitly."
        )

raw["source_row"] = np.arange(len(raw))


raw = pd.read_csv(
    TRADES_PATH,
    header=None,
    dtype="string",
    skipinitialspace=True,
)

if raw.shape[1] not in SCHEMAS:
    raise ValueError(f"Unsupported schema: {raw.shape[1]} columns")

raw.columns = SCHEMAS[raw.shape[1]]
raw["source_row"] = np.arange(len(raw))

raw["datetime"] = pd.to_datetime(
    raw["date"].str.strip() + " " + raw["time"].str.strip(),
    format="mixed",
    errors="coerce",
)

raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
raw["volume"] = pd.to_numeric(raw["volume"], errors="coerce")

valid = (
    raw["datetime"].notna()
    & np.isfinite(raw["price"])
    & np.isfinite(raw["volume"])
    & (raw["price"] > 0)
    & (raw["volume"] > 0)
)

if "exclude_record_flag" in raw.columns:
    valid &= (
        raw["exclude_record_flag"]
        .fillna("")
        .str.strip()
        .str.upper()
        .ne("X")
    )

trades_df = raw.loc[valid].copy()

if trades_df.empty:
    raise ValueError("No valid trades found")

trades_df["trade_date"] = trades_df["datetime"].dt.date
trades_df["dollar_value"] = (
    trades_df["price"] * trades_df["volume"] * MULTIPLIER
)

if "omd_sequence" in trades_df.columns:
    sequence = pd.to_numeric(
        trades_df["omd_sequence"],
        errors="coerce",
    )

    if sequence.notna().all():
        trades_df["omd_sequence"] = sequence
        trades_df = trades_df.sort_values(
            ["datetime", "omd_sequence", "source_row"],
            kind="mergesort",
        )
    else:
        trades_df = trades_df.sort_values(
            ["datetime", "source_row"],
            kind="mergesort",
        )
else:
    trades_df = trades_df.sort_values(
        ["datetime", "source_row"],
        kind="mergesort",
    )

trades_df = trades_df.reset_index(drop=True)

daily_turnover = (
    trades_df.groupby("trade_date")["dollar_value"]
    .sum()
    .sort_index()
)

threshold = (
    float(DOLLARS_PER_BAR)
    if DOLLARS_PER_BAR is not None
    else float(daily_turnover.mean() / TARGET_BARS_PER_DAY)
)

if not np.isfinite(threshold) or threshold <= 0:
    raise ValueError("Invalid dollar threshold")

trades = (
    Trade(
        timestamp=timestamp.timestamp(),
        price=price,
        size=volume,
    )
    for timestamp, price, volume in zip(
        trades_df["datetime"],
        trades_df["price"],
        trades_df["volume"],
    )
)

bars = dollar_bars(
    trades,
    dollars_per_bar=threshold,
    multiplier=MULTIPLIER,
    include_partial=INCLUDE_PARTIAL,
)

if not bars:
    raise ValueError("No Dollar Bars generated")

bars_df = pd.DataFrame([asdict(bar) for bar in bars])

bars_df["start_time"] = pd.to_datetime(
    bars_df["start_time"], unit="s"
)

bars_df["end_time"] = pd.to_datetime(
    bars_df["end_time"], unit="s"
)

bars_df["duration_seconds"] = (
    bars_df["end_time"] - bars_df["start_time"]
).dt.total_seconds()

bars_df["close_to_close_return"] = bars_df["close"].pct_change()

bars_df["notional_overshoot"] = (
    bars_df["notional"] - threshold
)

print("\nDATA COVERAGE")
print("First trade:", trades_df["datetime"].min())
print("Last trade:", trades_df["datetime"].max())
print("Trading dates:", trades_df["trade_date"].nunique())
print("Contracts:", trades_df["symbol"].unique())

daily = trades_df.groupby("trade_date").agg(
    trades=("price", "size"),
    contracts=("volume", "sum"),
    dollar_turnover=("dollar_value", "sum"),
)

bars_per_date = (
    bars_df.assign(bar_date=bars_df["start_time"].dt.date)
    .groupby("bar_date")
    .size()
)

daily["bars_started"] = bars_per_date.reindex(
    daily.index,
    fill_value=0,
)

print("\nDAILY STATISTICS")
print(daily.to_string())

print("\nBAR DATE RANGE")
print(bars_df["start_time"].min())
print(bars_df["end_time"].max())

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)

bars_df.to_parquet(
    OUTPUT_DIR / "ES_dollar_bars.parquet",
    index=False,
    compression="zstd",
)

bars_df.to_csv(
    OUTPUT_DIR / "ES_dollar_bars.csv",
    index=False,
)

daily_turnover.rename("dollar_turnover").to_csv(
    OUTPUT_DIR / "ES_daily_turnover.csv"
)

metadata = {
    "instrument": "ES",
    "multiplier": MULTIPLIER,
    "threshold_usd": threshold,
    "target_bars_per_day": TARGET_BARS_PER_DAY,
    "include_partial": INCLUDE_PARTIAL,
    "number_of_trades": len(trades_df),
    "number_of_bars": len(bars_df),
    "first_trade": str(trades_df["datetime"].iloc[0]),
    "last_trade": str(trades_df["datetime"].iloc[-1]),
    "average_daily_turnover": float(daily_turnover.mean()),
    "schema_columns": raw.shape[1],
}

with open(OUTPUT_DIR / "metadata.json", "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4, ensure_ascii=False)


fig = make_subplots(
    rows=4,
    cols=1,
    vertical_spacing=0.07,
    row_heights=[0.55, 0.15, 0.15, 0.15],
    subplot_titles=[
        "ES Dollar Bars — OHLC",
        "Dollar Notional Distribution",
        "Bar Duration Distribution",
        "Daily Dollar Turnover",
    ],
)

fig.add_trace(
    go.Candlestick(
        x=np.arange(len(bars_df)),
        open=bars_df["open"],
        high=bars_df["high"],
        low=bars_df["low"],
        close=bars_df["close"],
        customdata=bars_df[
            ["start_time", "end_time", "notional", "duration_seconds"]
        ].astype(str).to_numpy(),
        name="ES",
        hovertemplate=(
            "Bar: %{x}<br>"
            "Start: %{customdata[0]}<br>"
            "End: %{customdata[1]}<br>"
            "Open: %{open}<br>"
            "High: %{high}<br>"
            "Low: %{low}<br>"
            "Close: %{close}<br>"
            "Notional: %{customdata[2]}<br>"
            "Duration: %{customdata[3]} sec"
            "<extra></extra>"
        ),
    ),
    row=1,
    col=1,
)

fig.add_trace(
    go.Histogram(
        x=bars_df["notional"],
        nbinsx=60,
        name="Notional",
    ),
    row=2,
    col=1,
)

fig.add_vline(
    x=threshold,
    line_dash="dash",
    annotation_text=f"Threshold: ${threshold:,.0f}",
    row=2,
    col=1,
)

fig.add_trace(
    go.Histogram(
        x=bars_df["duration_seconds"],
        nbinsx=60,
        name="Duration",
    ),
    row=3,
    col=1,
)

fig.add_trace(
    go.Bar(
        x=[str(date) for date in daily_turnover.index],
        y=daily_turnover.values,
        name="Daily turnover",
    ),
    row=4,
    col=1,
)

fig.update_layout(
    title=(
        f"ES Dollar Bars | Threshold: ${threshold:,.0f} "
        f"| Multiplier: {MULTIPLIER:g}"
    ),
    template="plotly_white",
    height=1200,
    showlegend=False,
    xaxis_rangeslider_visible=False,
)

fig.update_yaxes(title_text="Index Points", row=1, col=1)
fig.update_xaxes(title_text="Time", row=1, col=1)
fig.update_xaxes(title_text="Notional ($)", row=2, col=1)
fig.update_xaxes(title_text="Duration (seconds)", row=3, col=1)
fig.update_xaxes(title_text="Trade Date", row=4, col=1)
fig.update_yaxes(title_text="Turnover ($)", row=4, col=1)

fig.write_html(
    CHART_DIR / "ES_dollar_bars.html",
    include_plotlyjs=True,
)

print(f"Trades: {len(trades_df):,}")
print(f"Dollar Bars: {len(bars_df):,}")
print(f"Threshold: ${threshold:,.2f}")
print(f"Average bar notional: ${bars_df['notional'].mean():,.2f}")
print(f"Average bar duration: {bars_df['duration_seconds'].mean():.2f} sec")
print(f"Results: {OUTPUT_DIR.resolve()}")
print(f"Chart: {(CHART_DIR / 'ES_dollar_bars.html').resolve()}")