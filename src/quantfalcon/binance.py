"""Read public Binance Spot trade archives into a Polars trade timeline."""

from __future__ import annotations

import hashlib
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, Literal
from zipfile import ZipFile

import polars as pl

__all__ = ["extract_spot_archive", "scan_spot_trades"]

_COMMON = {"trade_id": pl.Int64, "price": pl.Float64, "volume": pl.Float64}
_TAIL = {"epoch": pl.Int64, "buyer_maker": pl.String, "best_match": pl.String}
_SCHEMAS = {
    "aggTrades": {**_COMMON, "first_trade_id": pl.Int64, "last_trade_id": pl.Int64, **_TAIL},
    "trades": {**_COMMON, "quote_volume": pl.Float64, **_TAIL},
}
_SWITCH_US = 1_735_689_600_000_000  # 2025-01-01 00:00 UTC


def extract_spot_archive(
    archive: str | Path,
    output_dir: str | Path,
    *,
    checksum: str | Path | None = None,
) -> Path:
    """Extract the single CSV from a ZIP, optionally verifying its SHA-256 first.

    ``checksum`` is a SHA-256 hex digest or a path to a Binance ``.CHECKSUM`` file.
    The CSV is named after the ZIP and only replaces a destination after a complete copy.
    """
    archive = Path(archive)
    if archive.suffix.lower() != ".zip":
        raise ValueError("archive must have a .zip extension")
    if checksum is not None:
        if isinstance(checksum, str) and re.fullmatch(r"[0-9a-fA-F]{64}", checksum):
            expected = checksum.lower()
        else:
            text = Path(checksum).read_text(encoding="utf-8-sig").split()
            if not text or not re.fullmatch(r"[0-9a-fA-F]{64}", text[0]):
                raise ValueError("checksum must start with a SHA-256 hex digest")
            expected = text[0].lower()
        with archive.open("rb") as source:
            actual = _digest(source)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {archive.name}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / archive.with_suffix(".csv").name
    temp = None
    try:
        with ZipFile(archive) as zip_file:
            files = [member for member in zip_file.infolist() if not member.is_dir()]
            if len(files) != 1 or not files[0].filename.lower().endswith(".csv"):
                raise ValueError("expected a ZIP containing one CSV file")
            with zip_file.open(files[0]) as source, NamedTemporaryFile(dir=output_dir, delete=False) as target:
                temp = Path(target.name)
                shutil.copyfileobj(source, target, length=1024 * 1024)
        temp.replace(output)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return output


def _digest(source: BinaryIO) -> str:
    digest = hashlib.sha256()
    for data in iter(lambda: source.read(1024 * 1024), b""):
        digest.update(data)
    return digest.hexdigest()


def scan_spot_trades(
    paths: str | Path | Sequence[str | Path],
    *,
    kind: Literal["aggTrades", "trades"] = "aggTrades",
) -> pl.LazyFrame:
    """Scan headerless Spot CSVs with a fixed schema and normalize their epoch to UTC µs.

    Returns ``timestamp``, ``trade_id``, ``price``, ``volume``, ``is_buyer_maker``.
    Supply archives for one symbol and one stream type. Sort by timestamp and trade ID
    before using the result as a trade timeline. Overlapping files retain their rows.
    """
    if kind not in _SCHEMAS:
        raise ValueError("kind must be 'aggTrades' or 'trades'")
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not paths:
        raise ValueError("at least one CSV path is required")
    epoch = pl.col("epoch")
    micros = (
        pl.when(epoch.is_between(_SWITCH_US, 9_223_372_036_854_775))
        .then(epoch)
        .when(epoch.is_between(1_000_000_000_000, _SWITCH_US // 1000 - 1))
        .then(epoch * 1000)
    )
    return pl.scan_csv(paths, has_header=False, schema=_SCHEMAS[kind], glob=False).select(
        micros.cast(pl.Datetime("us", "UTC")).alias("timestamp"),
        "trade_id",
        "price",
        "volume",
        pl.col("buyer_maker").str.to_lowercase().replace_strict(
            {"true": True, "false": False}, return_dtype=pl.Boolean
        ).alias("is_buyer_maker"),
    )
