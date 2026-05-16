"""Pull OHLC (adjusted close), fundamentals; disk cache."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import yfinance as yf


def _project_root() -> Path:
    """Repo root (directory containing pyproject.toml)."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return Path(__file__).resolve().parent.parent


def _cache_dir() -> Path:
    d = _project_root() / ".cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_history(tickers: list[str], *, refresh: bool = False) -> pd.DataFrame:
    """
    Return wide daily adjusted close DataFrame (index=dates, columns=tickers).
    Uses Yahoo-adjusted Close via yfinance download(session length ~2y).
    """
    cache_path = _cache_dir() / "closes.parquet"
    meta_path = _cache_dir() / "closes_meta.json"
    tickers_sorted = sorted(set(tickers))

    if cache_path.exists() and meta_path.exists() and not refresh:
        meta = json.loads(meta_path.read_text())
        if meta.get("tickers") == tickers_sorted:
            return pd.read_parquet(cache_path)

    raw = yf.download(
        tickers_sorted,
        period="2y",
        interval="1d",
        group_by="ticker",
        auto_adjust=True,
        threads=True,
        progress=False,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        closes = pd.DataFrame({t: raw[t]["Close"] for t in tickers_sorted if t in raw.columns.levels[0]})
    else:
        # Single ticker edge case
        t = tickers_sorted[0]
        closes = pd.DataFrame({t: raw["Close"]})

    closes = closes.sort_index()
    closes.to_parquet(cache_path)
    meta_path.write_text(json.dumps({"tickers": tickers_sorted, "saved_at": datetime.now(UTC).isoformat()}))
    return closes


def load_fundamentals(tickers: list[str], *, refresh: bool = False) -> dict[str, dict]:
    """Return per-ticker snapshot dict from yfinance Ticker.info (cached JSON)."""
    cache_path = _cache_dir() / "fundamentals.json"
    tickers_sorted = sorted(set(tickers))

    if cache_path.exists() and not refresh:
        blob = json.loads(cache_path.read_text())
        if blob.get("tickers") == tickers_sorted:
            return blob["data"]

    data: dict[str, dict] = {}
    for sym in tickers_sorted:
        try:
            info = yf.Ticker(sym).info
            if not isinstance(info, dict):
                info = {}
        except Exception:
            info = {}
        data[sym] = {
            "shortName": info.get("shortName") or info.get("longName") or sym,
            "longName": info.get("longName") or info.get("shortName") or sym,
            "marketCap": info.get("marketCap"),
            "trailingPE": info.get("trailingPE"),
            "forwardPE": info.get("forwardPE"),
            "priceToSalesTrailing12Months": info.get("priceToSalesTrailing12Months"),
        }

    cache_path.write_text(json.dumps({"tickers": tickers_sorted, "saved_at": datetime.now(UTC).isoformat(), "data": data}))
    return data
