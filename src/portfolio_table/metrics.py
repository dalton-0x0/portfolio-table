"""Derived metrics: returns, SMA flags, RS mini-series, sparkline paths."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd


def last_valid(series: pd.Series) -> float | None:
    s = series.dropna()
    if s.empty:
        return None
    return float(s.iloc[-1])


def pct_change_since(close: pd.Series, start_idx: pd.Timestamp | None) -> float | None:
    if start_idx is None or close.empty:
        return None
    tail = close.dropna()
    if tail.empty:
        return None
    cur = float(tail.iloc[-1])
    sub = tail.loc[tail.index >= start_idx]
    if sub.empty:
        return None
    base = float(sub.iloc[0])
    if base == 0:
        return None
    return (cur / base - 1.0) * 100.0


def ytd_start_index(idx: pd.DatetimeIndex) -> pd.Timestamp | None:
    if len(idx) == 0:
        return None
    year = idx[-1].year
    # First trading day on or after Jan 1
    cand = idx[idx.year == year]
    return cand.min() if len(cand) else None


def pct_change_trailing_trading_days(close: pd.Series, days: int = 252) -> float | None:
    tail = close.dropna()
    if len(tail) < days + 1:
        return None
    cur = float(tail.iloc[-1])
    base = float(tail.iloc[-(days + 1)])
    if base == 0:
        return None
    return (cur / base - 1.0) * 100.0


def drawdown_from_rolling_high(close: pd.Series, window: int = 252) -> float | None:
    tail = close.dropna()
    if tail.empty:
        return None
    win = tail.iloc[-window:] if len(tail) >= window else tail
    high = float(win.max())
    cur = float(tail.iloc[-1])
    if high == 0:
        return None
    return (cur / high - 1.0) * 100.0


def sma_bias(close: pd.Series, window: int) -> str | None:
    tail = close.dropna()
    if len(tail) < window:
        return None
    cur = float(tail.iloc[-1])
    sma = float(tail.iloc[-window:].mean())
    return "above" if cur >= sma else "below"


def sparkline_points(close: pd.Series, days: int = 252) -> list[float]:
    tail = close.dropna().iloc[-days:]
    if tail.empty:
        return []
    arr = tail.astype(float).values
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    if hi <= lo:
        return [50.0 for _ in arr]
    return [float((v - lo) / (hi - lo) * 100.0) for v in arr]


def sparkline_color(pct_1y: float | None) -> str:
    if pct_1y is None:
        return "#94a3b8"
    return "#22c55e" if pct_1y >= 0 else "#ef4444"


def weekly_rsBars(stock: pd.Series, spy: pd.Series, weeks: int = 12) -> list[float]:
    """
    Mini histogram heights (0–100): weekly relative strength vs SPY.
    Each bar maps stock_week_ret - spy_week_ret through a logistic-ish scale.
    """
    s = stock.dropna().astype(float).to_frame(name="c")
    b = spy.dropna().astype(float).to_frame(name="c")
    sw = s["c"].resample("W-FRI").last().pct_change().dropna().iloc[-weeks:]
    bw = b["c"].resample("W-FRI").last().pct_change().dropna().reindex(sw.index).dropna()
    aligned = sw.align(bw, join="inner")
    diff = aligned[0] - aligned[1]
    if diff.empty:
        return [40.0] * weeks
    scores = []
    for v in diff.tail(weeks).values:
        try:
            x = float(v) * 100.0  # scale weekly excess return (~few % -> tens)
        except Exception:
            x = 0.0
        # squash to 15–92 for chart readability
        h = 50.0 + 400.0 * float(np.tanh(x / 12.0))
        scores.append(max(12.0, min(92.0, h)))
    while len(scores) < weeks:
        scores.insert(0, 35.0)
    return scores[-weeks:]


def format_currency(x: float | None) -> str:
    if x is None or np.isnan(x):
        return "—"
    return f"${x:,.2f}"


def format_market_cap(mc: float | None) -> str:
    if mc is None or mc <= 0 or np.isnan(mc):
        return "—"
    if mc >= 1e12:
        return f"${mc / 1e12:.2f}T"
    if mc >= 1e9:
        return f"${mc / 1e9:.1f}B"
    if mc >= 1e6:
        return f"${mc / 1e6:.1f}M"
    return f"${mc:,.0f}"


def format_ratio(x: float | None, *, ndigits: int = 2) -> str:
    if x is None or (isinstance(x, float) and (np.isnan(x) or np.isinf(x))):
        return "n/a"
    return f"{float(x):.{ndigits}f}"


def heat_ps_pe(ps: float | None, pe: float | None) -> tuple[str | None, str | None]:
    """Light tint CSS rgba for elevated multiples (simple thresholds)."""
    ps_bg = None
    if ps is not None and not np.isnan(ps):
        if ps >= 15:
            ps_bg = "rgba(251, 191, 36, 0.35)"
        elif ps >= 10:
            ps_bg = "rgba(253, 224, 71, 0.22)"
    pe_bg = None
    if pe is not None and not np.isnan(pe):
        if pe >= 45:
            pe_bg = "rgba(251, 191, 36, 0.35)"
        elif pe >= 30:
            pe_bg = "rgba(253, 224, 71, 0.22)"
    return ps_bg, pe_bg


def bar_width_pct(value: float | None, cap: float = 80.0) -> float:
    """Map signed percent return to half-bar width 0–50 for diverging bars."""
    if value is None or np.isnan(value):
        return 0.0
    mag = min(abs(float(value)), cap)
    return (mag / cap) * 48.0


@dataclass
class RowModel:
    ticker: str
    company: str
    initials: str
    price: str
    market_cap: str
    ps: str
    ps_bg: str | None
    pe: str
    pe_bg: str | None
    ytd: float | None
    ytd_bar_w: float
    spark_pts: list[float]
    spark_color: str
    one_y: float | None
    one_y_bar_w: float
    dd_highs: float | None
    dd_bar_w: float
    rs_bars: list[float]
    sma20: str | None
    sma50: str | None
    sma200: str | None


def build_rows(
    closes: pd.DataFrame,
    fundamentals: dict[str, dict],
    benchmark: str,
) -> list[RowModel]:
    spy = closes[benchmark].dropna() if benchmark in closes.columns else None

    rows: list[RowModel] = []
    for ticker in closes.columns:
        if ticker == benchmark:
            continue
        s = closes[ticker]
        px = last_valid(s)
        info = fundamentals.get(ticker, {})
        mc = info.get("marketCap")
        pe_raw = info.get("trailingPE")
        ps_raw = info.get("priceToSalesTrailing12Months")
        try:
            pe_f = float(pe_raw) if pe_raw is not None else None
        except (TypeError, ValueError):
            pe_f = None
        try:
            ps_f = float(ps_raw) if ps_raw is not None else None
        except (TypeError, ValueError):
            ps_f = None

        ps_bg, pe_bg = heat_ps_pe(ps_f, pe_f)

        yidx = s.dropna().index
        ytd = pct_change_since(s, ytd_start_index(yidx))
        one_y = pct_change_trailing_trading_days(s, 252)
        dd = drawdown_from_rolling_high(s, 252)

        pts = sparkline_points(s, 252)
        rs_vals = weekly_rsBars(s, spy, 12) if spy is not None and len(spy) else [45.0] * 12

        company = str(info.get("shortName") or ticker)
        initials = "".join(w[0] for w in company.replace("&", " ").split()[:3]).upper()[:4] or ticker[:2]

        rows.append(
            RowModel(
                ticker=ticker,
                company=company,
                initials=initials,
                price=format_currency(px),
                market_cap=format_market_cap(float(mc)) if mc is not None else "—",
                ps=format_ratio(ps_f),
                ps_bg=ps_bg,
                pe=format_ratio(pe_f),
                pe_bg=pe_bg,
                ytd=ytd,
                ytd_bar_w=bar_width_pct(ytd),
                spark_pts=pts,
                spark_color=sparkline_color(one_y),
                one_y=one_y,
                one_y_bar_w=bar_width_pct(one_y),
                dd_highs=dd,
                dd_bar_w=bar_width_pct(dd if dd is not None else None, cap=40.0),
                rs_bars=rs_vals,
                sma20=sma_bias(s, 20),
                sma50=sma_bias(s, 50),
                sma200=sma_bias(s, 200),
            )
        )

    rows.sort(key=lambda r: (r.ytd is not None, r.ytd or -1e9), reverse=True)
    return rows


def avg_footer(rows: Sequence[RowModel]) -> tuple[str, str]:
    """Mean P/S and P/E over numeric-backed rows."""

    ps_vals = []
    pe_vals = []
    for r in rows:
        if r.ps != "n/a":
            try:
                ps_vals.append(float(r.ps))
            except ValueError:
                pass
        if r.pe != "n/a":
            try:
                pe_vals.append(float(r.pe))
            except ValueError:
                pass
    ps_avg = f"{np.mean(ps_vals):.2f}" if ps_vals else "—"
    pe_avg = f"{np.mean(pe_vals):.2f}" if pe_vals else "—"
    return ps_avg, pe_avg


def fmt_pct_signed(x: float | None, ndigits: int = 2) -> str:
    if x is None or np.isnan(x):
        return "—"
    sign = "+" if x > 0 else ""
    return f"{sign}{x:.{ndigits}f}%"
