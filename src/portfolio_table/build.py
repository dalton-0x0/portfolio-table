"""CLI: load tickers.yaml, fetch quotes, render standalone watchlist HTML."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import yaml
from jinja2 import Environment, PackageLoader, select_autoescape

from portfolio_table.fetch import load_fundamentals, load_history
from portfolio_table.metrics import RowModel, avg_footer, build_rows, fmt_pct_signed


def _default_config_path() -> Path:
    cwd = Path.cwd() / "tickers.yaml"
    if cwd.is_file():
        return cwd
    for parent in Path(__file__).resolve().parents:
        if (parent / "tickers.yaml").is_file():
            return parent / "tickers.yaml"
    return cwd


def _default_output_path() -> Path:
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file():
        out = root / "dist" / "watchlist.html"
    else:
        out = Path.cwd() / "dist" / "watchlist.html"
    return out


def spark_polyline_points(pts: list[float], *, w: float = 118.0, h: float = 36.0) -> str:
    """SVG polyline `points` string; y-axis inverted so higher normalized values draw upward."""
    if not pts:
        return ""
    n = len(pts)
    if n == 1:
        x, y = w / 2.0, h - (pts[0] / 100.0) * h
        return f"{x:.2f},{y:.2f}"
    parts: list[str] = []
    for i, p in enumerate(pts):
        x = i * (w / (n - 1))
        y = h - (p / 100.0) * h
        parts.append(f"{x:.2f},{y:.2f}")
    return " ".join(parts)


def row_render_dict(r: RowModel) -> dict:
    d = asdict(r)
    d["spark_poly"] = spark_polyline_points(r.spark_pts)
    d["ytd_pct"] = fmt_pct_signed(r.ytd)
    d["one_y_pct"] = fmt_pct_signed(r.one_y)
    d["dd_pct"] = fmt_pct_signed(r.dd_highs)
    return d


def load_config(path: Path) -> tuple[str, list[str]]:
    data = yaml.safe_load(path.read_text()) or {}
    benchmark = data.get("benchmark") or "SPY"
    universe = data.get("universe") or []
    if not isinstance(universe, list):
        raise SystemExit(f"Config {path}: 'universe' must be a list of tickers.")
    universe = [str(u).strip().upper() for u in universe if str(u).strip()]
    benchmark = str(benchmark).strip().upper() or "SPY"
    return benchmark, universe


def render_html(
    *,
    rows: list[RowModel],
    ps_avg: str,
    pe_avg: str,
    as_of: str,
    benchmark: str,
) -> str:
    env = Environment(
        loader=PackageLoader("portfolio_table", "templates"),
        autoescape=select_autoescape(enabled_extensions=("html",)),
    )
    tpl = env.get_template("watchlist.html.j2")
    return tpl.render(
        rows=[row_render_dict(r) for r in rows],
        ps_avg=ps_avg,
        pe_avg=pe_avg,
        as_of=as_of,
        benchmark=benchmark,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a static HTML watchlist table with sparklines and performance bars. "
        "Default config: tickers.yaml in cwd or repo root. Default output: dist/watchlist.html."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to tickers.yaml (default: ./tickers.yaml or repo tickers.yaml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write HTML to this path (default: dist/watchlist.html under repo root).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Bypass parquet/JSON cache and refetch quotes and fundamentals.",
    )
    args = parser.parse_args(argv)

    cfg_path = args.config if args.config is not None else _default_config_path()
    if not cfg_path.is_file():
        print(f"Config not found: {cfg_path}", file=sys.stderr)
        sys.exit(1)

    out_path = args.output if args.output is not None else _default_output_path()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    benchmark, universe = load_config(cfg_path)
    if not universe:
        print(f"Config {cfg_path}: universe is empty.", file=sys.stderr)
        sys.exit(1)

    all_tickers = sorted(set(universe + [benchmark]))
    closes = load_history(all_tickers, refresh=args.refresh)
    fundamentals = load_fundamentals(sorted(set(universe)), refresh=args.refresh)
    rows = build_rows(closes, fundamentals, benchmark)
    ps_avg, pe_avg = avg_footer(rows)
    as_of = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    html = render_html(rows=rows, ps_avg=ps_avg, pe_avg=pe_avg, as_of=as_of, benchmark=benchmark)
    out_path.write_text(html, encoding="utf-8")
    print(f"Wrote {out_path} ({len(rows)} rows, benchmark={benchmark}).")


if __name__ == "__main__":
    main()
