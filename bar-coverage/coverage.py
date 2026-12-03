#!/usr/bin/env python
"""Is a one-minute bar a minute? How much of the month's grid each market covers.

`gold_ohlcv_1m` is built from a trade stream, not from a clock: a bar exists
because at least one trade printed inside that minute, so a quiet minute
produces no row at all. The dataset is a list of busy minutes, not a calendar.
That is fine for storing trades and wrong for anything that counts bars:

    rolling_mean(close, 60)   # "the last hour" — only if no minute is missing

This script measures the size of that gap for one span, across every listed
market:

  * coverage: rows present against the number of minutes in the span,
  * flat bars: minutes whose high equals their low (one price all minute),
  * lookback drift: the wall-clock span of a 60-bar and a 240-bar window, and
    the share of 60-bar windows that are not an hour,
  * gap shape: how the absent minutes are distributed (scattered single minutes
    or long silences),
  * the invariant the post leans on: no zero-trade and no zero-volume bars,
    because a minute without a trade cannot produce one.

Companion code for the post "Hyperliquid 1m OHLCV: the minutes with no bar":

    https://tesseralytics.dev/blog/the-1-minute-bar-that-isnt-there

Setup:

    export TESSERA_API_KEY="sk_..."     # free key, no card: https://tesseralytics.dev

The trailing 30 days, every listed market (free tier, a few minutes):

    uv run python bar-coverage/coverage.py --months 2026-10:2026-10

The published tables are 2026-10 over the whole universe, which needs the
history bundle behind the 30-day free window. On a single free-window month the
ordering is the same and the digits move: coverage is a property of the month
and the market, so the thin tail is thin either way.

It prints, in order: the universe summary, the coverage histogram, a liquidity
ladder from the deepest markets down to the thinnest, the lookback-drift column
for each, and the gap shape for two contrasting markets.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta

import polars as pl
import tessera

ASSET = "gold_ohlcv_1m"
#: Presigned download requests per read. A whole month in one call trips the
#: rate limit; lower this if you see a 429.
CHUNK = 25
#: A 60-bar and a 240-bar lookback, against the hour and four hours they claim.
WINDOWS = (60, 240)
#: Minutes covered below this share: "not a clock".
NEAR_COMPLETE = 95.0


def month_span(text: str) -> tessera.MonthSpan:
    start, _, end = text.partition(":")
    return tessera.MonthSpan(start, end or start)


def minutes_in(span: tessera.MonthSpan) -> int:
    """Calendar minutes across every month in the span."""
    total = 0
    for month in span.months():
        year, mon = (int(x) for x in month.split("-"))
        nxt = date(year + (mon == 12), mon % 12 + 1, 1)
        total += (nxt - date(year, mon, 1)).days * 1440
    return total


def coins_for(client: tessera.TesseraClient, span: tessera.MonthSpan) -> list[str]:
    """The coins this asset has a partition for, across the span.

    Not `client.datasets()`: that names a coin if it appears in *any* month, and a
    read for a month it has no file in is a 404.
    """
    coins: set[str] = set()
    for month in span.months():
        for part in client.partitions(ASSET, month=month).partitions:
            if part.coin:
                coins.add(part.coin)
    return sorted(coins)


def read_minutes(
    client: tessera.TesseraClient, span: tessera.MonthSpan
) -> pl.DataFrame:
    """Every coin of the tile, in batches (one presign request per coin)."""
    coins = coins_for(client, span)
    frames = [
        client.read(
            ASSET,
            coin=coins[i : i + CHUNK],
            month=span,
            columns=["time", "coin", "high", "low", "volume", "trade_count"],
        )
        for i in range(0, len(coins), CHUNK)
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def measure(minutes: pl.DataFrame, expected: int) -> pl.DataFrame:
    """One row per coin: coverage, flat bars, lookback drift, largest gap."""
    sort_by = ["coin", "time"]
    bars = minutes.sort(sort_by).with_columns(
        gap=pl.col("time").diff().dt.total_minutes().over("coin"),
        # The first row of a window has no value, so `count` is the honest
        # denominator: a window only counts once it is full.
        span60=pl.col("time").diff(59).dt.total_minutes().over("coin"),
        span240=pl.col("time").diff(239).dt.total_minutes().over("coin"),
    )
    return (
        bars.group_by("coin")
        .agg(
            rows=pl.len(),
            one_price_minutes=(pl.col("high") == pl.col("low")).sum(),
            zero_volume=(pl.col("volume") == 0).sum(),
            zero_trades=(pl.col("trade_count") == 0).sum(),
            span60_p50=pl.col("span60").drop_nulls().median(),
            # Interpolated, not nearest: a nearest-rank p95 moves by whole minutes
            # on a thin market, and the post quotes the interpolated one.
            span60_p95=pl.col("span60").drop_nulls().quantile(0.95, interpolation="linear"),
            span240_p95=pl.col("span240").drop_nulls().quantile(0.95, interpolation="linear"),
            span60_n=pl.col("span60").drop_nulls().len(),
            span60_over_hour=(pl.col("span60") > 60).sum(),
            largest_gap=pl.col("gap").max(),
        )
        .with_columns(
            coverage_pct=100.0 * pl.col("rows") / expected,
            one_price_pct=100.0 * pl.col("one_price_minutes") / pl.col("rows"),
            span60_not_an_hour_pct=100.0
            * pl.col("span60_over_hour")
            / pl.col("span60_n").clip(lower_bound=1),
        )
        .sort("coverage_pct", descending=True)
    )


def gap_shape(minutes: pl.DataFrame, coin: str) -> dict[str, int]:
    """How the absent minutes are distributed for one market."""
    gaps = (
        minutes.filter(pl.col("coin") == coin)
        .sort("time")
        .select(gap=pl.col("time").diff().dt.total_minutes())
        .drop_nulls()
    )
    return {
        "one missing minute": gaps.filter(pl.col("gap") == 2).height,
        "3-5 minutes": gaps.filter(pl.col("gap").is_between(3, 5)).height,
        "6-30 minutes": gaps.filter(pl.col("gap").is_between(6, 30)).height,
        "over 30 minutes": gaps.filter(pl.col("gap") > 30).height,
    }


def show(measured: pl.DataFrame, expected: int, minutes: pl.DataFrame) -> None:
    coins = measured.height
    coverage = measured["coverage_pct"]
    print(f"span: {expected:,} minutes in the calendar, {coins} markets\n")

    print("universe")
    print(f"  median coverage      {coverage.median():.2f}%")
    print(f"  p10 / p90            {coverage.quantile(0.1):.2f}% / {coverage.quantile(0.9):.2f}%")
    below = (coverage < NEAR_COMPLETE).sum()
    print(f"  below {NEAR_COMPLETE:.0f}% coverage   {below} of {coins} ({100 * below / coins:.1f}%)")
    print(f"  zero-volume bars     {measured['zero_volume'].sum()}")
    print(f"  zero-trade bars      {measured['zero_trades'].sum()}\n")

    edges = [0, 25, 50, 75, 90, 95, 99, 101]
    print("coverage histogram")
    for lo, hi in zip(edges, edges[1:]):
        n = coverage.is_between(lo, hi, closed="left").sum()
        label = f"{lo}-{hi}%" if hi < 101 else f"{lo}%+"
        print(f"  {label:<8} {n:>4} markets  {100 * n / coins:>5.1f}%  {'#' * round(40 * n / coins)}")
    print()

    ladder = pl.concat([measured.head(5), measured.tail(5)]).unique(
        subset="coin", maintain_order=True
    )
    print("liquidity ladder")
    header = (
        f"  {'market':<16}{'bars':>8}{'coverage':>10}{'one price':>11}"
        f"{'p95 60 bars':>13}{'60-bar != 1h':>14}{'largest gap':>13}"
    )
    print(header)
    for r in ladder.iter_rows(named=True):
        print(
            f"  {r['coin']:<16}{r['rows']:>8,}{r['coverage_pct']:>9.2f}%"
            f"{r['one_price_pct']:>10.1f}%{r['span60_p95'] or 0:>12.0f}m"
            f"{r['span60_not_an_hour_pct']:>13.1f}%{r['largest_gap'] or 0:>12.0f}m"
        )
    print()

    deepest = measured["coin"][0]
    thinnest = measured["coin"][-1]
    for coin in (deepest, thinnest):
        shape = gap_shape(minutes, coin)
        total = sum(shape.values())
        detail = ", ".join(f"{v:,} {k}" for k, v in shape.items() if v)
        print(f"gaps, {coin} ({total:,} in the span): {detail or 'none'}")

    # The invariant the post relies on.
    assert measured["zero_trades"].sum() == 0, "a zero-trade bar breaks the argument"
    assert measured["zero_volume"].sum() == 0, "a zero-volume bar breaks the argument"
    print("\nno bar exists without a trade: every absent minute is a silent minute")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--months",
        default=last_closed_month(),
        help="A month or span, e.g. 2026-10 or 2025-10:2026-10",
    )
    args = parser.parse_args()

    span = month_span(args.months)
    expected = minutes_in(span)
    client = tessera.TesseraClient()
    minutes = read_minutes(client, span)
    measured = measure(minutes, expected)
    show(measured, expected, minutes)


def last_closed_month(today: date | None = None) -> str:
    """The most recent month that is closed: the open month is daily files."""
    d = today or date.today()
    return (d.replace(day=1) - timedelta(days=1)).strftime("%Y-%m")


if __name__ == "__main__":
    main()
