# Hyperliquid 1m OHLCV: the minutes with no bar

Companion code for [Hyperliquid 1m OHLCV: the minutes with no
bar](https://tesseralytics.dev/blog/the-1-minute-bar-that-isnt-there).

## What it measures

A one-minute bar on a DEX is a bucket of trades, not a clock tick. A minute in which nothing
printed produces no row, so `gold_ohlcv_1m` is a list of busy minutes rather than a calendar. A
window counted in bars is only a window counted in time when the grid is complete.

The script counts, for every listed market over a span:

- **coverage** — rows present against the minutes in the calendar,
- **one-price minutes** — bars whose high equals their low,
- **lookback drift** — the wall-clock span of a 60-bar and a 240-bar window, and the share of
  60-bar windows that are not an hour,
- **gap shape** — whether the missing minutes are scattered singles or long silences,
- and the invariant the post leans on: **no zero-trade and no zero-volume bars**, because a minute
  without a trade cannot produce one.

## Run it

```bash
export TESSERA_API_KEY="sk_..."        # free key: https://tesseralytics.dev
uv run python bar-coverage/coverage.py --months 2026-10:2026-10
```

Every coin is read in batches of 25 (one presigned request per coin); a 429 means lower `CHUNK`.
The default span is the last closed month.

## What you should see

October 2026, whole universe: 299 markets, 44,640 minutes in the month.

| market | bars | minutes covered | one price | p95 span of 60 bars | 60-bar windows ≠ 1h |
|---|---:|---:|---:|---:|---:|
| BTC | 44,631 | 99.98 % | 0.00 % | 59m | 0.5 % |
| TIA | 42,214 | 94.57 % | 17.82 % | 69m | 59.3 % |
| WIF | 39,906 | 89.40 % | 35.58 % | 73m | 89.2 % |
| xyz:RELIANCE | 152 | 0.34 % | 42.11 % | 3,635m | 100 % |

Universe: median 83.82 % coverage, p10 16.62 %, and 250 of the 299 markets below 95 %.

The published tables are that month over every market. A free key reaches the trailing 30 days, so
the span you can run end to end moves with the calendar; coverage is a property of the month and
the market, so the ordering — the deep books essentially complete, the thin tail far from it — is
the same either way. The figures above reproduce exactly while 2026-10 sits inside the free window.

## The point

If you compute a rolling statistic over rows, reindex to a minute calendar per coin first, then
forward-fill the price state and zero the flow. After that `shift(60)` is an hour for every market
on the exchange, and a hole is a row you can count instead of a value that silently belongs to a
different moment.

A market with a hole count that is a large fraction of its month is usually better dropped from a
cross-section than filled: a forward-filled price on a market that traded 152 minutes is a straight
line pretending to be a market, and it will dominate any dispersion-based statistic over the panel.
