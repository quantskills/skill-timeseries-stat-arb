"""
Fetch real market data via panda_data (dataResourcesPandaAi.md interfaces) and
write the exact input files the two skills expect.

Interfaces used (per dataResourcesPandaAi.md):
  - panda_data.init_token(username, password)         # login
  - panda_data.get_trade_cal(...)                     # sanity check / trading calendar
  - panda_data.get_index_daily(symbol, start, end)    # -> index close series  (garch-volatility --csv)
  - panda_data.get_stock_daily(symbol, start, end)    # -> OHLCV panel        (pairs-trading-backtest --prices-csv)

Credentials come from env vars PANDA_USER / PANDA_PASS (never written to disk).

Usage:
    python fetch_panda.py --outdir data
"""
import argparse
import os
import sys

import pandas as pd

import panda_data

# CSI300 index for the GARCH skill
INDEX_SYMBOL = "000300.SH"

# Same-sector A-share basket for the pairs skill (banks / brokers / liquor)
BASKET = [
    "000001.SZ", "600036.SH", "601166.SH", "601398.SH",
    "601288.SH", "601939.SH", "600000.SH", "601328.SH",
    "600030.SH", "600837.SH", "000776.SZ", "601688.SH",
    "600519.SH", "000858.SZ", "000568.SZ",
]


def parse_args():
    p = argparse.ArgumentParser(description="Fetch validation data from panda_data")
    p.add_argument("--outdir", default="data")
    p.add_argument("--start", default="20180101", help="YYYYMMDD")
    p.add_argument("--end", default="20260828", help="YYYYMMDD")
    p.add_argument("--index-symbol", default=INDEX_SYMBOL)
    return p.parse_args()


def login():
    user, pwd = os.getenv("PANDA_USER"), os.getenv("PANDA_PASS")
    if not user or not pwd:
        sys.exit("Set PANDA_USER / PANDA_PASS environment variables first.")
    panda_data.init_token(username=user, password=pwd)
    print(f"[login] init_token OK for user {user!r}")


def windows(start: str, end: str, years: int = 4):
    """The API caps a single request at 5 years; split into <=4-year windows."""
    s = pd.Timestamp(start)
    e = pd.Timestamp(end)
    out = []
    while s <= e:
        w_end = min(s + pd.DateOffset(years=years) - pd.Timedelta(days=1), e)
        out.append((s.strftime("%Y%m%d"), w_end.strftime("%Y%m%d")))
        s = w_end + pd.Timedelta(days=1)
    return out


def fetch_chunked(fn, symbols, start, end, label):
    frames = []
    for w_start, w_end in windows(start, end):
        df = fn(symbol=symbols, start_date=w_start, end_date=w_end, fields=[])
        n = 0 if df is None else len(df)
        print(f"  [{label}] {w_start}-{w_end}: {n} rows")
        if df is not None and len(df):
            frames.append(df)
    if not frames:
        sys.exit(f"No data returned for {label}")
    return pd.concat(frames, ignore_index=True)


def main():
    args = parse_args()
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)
    login()

    # --- sanity check: trading calendar -------------------------------------
    cal = panda_data.get_trade_cal(start_date="20250101", end_date="20250115",
                                   exchange="SH", is_trading_day=None, fields=[])
    print(f"\n[get_trade_cal] {len(cal)} rows, columns={list(cal.columns)}")
    print(cal.head(3).to_string())

    # --- index daily -> GARCH input -----------------------------------------
    print(f"\n[get_index_daily] {args.index_symbol} {args.start}-{args.end}")
    idx_df = fetch_chunked(panda_data.get_index_daily, [args.index_symbol],
                           args.start, args.end, "index")
    idx_df["date"] = pd.to_datetime(idx_df["date"].astype(str), format="%Y%m%d")
    idx_df = idx_df.drop_duplicates("date").sort_values("date").set_index("date")
    index_csv = os.path.join(outdir, "index_close.csv")
    idx_df[["close"]].rename(columns={"close": "Close"}).to_csv(index_csv)
    print(f"  -> {index_csv}: {len(idx_df)} rows "
          f"{idx_df.index.min().date()} .. {idx_df.index.max().date()}")

    # --- stock daily -> pairs input -----------------------------------------
    print(f"\n[get_stock_daily] {len(BASKET)} symbols {args.start}-{args.end}")
    px = fetch_chunked(panda_data.get_stock_daily, BASKET, args.start, args.end, "stocks")
    px["date"] = pd.to_datetime(px["date"].astype(str), format="%Y%m%d")
    px = px.rename(columns={"symbol": "ticker"})
    keep = ["ticker", "date", "open", "high", "low", "close", "volume"]
    px = (px[keep]
          .drop_duplicates(["ticker", "date"])
          .sort_values(["ticker", "date"]))
    prices_csv = os.path.join(outdir, "prices.csv")
    px.to_csv(prices_csv, index=False)
    print(f"  -> {prices_csv}: {len(px)} rows, {px.ticker.nunique()} tickers, "
          f"{px.date.min().date()} .. {px.date.max().date()}")
    print(px.groupby("ticker").size().to_string())


if __name__ == "__main__":
    main()
