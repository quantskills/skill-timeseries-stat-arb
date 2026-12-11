"""
panda_data price loader (see dataResourcesPandaAi.md).

Replaces yfinance as the market-data source. All four daily endpoints share the
same request/response shape, so one loader covers A-shares, indices, HK and US:

    get_stock_daily(symbol, start_date, end_date, fields)   asset="stock"
    get_index_daily(symbol, start_date, end_date, fields)   asset="index"
    get_hk_daily(symbol, start_date, end_date, fields)      asset="hk"
    get_us_daily(symbol, start_date, end_date, fields)      asset="us"

Each returns rows of: date (YYYYMMDD), symbol, open, high, low, close, volume.

Login is required before any call (`panda_data.init_token`); credentials are
read from --panda-user/--panda-password or the PANDA_USER/PANDA_PASS env vars.
The API caps a single request at 5 years, so requests are split into windows.
"""
import os
import sys

import pandas as pd

ASSETS = ("stock", "index", "hk", "us")
_LOGGED_IN = False


def add_panda_args(parser):
    """Attach the shared panda_data options to an argparse parser."""
    g = parser.add_argument_group("panda_data source")
    g.add_argument("--asset", default="stock", choices=ASSETS,
                   help="Which panda_data daily endpoint to use (default: stock)")
    g.add_argument("--start", default="20180101", help="Start date, YYYYMMDD or YYYY-MM-DD")
    g.add_argument("--end", default=None, help="End date, YYYYMMDD or YYYY-MM-DD (default: today)")
    g.add_argument("--panda-user", default=None, help="panda_data username (or env PANDA_USER)")
    g.add_argument("--panda-password", default=None, help="panda_data password (or env PANDA_PASS)")
    return parser


def _norm_date(value, default=None):
    if value is None:
        return default
    return pd.Timestamp(str(value)).strftime("%Y%m%d")


def ensure_login(args=None):
    """Call panda_data.init_token once per process."""
    global _LOGGED_IN
    if _LOGGED_IN:
        return
    try:
        import panda_data
    except ImportError:
        sys.exit("panda_data is required. Install it with: pip install panda_data")

    user = getattr(args, "panda_user", None) or os.getenv("PANDA_USER")
    pwd = getattr(args, "panda_password", None) or os.getenv("PANDA_PASS")
    if not user or not pwd:
        sys.exit("panda_data credentials missing: pass --panda-user/--panda-password "
                 "or set the PANDA_USER / PANDA_PASS environment variables.")
    panda_data.init_token(username=user, password=pwd)
    _LOGGED_IN = True
    print(f"[panda_data] logged in as {user}")


def _windows(start, end, years=4):
    """Split a range into <=4-year windows (the API rejects spans over 5 years)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    out = []
    while s <= e:
        w_end = min(s + pd.DateOffset(years=years) - pd.Timedelta(days=1), e)
        out.append((s.strftime("%Y%m%d"), w_end.strftime("%Y%m%d")))
        s = w_end + pd.Timedelta(days=1)
    return out


def fetch_daily(symbols, start, end=None, asset="stock", args=None, verbose=True):
    """Fetch daily OHLCV for `symbols`; returns tidy ticker/date/OHLCV DataFrame."""
    import panda_data

    ensure_login(args)
    fetcher = {"stock": panda_data.get_stock_daily,
               "index": panda_data.get_index_daily,
               "hk": panda_data.get_hk_daily,
               "us": panda_data.get_us_daily}[asset]

    if isinstance(symbols, str):
        symbols = [symbols]
    start = _norm_date(start)
    end = _norm_date(end, pd.Timestamp.today().strftime("%Y%m%d"))

    frames = []
    for w_start, w_end in _windows(start, end):
        df = fetcher(symbol=list(symbols), start_date=w_start, end_date=w_end, fields=[])
        if verbose:
            print(f"  [{asset}] {w_start}-{w_end}: {0 if df is None else len(df)} rows")
        if df is not None and len(df):
            frames.append(df)
    if not frames:
        sys.exit(f"panda_data returned no {asset} data for {symbols} between {start} and {end}.")

    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"].astype(str), format="%Y%m%d")
    out = out.rename(columns={"symbol": "ticker"})

    cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    missing = [c for c in cols if c not in out.columns]
    if missing:
        sys.exit(f"panda_data response is missing expected columns {missing}; got {list(out.columns)}")
    return (out[cols]
            .drop_duplicates(["ticker", "date"])
            .sort_values(["ticker", "date"])
            .reset_index(drop=True))


def fetch_close_series(symbol, start, end=None, asset="stock", args=None, verbose=True):
    """Fetch a single symbol's close price as a date-indexed Series."""
    df = fetch_daily([symbol], start, end, asset=asset, args=args, verbose=verbose)
    s = df.set_index("date")["close"].sort_index()
    s.name = symbol
    return s
