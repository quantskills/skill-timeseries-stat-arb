"""
Build the `trades` signal table the pairs-trading-backtest skill requires.

The skill explicitly does NOT find pairs itself -- it consumes a table of
(date, s1, s2, side, hedge_ratio, period). This script produces that table
from the real panda_data prices, using the standard textbook procedure:

  for each rolling period:
    formation window -> Engle-Granger cointegration test + OLS hedge ratio
    trading window   -> z-score of the spread; |z| > entry  -> open (side=+/-1)
                                                |z| < exit  -> close (side=0)

Usage:
    python build_pairs.py --prices-csv data/prices.csv --out data/trades.csv
"""
import argparse
import itertools

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prices-csv", default="data/prices.csv")
    p.add_argument("--out", default="data/trades.csv")
    p.add_argument("--formation", type=int, default=252, help="formation window (trading days)")
    p.add_argument("--trading", type=int, default=126, help="trading window (trading days)")
    p.add_argument("--pvalue", type=float, default=0.05, help="cointegration p-value cutoff")
    p.add_argument("--top", type=int, default=5, help="max pairs kept per period")
    p.add_argument("--entry", type=float, default=2.0, help="entry z-score")
    p.add_argument("--exit", type=float, default=0.5, help="exit z-score")
    return p.parse_args()


def main():
    args = parse_args()
    px = pd.read_csv(args.prices_csv, parse_dates=["date"])
    close = px.pivot(index="date", columns="ticker", values="close").sort_index()
    # drop tickers with incomplete history (e.g. delisted/merged) so one thin
    # symbol does not truncate the whole panel
    coverage = close.notna().mean()
    thin = coverage[coverage < 0.95]
    if len(thin):
        print(f"Dropping thin tickers: {dict(thin.round(3))}")
        close = close.drop(columns=thin.index)
    close = close.dropna(how="any")
    print(f"Price panel: {close.shape[0]} dates x {close.shape[1]} tickers "
          f"({close.index.min().date()} .. {close.index.max().date()})")

    dates = close.index
    rows = []
    period = 0
    start = 0
    while start + args.formation + args.trading <= len(dates):
        form = close.iloc[start:start + args.formation]
        trade = close.iloc[start + args.formation:start + args.formation + args.trading]

        # --- cointegration screen on the formation window --------------------
        cands = []
        for s1, s2 in itertools.combinations(close.columns, 2):
            try:
                _, pval, _ = coint(form[s1], form[s2], trend="c")
            except Exception:
                continue
            if pval < args.pvalue:
                cands.append((pval, s1, s2))
        cands.sort()
        cands = cands[:args.top]

        for pval, s1, s2 in cands:
            # --- hedge ratio from formation-window OLS -----------------------
            beta = sm.OLS(form[s1], sm.add_constant(form[s2])).fit().params[s2]
            spread_form = form[s1] - beta * form[s2]
            mu, sigma = spread_form.mean(), spread_form.std()
            if sigma == 0 or not np.isfinite(beta) or beta <= 0:
                continue

            # --- z-score signals over the trading window ---------------------
            z = (trade[s1] - beta * trade[s2] - mu) / sigma
            pos = 0
            # no entries on the final bar: the period's forced close lands there,
            # and a same-day open+close for one pair id cannot both be honoured
            for dt, zv in z.iloc[:-1].items():
                if pos == 0 and zv < -args.entry:
                    rows.append((dt, s1, s2, 1, beta, period))   # spread cheap -> long spread
                    pos = 1
                elif pos == 0 and zv > args.entry:
                    rows.append((dt, s1, s2, -1, beta, period))  # spread rich -> short spread
                    pos = -1
                elif pos != 0 and abs(zv) < args.exit:
                    rows.append((dt, s1, s2, 0, beta, period))
                    pos = 0
            if pos != 0:  # force-close on the last trading day of the period
                rows.append((z.index[-1], s1, s2, 0, beta, period))

        print(f"  period {period}: formation {form.index[0].date()}..{form.index[-1].date()}, "
              f"trading {trade.index[0].date()}..{trade.index[-1].date()}, "
              f"{len(cands)} cointegrated pairs")
        period += 1
        start += args.trading

    trades = (pd.DataFrame(rows, columns=["date", "s1", "s2", "side", "hedge_ratio", "period"])
              .sort_values(["date", "period"]))
    trades.to_csv(args.out, index=False)
    print(f"\nWrote {len(trades)} signals ({(trades.side != 0).sum()} opens, "
          f"{(trades.side == 0).sum()} closes) over {trades.period.nunique()} periods -> {args.out}")
    print(trades.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
