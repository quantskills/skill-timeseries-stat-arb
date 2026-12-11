"""
Pairs trading backtest with Backtrader + PyFolio.

Follows the workflow from "Machine Learning for Algorithmic Trading"
(Packt, 2nd ed.), chapter 09_time_series_models/07_pairs_trading_backtest.ipynb:

1. Load a pre-computed pair-trade signal table (s1, s2, side, hedge_ratio, period)
   and matching price data.
2. Run a Backtrader strategy that opens/closes/rebalances long-short pairs
   according to those signals, with a per-pair risk limit.
3. Extract PyFolio-compatible returns/positions/transactions/leverage.
4. Report performance stats and save a diagnostic plot + an HDF5 results store.

This script does NOT identify pairs or estimate hedge ratios itself -- that is
a prior step (cointegration testing / rolling or Kalman-filter hedge ratios).
It only consumes an already-built trades table.

Price data can come from an HDF5 store, a CSV, or panda_data
(see dataResourcesPandaAi.md) -- in the last case the symbols and date range
are derived from the trades table, so only the signals need to be supplied.

Usage:
    python pairs_backtest.py --store backtest.h5 --cash 1000000 \
        --risk-limit -0.2 --out backtest_report.png

    python pairs_backtest.py --trades-csv trades.csv --prices-csv prices.csv \
        --out backtest_report.png

    python pairs_backtest.py --trades-csv trades.csv --panda-prices --asset stock \
        --out backtest_report.png
"""
import argparse
import csv
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from time import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import backtrader as bt
from backtrader.feeds import PandasData

from panda_source import add_panda_args, fetch_daily

idx = pd.IndexSlice

# extra calendar days of prices kept after the last signal so that closing
# orders, which backtrader fills on the following bar, can actually execute
TAIL_BUFFER_DAYS = 15


def parse_args():
    p = argparse.ArgumentParser(description="Pairs trading backtest (Backtrader + PyFolio)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--store", help="HDF5 store containing trades + prices datasets")
    src.add_argument("--trades-csv", help="CSV with columns date,s1,s2,side,hedge_ratio,period "
                                           "(use together with --prices-csv)")

    p.add_argument("--prices-csv", help="CSV with columns ticker,date,open,high,low,close,volume")
    p.add_argument("--panda-prices", action="store_true",
                   help="Fetch prices from panda_data for the symbols/date range in the trades table")
    p.add_argument("--trades-key", default="pair_trades", help="HDF5 key for the trades table")
    p.add_argument("--prices-key", default="prices", help="HDF5 key for the prices table")

    add_panda_args(p)

    p.add_argument("--cash", type=float, default=1_000_000, help="Initial portfolio cash")
    p.add_argument("--risk-limit", type=float, default=-0.2,
                   help="Per-pair spread-return drawdown that forces a close (negative number)")
    p.add_argument("--log-file", default="bt_log.csv", help="Per-order CSV log path")
    p.add_argument("--out-store", default="backtest_results.h5",
                   help="Output HDF5 with returns/positions/transactions/gross_lev/metrics/traded_pairs")
    p.add_argument("--out", default="backtest_report.png", help="Output plot path")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Step 1: data loading
# ---------------------------------------------------------------------------

def load_data(args):
    # --- trades ------------------------------------------------------------
    if args.store:
        trades = pd.read_hdf(args.store, args.trades_key).sort_index()
    else:
        trades = pd.read_csv(args.trades_csv, parse_dates=["date"]).set_index("date").sort_index()

    required_trade_cols = {"s1", "s2", "side", "hedge_ratio", "period"}
    missing = required_trade_cols - set(trades.columns)
    if missing:
        sys.exit(f"trades table is missing required columns: {missing}")

    # hedge_ratio is the positive beta of the spread s1 - beta * s2. A negative
    # value means both legs are traded in the same direction, which is almost
    # always a sign-convention mix-up rather than an intended trade.
    bad_hr = trades[trades.hedge_ratio <= 0]
    if not bad_hr.empty:
        print(f"WARNING: {len(bad_hr)} of {len(trades)} signals have hedge_ratio <= 0. "
              f"This script expects a POSITIVE hedge ratio (spread = s1 - hedge_ratio * s2); "
              f"a long spread buys s1 and sells hedge_ratio units of s2. "
              f"If your ratios came from a cointegrating vector [1, -beta], negate them.")

    traded_symbols = pd.concat([trades.s1, trades.s2]).unique()
    start, end = trades.index.min(), trades.index.max()

    # --- prices ------------------------------------------------------------
    # Backtrader fills on the NEXT bar, so the feed has to run past the final
    # signal or the last closing order never executes and the book ends dirty.
    fetch_end = end + pd.Timedelta(days=TAIL_BUFFER_DAYS)

    if args.panda_prices:
        # symbols and date range come from the trades table itself
        print(f"[panda_data] fetching {args.asset} daily for {len(traded_symbols)} symbols "
              f"({start.date()} .. {fetch_end.date()})")
        prices = (fetch_daily(list(traded_symbols), start.strftime("%Y%m%d"),
                              fetch_end.strftime("%Y%m%d"), asset=args.asset, args=args)
                  .set_index(["ticker", "date"])
                  .sort_index())
    elif args.store:
        prices = pd.read_hdf(args.store, args.prices_key).sort_index()
    elif args.prices_csv:
        prices = (pd.read_csv(args.prices_csv, parse_dates=["date"])
                  .set_index(["ticker", "date"])
                  .sort_index())
    else:
        sys.exit("--prices-csv or --panda-prices is required when using --trades-csv")

    prices = prices.loc[idx[traded_symbols, str(start.date()):str(fetch_end.date())], :]

    last_bar = prices.index.get_level_values("date").max()
    if last_bar <= end:
        print(f"WARNING: price data ends {last_bar.date()}, on or before the last signal "
              f"({end.date()}). The final closing orders cannot fill and the backtest will "
              f"end holding open positions. Supply prices a few days past the last signal.")
    return trades, prices, traded_symbols


# ---------------------------------------------------------------------------
# Step 2: Pair bookkeeping + custom feed
# ---------------------------------------------------------------------------

@dataclass
class Pair:
    """One open pair position.

    `size1` / `size2` are SIGNED share counts (positive = long leg, negative =
    short leg), so they always match the broker's actual position sign. That
    makes `compute_spread` the signed net value of the position (long notional
    minus short notional) and lets rebalance deltas be applied directly.
    """
    period: int
    s1: str
    s2: str
    size1: float
    size2: float
    long: bool
    hr: float
    p1: float
    p2: float
    pos1: float
    pos2: float
    exec1: bool = False
    exec2: bool = False
    active: bool = False
    aborted: bool = False   # an opening leg was rejected; do not hold this pair
    entry_date: date = None
    exit_date: date = None
    entry_spread: float = np.nan
    exit_spread: float = np.nan
    entry_gross: float = np.nan   # |leg1| + |leg2| notional at entry

    def executed(self):
        return self.exec1 and self.exec2

    def get_constituent(self, name):
        if name == self.s1:
            return 1
        elif name == self.s2:
            return 2
        return 0

    def compute_spread(self, p1, p2):
        return p1 * self.size1 + p2 * self.size2

    def compute_spread_return(self, p1, p2):
        """Mark-to-market P&L of the pair as a fraction of capital deployed.

        Sizes are fixed between rebalances, so the position's P&L is the change
        in its signed net value: current - entry. Negative => the pair is losing,
        which is what `risk_limit` (a negative drawdown threshold) tests against.

        The denominator is the GROSS notional (both legs), not the net spread:
        a properly hedged pair has a net value near zero, so dividing by it
        produces meaningless multi-hundred-percent "returns".
        """
        current_spread = self.compute_spread(p1, p2)
        delta = current_spread - self.entry_spread
        return delta / self.entry_gross


class CustomData(PandasData):
    """pandas DataFrame -> Backtrader feed (expects lower-case OHLCV columns)."""
    cols = ["open", "high", "low", "close", "volume"]
    lines = tuple(cols)
    params = {c: -1 for c in cols}
    params.update({"datetime": None})
    params = tuple(params.items())


# ---------------------------------------------------------------------------
# Step 3: strategy
# ---------------------------------------------------------------------------

class StatisticalArbitrageCointegration(bt.Strategy):
    params = (("trades", None),
              ("risk_limit", -0.2),
              ("verbose", True),
              ("log_file", "bt_log.csv"))

    def __init__(self):
        self.active_pairs = {}
        self.closing_pairs = {}
        self.exposure = []
        self.metrics = []
        self.last_close = {}
        self.cnt = 0
        self.today = None
        self.clear_log()
        self.order_status = dict(enumerate(["Created", "Submitted", "Accepted",
                                            "Partial", "Completed", "Canceled",
                                            "Expired", "Margin", "Rejected"]))

    def clear_log(self):
        if Path(self.p.log_file).exists():
            Path(self.p.log_file).unlink()
        with Path(self.p.log_file).open("a", newline="") as f:
            csv.writer(f).writerow(
                ["Date", "Pair", "Symbol", "Order #", "Reason",
                 "Status", "Long", "Price", "Size", "Position"])

    def log(self, txt, dt=None):
        dt = dt or self.datas[0].datetime.datetime(0)
        with Path(self.p.log_file).open("a", newline="") as f:
            csv.writer(f).writerow([dt.date()] + txt.split(","))

    def get_pair_id(self, s1, s2, period):
        return f"{s1}.{s2}.{period}"

    def check_risk_limit(self):
        for pair_id, pair in list(self.active_pairs.items()):
            if pair.active:
                p1 = self.last_close.get(pair.s1)
                p2 = self.last_close.get(pair.s2)
                if (p1 is None or p2 is None
                        or not np.isfinite(pair.entry_spread)
                        or not pair.entry_gross > 0):
                    continue
                ret = pair.compute_spread_return(p1, p2)
                if ret < self.p.risk_limit:
                    self.log(f"{pair_id},{pair.s1},{pair.s2},Risk Limit,{ret},")
                    del self.active_pairs[pair_id]
                    self.sell_pair(pair_id, pair)

    def order_signed(self, symbol, size, info):
        """Place an order from a signed size: positive => buy, negative => sell."""
        if size > 0:
            return self.buy(data=symbol, size=size, info=info)
        return self.sell(data=symbol, size=abs(size), info=info)

    def sell_pair(self, pair_id, pair, reason="close"):
        info = {"pair": pair_id, "type": reason}
        # closing = trade the exact opposite of the currently held signed sizes
        o1 = self.order_signed(pair.s1, -pair.size1, info)
        o2 = self.order_signed(pair.s2, -pair.size2, info)
        pair.active = False
        pair.exec1 = pair.exec2 = False
        self.closing_pairs[pair_id] = pair

        self.log(f"{pair_id},{pair.s1},{o1.ref},{reason},Created,{pair.long},,{pair.size1},")
        self.log(f"{pair_id},{pair.s2},{o2.ref},{reason},Created,{pair.long},,{pair.size2},")

    def notify_order(self, order):
        symbol = order.data._name
        if order.status in [order.Submitted, order.Accepted]:
            return
        if order.status in [order.Completed]:
            p = order.executed.price
            s = order.executed.size
            order_type = order.info.info["type"]
            if order_type in ["open", "close"]:
                pair_id = order.info.info["pair"]
                pair = (self.active_pairs.get(pair_id) if order_type == "open"
                        else self.closing_pairs.get(pair_id))
                if pair is None:
                    self.log(f"{pair_id},{symbol},{order.ref},{order_type},Completed (missing),,{p},{s},{p * s}")
                    return
                if pair.aborted:
                    # The sibling leg was rejected, so this fill would be a naked
                    # position. Reverse it immediately.
                    self.order_signed(symbol, -s, {"pair": pair_id, "type": "unwind"})
                    self.log(f"{pair_id},{symbol},{order.ref},{order_type},Unwound (sibling rejected),,{p},{s},{p * s}")
                    return
                component = pair.get_constituent(symbol)
                if component == 1:
                    pair.p1, pair.exec1 = p, True
                elif component == 2:
                    pair.p2, pair.exec2 = p, True
                if pair.executed():
                    pair.exec1 = pair.exec2 = False
                    if order_type == "open":
                        pair.entry_spread = pair.compute_spread(p1=pair.p1, p2=pair.p2)
                        pair.entry_gross = (abs(pair.p1 * pair.size1)
                                            + abs(pair.p2 * pair.size2))
                        pair.entry_date = self.today
                        pair.active = True
                    else:
                        pair.exit_spread = pair.compute_spread(p1=pair.p1, p2=pair.p2)
                        pair.exit_date = self.today
                        pair.active = False
                        self.closing_pairs.pop(pair_id)
                self.log(f"{pair_id},{symbol},{order.ref},{order_type},Completed,{pair.long},{p},{s},{p * s}")
            else:
                self.log(f",{symbol},{order.ref},{order_type},Completed,,{p},{s},{p * s}")
        elif order.status in [order.Canceled, order.Margin, order.Rejected]:
            info = order.info.info
            order_type = info["type"]
            self.log(f",{symbol},{order.ref},{order_type},{self.order_status[order.status]},,,")
            if order_type == "open":
                # A rejected opening leg would otherwise leave the pair holding a
                # single unhedged leg forever: abandon the pair and flatten
                # whichever leg did fill.
                pair_id = info["pair"]
                pair = self.active_pairs.pop(pair_id, None)
                if pair is None:
                    return
                pair.aborted = True
                for name, size, filled in ((pair.s1, pair.size1, pair.exec1),
                                           (pair.s2, pair.size2, pair.exec2)):
                    if name != symbol and filled:
                        self.order_signed(name, -size, {"pair": pair_id, "type": "unwind"})
                        self.log(f"{pair_id},{name},,unwind,Created,,,{-size},")

    def enter_pairs(self, df, long=True):
        for s1, s2, hr, period in zip(df.s1, df.s2, df.hedge_ratio, df.period):
            pair_id = self.get_pair_id(s1, s2, period)
            if self.active_pairs.get(pair_id):
                continue

            p1, p2 = self.last_close[s1], self.last_close[s2]
            # hedge_ratio is the positive beta of the spread s1 - hr * s2, so a
            # long spread is +1 unit of s1 against -hr units of s2 (and vice
            # versa for a short spread). Sizes carry the sign of the leg.
            if long:
                size1 = self.target_value / p1
                size2 = -hr * size1
            else:
                size2 = self.target_value / p2
                size1 = -size2 / hr

            pair = Pair(s1=s1, s2=s2, period=period, size1=size1, size2=size2,
                        pos1=p1 * size1, pos2=p2 * size2,
                        hr=hr, long=long, p1=p1, p2=p2, entry_date=self.today)
            info = {"pair": pair_id, "type": "open"}
            o1 = self.order_signed(s1, size1, info)
            o2 = self.order_signed(s2, size2, info)

            self.active_pairs[pair_id] = pair
            self.log(f"{pair_id},{s1},{o1.ref},Open,Created,{long},{p1},{size1},{pair.pos1}")
            self.log(f"{pair_id},{s2},{o2.ref},Open,Created,{long},{p2},{size2},{pair.pos2}")

    def adjust_pairs(self):
        orders = defaultdict(float)
        pairs = defaultdict(list)
        for pair_id, pair in self.active_pairs.items():
            p1, p2 = self.last_close[pair.s1], self.last_close[pair.s2]
            pos1, pos2 = pair.size1 * p1, pair.size2 * p2

            # Rescale the whole pair so its driving leg is worth target_value,
            # keeping both legs' ratio -- and their signs -- intact.
            anchor = abs(pos1) if pair.long else abs(pos2)
            if anchor == 0:
                continue
            scale = self.target_value / anchor
            target_size1 = pair.size1 * scale
            target_size2 = pair.size2 * scale
            orders[pair.s1] += target_size1 - pair.size1
            orders[pair.s2] += target_size2 - pair.size2
            pair.size1, pair.size2 = target_size1, target_size2
            # entry_spread / entry_gross are linear in the sizes, so rescale
            # them too -- otherwise the risk check compares a resized position
            # against a stale baseline.
            pair.entry_spread *= scale
            pair.entry_gross *= scale
            pairs[pair.s1].append(pair_id)
            pairs[pair.s2].append(pair_id)

        for symbol, size in orders.items():
            if size == 0:
                continue
            info = {"pairs": pairs[symbol], "type": "adjust"}
            order = self.order_signed(symbol, size, info)
            # keep the column count aligned with the CSV header (Long/Price blank)
            self.log(f",{symbol},{order.ref},Adjust,Created,,,{size},")

    def prenext(self):
        self.next()

    def next(self):
        # Must be a Timestamp: `trades` is indexed by a DatetimeIndex, and a
        # plain datetime.date never matches it, which would silently skip every
        # signal and produce an empty backtest.
        self.today = pd.Timestamp(self.datas[0].datetime.date())

        # Mark to market and enforce the per-pair stop EVERY bar. Doing this
        # only on days that carry a signal lets a pair blow far past risk_limit
        # before anyone looks at it.
        self.last_close = {d._name: d.close[0] for d in self.datas}
        if self.active_pairs:
            self.check_risk_limit()

        if self.today not in self.p.trades.index:
            return
        self.cnt += 1

        pf_value = self.broker.get_value()
        cash = self.broker.get_cash()

        exp = {d._name: pos.size for d, pos in self.getpositions().items() if pos}
        exposure = pd.DataFrame({"price": pd.Series(self.last_close),
                                 "position": pd.Series(exp)}).replace(0, np.nan).dropna()
        exposure["value"] = exposure.price * exposure.position
        positions = exposure.value.to_dict()
        positions["date"] = self.today
        positions["cash"] = cash
        if not exposure.empty:
            self.exposure.append(positions)
            long_pos = exposure[exposure.value > 0].value.sum()
            short_pos = exposure[exposure.value < 0].value.sum()
            for symbol, row in exposure.iterrows():
                self.log(f",{symbol},,Positions,Log,,{row.price},{row.position},{row.value}")
        else:
            long_pos = short_pos = 0

        trades = self.p.trades.loc[self.today]
        if isinstance(trades, pd.Series):
            trades = trades.to_frame().T

        close = trades[trades.side == 0].sort_values("period")
        for s1, s2, period in zip(close.s1, close.s2, close.period):
            pair_id = self.get_pair_id(s1, s2, period)
            pair = self.active_pairs.pop(pair_id, None)
            if pair is None:
                self.log(f"{pair_id},,,Close Attempt,Failed,,,")
                continue
            self.sell_pair(pair_id, pair)

        if len(self.active_pairs) > 0:
            self.check_risk_limit()

        long = trades[trades.side == 1]
        short = trades[trades.side == -1]
        if long.empty and short.empty:
            return
        target = 1 / (len(long) + len(short) + len(self.active_pairs))
        self.target_value = pf_value * target
        self.metrics.append([self.today, pf_value, pf_value - cash, cash, len(exposure),
                             len(self.active_pairs), long_pos, short_pos,
                             target, self.target_value, len(long), len(short), len(close)])
        if self.cnt % 21 == 0:
            holdings = pf_value - cash
            msg = (f"PF: {pf_value:11,.0f} | Net: {holdings: 11,.0f} | # Pos: {len(exposure):3,.0f} | "
                   f"# Pairs: {len(self.active_pairs):3,.0f} | Long: {long_pos: 10,.0f} | Short: {short_pos: 10,.0f}")
            print(self.today, msg)

        self.adjust_pairs()
        if not long.empty:
            self.enter_pairs(long, long=True)
        if not short.empty:
            self.enter_pairs(short, long=False)


# ---------------------------------------------------------------------------
# Step 4: run + report
# ---------------------------------------------------------------------------

def run_backtest(trades, prices, traded_symbols, args):
    cerebro = bt.Cerebro()
    cerebro.broker.setcash(args.cash)

    for symbol in traded_symbols:
        df = prices.loc[idx[symbol, :], :].droplevel("ticker", axis=0)
        df.index.name = "datetime"
        cerebro.adddata(CustomData(dataname=df), name=symbol)

    cerebro.addstrategy(StatisticalArbitrageCointegration,
                        trades=trades, risk_limit=args.risk_limit,
                        verbose=True, log_file=args.log_file)
    cerebro.addanalyzer(bt.analyzers.PyFolio, _name="pyfolio")

    start = time()
    results = cerebro.run()
    duration = time() - start
    print(f"\nFinal Portfolio Value: {cerebro.broker.getvalue():,.2f} | Duration: {duration:.1f}s")
    return results[0]


def extract_outputs(strategy):
    pyfolio_analyzer = strategy.analyzers.getbyname("pyfolio")
    returns, positions, transactions, gross_lev = pyfolio_analyzer.get_pf_items()

    traded_pairs = pd.DataFrame(strategy.exposure)
    if not traded_pairs.empty:
        traded_pairs.date = pd.to_datetime(traded_pairs.date)
        traded_pairs = traded_pairs.set_index("date").tz_localize("UTC")

    metrics = pd.DataFrame(strategy.metrics,
                           columns=["date", "pf", "net_holdings", "cash",
                                    "npositions", "npairs", "nlong_pos", "nshort_pos",
                                    "target", "target_val", "nlong_trades",
                                    "nshort_trades", "nclose_trades"]).set_index("date")
    return returns, positions, transactions, gross_lev, traded_pairs, metrics


def save_results(out_store, returns, positions, transactions, gross_lev, traded_pairs, metrics):
    returns.to_hdf(out_store, "returns")
    positions.to_hdf(out_store, "positions")
    transactions.to_hdf(out_store, "transactions")
    gross_lev.to_hdf(out_store, "gross_lev")
    if not traded_pairs.empty:
        traded_pairs.to_hdf(out_store, "traded_pairs")
    metrics.to_hdf(out_store, "metrics")
    print(f"\nSaved returns/positions/transactions/gross_lev/traded_pairs/metrics to {out_store}")


def print_perf_stats(returns, gross_lev, metrics):
    try:
        from pyfolio.timeseries import perf_stats
        stats = perf_stats(returns)
        print("\n[PyFolio perf_stats]")
        print(stats.to_string())
    except Exception as exc:
        print(f"\n(Could not compute pyfolio perf_stats: {exc})")
        cum_return = (1 + returns).prod() - 1
        print(f"Cumulative return: {cum_return:.2%}")

    if not gross_lev.empty:
        print(f"\nAverage gross leverage: {gross_lev.mean():.2f}x")
    if not metrics.empty:
        print(f"Average concurrent pairs held: {metrics.npairs.mean():.1f}")


def plot_results(returns, metrics, gross_lev, out_path):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)

    cum_returns = (1 + returns).cumprod() - 1
    axes[0].plot(cum_returns.index, cum_returns.values, color="steelblue")
    axes[0].set_title("Cumulative Portfolio Return")

    if not metrics.empty:
        axes[1].plot(metrics.index, metrics.nlong_pos, label="Long value", color="seagreen")
        axes[1].plot(metrics.index, metrics.nshort_pos, label="Short value", color="crimson")
        axes[1].set_title("Long / Short Notional Exposure")
        axes[1].legend()

    if not gross_lev.empty:
        axes[2].plot(gross_lev.index, gross_lev.values, color="darkorange")
        axes[2].set_title("Gross Leverage")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


def main():
    args = parse_args()
    trades, prices, traded_symbols = load_data(args)
    print(f"Loaded {len(trades)} trade signals across {len(traded_symbols)} symbols "
          f"from {trades.index.min().date()} to {trades.index.max().date()}.")

    strategy = run_backtest(trades, prices, traded_symbols, args)
    returns, positions, transactions, gross_lev, traded_pairs, metrics = extract_outputs(strategy)

    save_results(args.out_store, returns, positions, transactions, gross_lev, traded_pairs, metrics)
    print_perf_stats(returns, gross_lev, metrics)
    plot_results(returns, metrics, gross_lev, args.out)


if __name__ == "__main__":
    main()
