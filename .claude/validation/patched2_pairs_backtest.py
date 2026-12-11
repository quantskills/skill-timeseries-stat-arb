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

Usage:
    python pairs_backtest.py --store backtest.h5 --cash 1000000 \
        --risk-limit -0.2 --out backtest_report.png

    python pairs_backtest.py --trades-csv trades.csv --prices-csv prices.csv \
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

idx = pd.IndexSlice


def parse_args():
    p = argparse.ArgumentParser(description="Pairs trading backtest (Backtrader + PyFolio)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--store", help="HDF5 store containing trades + prices datasets")
    src.add_argument("--trades-csv", help="CSV with columns date,s1,s2,side,hedge_ratio,period "
                                           "(use together with --prices-csv)")

    p.add_argument("--prices-csv", help="CSV with columns ticker,date,open,high,low,close,volume")
    p.add_argument("--trades-key", default="pair_trades", help="HDF5 key for the trades table")
    p.add_argument("--prices-key", default="prices", help="HDF5 key for the prices table")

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
    if args.store:
        trades = pd.read_hdf(args.store, args.trades_key).sort_index()
        prices = pd.read_hdf(args.store, args.prices_key).sort_index()
    else:
        if not args.prices_csv:
            sys.exit("--prices-csv is required when using --trades-csv")
        trades = pd.read_csv(args.trades_csv, parse_dates=["date"]).set_index("date").sort_index()
        prices = (pd.read_csv(args.prices_csv, parse_dates=["date"])
                  .set_index(["ticker", "date"])
                  .sort_index())

    required_trade_cols = {"s1", "s2", "side", "hedge_ratio", "period"}
    missing = required_trade_cols - set(trades.columns)
    if missing:
        sys.exit(f"trades table is missing required columns: {missing}")

    traded_symbols = pd.concat([trades.s1, trades.s2]).unique()
    start, end = trades.index.min(), trades.index.max()
    prices = prices.loc[idx[traded_symbols, str(start.date()):str(end.date())], :]
    return trades, prices, traded_symbols


# ---------------------------------------------------------------------------
# Step 2: Pair bookkeeping + custom feed
# ---------------------------------------------------------------------------

@dataclass
class Pair:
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
    entry_date: date = None
    exit_date: date = None
    entry_spread: float = np.nan
    exit_spread: float = np.nan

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
        current_spread = self.compute_spread(p1, p2)
        delta = self.entry_spread - current_spread
        return delta / (np.sign(self.entry_spread) * self.entry_spread)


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
                ret = pair.compute_spread_return(p1, p2)
                if ret < self.p.risk_limit:
                    self.log(f"{pair_id},{pair.s1},{pair.s2},Risk Limit,{ret},")
                    del self.active_pairs[pair_id]
                    self.sell_pair(pair_id, pair)

    def sell_pair(self, pair_id, pair, reason="close"):
        info = {"pair": pair_id, "type": reason}
        if pair.long:
            o1 = self.sell(data=pair.s1, size=abs(pair.size1), info=info)
            o2 = self.buy(data=pair.s2, size=abs(pair.size2), info=info)
        else:
            o1 = self.buy(data=pair.s1, size=abs(pair.size1), info=info)
            o2 = self.sell(data=pair.s2, size=abs(pair.size2), info=info)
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
                component = pair.get_constituent(symbol)
                if component == 1:
                    pair.p1, pair.exec1 = p, True
                elif component == 2:
                    pair.p2, pair.exec2 = p, True
                if pair.executed():
                    pair.exec1 = pair.exec2 = False
                    if order_type == "open":
                        pair.entry_spread = pair.compute_spread(p1=pair.p1, p2=pair.p2)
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
            order_type = order.info.info["type"]
            self.log(f",{symbol},{order.ref},{order_type},{self.order_status[order.status]},,,")

    def enter_pairs(self, df, long=True):
        for s1, s2, hr, period in zip(df.s1, df.s2, df.hedge_ratio, df.period):
            pair_id = self.get_pair_id(s1, s2, period)
            if self.active_pairs.get(pair_id):
                continue

            p1, p2 = self.last_close[s1], self.last_close[s2]
            if long:
                size1 = self.target_value / p1
                size2 = hr * size1
            else:
                size2 = self.target_value / p2
                size1 = 1 / hr * size2

            pair = Pair(s1=s1, s2=s2, period=period, size1=size1, size2=size2,
                        pos1=p1 * size1, pos2=p2 * size2,
                        hr=hr, long=long, p1=p1, p2=p2, entry_date=self.today)
            info = {"pair": pair_id, "type": "open"}
            if long:
                o1 = self.buy(data=s1, size=size1, info=info)
                o2 = self.sell(data=s2, size=abs(size2), info=info)
            else:
                o1 = self.sell(data=pair.s1, size=abs(pair.size1), info=info)
                o2 = self.buy(data=pair.s2, size=abs(pair.size2), info=info)

            self.active_pairs[pair_id] = pair
            self.log(f"{pair_id},{s1},{o1.ref},Open,Created,{long},{p1},{size1},{pair.pos1}")
            self.log(f"{pair_id},{s2},{o2.ref},Open,Created,{long},{p2},{size2},{pair.pos2}")

    def adjust_pairs(self):
        orders = defaultdict(float)
        pairs = defaultdict(list)
        for pair_id, pair in self.active_pairs.items():
            p1, p2 = self.last_close[pair.s1], self.last_close[pair.s2]
            pos1, pos2 = pair.size1 * p1, pair.size2 * p2

            if pair.long:
                # s1 is held long (+size1), s2 is held short (-size2):
                # the short leg's delta must be applied with the opposite sign.
                target_size1 = self.target_value / p1
                orders[pair.s1] += target_size1 - pair.size1
                target_size2 = pos2 / pos1 * self.target_value / p2
                orders[pair.s2] -= target_size2 - pair.size2
            else:
                # s2 is held long (+size2), s1 is held short (-size1).
                target_size2 = self.target_value / p2
                orders[pair.s2] += target_size2 - pair.size2
                target_size1 = pos1 / pos2 * self.target_value / p1
                orders[pair.s1] -= target_size1 - pair.size1
            pair.size1, pair.size2 = target_size1, target_size2
            pairs[pair.s1].append(pair_id)
            pairs[pair.s2].append(pair_id)

        for symbol, size in orders.items():
            info = {"pairs": pairs[symbol], "type": "adjust"}
            if size > 0:
                order = self.buy(symbol, size=size, info=info)
            elif size < 0:
                order = self.sell(symbol, size=abs(size), info=info)
            else:
                continue
            self.log(f",{symbol},{order.ref},Adjust,Created,{size}")

    def prenext(self):
        self.next()

    def next(self):
        self.today = pd.Timestamp(self.datas[0].datetime.date())
        if self.today not in self.p.trades.index:
            return
        self.cnt += 1

        pf_value = self.broker.get_value()
        cash = self.broker.get_cash()

        exp = {d._name: pos.size for d, pos in self.getpositions().items() if pos}
        self.last_close = {d._name: d.close[0] for d in self.datas}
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
