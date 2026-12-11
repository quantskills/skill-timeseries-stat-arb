"""
GARCH volatility forecasting.

Follows the 4-step workflow from "Machine Learning for Algorithmic Trading"
(Packt, 2nd ed.), chapter 09_time_series_models/03_arch_garch_models.ipynb:

1. Prepare log returns (scaled x100) from a price series.
2. Test for ARCH effects (Ljung-Box on squared returns).
3. Fit a GARCH-family model via the `arch` package.
4. Diagnose residuals and forecast future conditional volatility.

Market data comes from panda_data (see dataResourcesPandaAi.md).

Usage:
    python garch_forecast.py --symbol 000300.SH --asset index --start 20180101 \
        --vol Garch --p 1 --q 1 --dist t --horizon 10 --out garch_forecast.png

    python garch_forecast.py --csv prices.csv --price-col Close \
        --dist skewt --horizon 20
"""
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import acf, q_stat
from arch import arch_model

from panda_source import add_panda_args, fetch_close_series


def parse_args():
    p = argparse.ArgumentParser(description="GARCH volatility forecasting")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--symbol", help="Symbol to fetch via panda_data, e.g. 000300.SH, 000001.SZ, AAPL.O")
    src.add_argument("--csv", help="Local CSV file with a date index and a price column")

    p.add_argument("--price-col", default="Close", help="Price column name when using --csv")

    add_panda_args(p)

    p.add_argument("--vol", default="Garch", choices=["Garch", "Egarch", "Arch", "Harch"],
                    help="Volatility model family")
    p.add_argument("--p", type=int, default=1, help="ARCH order p")
    p.add_argument("--q", type=int, default=1, help="GARCH order q")
    p.add_argument("--mean", default="Constant", choices=["Constant", "AR", "Zero"],
                    help="Mean model")
    p.add_argument("--lags", type=int, default=1, help="AR lags when --mean AR")
    p.add_argument("--dist", default="t", choices=["normal", "t", "skewt"], help="Error distribution")

    p.add_argument("--horizon", type=int, default=10, help="Forecast horizon in trading days")
    p.add_argument("--lags-test", type=int, default=10, help="Lags used for the ARCH-effect Ljung-Box test")
    p.add_argument("--out", default="garch_forecast.png", help="Output plot path")
    return p.parse_args()


def load_returns(args) -> pd.Series:
    if args.csv:
        df = pd.read_csv(args.csv, index_col=0, parse_dates=True)
        price = df[args.price_col].dropna()
    else:
        print(f"[panda_data] fetching {args.asset} daily for {args.symbol} "
              f"({args.start} .. {args.end or 'today'})")
        price = fetch_close_series(args.symbol, args.start, args.end,
                                   asset=args.asset, args=args).dropna()

    price = price.squeeze()
    returns = np.log(price).diff().dropna() * 100
    returns.name = "returns"
    return returns


def test_arch_effect(returns: pd.Series, lags: int) -> float:
    """Ljung-Box test on squared returns; low p-value => ARCH effects present."""
    squared = returns**2
    q_p = q_stat(acf(squared, nlags=lags, fft=False)[1:lags + 1], len(squared))[1]
    return float(np.min(q_p))


def fit_garch(returns: pd.Series, args):
    kwargs = dict(vol=args.vol, p=args.p, q=args.q, mean=args.mean, dist=args.dist)
    if args.mean == "AR":
        kwargs["lags"] = args.lags
    model = arch_model(returns, **kwargs)
    results = model.fit(update_freq=5, disp="off")
    return results


def diagnose_residuals(results, lags: int) -> float:
    std_resid = results.resid / results.conditional_volatility
    std_resid = std_resid.dropna()
    return test_arch_effect(std_resid, lags)


def forecast_volatility(results, horizon: int) -> pd.DataFrame:
    fc = results.forecast(horizon=horizon, reindex=False)
    variance = fc.variance.iloc[-1]
    daily_vol = np.sqrt(variance)
    annualized_vol = daily_vol * np.sqrt(252)
    out = pd.DataFrame({
        "step": range(1, horizon + 1),
        "daily_vol_pct": daily_vol.values,
        "annualized_vol_pct": annualized_vol.values,
    })
    return out


def plot_results(returns, results, forecast_df, out_path, title):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(returns.index, returns.values, lw=0.8, color="steelblue")
    axes[0].set_title("Returns (%)")

    axes[1].plot(results.conditional_volatility.index,
                 results.conditional_volatility.values,
                 lw=1, color="darkorange")
    axes[1].set_title("In-sample Conditional Volatility (daily, %)")

    axes[2].plot(forecast_df["step"], forecast_df["annualized_vol_pct"],
                 marker="o", color="crimson")
    axes[2].set_title("Out-of-sample Volatility Forecast (annualized, %)")
    axes[2].set_xlabel("Trading days ahead")

    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    fig.subplots_adjust(top=0.93)
    fig.savefig(out_path, dpi=150)
    print(f"\nSaved plot to {out_path}")


def main():
    args = parse_args()
    returns = load_returns(args)

    print(f"Loaded {len(returns)} return observations.")

    arch_p = test_arch_effect(returns, args.lags_test)
    print(f"\n[Step 1] ARCH effect test (Ljung-Box on squared returns, lags={args.lags_test}):")
    print(f"  min p-value = {arch_p:.4g}  -> "
          f"{'ARCH effects present (p<0.05), GARCH modeling justified.' if arch_p < 0.05 else 'No strong ARCH effect detected; interpret results with caution.'}")

    print(f"\n[Step 2] Fitting {args.vol}({args.p},{args.q}) with mean={args.mean}, dist={args.dist} ...")
    results = fit_garch(returns, args)
    print(results.summary())

    resid_p = diagnose_residuals(results, args.lags_test)
    print(f"\n[Step 3] Standardized residual diagnostic (Ljung-Box on resid^2, lags={args.lags_test}):")
    print(f"  min p-value = {resid_p:.4g}  -> "
          f"{'Residual ARCH effect remains; consider higher p/q or a different vol model.' if resid_p < 0.05 else 'No remaining ARCH effect; model captured volatility clustering well.'}")

    forecast_df = forecast_volatility(results, args.horizon)
    print(f"\n[Step 4] {args.horizon}-day volatility forecast:")
    print(forecast_df.to_string(index=False))

    title = args.symbol if args.symbol else args.csv
    plot_results(returns, results, forecast_df, args.out, f"GARCH Volatility Forecast: {title}")


if __name__ == "__main__":
    main()
