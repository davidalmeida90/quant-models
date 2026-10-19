"""vectorbt sweep, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Backtest step. Every fast and slow moving average pair from 2 to 100 days on SPY, 4,851 settings,
backtested in one vectorized call on 2010 to 2019. Best pair by Sharpe is then run on 2020 onward,
which it never saw, next to buy and hold. Heatmap of the in sample Sharpe lands in charts/.

    pip install vectorbt yfinance matplotlib
    py -3 vectorbt_sweep.py
"""
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import vectorbt as vbt
import yfinance as yf

px = yf.download("SPY", start="2010-01-01", auto_adjust=True, progress=False)["Close"]["SPY"]
ins, oos = px[:"2019-12-31"], px["2020-01-01":]

warm = ins.iloc[:200]                    # compile numba once on a small slice, so the timing below is the backtest
wf, ws = vbt.MA.run_combs(warm, window=[2, 3, 4], r=2)
vbt.Portfolio.from_signals(warm, wf.ma_crossed_above(ws), wf.ma_crossed_below(ws), freq="1D").sharpe_ratio()

# 1. all 4,851 pairs at once, fast window below slow window, 5 bp a trade
t0 = time.perf_counter()
fast, slow = vbt.MA.run_combs(ins, window=np.arange(2, 101), r=2, short_names=["fast", "slow"])
entries, exits = fast.ma_crossed_above(slow), fast.ma_crossed_below(slow)
pf = vbt.Portfolio.from_signals(ins, entries, exits, fees=0.0005, freq="1D")
sharpe = pf.sharpe_ratio()
secs = time.perf_counter() - t0
print(f"{sharpe.size:,} backtests on {len(ins):,} days in {secs:.1f} s")

# 2. best pair in sample, then the same pair out of sample against buy and hold
f, s = sharpe.idxmax()
print(f"in sample  2010-2019: best fast {f}, slow {s}, Sharpe {sharpe.max():.2f}, "
      f"median of all {sharpe.median():.2f}, buy and hold {vbt.Portfolio.from_holding(ins, freq='1D').sharpe_ratio():.2f}")
mf, ms = vbt.MA.run(px, f), vbt.MA.run(px, s)                     # full history so the windows are warm on day 1
oos_pf = vbt.Portfolio.from_signals(oos, mf.ma_crossed_above(ms)[oos.index], mf.ma_crossed_below(ms)[oos.index],
                                    fees=0.0005, freq="1D")
hold = vbt.Portfolio.from_holding(oos, freq="1D")
print(f"out of sample {oos.index[0]:%Y}-{oos.index[-1]:%Y}: pair {f}/{s} Sharpe {oos_pf.sharpe_ratio():.2f}, "
      f"return {oos_pf.total_return():.0%}, max drawdown {oos_pf.max_drawdown():.0%} | "
      f"buy and hold Sharpe {hold.sharpe_ratio():.2f}, return {hold.total_return():.0%}, "
      f"max drawdown {hold.max_drawdown():.0%}")

# 3. heatmap of the in sample Sharpe, fast window across, slow window down
grid = sharpe.unstack("fast_window")
fig, ax = plt.subplots(figsize=(12, 6.3), dpi=100)
im = ax.imshow(grid.values, origin="lower", aspect="auto", cmap="viridis",
               extent=[grid.columns.min(), grid.columns.max(), grid.index.min(), grid.index.max()])
ax.plot(f, s, "o", ms=11, mfc="none", mec="white", mew=2)
ax.set(xlabel="fast window (days)", ylabel="slow window (days)",
       title=f"SPY moving average crossover, Sharpe of {sharpe.size:,} settings, 2010 to 2019")
fig.colorbar(im, ax=ax, label="Sharpe ratio")
fig.tight_layout()
Path("charts").mkdir(exist_ok=True)
fig.savefig("charts/vectorbt_sharpe_heatmap.png")
print("chart: charts/vectorbt_sharpe_heatmap.png")
