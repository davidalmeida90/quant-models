"""loop, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Data, signal, backtest, route the order, read the fill, in one file. A moving average rule on SPY
with the pair vectorbt_sweep.py picked in sample, backtested with vectorbt, then routed with the
skeleton from trading-integration/route.py. --broker dry (default) logs the order with the last close
as the fill, so it runs anywhere; --broker ibkr sends it to TWS paper through ibkr_engine.py.

    pip install vectorbt yfinance ib_async
    py -3 loop.py                   dry run
    py -3 loop.py --broker ibkr     real paper order, TWS on 7497
"""
import argparse
import json
import os
from datetime import datetime, timezone

import vectorbt as vbt
import yfinance as yf

FAST, SLOW, QTY = 43, 79, 10            # pair from vectorbt_sweep.py, in sample 2010 to 2019; shares per trade
LOG = "output/fills.jsonl"


def data(symbol):                                                       # 1. data in
    return yf.download(symbol, start="2015-01-01", auto_adjust=True, progress=False)["Close"][symbol]


def rule(px):                                                           # 2. signal: long while fast MA > slow MA
    return px.rolling(FAST).mean() > px.rolling(SLOW).mean()


def backtest(px, long):                                                 # 3. same rule, 5 bp a trade
    entries, exits = long & ~long.shift(fill_value=False), ~long & long.shift(fill_value=False)
    return vbt.Portfolio.from_signals(px, entries, exits, fees=0.0005, freq="1D")


def held(symbol, broker):                                               # position now, from the broker or the log
    if broker == "ibkr":
        from ibkr_engine import connect, position
        ib = connect()
        n = position(ib, symbol)
        ib.disconnect()
        return n
    rows = [json.loads(line) for line in open(LOG)] if os.path.exists(LOG) else []
    return sum(r["qty"] * (1 if r["side"] == "BUY" else -1) for r in rows if r["symbol"] == symbol)


def route(signal_fn, symbol="SPY", qty=QTY, broker="dry", max_notional=50_000, log=LOG):
    side, ref = signal_fn(symbol)                                       # 4. route, skeleton of route.py
    if side is None or qty * ref > max_notional:                        # risk check before any broker call
        return None
    if broker == "ibkr":
        from ib_async import Stock
        from ibkr_engine import connect, send
        ib = connect()
        contract = Stock(symbol, "SMART", "USD")
        ib.qualifyContracts(contract)
        fill = send(ib, contract, side, qty)                            # 5. fill, read from the executions
        ib.disconnect()
    else:
        fill = ref                                                      # dry run: fill at the reference price
    row = {"t": datetime.now(timezone.utc).isoformat(timespec="seconds"), "broker": broker, "symbol": symbol,
           "side": side, "qty": qty, "signal_px": round(ref, 2), "fill_px": fill and round(fill, 2),
           "slip_bps": fill and round(1e4 * (fill - ref) / ref, 1)}     # signed, compare with the backtest weekly
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a") as f:
        f.write(json.dumps(row) + "\n")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--broker", default="dry", choices=["dry", "ibkr"])
    broker = ap.parse_args().broker

    px = data("SPY")
    long = rule(px)
    pf = backtest(px, long)
    print(f"backtest {px.index[0]:%Y-%m-%d} to {px.index[-1]:%Y-%m-%d}: Sharpe {pf.sharpe_ratio():.2f}, "
          f"return {pf.total_return():.0%}, max drawdown {pf.max_drawdown():.0%}, {pf.trades.count()} trades")

    def ma_signal(symbol):                                              # target today minus what is held
        gap = (QTY if long.iloc[-1] else 0) - held(symbol, broker)
        return ("BUY" if gap > 0 else "SELL" if gap < 0 else None), float(px.iloc[-1])

    print(f"rule on {px.index[-1]:%Y-%m-%d}: {'long' if long.iloc[-1] else 'flat'} ({FAST}/{SLOW} day MA)")
    print("order:", route(ma_signal, broker=broker))
