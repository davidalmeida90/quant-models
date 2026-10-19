"""ibkr engine, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Order step. A small engine that sends real orders to an Interactive Brokers paper account through
TWS: a stock at market, or a SPY put picked from the chain IBKR lists, at a limit. Fills are read
back from the execution reports, never from the order status alone. loop.py imports it.

Not run for the write-up: it needs TWS or IB Gateway open and logged into a paper account (DU...).

    pip install ib_async
    py -3 ibkr_engine.py                 1 SPY share at market
    py -3 ibkr_engine.py --put 2.50      1 SPY put, about 30 days, 5% below spot, limit 2.50
"""
# TWS, Global Configuration > API > Settings: Enable ActiveX and Socket Clients ticked,
# Read-Only API unticked, 127.0.0.1 in Trusted IPs
import argparse
from datetime import date, datetime

from ib_async import IB, LimitOrder, MarketOrder, Option, Stock

PAPER_PORTS = (7497, 4002)                         # TWS paper, IB Gateway paper; live ports are refused


def connect(port=7497, client_id=11):
    if port not in PAPER_PORTS:
        raise SystemExit(f"port {port} is not a paper port")
    ib = IB()
    ib.connect("127.0.0.1", port, clientId=client_id)
    if not ib.managedAccounts()[0].startswith("DU"):           # paper account ids start with DU
        ib.disconnect()
        raise SystemExit("not a paper account")
    return ib


def last_close(ib, contract):                      # historical bars need no market data subscription
    return ib.reqHistoricalData(contract, "", "5 D", "1 day", "TRADES", useRTH=True)[-1].close


def spy_put(ib, spot, days=30, otm=0.05):
    """SPY put with the expiry closest to `days` and the strike closest to `otm` below spot."""
    und = Stock("SPY", "SMART", "USD")
    ib.qualifyContracts(und)
    chain = next(c for c in ib.reqSecDefOptParams("SPY", "", "STK", und.conId) if c.exchange == "SMART")
    dte = lambda e: (datetime.strptime(e, "%Y%m%d").date() - date.today()).days
    expiry = min(chain.expirations, key=lambda e: abs(dte(e) - days))
    for strike in sorted(chain.strikes, key=lambda k: abs(k - spot * (1 - otm)))[:10]:
        put = Option("SPY", expiry, strike, "P", "SMART", tradingClass=chain.tradingClass)
        ib.qualifyContracts(put)
        if put.conId:                              # strike listed on this expiry
            return put
    raise LookupError("no listed put near the target strike")


def send(ib, contract, side, qty, limit=None, wait_s=10):
    """Place the order, wait on executed quantity, return the average fill price (None if unfilled)."""
    trade = ib.placeOrder(contract, LimitOrder(side, qty, limit) if limit else MarketOrder(side, qty))
    for _ in range(wait_s * 2):                    # wait on fills, not on isDone(): a parent order can
        if trade.filled() >= qty:                  # report Cancelled while its executions are correct
            break
        ib.sleep(0.5)
    done = sum(f.execution.shares for f in trade.fills)
    return sum(f.execution.shares * f.execution.price for f in trade.fills) / done if done else None


def position(ib, symbol):
    return sum(p.position for p in ib.positions() if p.contract.symbol == symbol and p.contract.secType == "STK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--put", type=float, help="limit price for 1 SPY put instead of 1 share at market")
    args = ap.parse_args()
    ib = connect()
    spy = Stock("SPY", "SMART", "USD")
    ib.qualifyContracts(spy)
    spot = last_close(ib, spy)
    if args.put:
        put = spy_put(ib, spot)
        print(put.localSymbol, "limit", args.put, "fill", send(ib, put, "BUY", 1, limit=args.put))
    else:
        print("SPY last close", spot, "market fill", send(ib, spy, "BUY", 1))
    print("SPY shares held:", position(ib, "SPY"))
    ib.disconnect()
