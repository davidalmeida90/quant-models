"""openbb data, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Data in. One OpenBB session pulls what an options strategy reads, all on free providers with no key
and no account: the SPY option chain with implied vol and Greeks (Cboe), daily closes and the VIX
(yfinance), Treasury yields (Federal Reserve) and one company's fundamentals (yfinance). Last lines
turn it into a signal input: 30 day implied vol against 21 day realized vol.

    pip install openbb openbb-yfinance
    py -3 openbb_data.py
"""
from datetime import date, timedelta

import numpy as np
from openbb import obb

SYMBOL = "SPY"
since = (date.today() - timedelta(days=90)).isoformat()

# 1. option chain: every listed expiry and strike, with implied vol and Greeks
chain = obb.cboe.options.chains(SYMBOL).to_df()
spot = float(chain["underlying_price"].iloc[0])
expiry = chain.loc[(chain["dte"] - 30).abs().idxmin(), "expiration"]          # expiry closest to 30 days
month = chain[chain["expiration"] == expiry]
atm = month.loc[(month["strike"] - spot).abs().idxmin(), "strike"]
iv30 = month.loc[month["strike"] == atm, "implied_volatility"].mean()          # call and put at the money

# 2. realized vol over 21 trading days, annualized
close = obb.yfinance.equity.price.historical(SYMBOL, start_date=since).to_df()["close"]
rv21 = np.log(close).diff().tail(21).std() * np.sqrt(252)

# 3. macro: VIX and the 10 year Treasury yield
vix = obb.yfinance.index.price.historical("^VIX", start_date=since).to_df()["close"].iloc[-1]
ust10 = obb.federal_reserve.treasury_rates(start_date=since).to_df()["year_10"].iloc[-1]

# 4. fundamentals, for a single stock strategy
nvda = obb.yfinance.equity.fundamental.metrics("NVDA").to_df().iloc[0]

print(f"{SYMBOL} {spot:.2f}, {len(chain):,} contracts, expiry {expiry} "
      f"({int(month['dte'].iloc[0])} days), ATM strike {atm:g}")
print(f"implied vol 30d {iv30:.1%}, realized vol 21d {rv21:.1%}, ratio {iv30 / rv21:.2f}")
print(f"VIX {vix:.2f}, 10 year Treasury {ust10:.2%}")
print(f"NVDA forward P/E {nvda['forward_pe']:.1f}, operating margin {nvda['operating_margin']:.1%}")

# signal input: options rich against realized vol favour selling premium, cheap favour buying it
# (1.2 and 0.8 are placeholders, set them from your own backtest)
ratio = iv30 / rv21
print("IV/RV signal:", "sell premium" if ratio > 1.2 else "buy premium" if ratio < 0.8 else "no edge")
