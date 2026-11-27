# Quant models for trading

Five models a trading desk runs, each on real data: dealer gamma exposure (GEX) on the SPX chain, gamma
scalping with real paper account fills, Almgren-Chriss optimal execution on ADBE's intraday volume and
volatility, Avellaneda-Stoikov market making on a real SPY session, and LLM trading agents on Alpaca paper
accounts.

![Net dealer gamma by strike on the SPX chain](charts/gex_by_strike.png)

Full write-up, step by step with every chart: https://davidariasfinance.com/scripts/quant-models-for-trading/

Latest video: [Kronos AI Fine Tuned: Volatility Prediction With a Candlestick Model](https://youtu.be/248IxtRoiQg)

## Run

```bash
pip install -r ../requirements.txt
python model.py          # output.txt, results.json and charts/
```

No API key. Sections 1 to 3 read only the files in `data/` and run offline. Section 4 downloads one SPY
session (25 Nov 2026) from Yahoo Finance at run time, and section 5 reads the public Harness Arena results
from [Glassbench](https://github.com/davidalmeida90/glassbench/tree/main/arena), so both need an internet connection. Each section of `model.py` between
`# ==== page` and `# ==== end` is the code block shown on the write-up, where it reads the same files from
GitHub. `output.txt` is what the script prints.

Yahoo keeps 5 minute bars for about 60 days. Once 25 Nov 2026 is gone, section 4 says so, runs on a path
simulated from the shipped volatilities, and prints numbers that differ from the write-up.

## Data

Only derived tables are shipped. Raw market data behind them (the Cboe SPX chain, Alpaca SIP 5 minute bars)
is licensed and stays out of the repository.

| File | What it is | Derived from |
|---|---|---|
| `data/gex_summary.json` | spot, net dealer gamma, calls, puts, contract count, expiries, open interest | Cboe SPX chain at the close of 9 Sep 2026, 19,859 contracts |
| `data/gex_by_strike.csv` | net dealer gamma by strike, $bn per 1% move | same chain |
| `data/gex_by_expiry.csv` | net dealer gamma by days to expiry | same chain |
| `data/gex_profile.csv` | net dealer gamma with the whole book repriced at each SPX level | same chain |
| `data/adbe_5min_profile.csv` | share of daily volume and return vol of each 5 minute bucket | ADBE 5 minute bars, 12 Nov 2024 to 17 Nov 2026, 500 sessions |
| `data/adbe_sessions.json` | average daily volume, last close, the sessions used | same bars |
| `data/as_parameters.json` | share of bars reaching each distance from their open, session vol, vol by bucket | SPY 5 minute bars, 21 Oct to 17 Nov 2026, 20 sessions |
| `data/gamma_scalping_fills_2026-11-02.csv` | every fill of the gamma scalping run: straddle legs, MES hedges, commissions | Interactive Brokers paper account |
| `data/gamma_scalping_path_2026-11-02.csv` | the engine's log every minute: S&P 500, delta, hedge band | engine log, S&P 500 from Yahoo Finance |
| Yahoo Finance, at run time | SPY 5 minute bars of 25 Nov 2026 | downloaded by section 4 |
| Glassbench `arena/results/` | minute equity marks and reports of the two Harness Arena sessions | Alpaca paper accounts |

## What it does

| Section | Model | Output |
|---|---|---|
| 1 | Dealer gamma by strike, net gamma as spot moves, the gamma flip, call and put walls | `charts/gex_by_strike.png`, `charts/gex_profile.png` |
| 2 | Implied vol from the straddle fills (Black 76, forward from put call parity), theta, breakeven move, realized vol, P&L split | `charts/gamma_run.png`, `charts/gamma_pnl.png` |
| 3 | Almgren-Chriss with impact and vol by 5 minute bucket, impact from Almgren et al. (2005), TWAP, VWAP, the efficient frontier | `charts/ac_schedules.png`, `charts/ac_frontier.png` |
| 4 | Avellaneda-Stoikov reservation price and spread, fill intensity fitted to real bars, 1,000 fill draws on one real session | `charts/as_day.png`, `charts/as_pnl.png` |
| 5 | Two live sessions of five AI books, returns and the luck test against 10,000 random books | `charts/agents_equity.png`, `charts/agents_luck.png` |

## Results

| Model | Result |
|---|---|
| GEX, SPX close of 9 Sep 2026 | net dealer gamma -$40.7bn per 1% move (-$31.8bn expiring within a day), gamma flip 7,667 with spot at 7,637, call wall 7,800, put wall 7,500 |
| Gamma scalping, 2 Nov 2026 | +$899.79 on 1 SPX straddle and 4 MES trades; implied vol 15.03% to 15.56% worth +$886, everything else +$14; realized vol 10.9% |
| Almgren-Chriss, sell 369,562 ADBE shares (10% of daily volume) | TWAP 8.1 bp for 152.7 bp of risk, VWAP 6.7 for 143.7, lambda 3.2e-07 14.6 for 110.3, half sold by 10:00 |
| Avellaneda-Stoikov, SPY on 25 Nov 2026, simulated fills | inventory skew +$2,555 a session with sd $1,229, symmetric +$2,857 with sd $7,051; fills only on real touches -$656 |
| LLM agents, 26 and 27 Oct 2026 | TradingAgents +0.53% over two days, SPY +0.38%; prompted books between +0.15% and +0.42% |

## Assumptions

- **GEX sign.** Dealers are taken as long the calls and short the puts. Open interest is from the morning,
  gamma is Black-Scholes on calendar days with a flat 4% rate and a four hour floor on time to expiry.
- **Gamma scalping.** One afternoon. Implied vol comes from two fills a few minutes apart, and the vol part
  of the P&L is the exit repriced at the entry vol.
- **Almgren-Chriss.** Linear temporary impact, inversely proportional to each bucket's volume and matched
  to Almgren, Thum, Hauptmann and Li (2005): a one day VWAP at participation p costs 0.142 sigma p^0.6.
  Permanent impact costs the same for every schedule and is left out.
- **Avellaneda-Stoikov.** Fills are random draws with an intensity fitted to 20 earlier sessions, one lot
  of 100 shares at a time, no fees or rebates, on one session. Fills only on real touches, the last line, show what adverse
  selection costs.
- **Agents.** Two sessions on paper accounts, fills at the quote with no impact. Two days are far too few
  to judge a strategy.

## References

- Baltussen, Da, Lammers and Martens (2021), Hedging Demand and Market Intraday Momentum, Journal of Financial Economics
- Carr and Madan (1998), Towards a Theory of Volatility Trading
- Almgren and Chriss (2000), Optimal Execution of Portfolio Transactions, Journal of Risk
- Almgren, Thum, Hauptmann and Li (2005), Direct Estimation of Equity Market Impact, Risk
- Avellaneda and Stoikov (2008), High-Frequency Trading in a Limit Order Book, Quantitative Finance
- [TradingAgents](https://github.com/TauricResearch/TradingAgents), Tauric Research

## License

MIT, see [LICENSE](../LICENSE).
