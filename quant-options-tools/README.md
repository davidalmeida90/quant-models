# Quant and Options Tools: 5 Free Tools Wired Into a Strategy

Runnable code behind the write-up on integrating 5 free tools for quant and options trading with a trading strategy: OpenBB for the data, a TradingView MCP server for the screen, QuantLib for the price, TradingAgents for a second opinion, vectorbt for the backtest, and an Interactive Brokers paper engine for the order. One small script per tool, plus `loop.py`, which joins them.

![Sharpe ratio of 4,851 moving average settings on SPY, 2010 to 2019, from vectorbt_sweep.py](charts/vectorbt_sharpe_heatmap.png)

## Tools

| Step | Tool | File here | Account or key | Upstream |
|---|---|---|---|---|
| Data in | OpenBB | [openbb_data.py](openbb_data.py) | none: Cboe, yfinance and Federal Reserve providers | [OpenBB-finance/OpenBB](https://github.com/OpenBB-finance/OpenBB) |
| Screen | TradingView MCP | [tradingview_mcp_client.py](tradingview_mcp_client.py) | none | [atilaahmettaner/tradingview-mcp](https://github.com/atilaahmettaner/tradingview-mcp) |
| Price | QuantLib | [quantlib_pricing.py](quantlib_pricing.py) | none | [lballabio/QuantLib](https://github.com/lballabio/QuantLib) |
| Signal | TradingAgents | [tradingagents_signal.py](tradingagents_signal.py) | an LLM: local through Ollama, or a DeepSeek key | [TauricResearch/TradingAgents](https://github.com/TauricResearch/TradingAgents) |
| Backtest | vectorbt | [vectorbt_sweep.py](vectorbt_sweep.py) | none | [polakowo/vectorbt](https://github.com/polakowo/vectorbt) |
| Order | Interactive Brokers paper API | [ibkr_engine.py](ibkr_engine.py) | TWS or IB Gateway logged into a paper account | [ib-api-reloaded/ib_async](https://github.com/ib-api-reloaded/ib_async) |
| Loop | all of the above | [loop.py](loop.py) | none in dry mode | routing skeleton from [trading-integration/route.py](../trading-integration/route.py) |

## Run

```bash
pip install -r requirements.txt

py -3 openbb_data.py                 # SPY chain, 30 day IV against realized vol, VIX, 10 year yield, NVDA metrics
py -3 tradingview_mcp_client.py      # starts the MCP server through uvx, screens 6 Nasdaq names
py -3 quantlib_pricing.py            # QuantLib's EquityOption example with 20 methods, then quote to IV and Greeks
py -3 tradingagents_signal.py NVDA   # needs Ollama with qwen3:8b, or TA_PROVIDER=deepseek and DEEPSEEK_API_KEY
py -3 vectorbt_sweep.py              # 4,851 backtests, out of sample check, heatmap in charts/
py -3 ibkr_engine.py                 # 1 SPY share at market on TWS paper, port 7497
py -3 ibkr_engine.py --put 2.50      # 1 SPY put, about 30 days, 5% below spot, limit 2.50
py -3 loop.py                        # data, signal, backtest, route, fill; dry run by default
py -3 loop.py --broker ibkr          # same loop, real paper order through ibkr_engine.py
```

TradingAgents is a git install, so it is not in requirements.txt:

```bash
git clone https://github.com/TauricResearch/TradingAgents.git
cd TradingAgents && pip install .
ollama pull qwen3:8b                 # local model, no key
```

Keys only through environment variables, never in a file. Nothing else here needs one.

## What the scripts printed, 19 October 2026

`openbb_data.py`

```
SPY 767.35, 12,730 contracts, expiry 2026-11-20 (32 days), ATM strike 767
implied vol 30d 14.1%, realized vol 21d 10.2%, ratio 1.38
VIX 18.65, 10 year Treasury 5.10%
NVDA forward P/E 13.5, operating margin 66.2%
IV/RV signal: sell premium
```

`quantlib_pricing.py` (a selection of the 20 rows; same inputs and engine settings as QuantLib's C++ example)

```
Barone-Adesi/Whaley                      N/A       N/A  4.459628
Bjerksund/Stensland                      N/A       N/A  4.453064
QD+ fixed-point (high precision)         N/A       N/A  4.486674
Finite differences                  3.844330  4.360765  4.486113
Binomial Cox-Ross-Rubinstein        3.843504  4.360861  4.486415
MC (Longstaff Schwartz)                  N/A       N/A  4.456935
quote 4.00 on the same put: {'iv': 0.2109, 'delta': -0.5436, 'gamma': 0.0522, 'vega': 0.1428}
```

`vectorbt_sweep.py`

```
4,851 backtests on 2,516 days in 2.2 s
in sample  2010-2019: best fast 43, slow 79, Sharpe 1.25, median of all 0.88, buy and hold 1.11
out of sample 2020-2026: pair 43/79 Sharpe 1.08, return 101%, max drawdown -21% | buy and hold Sharpe 0.96, return 158%, max drawdown -34%
```

`loop.py` (dry run)

```
backtest 2015-01-02 to 2026-10-16: Sharpe 0.64, return 104%, max drawdown -32%, 13 trades
rule on 2026-10-16: long (43/79 day MA)
order: {'t': '2026-10-19T11:31:34+00:00', 'broker': 'dry', 'symbol': 'SPY', 'side': 'BUY', 'qty': 10, 'signal_px': 763.25, 'fill_px': 763.25, 'slip_bps': 0.0}
```

`tradingview_mcp_client.py` started the server (37 tools), then TradingView's scanner returned `UPSTREAM_ERROR` on every analysis call for several minutes after a burst of test calls, so all 6 names were skipped. A single earlier call returned AAPL at 343.46, SMA200 292.46, RSI 62.1, Bollinger rating +2, which passes the filter.

`tradingagents_signal.py` and `ibkr_engine.py` were not run for the write-up: one needs an LLM, the other TWS logged into a paper account.

## Traps found while writing these

- **OpenBB 5 is organised by provider.** `pip install openbb` now gives `obb.cboe.options.chains`, `obb.federal_reserve.treasury_rates` and so on. Tutorials written for 4.x call `obb.derivatives.options.chains(provider=...)`, which needs the separate router extensions. yfinance is its own install, `openbb-yfinance`.
- **TradingView MCP through pip on Python 3.14.** Versions 0.8.x declare Python below 3.14, so pip falls back to 0.7.1, which imports `mcp.server.fastmcp`, a module mcp 2.x removed. uvx resolves 0.8.1 with mcp 1.x and works, which is why the script starts the server with uvx, as the server's README does.
- **TradingView throttles.** A burst of calls can return `UPSTREAM_ERROR` for a minute or more. Client pauses 2 seconds between symbols and skips a name that errors instead of stopping.
- **QuantLib's Python bindings have no Black Vasicek engine**, so the port prices 20 of the C++ example's 21 methods.
- **vectorbt compiles with numba on first use**, about 19 seconds here. Sweep warms up on a small slice first, so the timing it prints is the backtest.
- **IBKR fills come from executions.** `ibkr_engine.py` waits on executed quantity, refuses live ports and any account id that does not start with DU.

## Write-up

Full explanation, one section per tool, with the code and these results: [https://davidariasfinance.com/scripts/free-quant-options-tools/](https://davidariasfinance.com/scripts/free-quant-options-tools/)

## License

MIT, see [LICENSE](../LICENSE). Paper accounts only; nothing here is investment advice.
