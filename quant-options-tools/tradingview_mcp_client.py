"""tradingview mcp client, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Screen step. Starts the TradingView MCP server and calls its tools from Python, the same tools Claude
or Cursor call in a chat, then keeps the names that pass a trend filter. No TradingView account, no key.

    pip install mcp uv
    py -3 tradingview_mcp_client.py

uvx runs the server from PyPI in its own environment, which is how its README installs it. A plain
pip install of tradingview-mcp-server on Python 3.14 resolves the older 0.7.1, which breaks against
mcp 2.x; uvx resolves 0.8.1 with mcp 1.x (checked 19 October 2026).
"""
import asyncio
import json

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER = StdioServerParameters(command="uvx", args=["--from", "tradingview-mcp-server", "tradingview-mcp"])
WATCHLIST = ["AAPL", "MSFT", "NVDA", "AMZN", "META", "TSLA"]


async def call(tv, tool, **args):
    res = await tv.call_tool(tool, args)
    return [json.loads(c.text) for c in res.content]          # one JSON block per row


async def main():
    async with stdio_client(SERVER) as (read, write), ClientSession(read, write) as tv:
        await tv.initialize()
        print(len((await tv.list_tools()).tools), "tools on the server")
        keep = []
        for sym in WATCHLIST:
            await asyncio.sleep(2)                                    # TradingView throttles bursts of calls
            a = (await call(tv, "coin_analysis", symbol=sym, exchange="NASDAQ", timeframe="1D"))[0]
            if "error" in a:                                          # TradingView throttles, skip and move on
                err = a["error"]
                print(f"{sym:<5} skipped, {err.get('code', '') if isinstance(err, dict) else err}")
                continue
            close, sma200, rsi = a["price_data"]["close"], a["sma"]["sma200"], a["rsi"]["value"]
            bb = a["market_sentiment"]["overall_rating"]           # Bollinger position, -3 to +3
            ok = close > sma200 and rsi < 70 and bb >= 0              # uptrend, not overbought, upper half
            print(f"{sym:<5} close {close:>8.2f}  SMA200 {sma200:>8.2f}  RSI {rsi:5.1f}  BB {bb:+d}  "
                  f"{'keep' if ok else 'skip'}")
            keep.append(sym) if ok else None
        print("watchlist for the strategy:", keep)


asyncio.run(main())
