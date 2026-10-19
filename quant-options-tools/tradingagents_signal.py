"""tradingagents signal, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Signal step. Runs the TradingAgents committee (4 analysts, a bull and bear debate, a trader, a risk
team, a portfolio manager) on one ticker and maps its 5 tier rating to an order side, in the
(side, reference_price) shape that route() in loop.py expects.

Not run for the write-up: it needs an LLM. Local through Ollama by default, free and no key; or
DeepSeek with DEEPSEEK_API_KEY set in the environment, never in code.

    git clone https://github.com/TauricResearch/TradingAgents.git && cd TradingAgents && pip install .
    ollama pull qwen3:8b
    py -3 tradingagents_signal.py NVDA
"""
import os
import sys
from datetime import date

import yfinance as yf
from tradingagents.default_config import DEFAULT_CONFIG
from tradingagents.graph.trading_graph import TradingAgentsGraph

# Buy, Overweight, Hold, Underweight, Sell; REVIEW (no readable rating) is not in the map, so no trade
SIDE = {"Buy": "BUY", "Overweight": "BUY", "Hold": None, "Underweight": "SELL", "Sell": "SELL"}


def tradingagents_signal(symbol, trade_date=None, provider=os.environ.get("TA_PROVIDER", "ollama")):
    config = DEFAULT_CONFIG.copy()
    config["max_debate_rounds"] = 1
    if provider == "ollama":                              # local model, free, through Ollama on port 11434
        config["llm_provider"] = "ollama"
        config["backend_url"] = "http://localhost:11434/v1"
        config["deep_think_llm"] = config["quick_think_llm"] = "qwen3:8b"
    else:                                                 # DeepSeek, about 6 cents a full run
        config["llm_provider"] = "deepseek"
        config["deep_think_llm"], config["quick_think_llm"] = "deepseek-v4-pro", "deepseek-v4-flash"
    ta = TradingAgentsGraph(debug=False, config=config)
    _, rating = ta.propagate(symbol, trade_date or date.today().isoformat())
    ref = float(yf.Ticker(symbol).history(period="5d")["Close"].iloc[-1])    # price the committee saw
    return SIDE.get(rating), ref


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    print(sym, tradingagents_signal(sym))                # ('BUY', last close), or (None, last close) on Hold
