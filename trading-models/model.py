"""Quant models for trading, five of them on real data.

  1. GEX, dealer gamma exposure on the SPX chain: gamma by strike, the gamma flip, the walls
  2. Gamma scalping: a long SPX straddle hedged with MES futures, on real paper account fills
  3. Almgren-Chriss optimal execution on real SPY intraday volume and volatility
  4. Avellaneda-Stoikov market making on a real SPY path, fills drawn at random (a simulation)
  5. LLM trading agents: two live sessions on Alpaca paper accounts

Each section between "# ==== page" and "# ==== end" is the code block shown on
https://davidariasfinance.com/scripts/quant-models-for-trading/ (there it reads the same files
from GitHub). Run top to bottom:

    pip install -r ../requirements.txt
    python model.py            # numbers to the screen and output.txt, figures to charts/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = (HERE / "data").as_posix() + "/"
CHARTS = HERE / "charts"
CHARTS.mkdir(exist_ok=True)
RESULTS = {}


class Tee:
    """Print to the screen and to output.txt at once."""
    def __init__(self, path):
        self.f, self.out = open(path, "w", encoding="utf-8"), sys.stdout
    def write(self, s):
        self.f.write(s); self.out.write(s)
    def flush(self):
        self.f.flush(); self.out.flush()


sys.stdout = Tee(HERE / "output.txt")

# ---------------------------------------------------------------------------- chart style
INK, MUTED, GRID = "#191936", "#5b6472", "#e3e7ef"
DARK_BG, DARK_INK, DARK_MUTED, DARK_GRID = "#0d1117", "#e6ebf2", "#9aa4b2", "#262c36"
SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]


def figure(dark=False, size=(10.5, 5.6), **kw):
    rc = {"font.size": 11.5, "axes.titlesize": 14.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
          "axes.spines.top": False, "axes.spines.right": False}
    if dark:
        rc.update({"figure.facecolor": DARK_BG, "axes.facecolor": DARK_BG, "axes.edgecolor": DARK_GRID,
                   "axes.labelcolor": DARK_INK, "text.color": DARK_INK, "xtick.color": DARK_MUTED,
                   "ytick.color": DARK_MUTED, "grid.color": DARK_GRID, "legend.facecolor": DARK_BG,
                   "legend.edgecolor": DARK_BG})
    else:
        rc.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": "#c9d0dc",
                   "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                   "grid.color": GRID, "legend.edgecolor": "white"})
    plt.rcdefaults()
    plt.rcParams.update(rc)                     # charts are drawn one at a time, so the style stays set
    fig, ax = plt.subplots(figsize=size, dpi=130, **kw)
    for a in np.atleast_1d(ax):
        a.grid(True, lw=0.8)
        a.set_axisbelow(True)
    return fig, ax


def save(fig, name):
    fig.tight_layout()
    fig.savefig(CHARTS / f"{name}.png", facecolor=fig.get_facecolor())
    plt.close(fig)


# ============================================================================ 1. GEX
print("=" * 78 + "\n1. GEX, dealer gamma exposure\n" + "=" * 78)
# ==== page gex
import numpy as np, pandas as pd
from scipy.stats import norm


def dealer_gex(S, K, T, iv, oi, is_call, r=0.04):
    """Dollars of SPX dealers re-hedge per 1% move, if they are long the calls and short the puts.
    Summed over every contract of the SPX chain, it gives the tables read below."""
    T = np.maximum(T, 4 / (365 * 24))                    # four hour floor, for options expiring today
    d1 = (np.log(S / K) + (r + iv ** 2 / 2) * T) / (iv * np.sqrt(T))
    gamma = norm.pdf(d1) / (S * iv * np.sqrt(T))
    return np.where(is_call, 1, -1) * gamma * oi * 100 * S ** 2 * 0.01


# DATA
book = pd.read_json(DATA + "gex_summary.json", typ="series")              # SPX chain, close of 9 Sep 2026
by_strike = pd.read_csv(DATA + "gex_by_strike.csv", index_col="strike")    # $bn per 1% move at the close
by_expiry = pd.read_csv(DATA + "gex_by_expiry.csv", index_col="days_to_expiry")
profile = pd.read_csv(DATA + "gex_profile.csv")                            # net $bn if SPX sat at each level
spot, walls, net = book.spot, by_strike.net_bn, profile.net_bn.values

i = np.where(np.diff(np.sign(net)))[0][0]                                  # net gamma changes sign here
flip = profile.spx[i] - net[i] * (profile.spx[i + 1] - profile.spx[i]) / (net[i + 1] - net[i])

example = dealer_gex(spot, 7700, 30 / 365, 0.13, 10_000, True) / 1e9       # a made-up call, to show the formula
print(f"one 7,700 call, 30 days, 13% vol, 10,000 contracts open: {example:+.2f}bn per 1% move")
print(f"{book.contracts:,} contracts on {book.expiries} expiries, net dealer gamma {book.net_bn:+.1f}bn per 1% move")
print(f"calls {book.calls_bn:+.1f}bn, puts {book.puts_bn:+.1f}bn, expiring within a day {by_expiry.net_bn['0-1d']:+.1f}bn")
print(f"gamma flip {flip:,.0f}, spot {spot:,.0f}, {spot / flip - 1:+.1%} from it")
print(f"call wall {walls.idxmax():,.0f} ({walls.max():+.1f}bn), put wall {walls.idxmin():,.0f} ({walls.min():+.1f}bn)")
# ==== end

grid = profile.spx.values
RESULTS["gex"] = dict(contracts=int(book.contracts), net=book.net_bn, calls=book.calls_bn, puts=book.puts_bn,
                      flip=flip, spot=spot, call_wall=walls.idxmax(), call_wall_bn=walls.max(),
                      put_wall=walls.idxmin(), put_wall_bn=walls.min(), expiries=int(book.expiries),
                      oi=int(book.open_interest), by_expiry=by_expiry.net_bn.to_dict(), example=example,
                      gex_at_call_wall=float(np.interp(walls.idxmax(), grid, net)),
                      gex_at_put_wall=float(np.interp(walls.idxmin(), grid, net)),
                      max_level=float(grid[np.argmax(net)]), max_net=float(net.max()))
by_strike = walls                                                          # the charts use the net column

# chart 1a, dark: dealer gamma by strike
fig, ax = figure(dark=True)
win = (by_strike.index >= 7300) & (by_strike.index <= 8050)
net_k = by_strike[win]
ax.bar(net_k.index[net_k >= 0], net_k[net_k >= 0], width=4.2, color=SERIES_DARK[0], label="calls dominate")
ax.bar(net_k.index[net_k < 0], net_k[net_k < 0], width=4.2, color=SERIES_DARK[1], label="puts dominate")
ax.axhline(0, color=DARK_MUTED, lw=0.8)
ax.set_ylim(net_k.min() - 1.5, net_k.max() + 2.5)
for x, lab, col in ((spot, f"spot {spot:,.0f}", DARK_INK), (flip, f"flip {flip:,.0f}", "#f2c14e")):
    ax.axvline(x, color=col, lw=1.4, ls="--")
    right = x == max(spot, flip)                         # the higher of the two lines labels to its right
    ax.text(x, net_k.max() + 1.2, (" " + lab) if right else (lab + " "), color=col, fontsize=11,
            fontweight="bold", ha="left" if right else "right")
ax.annotate(f"call wall {by_strike.idxmax():,.0f}", (by_strike.idxmax(), by_strike.max()),
            xytext=(8, -2), textcoords="offset points", color=DARK_INK, fontsize=10.5)
ax.annotate(f"put wall {by_strike.idxmin():,.0f}", (by_strike.idxmin(), by_strike.min()),
            xytext=(-8, -4), textcoords="offset points", color=DARK_INK, fontsize=10.5, ha="right")
ax.set_title("Net dealer gamma by strike, SPX close of 9 Sep 2026")
ax.set_xlabel("strike")
ax.set_ylabel("$bn re-hedged per 1% move")
ax.legend(loc="upper left", frameon=False)
save(fig, "gex_by_strike")

# chart 1b, light: net gamma as spot moves, and the flip
w = (grid >= 7420) & (grid <= 8050)
gx, nx = grid[w], net[w]
fig, ax = figure()
ax.fill_between(gx, nx, 0, where=nx >= 0, color="#257de0", alpha=0.14, lw=0, interpolate=True)
ax.fill_between(gx, nx, 0, where=nx < 0, color="#f47230", alpha=0.16, lw=0, interpolate=True)
ax.plot(gx, nx, color=INK, lw=2)
ax.axhline(0, color=MUTED, lw=0.8)
ax.axvline(flip, color="#c2410c", lw=1.4, ls="--")
g_spot = float(np.interp(spot, grid, net))
ax.plot([spot], [g_spot], "o", ms=8, color=INK, mec="white", mew=2, zorder=5)
ax.annotate(f"spot {spot:,.0f}, {g_spot:+.0f}bn", (spot, g_spot), xytext=(-12, -4), textcoords="offset points",
            ha="right", va="top", color=INK, fontweight="bold")
ax.text(flip + 10, nx.max() * 0.85, f"gamma flip {flip:,.0f}", ha="left", color="#c2410c", fontweight="bold")
ax.text(0.97, 0.62, "dealers long gamma:\nthey sell rallies, buy dips", transform=ax.transAxes, ha="right",
        color="#1d4ed8", fontsize=10.5)
ax.text(0.03, 0.10, "dealers short gamma:\nthey sell dips, buy rallies", transform=ax.transAxes,
        color="#c2410c", fontsize=10.5)
ax.set_xlim(gx[0], gx[-1])
ax.set_title("Net dealer gamma if SPX moved, same chain")
ax.set_xlabel("SPX level")
ax.set_ylabel("$bn re-hedged per 1% move")
save(fig, "gex_profile")

# ============================================================================ 2. Gamma scalping
print("\n" + "=" * 78 + "\n2. Gamma scalping, 2 Nov 2026, paper account fills\n" + "=" * 78)
# ==== page gamma
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq

# DATA
fills = pd.read_csv(DATA + "gamma_scalping_fills_2026-11-02.csv", parse_dates=["time_et"])
path = pd.read_csv(DATA + "gamma_scalping_path_2026-11-02.csv")      # SPX every minute of the run
K, expiry, r = 7615, pd.Timestamp("2026-11-30 16:00"), 0.037


def black(F, T, vol):
    """Black 76 straddle on the forward: call plus put, same strike."""
    d1 = (np.log(F / K) + vol ** 2 * T / 2) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    return np.exp(-r * T) * (F * norm.cdf(d1) - K * norm.cdf(d2) + K * norm.cdf(-d2) - F * norm.cdf(-d1))


def implied(call, put, when):
    T = (expiry - when).total_seconds() / (365 * 86400)
    F = K + (call - put) * np.exp(r * T)                                # put call parity gives the forward
    return F, T, brentq(lambda v: black(F, T, v) - call - put, 0.01, 1.0)


leg = lambda inst, kind: fills[(fills.instrument == inst) & (fills.kind == kind)].iloc[0]
c0, p0, c1, p1 = leg("call", "entry"), leg("put", "entry"), leg("call", "exit"), leg("put", "exit")
F0, T0, iv0 = implied(c0.price, p0.price, c0.time_et)
F1, T1, iv1 = implied(c1.price, p1.price, p1.time_et)

d1 = (np.log(F0 / K) + iv0 ** 2 * T0 / 2) / (iv0 * np.sqrt(T0))
gamma = 2 * np.exp(-r * T0) * norm.pdf(d1) / (F0 * iv0 * np.sqrt(T0))   # straddle gamma per SPX point
theta = 0.5 * gamma * F0 ** 2 * iv0 ** 2 / 252 * 100                    # dollars lost per trading day
breakeven = iv0 * c0.spx / np.sqrt(252)                                 # daily move that pays it back
realized = np.diff(np.log(path.spx)).std() * np.sqrt(252 * 390)         # 1 minute returns

straddle = (c1.price + p1.price - c0.price - p0.price) * 100            # SPX multiplier 100
mes = fills[fills.instrument == "MES"]
hedges = (np.where(mes.side == "SELL", 1, -1) * mes.price).sum() * 5    # MES multiplier 5
fees = fills.commission.sum()
vol_part = (black(F1, T1, iv1) - black(F1, T1, iv0)) * 100              # exit, repriced at the entry vol

print(f"bought the {K} straddle for {c0.price + p0.price:.2f} points, implied vol {iv0:.1%}")
print(f"theta {-theta:,.0f} dollars a trading day, breakeven move {breakeven:.0f} points "
      f"({breakeven / c0.spx:.2%}), realized vol over the run {realized:.1%}")
print(f"straddle {straddle:+,.2f}, MES hedges {hedges:+,.2f}, commissions {-fees:+,.2f}, "
      f"total {straddle + hedges - fees:+,.2f} dollars")
print(f"implied vol {iv0:.2%} to {iv1:.2%}: worth {vol_part:+,.0f}, "
      f"everything else {straddle + hedges - fees - vol_part:+,.0f} dollars")
# ==== end

RESULTS["gamma"] = dict(cost=c0.price + p0.price, iv0=iv0, iv1=iv1, theta=theta, breakeven=breakeven,
                        breakeven_pct=breakeven / c0.spx, realized=realized, straddle=straddle, hedges=hedges,
                        fees=fees, total=straddle + hedges - fees, vol_part=vol_part,
                        rest=straddle + hedges - fees - vol_part, spx0=c0.spx, spx1=p1.spx,
                        call0=c0.price, put0=p0.price, call1=c1.price, put1=p1.price,
                        call_pnl=(c1.price - c0.price) * 100, put_pnl=(p1.price - p0.price) * 100,
                        hedge_trades=len(mes), fall=c0.spx - path.spx.min(), low=path.spx.min())

# chart 2a, light: the afternoon, the band and the hedges
t = pd.to_datetime("2026-11-02 " + path.time_et)
fig, ax = figure(size=(10.5, 5.4))
ax.fill_between(t, path.band_low, path.band_high, step="post", color="#257de0", alpha=0.10, lw=0,
                label="hedge band, net delta within 1 MES")
ax.step(t, path.band_low, where="post", color="#257de0", lw=0.8, alpha=0.6)
ax.step(t, path.band_high, where="post", color="#257de0", lw=0.8, alpha=0.6)
ax.plot(t, path.spx, color=INK, lw=1.8, label="S&P 500, every minute")
for n_, (_, f) in enumerate(mes.iterrows()):
    col = "#c2410c" if f.side == "SELL" else "#0f766e"
    lab = ("sell 1 MES, first hedge", "buy 1 MES", "buy 1 MES", "sell 1 MES, exit")[n_]
    ax.plot([f.time_et], [f.spx], "o", ms=9, color=col, mec="white", mew=2, zorder=5)
    ax.annotate(lab, (f.time_et, f.spx), xytext=((8, 10), (-10, -6), (-10, -6), (-10, 12))[n_],
                textcoords="offset points", ha=("left", "right", "right", "right")[n_], color=col,
                fontsize=10.5, fontweight="bold")
ax.set_title("Three hedges and an exit in one afternoon")
ax.set_ylabel("S&P 500")
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
ax.set_xlabel("2 Nov 2026, New York time")
ax.legend(loc="upper right", frameon=False)
save(fig, "gamma_run")

# chart 2b, dark: where the dollars came from
steps = [(f"implied vol\n{iv0:.1%} to {iv1:.1%}", vol_part), ("straddle, the rest\n(gamma, theta, delta)",
                                                                  straddle - vol_part),
         ("MES hedges", hedges), ("commissions", -fees)]
fig, ax = figure(dark=True, size=(10.5, 5.4))
base = 0.0
for i, (lab, v) in enumerate(steps):
    ax.bar(i, abs(v), bottom=min(base, base + v), width=0.58,
           color=SERIES_DARK[2] if v >= 0 else SERIES_DARK[1])
    ax.text(i, base + v + (25 if v >= 0 else -25), f"{v:+,.0f}", ha="center", va="bottom" if v >= 0 else "top",
            color=DARK_INK, fontweight="bold")
    base += v
ax.bar(len(steps), base, width=0.58, color=SERIES_DARK[0])
ax.text(len(steps), base + 25, f"{base:+,.0f}", ha="center", color=DARK_INK, fontweight="bold")
ax.axhline(0, color=DARK_MUTED, lw=0.8)
ax.set_xticks(range(len(steps) + 1), [s[0] for s in steps] + ["total"])
cum = np.cumsum([v for _, v in steps])
ax.set_ylim(min(0, cum.min()) - 120, cum.max() + 140)
ax.set_title("Where the $900 came from")
ax.set_ylabel("dollars")
save(fig, "gamma_pnl")

# ============================================================================ 3. Almgren-Chriss
print("\n" + "=" * 78 + "\n3. Almgren-Chriss optimal execution\n" + "=" * 78)
# ==== page ac
import numpy as np, pandas as pd

# DATA
prof = pd.read_csv(DATA + "adbe_5min_profile.csv")      # 78 buckets, ADBE averaged over 500 sessions
adbe = pd.read_json(DATA + "adbe_sessions.json", typ="series")

ADV, S0, N = adbe.average_daily_volume, adbe.last_close, len(prof)
V = prof.volume_share.values * ADV                      # shares per 5 minute bucket, the U shape
vol = prof.return_vol.values                            # return vol of each bucket
sigma_day = np.sqrt((vol ** 2).sum())                   # vol of one session

p = 0.10                                                # sell 10% of a day's volume
X = p * ADV
Y = 0.142 * p ** -0.4                                   # Almgren et al. (2005): VWAP costs 0.142 sigma p^0.6
eta = Y * sigma_day * S0 / V                            # temporary impact, $ per share per share in each bucket
s2 = (vol * S0) ** 2                                    # price variance of each bucket, $^2


def schedule(lam):
    """Shares held at the start of each bucket that minimise E[cost] + lam * Var[cost]."""
    A = np.diag(eta[:-1] + eta[1:] + lam * s2[1:]) - np.diag(eta[1:-1], 1) - np.diag(eta[1:-1], -1)
    b = np.zeros(N - 1)
    b[0] = eta[0] * X
    return np.r_[X, np.linalg.solve(A, b), 0.0]


def cost_bp(x):
    """Expected impact cost and its standard deviation, in basis points of the order."""
    n = -np.diff(x)
    return 1e4 * (eta * n ** 2).sum() / (X * S0), 1e4 * np.sqrt((s2 * x[:-1] ** 2).sum()) / (X * S0)


def half(x):
    """Clock time when half the order is sold."""
    m = 9 * 60 + 30 + 5 * int(np.argmax(x <= X / 2))
    return f"{m // 60}:{m % 60:02d}"


lams = np.geomspace(1e-9, 3e-5, 60)
lam = lams[np.argmin([abs(cost_bp(schedule(l))[1] - 110) for l in lams])]   # a risk of about 110 bp

print(f"ADBE {S0:.2f}, {ADV / 1e6:.2f}M shares a day, session vol {sigma_day:.2%}; first 30 minutes "
      f"{prof.volume_share[:6].sum():.1%} of the volume, last 30 minutes {prof.volume_share[-6:].sum():.1%}")
print(f"order: sell {X:,.0f} shares, {X * S0 / 1e6:.1f}M dollars; risk aversion {lam:.2e}")
for name, x in (("TWAP", np.linspace(X, 0, N + 1)), ("VWAP", schedule(0.0)), ("Almgren-Chriss", schedule(lam))):
    e, r = cost_bp(x)
    print(f"{name:15s} expected cost {e:5.1f} bp, risk {r:6.1f} bp, half sold by {half(x)}")
# ==== end

ac_rows = {}
for name, x in (("TWAP", np.linspace(X, 0, N + 1)), ("VWAP", schedule(0.0)), ("AC", schedule(lam))):
    e, r = cost_bp(x)
    ac_rows[name] = dict(cost=e, risk=r, half=half(x))
RESULTS["ac"] = dict(S0=S0, ADV=ADV, sigma_day=sigma_day, X=X, notional=X * S0, lam=lam, Y=Y,
                     open_share=prof.volume_share[:6].sum(), close_share=prof.volume_share[-6:].sum(),
                     rows=ac_rows, ndays=int(adbe.sessions),
                     days=f"{pd.Timestamp(adbe.first_session):%d %b %Y} to {pd.Timestamp(adbe.last_session):%d %b %Y}")

# chart 3a, dark: shares left through the day, with the volume profile underneath
slots = pd.DatetimeIndex(pd.to_datetime("2026-11-17 " + prof.slot))
tt = np.r_[slots, slots[-1] + pd.Timedelta(minutes=5)]
fig, (ax, bx) = figure(dark=True, size=(10.5, 6.4), nrows=2, sharex=True, gridspec_kw={"height_ratios": [3, 1.2]})
for (name, x), col in zip((("TWAP", np.linspace(X, 0, N + 1)), ("VWAP, no risk aversion", schedule(0.0)),
                           ("Almgren-Chriss, risk averse", schedule(lam))), SERIES_DARK):
    ax.plot(tt, 100 * x / X, color=col, lw=2.2, label=name)
ax.set_ylabel("% of the order left")
ax.set_title(f"Selling {X:,.0f} ADBE shares, 10% of a day's volume")
ax.legend(frameon=False, loc="upper right")
bx.bar(slots + pd.Timedelta(minutes=2.5), 100 * V / ADV, width=0.0028, color=DARK_MUTED)
bx.set_ylabel("% of volume")
bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
bx.set_xlabel(f"New York time, average 5 minute bar over {int(adbe.sessions)} sessions")
save(fig, "ac_schedules")

# chart 3b, light: the frontier
front = np.array([cost_bp(schedule(l)) for l in np.r_[0, lams]])
fig, ax = figure()
ax.plot(front[:, 1], front[:, 0], color=INK, lw=2, label="Almgren-Chriss frontier")
for (name, row), col, off, ha in zip(ac_rows.items(), ("#c2410c", "#1d4ed8", "#0f766e"),
                                     ((0, 12), (-12, -18), (10, 6)), ("center", "right", "left")):
    ax.plot(row["risk"], row["cost"], "o", ms=9, color=col, mec="white", mew=2, zorder=5)
    lab = {"TWAP": "TWAP", "VWAP": "VWAP, \u03bb = 0", "AC": f"\u03bb = {lam:.1e}, the schedule above"}[name]
    ax.annotate(lab, (row["risk"], row["cost"]), xytext=off, textcoords="offset points", color=col,
                fontweight="bold", ha=ha)
ax.set_xlabel("risk: standard deviation of the cost, bp")
ax.set_ylabel("expected impact cost, bp")
ax.set_title("Paying impact to cut risk, the efficient frontier")
ax.set_xlim(front[:, 1].min() - 8, ac_rows["TWAP"]["risk"] * 1.08)
ax.set_ylim(0, 60)
save(fig, "ac_frontier")

# ============================================================================ 4. Avellaneda-Stoikov
print("\n" + "=" * 78 + "\n4. Avellaneda-Stoikov market making, simulated fills\n" + "=" * 78)
# ==== page as
import numpy as np, pandas as pd

# DATA
par = pd.read_json(DATA + "as_parameters.json", typ="series")      # measured on 20 SPY sessions to 17 Nov 2026

# fill intensity A * exp(-k * delta) per 5 minute bar, fitted to how often those bars reached each distance
delta, reach = np.array(par.delta_dollars), np.array(par.reach)
slope, icpt = np.polyfit(delta, np.log(-np.log(1 - reach)), 1)
k, A, sigma = -slope, np.exp(icpt), par.session_vol
gamma = 0.01                                            # risk aversion, inventory counted in lots of 100 shares

SESSION = "2026-11-25"                                  # one fixed session, after the 20 that set the inputs
try:                                                    # Yahoo Finance keeps 5 minute bars for about 60 days
    import yfinance as yf
    g = yf.download("SPY", start=SESSION, end="2026-11-26", interval="5m", auto_adjust=False, progress=False)
    g = g.droplevel(1, axis=1) if g.columns.nlevels > 1 else g
    g = g[["Open", "High", "Low", "Close"]].set_axis(["open", "high", "low", "close"], axis=1)
    assert len(g) == 78
    path = f"real SPY path, Yahoo Finance 5 minute bars, {SESSION}"
except Exception:                                       # fallback: a path simulated from the shipped vol profile
    z = np.array(par.bucket_vol)[:, None] / np.sqrt(5) * np.random.default_rng(1).standard_normal((78, 5))
    minute = (700 * np.exp(np.cumsum(z.ravel()))).reshape(78, 5)
    op = np.r_[700.0, minute[:-1, -1]]
    g = pd.DataFrame({"open": op, "high": np.maximum(op, minute.max(1)), "low": np.minimum(op, minute.min(1)),
                      "close": minute[:, -1]})
    path = "SIMULATED path from the shipped vol profile (the download was unavailable)"
g.index = pd.date_range(SESSION + " 09:30", periods=78, freq="5min")


def session(g, u=None, skew=True):
    """One session of quotes. u: uniform draws for random fills (the simulation);
    u=None fills only when the bar's high or low reached the quote."""
    s2 = (sigma * g.open.iloc[0]) ** 2                  # dollar variance of a session
    q, cash, inv = 0, 0.0, []
    for i, (o, hi, lo) in enumerate(zip(g.open, g.high, g.low)):
        tau = 1 - i / len(g)                            # share of the session left
        spread = gamma * s2 * tau + 2 / gamma * np.log(1 + gamma / k)
        res = o - q * gamma * s2 * tau if skew else o   # reservation price
        bid, ask = res - spread / 2, res + spread / 2
        if (lo <= bid) if u is None else u[i, 0] < 1 - np.exp(-A * np.exp(-k * (o - bid))):
            q, cash = q + 1, cash - bid
        if (hi >= ask) if u is None else u[i, 1] < 1 - np.exp(-A * np.exp(-k * (ask - o))):
            q, cash = q - 1, cash + ask
        inv.append(q)
    return 100 * (cash + q * g.close.iloc[-1]), np.abs(inv).mean()


rng = np.random.default_rng(7)
runs = []
for _ in range(1000):                                   # 1,000 random fill sequences on the same path
    u = rng.random((len(g), 2))
    runs += [("inventory skew", *session(g, u, True)), ("symmetric", *session(g, u, False))]
runs.append(("skew, touch fills", *session(g)))
res = pd.DataFrame(runs, columns=["quotes", "pnl", "abs_inventory"])

s2 = (sigma * g.open.iloc[0]) ** 2
print(path)
print(f"{'SPY' if path.startswith('real') else 'simulated'} {g.open.iloc[0]:.2f} at the open, {g.close.iloc[-1]:.2f} at the close, "
      f"{g.close.iloc[-1] / g.open.iloc[0] - 1:+.2%}")
print(f"k {k:.2f} per dollar, A {A:.2f} per bar, session vol {sigma:.2%}")
print(f"spread at the open {gamma * s2 + 2 / gamma * np.log(1 + gamma / k):.2f}, at the close "
      f"{2 / gamma * np.log(1 + gamma / k):.2f}, skew per lot held at the open {gamma * s2:.2f} dollars")
print(res.groupby("quotes").agg(mean_pnl=("pnl", "mean"), sd_pnl=("pnl", "std"),
                                avg_abs_lots=("abs_inventory", "mean")).round(2).to_string())
# ==== end

summ = res.groupby("quotes").agg(mean_pnl=("pnl", "mean"), sd_pnl=("pnl", "std"), lots=("abs_inventory", "mean"))
RESULTS["as"] = dict(k=k, A=A, sigma=sigma, gamma=gamma, spread_open=gamma * s2 + 2 / gamma * np.log(1 + gamma / k),
                     spread_close=2 / gamma * np.log(1 + gamma / k), skew_open=gamma * s2,
                     reach_10c=float(reach[1]), reach_50c=float(reach[9]), day=f"{pd.Timestamp(SESSION):%d %b %Y}",
                     path=path, real_path=path.startswith("real"), open=float(g.open.iloc[0]),
                     close=float(g.close.iloc[-1]), low=float(g.low.min()), high=float(g.high.max()),
                     move=float(g.close.iloc[-1] / g.open.iloc[0] - 1),
                     table={q: row.to_dict() for q, row in summ.iterrows()}, nsims=1000)
g0 = g

# chart 4a, light: one day, quotes, fills and inventory
def session_path(g, u, skew=True):
    s2 = (sigma * g.open.iloc[0]) ** 2
    q, rows = 0, []
    for i, (o, hi, lo) in enumerate(zip(g.open, g.high, g.low)):
        tau = 1 - i / len(g)
        spread = gamma * s2 * tau + 2 / gamma * np.log(1 + gamma / k)
        res_ = o - q * gamma * s2 * tau if skew else o
        bid, ask = res_ - spread / 2, res_ + spread / 2
        b = u[i, 0] < 1 - np.exp(-A * np.exp(-k * (o - bid)))
        a = u[i, 1] < 1 - np.exp(-A * np.exp(-k * (ask - o)))
        q += int(b) - int(a)
        rows.append((o, res_, bid, ask, b, a, q))
    return pd.DataFrame(rows, columns=["mid", "res", "bid", "ask", "buy", "sell", "q"])


u0 = np.random.default_rng(11).random((len(g0), 2))
pa, ps = session_path(g0, u0, True), session_path(g0, u0, False)
tx = g0.index
fig, (ax, bx) = figure(size=(10.5, 6.6), nrows=2, sharex=True, gridspec_kw={"height_ratios": [2.3, 1]})
ax.plot(tx, pa.mid, color=INK, lw=1.6, label="SPY, open of each 5 minute bar" if RESULTS["as"]["real_path"] else "simulated path")
ax.plot(tx, pa.res, color="#7c3aed", lw=1.2, ls="--", label="reservation price")
ax.fill_between(tx, pa.bid, pa.ask, color="#257de0", alpha=0.13, lw=0, label="bid to ask quoted")
ax.plot(tx[pa.buy.values], pa.bid[pa.buy].values, "^", ms=7, color="#0f766e", label="bid filled, buy")
ax.plot(tx[pa.sell.values], pa.ask[pa.sell].values, "v", ms=7, color="#c2410c", label="ask filled, sell")
ax.set_title(f"Avellaneda-Stoikov quotes on SPY, {g0.index[0]:%d %b %Y}, simulated fills")
ax.set_ylabel("dollars")
ax.legend(frameon=False, loc="upper left", fontsize=9.8, ncol=2)
bx.step(tx, pa.q, where="post", color="#7c3aed", lw=1.8, label="with inventory skew")
bx.step(tx, ps.q, where="post", color=MUTED, lw=1.4, ls="--", label="symmetric quotes, same random draws")
bx.axhline(0, color=MUTED, lw=0.8)
bx.set_ylabel("lots held")
bx.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M"))
bx.legend(frameon=False, loc="lower left", fontsize=9.8)
save(fig, "as_day")

# chart 4b, dark: distribution of daily P&L
fig, ax = figure(dark=True)
sim = res[res.quotes != "skew, touch fills"]
binsx = np.linspace(sim.pnl.quantile(0.005), sim.pnl.quantile(0.995), 60)
for name, col in (("symmetric", SERIES_DARK[1]), ("inventory skew", SERIES_DARK[0])):
    ax.hist(res.pnl[res.quotes == name], bins=binsx, color=col, histtype="step", lw=2.2,
            label=f"{name}: mean {summ.loc[name, 'mean_pnl']:+,.0f}, sd {summ.loc[name, 'sd_pnl']:,.0f}")
ax.axvline(0, color=DARK_MUTED, lw=0.8)
ax.set_title(f"P&L of one SPY session, {g0.index[0]:%d %b %Y}, under 1,000 fill draws")
ax.set_xlabel("dollars per session")
ax.set_ylabel("simulated sessions")
ax.legend(frameon=False, loc="upper left")
save(fig, "as_pnl")

# ============================================================================ 5. Trading agents
print("\n" + "=" * 78 + "\n5. LLM trading agents, Harness Arena on Alpaca paper\n" + "=" * 78)
# ==== page agents
import json, urllib.request
import pandas as pd

RUNS = "https://raw.githubusercontent.com/davidalmeida90/glassbench/main/arena/results/"
names = {"B1": "dsh + DeepSeek", "B2": "dsh + Haiku", "B3": "Claude Code + DeepSeek",
         "B4": "Claude Code + Haiku", "B5": "TradingAgents, DeepSeek", "SPY": "SPY"}
table, marks = {}, {}
for run in ("live-1026", "live-1027"):
    m = pd.read_csv(RUNS + run + "/marks.csv", parse_dates=["ts_utc"])  # Alpaca equity, every minute
    eq = m.groupby("book").equity
    table[run] = 100 * (eq.last() / eq.first() - 1)
    luck = json.load(urllib.request.urlopen(RUNS + run + "/report.json"))["luck"]["books"]
    table[run + " luck"] = pd.Series({b: 100 * v["percentile"] for b, v in luck.items()})
    marks[run] = m

t = pd.DataFrame(table).rename(index=names)
t["two days"] = 100 * ((1 + t["live-1026"] / 100) * (1 + t["live-1027"] / 100) - 1)
print(t[["live-1026", "live-1027", "two days", "live-1026 luck", "live-1027 luck"]].round(2).to_string())
# ==== end

RESULTS["agents"] = {b: dict(d1=float(t.loc[b, "live-1026"]), d2=float(t.loc[b, "live-1027"]),
                             two=float(t.loc[b, "two days"]),
                             l1=None if pd.isna(t.loc[b, "live-1026 luck"]) else float(t.loc[b, "live-1026 luck"]),
                             l2=None if pd.isna(t.loc[b, "live-1027 luck"]) else float(t.loc[b, "live-1027 luck"]))
                     for b in t.index}

# chart 5a, dark: every minute of both sessions
fig, axes = figure(dark=True, size=(11, 5.6), ncols=2, sharey=True)
order = ["B1", "B2", "B3", "B4", "B5"]
for ax, (run, m), title in zip(axes, marks.items(), ("26 Oct, from 13:20, a falling afternoon",
                                                     "27 Oct, full session, a rally")):
    m = m.copy()
    m["t"] = m.ts_utc.dt.tz_convert("America/New_York")
    for b, col in zip(order, SERIES_DARK):
        s = m[m.book == b]
        ax.plot(s.t, 100 * (s.equity / s.equity.iloc[0] - 1), color=col, lw=1.6, label=names[b])
    s = m[m.book == "SPY"]
    ax.plot(s.t, 100 * (s.equity / s.equity.iloc[0] - 1), color=DARK_INK, lw=1.4, ls="--", label="SPY")
    ax.axhline(0, color=DARK_MUTED, lw=0.8)
    ax.set_title(title, fontsize=12.5)
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%H:%M", tz=m.t.dt.tz))
    ax.set_xlabel("New York time")
axes[0].set_ylabel("return since the first mark, %")
axes[1].legend(frameon=False, loc="lower right", fontsize=9.5)
save(fig, "agents_equity")

# chart 5b, light: luck test, each book against 10,000 random books with its footprint
fig, ax = figure(size=(10.5, 5.2))
rows = []
for run in ("live-1026", "live-1027"):
    rep = json.load(urllib.request.urlopen(RUNS + run + "/report.json"))["luck"]["books"]
    for b in order:
        rows.append((run, b, rep[b]["replayed_return"], rep[b]["random_p05"], rep[b]["random_median"],
                     rep[b]["random_p95"], rep[b]["percentile"]))
lk = pd.DataFrame(rows, columns=["run", "book", "ret", "p05", "p50", "p95", "pct"])
for j, (run, col) in enumerate((("live-1026", "#c2410c"), ("live-1027", "#1d4ed8"))):
    s = lk[lk.run == run].reset_index(drop=True)
    y = np.arange(len(s)) + (0.18 if j == 0 else -0.18)
    ax.hlines(y, 100 * s.p05, 100 * s.p95, color=col, alpha=0.35, lw=7)
    ax.plot(100 * s.ret, y, "o", ms=8, color=col, mec="white", mew=1.5,
            label={"live-1026": "26 Oct", "live-1027": "27 Oct"}[run])
    for yy, x, p in zip(y, 100 * s.ret, s.pct):
        ax.text(x + 0.04, yy, f"{100 * p:.0f}%", va="center", fontsize=9.5, color=col)
ax.set_yticks(range(len(order)), [names[b] for b in order])
ax.invert_yaxis()
ax.axvline(0, color=MUTED, lw=0.8)
ax.set_xlabel("return over the session, %  (bar: 5% to 95% of 10,000 random books with the same trades)")
ax.set_title("Skill or luck: each book against random books with its footprint")
ax.legend(frameon=False, loc="lower right")
save(fig, "agents_luck")

# ---------------------------------------------------------------------------- results
clean = json.loads(json.dumps(RESULTS, default=str), parse_constant=lambda c: None)   # NaN becomes null
(HERE / "results.json").write_text(json.dumps(clean, indent=1), encoding="utf-8")
print(f"\ncharts in {CHARTS.name}/, numbers in results.json")
