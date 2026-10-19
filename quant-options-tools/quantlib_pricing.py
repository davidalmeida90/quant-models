"""quantlib pricing, from the write-up at
https://davidariasfinance.com/scripts/free-quant-options-tools/

Price step. Part 1 is QuantLib's own Examples/EquityOption ported to Python: one put, three exercise
styles, 20 of the example's 21 pricing methods (Black Vasicek has no Python binding), same inputs
and engine settings as the C++ file. Part 2 is the call a strategy makes: a market quote in, implied
vol and the Greeks out.

    pip install QuantLib
    py -3 quantlib_pricing.py
"""
import QuantLib as ql

# ---- part 1: the EquityOption example, same inputs as the C++ file ----
today, settle, maturity = ql.Date(15, ql.May, 1998), ql.Date(17, ql.May, 1998), ql.Date(17, ql.May, 1999)
ql.Settings.instance().evaluationDate = today
spot, strike, q, r, vol = 36.0, 40.0, 0.00, 0.06, 0.20
dc, cal = ql.Actual365Fixed(), ql.TARGET()

S = ql.QuoteHandle(ql.SimpleQuote(spot))
R = ql.YieldTermStructureHandle(ql.FlatForward(settle, r, dc))
Q = ql.YieldTermStructureHandle(ql.FlatForward(settle, q, dc))
V = ql.BlackVolTermStructureHandle(ql.BlackConstantVol(settle, cal, vol, dc))
bsm = ql.BlackScholesMertonProcess(S, Q, R, V)

payoff = ql.PlainVanillaPayoff(ql.Option.Put, strike)
options = {
    "European": ql.VanillaOption(payoff, ql.EuropeanExercise(maturity)),
    "Bermudan": ql.VanillaOption(payoff, ql.BermudanExercise([settle + ql.Period(3 * i, ql.Months) for i in range(1, 5)])),
    "American": ql.VanillaOption(payoff, ql.AmericanExercise(settle, maturity)),
}
heston = ql.HestonModel(ql.HestonProcess(R, Q, S, vol**2, 1.0, vol**2, 0.001, 0.0))
bates = ql.BatesModel(ql.BatesProcess(R, Q, S, vol**2, 1.0, vol**2, 0.001, 0.0, 1e-14, 1e-14, 1e-14))
qdfp = ql.QdFpAmericanEngine
steps, E, B, A = 801, ("European",), ("Bermudan",), ("American",)
ALL = E + B + A

methods = [   # (name, engine, which exercise styles it prices)
    ("Black-Scholes", ql.AnalyticEuropeanEngine(bsm), E),
    # Black Vasicek, method 2 of the C++ file, has no Python binding in QuantLib 1.44, so 20 of 21 here
    ("Heston semi-analytic", ql.AnalyticHestonEngine(heston), E),
    ("Bates semi-analytic", ql.BatesEngine(bates), E),
    ("Barone-Adesi/Whaley", ql.BaroneAdesiWhaleyApproximationEngine(bsm), A),
    ("Bjerksund/Stensland", ql.BjerksundStenslandApproximationEngine(bsm), A),
    ("QD+ fixed-point (fast)", qdfp(bsm, qdfp.fastScheme()), A),
    ("QD+ fixed-point (accurate)", qdfp(bsm, qdfp.accurateScheme()), A),
    ("QD+ fixed-point (high precision)", qdfp(bsm, qdfp.highPrecisionScheme()), A),
    ("Integral", ql.IntegralEngine(bsm), E),
    ("Finite differences", ql.FdBlackScholesVanillaEngine(bsm, steps, steps - 1), ALL),
] + [(name, ql.BinomialVanillaEngine(bsm, tree, steps), ALL) for name, tree in [
    ("Binomial Jarrow-Rudd", "jr"), ("Binomial Cox-Ross-Rubinstein", "crr"), ("Additive equiprobabilities", "eqp"),
    ("Binomial Trigeorgis", "trigeorgis"), ("Binomial Tian", "tian"), ("Binomial Leisen-Reimer", "lr"),
    ("Binomial Joshi", "joshi4")]] + [
    ("MC (crude)", ql.MCEuropeanEngine(bsm, "pseudorandom", timeSteps=1, requiredTolerance=0.02, seed=42), E),
    ("QMC (Sobol)", ql.MCEuropeanEngine(bsm, "lowdiscrepancy", timeSteps=1, requiredSamples=32768), E),
    ("MC (Longstaff Schwartz)", ql.MCAmericanEngine(bsm, "pseudorandom", timeSteps=100, antitheticVariate=True,
                                                    nCalibrationSamples=4096, requiredTolerance=0.02, seed=42), A),
]

print(f"Put, spot {spot:g}, strike {strike:g}, rate {r:.0%}, vol {vol:.0%}, 1 year\n")
print(f"{'Method':<34}{'European':>10}{'Bermudan':>10}{'American':>10}")
for name, engine, styles in methods:
    cells = []
    for style, opt in options.items():
        if style in styles:
            opt.setPricingEngine(engine)
            cells.append(f"{opt.NPV():10.6f}")
        else:
            cells.append(f"{'N/A':>10}")
    print(f"{name:<34}" + "".join(cells))
print(f"\n{len(methods)} methods")


# ---- part 2: what a strategy calls, a market quote in, implied vol and Greeks out ----
def quote_to_greeks(price, spot, strike, days, rate, div=0.0, right=ql.Option.Put):
    """Implied vol from a quoted European price, then delta, gamma, vega at that vol."""
    expiry = today + ql.Period(days, ql.Days)
    vol_q = ql.SimpleQuote(0.20)
    proc = ql.BlackScholesMertonProcess(
        ql.QuoteHandle(ql.SimpleQuote(spot)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, div, dc)),
        ql.YieldTermStructureHandle(ql.FlatForward(today, rate, dc)),
        ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, cal, ql.QuoteHandle(vol_q), dc)))
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(right, strike), ql.EuropeanExercise(expiry))
    opt.setPricingEngine(ql.AnalyticEuropeanEngine(proc))
    vol_q.setValue(opt.impliedVolatility(price, proc))
    return {"iv": vol_q.value(), "delta": opt.delta(), "gamma": opt.gamma(), "vega": opt.vega() / 100}


print("\nquote 4.00 on the same put:", {k: round(v, 4) for k, v in quote_to_greeks(4.00, 36, 40, 365, 0.06).items()})
