"""Black-Scholes(-Merton) European option pricer with Greeks.

Inputs: S spot price, K strike, T years to expiry, r risk-free rate (continuous, e.g. 0.0375), sigma annual
volatility (e.g. 0.25), q dividend yield (continuous). Prices are per share, in the same currency as S.
"""
from math import erf, exp, log, pi, sqrt


def _N(x):
    return 0.5 * (1 + erf(x / sqrt(2)))


def _n(x):
    return exp(-0.5 * x * x) / sqrt(2 * pi)


def black_scholes(S, K, T, r, sigma, q=0.0, kind="call"):
    """Returns dict: price, delta, gamma, vega (per 1 vol point), theta (per day), rho (per 1% rate)."""
    if T <= 0 or sigma <= 0:
        intrinsic = max(S - K, 0.0) if kind == "call" else max(K - S, 0.0)
        return {"price": intrinsic, "delta": float(intrinsic > 0) * (1 if kind == "call" else -1),
                "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
    d1 = (log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    dq, dr = exp(-q * T), exp(-r * T)
    gamma = dq * _n(d1) / (S * sigma * sqrt(T))
    vega = S * dq * _n(d1) * sqrt(T) / 100
    if kind == "call":
        price = S * dq * _N(d1) - K * dr * _N(d2)
        delta = dq * _N(d1)
        theta = (-S * dq * _n(d1) * sigma / (2 * sqrt(T)) - r * K * dr * _N(d2) + q * S * dq * _N(d1)) / 365
        rho = K * T * dr * _N(d2) / 100
    else:
        price = K * dr * _N(-d2) - S * dq * _N(-d1)
        delta = -dq * _N(-d1)
        theta = (-S * dq * _n(d1) * sigma / (2 * sqrt(T)) + r * K * dr * _N(-d2) - q * S * dq * _N(-d1)) / 365
        rho = -K * T * dr * _N(-d2) / 100
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


if __name__ == "__main__":
    c = black_scholes(100, 100, 1, 0.05, 0.2, kind="call")
    p = black_scholes(100, 100, 1, 0.05, 0.2, kind="put")
    assert abs(c["price"] - 10.4506) < 1e-3, c                     # textbook value (Hull)
    assert abs(c["price"] - p["price"] - (100 - 100 * exp(-0.05))) < 1e-9   # put-call parity
    print("ok", round(c["price"], 4), round(p["price"], 4))
