"""Markowitz mean-variance tools: efficient frontier, minimum-volatility and maximum-Sharpe portfolios.

Long-only, fully invested, each weight between LB and UB. Covariance uses Ledoit-Wolf shrinkage (more stable than
the raw sample covariance). Expected returns are past annualised mean returns: the textbook choice, and the
weak point of the method (past returns predict future returns badly, so max-Sharpe weights are unstable).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

LB, UB = 0.02, 0.25


def inputs(returns):
    """returns: DataFrame of daily returns (rows = days, columns = stocks). Returns (mu, cov), annualised."""
    R = returns.fillna(0.0)
    cov = LedoitWolf().fit(R.values).covariance_ * 252
    return R.mean().values * 252, cov


def _solve(f, n, extra=()):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra]
    res = minimize(f, np.full(n, 1 / n), method="SLSQP", bounds=[(LB, UB)] * n, constraints=cons,
                   options={"maxiter": 300})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_vol(mu, cov):
    return _solve(lambda w: w @ cov @ w, len(mu))


def max_sharpe(mu, cov, rf=0.0):
    return _solve(lambda w: -(w @ mu - rf) / np.sqrt(w @ cov @ w), len(mu))


def frontier(mu, cov, points=25):
    """Efficient frontier: lowest volatility for each target return between the min-vol and max-return portfolios."""
    w0 = min_vol(mu, cov)
    lo = float(w0 @ mu)
    hi = float(_solve(lambda w: -(w @ mu), len(mu)) @ mu)
    out = []
    for tgt in np.linspace(lo, hi, points):
        w = _solve(lambda w: w @ cov @ w, len(mu), ({"type": "eq", "fun": lambda w, t=tgt: w @ mu - t},))
        out.append((float(np.sqrt(w @ cov @ w)), float(w @ mu)))
    return out


def summary(returns, rf=0.0):
    """Everything the dashboard needs for a set of stocks."""
    names = list(returns.columns)
    mu, cov = inputs(returns)
    stats = lambda w: {"vol": float(np.sqrt(w @ cov @ w)), "ret": float(w @ mu),
                       "sharpe": float((w @ mu - rf) / np.sqrt(w @ cov @ w)),
                       "weights": {n: round(float(x), 4) for n, x in zip(names, w)}}
    eq = np.full(len(names), 1 / len(names))
    return {"frontier": frontier(mu, cov), "min_vol": stats(min_vol(mu, cov)),
            "max_sharpe": stats(max_sharpe(mu, cov, rf)), "equal": stats(eq),
            "stocks": [{"t": n, "vol": float(np.sqrt(cov[i, i])), "ret": float(mu[i])} for i, n in enumerate(names)],
            "rf": rf, "lookback_days": len(returns)}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    R = pd.DataFrame(rng.normal(0.0004, 0.015, (252, 6)), columns=list("ABCDEF"))
    s = summary(R, 0.0375)
    assert s["min_vol"]["vol"] <= s["equal"]["vol"] + 1e-9
    assert s["max_sharpe"]["sharpe"] >= s["equal"]["sharpe"] - 1e-9
    assert abs(sum(s["max_sharpe"]["weights"].values()) - 1) < 1e-6
    print("ok", round(s["min_vol"]["vol"], 4), round(s["max_sharpe"]["sharpe"], 3), len(s["frontier"]))
