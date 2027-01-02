"""Risk view of the current holdings, for the dashboard only: it never feeds into picks, sizes or trades.

* Correlation: how closely each pair of holdings has moved together, day by day, over the last year. Rank (Spearman)
  correlation, because one freak day (Vistry really fell 75% on 30 Nov 2026) would otherwise swamp a stock's whole year.
* Value at Risk (historical simulation): hold today's mix through each past day (and each 21-day stretch) of up to
  five years and read off the loss that was reached or passed 1 time in 20. No bell-curve assumption.
"""
import numpy as np
import pandas as pd

CORR_DAYS, VAR_DAYS, MONTH = 252, 1260, 21
MIN_DAYS = 60             # shared days needed before a pair's correlation means anything
MIN_COVER = 0.8           # a past day counts only if stocks worth 80% of today's portfolio had prices
TAIL = 0.05               # "1 time in 20"


def portfolio_returns(returns, weights):
    """Daily return of today's mix. Stocks too young to have a price on a past day are left out of that day."""
    w = pd.Series(weights, dtype=float).reindex(returns.columns)
    w = w / w.sum()
    cover = returns.notna().mul(w, axis=1).sum(axis=1)
    return (returns.mul(w, axis=1).sum(axis=1) / cover)[cover >= MIN_COVER]


def value_at_risk(daily):
    """1-in-20 loss over a day and over a month (overlapping 21-day stretches), as positive fractions."""
    month = (1 + daily).rolling(MONTH).apply(np.prod, raw=True).dropna() - 1
    out = {}
    for name, r in (("day", daily), ("month", month)):
        q = r.quantile(TAIL)
        out[name] = {"var": round(max(-float(q), 0.0), 5), "beyond": round(max(-float(r[r <= q].mean()), 0.0), 5),
                     "worst": round(float(r.min()), 5), "worst_end": r.idxmin().strftime("%Y-%m-%d")}
    return out


def alike_order(corr):
    """Order stocks so that ones which move together sit next to each other on the heatmap."""
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    d = (1 - corr.fillna(0)).clip(lower=0).values.copy()
    np.fill_diagonal(d, 0)
    return [corr.columns[i] for i in leaves_list(linkage(squareform(d, checks=False), "average", optimal_ordering=True))]


def summary(returns, values, bench=None):
    """returns: daily returns (rows = days, columns = holdings). values: {ticker: £ held}. bench: daily returns of the
    main benchmark, measured over the same days for comparison."""
    recent = returns.iloc[-CORR_DAYS:]
    corr = recent.corr(method="spearman", min_periods=MIN_DAYS)
    order = alike_order(corr)
    corr = corr.loc[order, order]
    daily = portfolio_returns(returns.iloc[-VAR_DAYS:], values)
    if len(daily) < CORR_DAYS:
        raise ValueError(f"only {len(daily)} days of history for today's mix")
    out = {"tickers": order, "corr": [[None if pd.isna(x) else round(float(x), 3) for x in row] for row in corr.values],
           "corr_days": len(recent), "var": value_at_risk(daily), "var_days": len(daily),
           "var_from": daily.index[0].strftime("%Y-%m-%d"), "var_to": daily.index[-1].strftime("%Y-%m-%d")}
    if bench is not None:
        out["bench_var"] = value_at_risk(bench.reindex(daily.index).fillna(0.0))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2020-01-01", periods=1300)
    f = rng.normal(0, 0.01, (1300, 1))
    R = pd.DataFrame(np.hstack([f + rng.normal(0, 0.004, (1300, 2)), rng.normal(0, 0.01, (1300, 2))]), days, list("ACBD"))
    R.iloc[:600, 3] = np.nan                                            # D listed later
    s = summary(R, {"A": 1, "B": 1, "C": 1, "D": 0.5}, R["A"])
    i, j = s["tickers"].index("A"), s["tickers"].index("C")
    assert abs(i - j) == 1 and s["corr"][i][j] > 0.7                    # the linked pair sits together
    one = value_at_risk(pd.Series(rng.normal(0, 0.01, 20000), pd.bdate_range("1950-01-01", periods=20000)))
    assert abs(one["day"]["var"] - 0.01645) < 0.0006                    # matches the textbook normal answer
    assert abs(one["month"]["var"] - 0.0735) < 0.006
    assert s["var_days"] == 1260 and s["var"]["day"]["beyond"] >= s["var"]["day"]["var"]
    young = portfolio_returns(pd.DataFrame({"A": [0.01, 0.02], "B": [np.nan, 0.04]}), {"A": 9, "B": 1})
    assert np.allclose(young, [0.01, 0.022])
    print("ok", s["var"])
