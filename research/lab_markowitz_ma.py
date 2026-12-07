"""Markowitz weights on the model's 10 picks, and a moving-average crossover filter, vs the current setup.
Dev 2012-2023, same run (v4feats ranked_lgbm), 5 start offsets. Also saves each strategy's daily returns."""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

exec(open("lab3.py").read().split('if __name__ == "__main__":')[0])

r1 = close.pct_change(fill_method=None)
p = load_preds("v4feats"); setup(p); raw = wide(p, "ranked_lgbm")
smooth_ = raw.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(raw.notna())
slope_r, pct_r = slopes(raw)
LB, UB = 0.02, 0.25          # each stock between 2% and 25%


def cov_mu(names, d, lookback=252):
    i = close.index.get_loc(d)
    R = r1.iloc[max(0, i - lookback + 1):i + 1][names].dropna(axis=1, thresh=int(lookback * 0.6))
    R = R.fillna(0.0)
    S = LedoitWolf().fit(R.values).covariance_ * 252        # shrunk covariance (more stable than the sample one)
    return pd.DataFrame(S, index=R.columns, columns=R.columns), R.mean() * 252


def solve(S, mu=None, kind="minvol"):
    n = len(S); x0 = np.full(n, 1 / n)
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    bnds = [(LB, UB)] * n
    if kind == "minvol":
        f = lambda w: w @ S @ w
    else:
        f = lambda w: -(w @ mu) / np.sqrt(w @ S @ w)
    res = minimize(f, x0, method="SLSQP", bounds=bnds, constraints=cons, options={"maxiter": 200})
    w = np.clip(res.x if res.success else x0, 0, None)
    return w / w.sum()


def weight_fn(kind):
    def f(names, d):
        names = list(names)
        S, mu_hist = cov_mu(names, d)
        good = list(S.index)
        if len(good) < 3:
            return pd.Series(1 / len(names), index=names)
        if kind == "minvol":
            w = solve(S.values, kind="minvol")
        elif kind == "maxsharpe_hist":
            w = solve(S.values, mu_hist[good].values, "maxsharpe")
        else:                                                  # model-implied expected excess returns (annualised)
            b = slope_r.get(d, np.nan); pc = pct_r.loc[d].reindex(good).fillna(0.5)
            mu = ((b if np.isfinite(b) else 0.0) * (pc - 0.5) * 12 + 0.06).values
            w = solve(S.values, mu, "maxsharpe")
        out = pd.Series(w, index=good)
        miss = [t for t in names if t not in good]             # too little history: give them the average weight
        if miss:
            out = pd.concat([out * (1 - len(miss) / len(names)), pd.Series(1 / len(names), index=miss)])
        return out / out.sum()
    return f


def equal(names, d):
    return pd.Series(1 / len(names), index=names)


# --- simulator: lab3.sim with (a) pluggable monthly weights, (b) optional MA-crossover filter
src = open("lab3.py").read().split('if __name__ == "__main__":')[0]
src = src.replace("def sim(raw, phase=0, end=VAULT, start=None):", "def sim2(raw, phase=0, end=VAULT, start=None, WEIGHT=None, MA=None):")
src = src.replace("            new = pd.Series(1 / len(names), index=names)", "            new = WEIGHT(names, d)")
src = src.replace("""        r = ret_next.loc[d, w.index].fillna(0.0)
        gross = float((w * r).sum())
        out[d] = gross - cost
        w = w * (1 + r) / (1 + gross)""", """        r = ret_next.loc[d, w.index].fillna(0.0)
        if MA is not None:                                      # crossover filter: a slot sits in cash while short MA <= long MA
            act = MA.loc[d].reindex(w.index).fillna(False).astype(float)
            prev = ACT.reindex(w.index).fillna(1.0)
            cost += float((w * (act - prev).clip(lower=0)).sum()) * ts.BUY_COST_BPS / 1e4 \\
                + float((w * (prev - act).clip(lower=0)).sum()) * ts.SELL_COST_BPS / 1e4
            ACT.loc[:] = np.nan; ACT[w.index] = act; r = r * act
        gross = float((w * r).sum())
        out[d] = gross - cost
        w = w * (1 + r) / (1 + gross)""")
g = dict(globals()); exec(src, g); sim2 = g["sim2"]


def ma_state(s, l):
    sm, lm = close.rolling(s).mean(), close.rolling(l).mean()
    return (sm > lm).reindex(days)                              # known at the close of day d


V_ = {"current": dict(WEIGHT=equal), "minvol": dict(WEIGHT=weight_fn("minvol")),
      "maxsharpe_hist": dict(WEIGHT=weight_fn("maxsharpe_hist")), "maxsharpe_model": dict(WEIGHT=weight_fn("maxsharpe_model")),
      "ma10_30": dict(WEIGHT=equal, MA=(10, 30)), "ma20_50": dict(WEIGHT=equal, MA=(20, 50)), "ma50_200": dict(WEIGHT=equal, MA=(50, 200))}
res, daily = {}, {}
for name in sys.argv[1].split(","):
    kw = dict(V_[name])
    if "MA" in kw:
        kw["MA"] = ma_state(*kw["MA"])
    sh, dd, vol, cagr = [], [], [], []
    for ph in PHASES:
        g["ACT"] = pd.Series(dtype=float, index=close.columns)
        r = sim2(raw, phase=ph, **kw); st = ts.stats(r)
        sh.append(round(st["Sharpe"], 3)); dd.append(st["Max drawdown"]); vol.append(st["Volatility"]); cagr.append(st["CAGR"])
        if ph == 0:
            daily[name] = r
    res[name] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "CAGR": round(float(np.mean(cagr)), 4),
                 "volatility": round(float(np.mean(vol)), 4), "worst_drawdown": round(float(min(dd)), 3)}
    print(name, res[name], flush=True)
tag = sys.argv[1].replace(",", "+")
json.dump(res, open(f"mk_{tag}.json", "w"))
pd.DataFrame(daily).to_csv(f"mk_daily_{tag}.csv")
