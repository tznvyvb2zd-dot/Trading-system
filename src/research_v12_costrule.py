"""Research round 12: is the cost rule ("tax rule") for swapping stocks too strict?

Live rule: swap only if slope x percentile gain > 0.7% (HURDLE), where slope is a straight-line fit of NEXT-MONTH excess
return on score percentile. The real costs (0.5% stamp duty + spreads) are charged in every variant; only the decision
to swap changes. Variants were fixed before seeing any result:
  half      hurdle 0.35%
  none      hurdle 0 (swap whenever the replacement scores better)
  line63    gain measured over the next 63 days instead of 21 (holdings usually last longer than a month)
  curve21   gain read off a rising curve (20 score buckets, isotonic) instead of a straight line
  curve63   both of the above
  stale     live rule, but a holding ranked in the bottom half of the index can always be swapped out
Bar: dev 2012-2023, same run, avg Sharpe >= +0.10 and >= 4 of 5 start dates. Run on two separate 10-seed ensembles
(0-9 = live, 10-19 = re-check). Scores are untouched, so IC is identical by construction. The 2024+ vault is not used."""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd

import research_v3_common as rc
import trading_system as ts

ENSEMBLES = {"seeds_0_9": range(10), "seeds_10_19": range(10, 20)}
PHASES = [0, 4, 8, 12, 16]
DEV_END = pd.Timestamp("2023-12-31")
BINS = 20
CAP = {}
_orig_build, _orig_fp, _orig_tax = ts.build_dataset, rc.fit_predict, ts.tax_check


def _capture(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, mask=mask, sector_of=sector_of)
    return _orig_build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k)


def fit_predict(spec, train, test, feats):
    if spec.startswith("lgbm_seed:"):
        m = rc._lgbm_cls(random_state=int(spec.split(":")[1]))
        m.fit(train[feats], train["target"])
        return m.predict_proba(test[feats])[:, 1]
    return _orig_fp(spec, train, test, feats)


class Recorder:
    """Stands in for the next-day return table and notes which stocks the simulation held each day."""

    def __init__(self, table):
        self.table, self.held = table, {}

    @property
    def loc(self):
        return self

    def __getitem__(self, key):
        self.held[key[0]] = list(key[1])
        return self.table.loc[key]


def excess(close, days, members, h):
    f = (close.shift(-h) / close - 1).reindex(days).where(members)
    return f.sub(f.mean(axis=1), axis=0)


def line(score, close, members, h):
    """ts.score_slopes for an h-day outcome (its knowledge lag follows ts.H)."""
    live_h = ts.H
    try:
        ts.H = h
        return ts.score_slopes(score, excess(close, score.index, members, h), members)
    finally:
        ts.H = live_h


def curve(score, close, members, h, fallback):
    """Expected h-day excess return for each stock from past buckets only (outcome known: lag h+1), as (slope=1, gain table)
    so ts.tax_check works unchanged. Uses the live straight line until 126 outcome days are known."""
    from sklearn.isotonic import IsotonicRegression
    slope, pct = fallback
    y = excess(close, score.index, members, h)
    b = np.ceil(pct * BINS).clip(1, BINS)
    ok = y.notna() & pct.notna()
    n = pd.DataFrame({k: (ok & b.eq(k)).sum(axis=1) for k in range(1, BINS + 1)})
    s = pd.DataFrame({k: y.where(ok & b.eq(k)).sum(axis=1) for k in range(1, BINS + 1)})
    known = n.sum(axis=1).gt(0).cumsum().shift(h + 1)
    n, s = n.cumsum().shift(h + 1), s.cumsum().shift(h + 1)
    mid = (np.arange(BINS) + 0.5) / BINS
    out = pct.mul(slope, axis=0)
    vals = out.to_numpy(copy=True)
    for i in range(len(pct)):
        if known.iloc[i] >= 126 and (n.iloc[i] > 0).all():
            g = IsotonicRegression().fit_transform(mid, s.iloc[i] / n.iloc[i], sample_weight=n.iloc[i])
            p = pct.iloc[i].to_numpy()
            vals[i] = np.where(np.isnan(p), np.nan, np.interp(p, mid, g))
    return slope.where(slope.isna(), 1.0), pd.DataFrame(vals, index=pct.index, columns=pct.columns)


def score(ens, close, mask, sector_of):
    days = ens.index.get_level_values("date").unique().sort_values()
    days = days[days <= DEV_END]
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    wide = ens.unstack("ticker").reindex(days).reindex(columns=close.columns)
    smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
    pair = lambda f: (f(wide), f(smooth))
    l21 = pair(lambda w: line(w, close, members, 21))
    l63 = pair(lambda w: line(w, close, members, 63))
    l63 = tuple((a.fillna(b[0]), p) for (a, p), b in zip(l63, l21))          # same warm-up as the live rule
    c21 = tuple(curve(w, close, members, 21, f) for w, f in zip((wide, smooth), l21))
    c63 = tuple(curve(w, close, members, 63, f) for w, f in zip((wide, smooth), l21))
    full = ts.HURDLE
    variants = {"live": (l21, full, 0), "half": (l21, full / 2, 0), "none": (l21, 0.0, 0), "line63": (l63, full, 0),
                "curve21": (c21, full, 0), "curve63": (c63, full, 0), "stale": (l21, full, 0.5)}
    q = lambda s: [round(float(x), 5) for x in s.dropna().quantile([0, .25, .5, .75, 1])]
    print("SLOPES", json.dumps({"month_raw": q(l21[0][0]), "month_smooth": q(l21[1][0]), "3month_raw": q(l63[0][0]),
          "3month_smooth": q(l63[1][0]), "days_month_raw_above_hurdle": round(float((l21[0][0].dropna() > full).mean()), 3),
          "days_month_smooth_above_hurdle": round(float((l21[1][0].dropna() > full).mean()), 3)}), flush=True)
    pct = l21[1][1]
    costs, res = (ts.BUY_COST_BPS, ts.SELL_COST_BPS), {}
    for name, (slopes, hurdle, floor) in variants.items():
        count = [0]

        def check(old, new, p, slope, forced=()):
            ok, gain = _orig_tax(old, new, p, slope, forced)
            if not ok and floor and p[old] < floor and gain > 0:
                ok = True
            count[0] += ok
            return ok, gain

        ts.HURDLE, ts.tax_check = hurdle, check
        rows, curves = [], []
        for ph in PHASES:
            count[0] = 0
            rec = Recorder(ret_next)
            args = (wide.iloc[ph:], smooth.iloc[ph:], rec, sector_of, members.iloc[ph:])
            r = ts.simulate(*args, daily=True, slopes=slopes)
            swaps = count[0]
            ts.BUY_COST_BPS = ts.SELL_COST_BPS = 0
            gross = ts.simulate(*args, daily=True, slopes=slopes)            # same trades, no costs charged
            ts.BUY_COST_BPS, ts.SELL_COST_BPS = costs
            low = np.mean([(pct.loc[d, h] < 0.5).mean() for d, h in rec.held.items()])
            st = ts.stats(r)
            rows.append([st["Sharpe"], st["CAGR"], st["Volatility"], st["Max drawdown"], swaps / (len(r) / 252),
                         float((gross - r).mean() * 252), low, ts.stats(gross)["Sharpe"]])
            curves.append((1 + r).groupby(r.index.year).prod() - 1)
        ts.HURDLE, ts.tax_check = full, _orig_tax
        a = np.array(rows)
        m = a.mean(axis=0)
        res[name] = {"sharpe": round(m[0], 3), "by_start": [round(x, 3) for x in a[:, 0]], "cagr": round(m[1], 4),
                     "vol": round(m[2], 4), "worst_dd": round(a[:, 3].min(), 3), "swaps_per_year": round(m[4], 1),
                     "cost_per_year": round(m[5], 4), "share_held_below_median": round(m[6], 3),
                     "sharpe_before_costs": round(m[7], 3),
                     "yearly": {str(k): round(float(v), 3) for k, v in pd.concat(curves, axis=1).mean(axis=1).items()}}
        if name != "live":
            wins = sum(x > y for x, y in zip(a[:, 0], live_rows[:, 0]))
            gain = m[0] - live_rows[:, 0].mean()
            res[name]["vs_live"] = {"gain": round(gain, 3), "wins_of_5": int(wins), "passes": bool(gain >= 0.10 and wins >= 4)}
        else:
            live_rows = a
        ts.log(f"[score] {name}: {res[name]}")
    return res


if __name__ == "__main__":
    ts.build_dataset, rc.fit_predict = _capture, fit_predict
    tag = "v12cost"
    rc.run({f"seed_{s}": (f"lgbm_seed:{s}", "ranked") for e in ENSEMBLES.values() for s in e}, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    ens = {name: pd.Series(np.mean([p[f"seed_{s}"].groupby(d).rank(pct=True) for s in seeds], axis=0), index=p.index)
           for name, seeds in ENSEMBLES.items()}
    with ProcessPoolExecutor(len(ens), mp_context=get_context("spawn")) as pool:     # one process per ensemble
        jobs = {k: pool.submit(score, e, CAP["close"], CAP["mask"], CAP["sector_of"]) for k, e in ens.items()}
        res = {k: j.result() for k, j in jobs.items()}
    for name in res:
        print(f"RESULTS_JSON {name} " + json.dumps(res[name]), flush=True)
    out = ts.ROOT / "research" / "v12"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cost_rule_results.json").write_text(json.dumps(res, indent=2))
