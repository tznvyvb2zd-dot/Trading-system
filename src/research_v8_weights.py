"""Research round 7: let the model decide how much goes into each of its 10 picks (instead of 10% each).

Model: the live 10-seed average. At each monthly re-pick the 10 names get weights from their scores:
  equal         10% each (current)
  tilt_gentle   straight line by rank within the 10: best 14% ... 10th 6%
  tilt_strong   straight line by rank: best 18% ... 10th 2%
  score_prop    in proportion to how far each score sits above the day's median score, kept between 4% and 25%
Daily-check swaps keep the slot's money (as now). Topping up a kept holding pays stamp duty like any buy.
Dev 2012-2023 only, 5 start offsets, live rules + stamp duty; the 2024+ vault is not touched."""
import json

import numpy as np
import pandas as pd

import research_v3_common as rc
import research_v5_shorts as v5
import research_v6_ensemble  # noqa: F401  (adds the "lgbm_seed:k" model kind)
import trading_system as ts

SEEDS = list(range(10))
WEIGHT = {}


def _line(hi, lo):
    def f(names, s):
        sc = s.reindex(names).fillna(-np.inf)
        order = sc.rank(ascending=False, method="first") - 1          # 0 = best
        n = len(names)
        w = hi - (hi - lo) * order / max(n - 1, 1)
        return w / w.sum()
    return f


def score_prop(names, s):
    gap = (s.reindex(names) - s.median()).clip(lower=0).fillna(0) + 1e-9
    w = gap / gap.sum()
    for _ in range(20):                                                  # keep within 4%-25%
        w = w.clip(0.04, 0.25); w = w / w.sum()
    return w


RULES = {"equal": lambda names, s: pd.Series(1 / len(names), index=names),
         "tilt_gentle": _line(0.14, 0.06), "tilt_strong": _line(0.18, 0.02), "score_prop": score_prop}

# simulator copy with pluggable monthly weights (same rules otherwise)
import inspect  # noqa: E402
_src = inspect.getsource(ts.simulate)
assert "new = pd.Series(1 / len(names), index=names)" in _src
_src = _src.replace("def simulate(", "def simulate_w(").replace(
    "new = pd.Series(1 / len(names), index=names)", "new = WEIGHT['f'](names, s)")
_g = dict(vars(ts)); _g["WEIGHT"] = WEIGHT
exec(_src, _g)
simulate_w = _g["simulate_w"]

if __name__ == "__main__":
    tag = "v8w"
    rc.run({f"seed_{s}": (f"lgbm_seed:{s}", "ranked") for s in SEEDS}, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    p["ens10"] = np.mean([p[f"seed_{s}"].groupby(d).rank(pct=True) for s in SEEDS], axis=0).astype("float32")
    close, mask, sector_of = v5.CAP["close"], v5.CAP["mask"], v5.CAP["sector_of"]
    days = d.unique().sort_values()
    days = days[days <= v5.DEV_END]
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    fwd = (close.shift(-ts.H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    wide = p["ens10"].unstack("ticker").reindex(days).reindex(columns=close.columns)
    smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
    slopes = (ts.score_slopes(wide, fwd_ex, members), ts.score_slopes(smooth, fwd_ex, members))
    res = {}
    for name, f in RULES.items():
        WEIGHT["f"] = f
        sh, cagr, vol, dd = [], [], [], []
        for ph in v5.PHASES:
            r = simulate_w(wide.iloc[ph:], smooth.iloc[ph:], ret_next, sector_of, members.iloc[ph:], daily=True, slopes=slopes)
            st = ts.stats(r)
            sh.append(round(st["Sharpe"], 3)); cagr.append(st["CAGR"]); vol.append(st["Volatility"]); dd.append(st["Max drawdown"])
        res[name] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "CAGR": round(float(np.mean(cagr)), 4),
                     "volatility": round(float(np.mean(vol)), 4), "worst_drawdown": round(float(min(dd)), 3)}
        ts.log(f"[score] {name}: {res[name]}")
    base = res["equal"]
    for name in RULES:
        if name != "equal":
            wins = sum(a > b for a, b in zip(res[name]["by_start"], base["by_start"]))
            gain = round(res[name]["Sharpe_avg"] - base["Sharpe_avg"], 3)
            res[name]["vs_equal"] = {"sharpe_gain": gain, "wins_of_5": wins, "passes_bar": bool(gain >= 0.10 and wins >= 4)}
    out = v5.OUT.parent / "v8"
    out.mkdir(exist_ok=True)
    (out / "weights_results.json").write_text(json.dumps(res, indent=2))
    print("RESULTS_JSON " + json.dumps(res), flush=True)
