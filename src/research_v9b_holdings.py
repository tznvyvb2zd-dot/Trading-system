"""Re-check of research_v9_holdings with fresh seeds (10-19) and finer sizes. Research round 8: how many stocks to hold - 10 (current), 15, 20 or 30.

Live setup otherwise: 10-seed "LightGBM ranked" average, conviction sizing (best pick 14/6 times the worst, straight
line by rank), monthly re-pick + daily check + tax rule, stamp duty, max 2 per sector. The daily-check sell line
scales with the number held (BUFFER_RANK = 5 x N: 50 for 10, as now). Dev 2012-2023 only, 5 start offsets; the
2024+ vault is not touched. Same run, so all sizes share the same predictions."""
import json

import numpy as np
import pandas as pd

import research_v3_common as rc
import trading_system as ts

SEEDS = list(range(10, 20))         # re-check: 10 fresh seeds
SIZES = [10, 12, 15, 18, 20]
PHASES = [0, 4, 8, 12, 16]
DEV_END = pd.Timestamp("2023-12-31")
CAP = {}
_orig_build = ts.build_dataset


def _capture(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, mask=mask, sector_of=sector_of)
    return _orig_build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k)


ts.build_dataset = _capture
_orig_fp = rc.fit_predict


def fit_predict(spec, train, test, feats):
    if spec.startswith("lgbm_seed:"):
        m = rc._lgbm_cls(random_state=int(spec.split(":")[1]))
        m.fit(train[feats], train["target"])
        return m.predict_proba(test[feats])[:, 1]
    return _orig_fp(spec, train, test, feats)


rc.fit_predict = fit_predict

if __name__ == "__main__":
    tag = "v9bhold"
    rc.run({f"seed_{s}": (f"lgbm_seed:{s}", "ranked") for s in SEEDS}, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    ens = pd.Series(np.mean([p[f"seed_{s}"].groupby(d).rank(pct=True) for s in SEEDS], axis=0), index=p.index)
    close, mask, sector_of = CAP["close"], CAP["mask"], CAP["sector_of"]
    days = d.unique().sort_values()
    days = days[days <= DEV_END]
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    fwd = (close.shift(-ts.H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    wide = ens.unstack("ticker").reindex(days).reindex(columns=close.columns)
    smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
    slopes = (ts.score_slopes(wide, fwd_ex, members), ts.score_slopes(smooth, fwd_ex, members))
    res = {}
    for n in SIZES:
        ts.TOP_N, ts.BUFFER_RANK = n, 5 * n
        sh, cagr, vol, dd, turn = [], [], [], [], []
        for ph in PHASES:
            r = ts.simulate(wide.iloc[ph:], smooth.iloc[ph:], ret_next, sector_of, members.iloc[ph:], daily=True, slopes=slopes)
            st = ts.stats(r)
            sh.append(round(st["Sharpe"], 3)); cagr.append(st["CAGR"]); vol.append(st["Volatility"]); dd.append(st["Max drawdown"])
        res[str(n)] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "CAGR": round(float(np.mean(cagr)), 4),
                       "volatility": round(float(np.mean(vol)), 4), "worst_drawdown": round(float(min(dd)), 3)}
        ts.log(f"[score] hold {n}: {res[str(n)]}")
    base = res["10"]
    for n in SIZES[1:]:
        r_ = res[str(n)]
        wins = sum(a > b for a, b in zip(r_["by_start"], base["by_start"]))
        gain = round(r_["Sharpe_avg"] - base["Sharpe_avg"], 3)
        r_["vs_10"] = {"sharpe_gain": gain, "wins_of_5": wins, "passes_bar": bool(gain >= 0.10 and wins >= 4)}
    out = ts.ROOT / "research" / "v9b"
    out.mkdir(parents=True, exist_ok=True)
    (out / "holdings_results.json").write_text(json.dumps(res, indent=2))
    print("RESULTS_JSON " + json.dumps(res), flush=True)
