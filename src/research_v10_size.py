"""Research round 9: balance big vs mid-sized companies (the 2022 and 2025 gaps came from FTSE 100 names beating
mid-caps).

Size proxy (free, no look-ahead): 60-day average daily £ traded (close x volume), ranked across FTSE 350 members each
day (1 = biggest). Tightly linked to market value. Variants, all on the live setup (10-seed "LightGBM ranked" average,
15 holdings, 14%->6% sizing, monthly re-pick + daily check + tax rule, stamp duty):
  live          as now
  nudge_light   picking score = model score + 0.10 x size rank   (scores are 0-1 ranks)
  nudge_strong  picking score = model score + 0.25 x size rank
  size_feature  the model also gets the size rank as an input (its own 10 seeds)
Dev 2012-2023 only, 5 start offsets; the 2024+ vault is not touched. Also reports each year 2012-2023 vs FTSE 100/250."""
import json

import numpy as np
import pandas as pd

import research_v3_common as rc
import trading_system as ts

SEEDS = list(range(10))
PHASES = [0, 4, 8, 12, 16]
DEV_END = pd.Timestamp("2023-12-31")
CAP = {}
_orig_build = ts.build_dataset


def _capture(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, volume=volume, mask=mask, sector_of=sector_of)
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


def size_rank(close, volume, mask):
    dv = (close * volume).rolling(60, min_periods=40).mean()
    return dv.where(mask).rank(axis=1, pct=True)                    # 1 = biggest


_orig_load = rc.load_all


def load_v10(save_shared=False):
    df, dates, sets = _orig_load(save_shared)
    sr = size_rank(CAP["close"], CAP["volume"], CAP["mask"])
    CAP["size"] = sr
    km = CAP["mask"].loc[dates]
    df["xr_size"] = sr.loc[dates].where(km).unstack().swaplevel().reindex(df.index).astype("float32")
    sets["ranked_size"] = sets["ranked"] + ["xr_size"]
    return df, dates, sets


def ens(p, prefix, d):
    return pd.Series(np.mean([p[f"{prefix}_{s}"].groupby(d).rank(pct=True) for s in SEEDS], axis=0), index=p.index)


if __name__ == "__main__":
    rc.load_all = load_v10
    tag = "v10size"
    specs = {f"base_{s}": (f"lgbm_seed:{s}", "ranked") for s in SEEDS}
    specs.update({f"size_{s}": (f"lgbm_seed:{s}", "ranked_size") for s in SEEDS})
    rc.run(specs, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    close, mask, sector_of = CAP["close"], CAP["mask"], CAP["sector_of"]
    days = d.unique().sort_values()
    days = days[days <= DEV_END]
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    fwd = (close.shift(-ts.H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    wide_of = lambda s: s.unstack("ticker").reindex(days).reindex(columns=close.columns)   # noqa: E731
    base_w = wide_of(ens(p, "base", d))
    sr = CAP["size"].reindex(days).reindex(columns=close.columns)
    variants = {"live": base_w, "nudge_light": base_w + 0.10 * sr.fillna(0).where(base_w.notna()),
                "nudge_strong": base_w + 0.25 * sr.fillna(0).where(base_w.notna()), "size_feature": wide_of(ens(p, "size", d))}
    bench = rc.ts.market_data()[1]
    bret = {k: bench[v].pct_change() for k, v in ts.BENCHMARKS.items()}
    res = {}
    for name, wide in variants.items():
        smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
        slopes = (ts.score_slopes(wide, fwd_ex, members), ts.score_slopes(smooth, fwd_ex, members))
        sh, cagr, vol, dd = [], [], [], []
        for ph in PHASES:
            r = ts.simulate(wide.iloc[ph:], smooth.iloc[ph:], ret_next, sector_of, members.iloc[ph:], daily=True, slopes=slopes)
            st = ts.stats(r)
            sh.append(round(st["Sharpe"], 3)); cagr.append(st["CAGR"]); vol.append(st["Volatility"]); dd.append(st["Max drawdown"])
            if ph == 0:
                yearly = {str(y): round(float(v), 3) for y, v in ((1 + r).groupby(r.index.year).prod() - 1).items()}
                # average size rank of what it held is not tracked by simulate; report picks' size at re-pick days instead
        top = wide.rank(axis=1, ascending=False) <= ts.TOP_N
        avg_size = float(sr.where(top).stack().mean())
        res[name] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "CAGR": round(float(np.mean(cagr)), 4),
                     "volatility": round(float(np.mean(vol)), 4), "worst_drawdown": round(float(min(dd)), 3),
                     "avg_size_rank_of_top15": round(avg_size, 3), "yearly_start0": yearly}
        ts.log(f"[score] {name}: {res[name]}")
    res["benchmarks_yearly"] = {k: {str(y): round(float(v), 3) for y, v in
                                    ((1 + r.reindex(days).fillna(0)).groupby(days.year).prod() - 1).items()}
                                for k, r in bret.items()}
    base = res["live"]
    for name in ["nudge_light", "nudge_strong", "size_feature"]:
        r_ = res[name]
        wins = sum(a > b for a, b in zip(r_["by_start"], base["by_start"]))
        gain = round(r_["Sharpe_avg"] - base["Sharpe_avg"], 3)
        r_["vs_live"] = {"sharpe_gain": gain, "wins_of_5": wins, "passes_bar": bool(gain >= 0.10 and wins >= 4)}
    out = ts.ROOT / "research" / "v10"
    out.mkdir(parents=True, exist_ok=True)
    (out / "size_results.json").write_text(json.dumps(res, indent=2))
    print("RESULTS_JSON " + json.dumps(res), flush=True)
