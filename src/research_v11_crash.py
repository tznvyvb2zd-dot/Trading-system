"""Research round 10: crash protection for sharp market turns (2022-style).

Papers: Daniel & Moskowitz (2016), "Momentum crashes", JFE - momentum-style strategies crash when markets turn after
a fall and volatility is high; Cooper, Gutierrez & Hameed (2004), "Market states and momentum", JF.

Market = equal-weighted average of FTSE 350 members (the model's own universe; mid-cap heavy like the FTSE 250).
Variants on the live setup (10-seed "LightGBM ranked", 15 holdings, 14%->6% sizing, daily check, tax rule, stamp duty):
  live          as now
  state_feats   the model also gets market-state inputs: market 1-year return, market drop from its 1-year high,
                market 3-month volatility vs its 1-year volatility (own 10 seeds)
  defend_bear   rule: while the market is below where it was a year ago, picking score = half model score + half
                "calm stock" score (rank of low 1-year volatility)
  defend_panic  same blend, but only in Daniel-Moskowitz "panic" states: market down over 2 years AND its 3-month
                volatility above its 5-year median
Dev 2012-2023 only, 5 start offsets; the 2024+ vault is not touched."""
import json

import numpy as np
import pandas as pd

import research_v3_common as rc
import research_v10_size as v10          # capture (close, volume, mask, sectors), seed models, ensemble helper
import trading_system as ts

SEEDS, PHASES, DEV_END, CAP = v10.SEEDS, v10.PHASES, v10.DEV_END, v10.CAP
_orig_load = rc.load_all


def market_index(close, mask):
    r = close.pct_change(fill_method=None).where(mask.shift(1, fill_value=False)).mean(axis=1).fillna(0)
    return (1 + r).cumprod(), r


def rows(flag, like):
    """Day-level True/False -> a frame shaped like `like`."""
    return pd.DataFrame(np.repeat(flag.reindex(like.index).fillna(False).values[:, None], like.shape[1], axis=1),
                        index=like.index, columns=like.columns)


def load_v11(save_shared=False):
    df, dates, sets = _orig_load(save_shared)
    lvl, r = market_index(CAP["close"], CAP["mask"])
    vol63, vol252 = r.rolling(63).std(), r.rolling(252).std()
    st = {"mkt_ret_252d": lvl / lvl.shift(252) - 1, "mkt_dd_252d": lvl / lvl.rolling(252).max() - 1,
          "mkt_vol_ratio": vol63 / vol252}
    CAP["state"] = {"bear": (lvl / lvl.shift(252) - 1) < 0,
                    "panic": ((lvl / lvl.shift(504) - 1) < 0) & (vol63 > vol63.rolling(1260, min_periods=504).median())}
    d = df.index.get_level_values("date")
    for k, s in st.items():
        df[k] = s.reindex(d).values.astype("float32")
    CAP["calm"] = df["xr_vol_252d"].groupby(d).rank(pct=True, ascending=False) if "xr_vol_252d" in df else None
    sets["ranked_state"] = sets["ranked"] + list(st)
    return df, dates, sets


if __name__ == "__main__":
    rc.load_all = load_v11
    tag = "v11crash"
    specs = {f"base_{s}": (f"lgbm_seed:{s}", "ranked") for s in SEEDS}
    specs.update({f"state_{s}": (f"lgbm_seed:{s}", "ranked_state") for s in SEEDS})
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
    base_w = wide_of(v10.ens(p, "base", d))
    calm = wide_of(CAP["calm"].reindex(p.index)) if CAP["calm"] is not None else base_w * np.nan
    blend = 0.5 * base_w + 0.5 * calm.where(calm.notna(), base_w)
    on = {k: s.reindex(days).fillna(False).astype(bool) for k, s in CAP["state"].items()}
    variants = {"live": base_w, "state_feats": wide_of(v10.ens(p, "state", d)),
                "defend_bear": base_w.mask(rows(on["bear"], base_w), blend),
                "defend_panic": base_w.mask(rows(on["panic"], base_w), blend)}
    res = {"days_in_state": {k: round(float(v.mean()), 3) for k, v in on.items()},
           "state_by_year": {k: {str(y): round(float(x), 2) for y, x in v.groupby(v.index.year).mean().items()} for k, v in on.items()}}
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
        res[name] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "CAGR": round(float(np.mean(cagr)), 4),
                     "volatility": round(float(np.mean(vol)), 4), "worst_drawdown": round(float(min(dd)), 3),
                     "yearly_start0": yearly}
        ts.log(f"[score] {name}: {res[name]}")
    base = res["live"]
    for name in ["state_feats", "defend_bear", "defend_panic"]:
        r_ = res[name]
        wins = sum(a > b for a, b in zip(r_["by_start"], base["by_start"]))
        gain = round(r_["Sharpe_avg"] - base["Sharpe_avg"], 3)
        r_["vs_live"] = {"sharpe_gain": gain, "wins_of_5": wins, "passes_bar": bool(gain >= 0.10 and wins >= 4)}
    out = ts.ROOT / "research" / "v11"
    out.mkdir(parents=True, exist_ok=True)
    (out / "crash_results.json").write_text(json.dumps(res, indent=2))
    print("RESULTS_JSON " + json.dumps(res), flush=True)
