"""Research round 3 (papers): frog-in-the-pan and network momentum as extra ranked features for LightGBM ranked.

- Frog in the pan (Da, Gurun & Warachka 2014): information discreteness
  ID = sign(past return) x (% down days - % up days) over months t-12..t-1. Low ID = momentum built from many
  small steady moves (investors underreact to it, so it persists longer).
- Network momentum (Pu, Roberts, Dong & Zohren 2023 idea, adapted to single stocks): each stock's 10 most
  correlated peers over the past year (refreshed every 21 days); features = peers' recent returns and the gap
  between the peers' move and the stock's own move (lead-lag catch-up)."""
import numpy as np
import pandas as pd

import research_v3_common as rc
import trading_system as ts

CAP = {}
_orig_build = ts.build_dataset


def _capture(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, mask=mask)
    return _orig_build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k)


ts.build_dataset = _capture


def frog(close):
    r1 = close.pct_change(fill_method=None)
    pos = (r1 > 0).astype(float).where(r1.notna()).shift(21).rolling(231, min_periods=150).mean()
    neg = (r1 < 0).astype(float).where(r1.notna()).shift(21).rolling(231, min_periods=150).mean()
    pret = close.shift(21) / close.shift(252) - 1
    fid = np.sign(pret) * (neg - pos)
    return {"frog_id": fid, "frog_mom": pret * (-fid)}       # steady-momentum interaction


def network(close, mask, k=10, look=252, every=21):
    r1 = close.pct_change(fill_method=None)
    ret5, ret20, ret60 = (close.pct_change(n, fill_method=None) for n in (5, 20, 60))
    out = {n: pd.DataFrame(np.nan, index=close.index, columns=close.columns)
           for n in ["net_mom_5d", "net_mom_20d", "net_mom_60d"]}
    idx = close.index
    for i in range(look, len(idx), every):
        win = r1.iloc[i - look + 1:i + 1]
        live = mask.iloc[i].values & (win.notna().sum().values > look * 0.7)
        cols = close.columns[live]
        if len(cols) < k + 5:
            continue
        c = win[cols].corr(min_periods=int(look * 0.6)).to_numpy(copy=True)
        np.fill_diagonal(c, -np.inf)
        c = np.nan_to_num(c, nan=-np.inf)
        nb = np.argsort(-c, axis=1)[:, :k]                   # k most correlated peers (past data only)
        W = np.zeros((len(cols), len(cols)))
        W[np.repeat(np.arange(len(cols)), k), nb.ravel()] = 1.0 / k
        span = idx[i:i + every]
        for name, src in [("net_mom_5d", ret5), ("net_mom_20d", ret20), ("net_mom_60d", ret60)]:
            x = src.loc[span, cols].values
            ok = ~np.isnan(x)
            num = np.nan_to_num(x) @ W.T
            den = ok.astype(float) @ W.T
            out[name].loc[span, cols] = np.where(den > 0.5 / k, num / np.maximum(den, 1e-9), np.nan)
    out["net_gap_20d"] = out["net_mom_20d"] - ret20
    return out


_orig_load = rc.load_all


def load_v4(save_shared=False):
    df, dates, sets = _orig_load(save_shared)
    close, mask = CAP["close"], CAP["mask"]
    feats = {**frog(close), **network(close, mask)}
    d = df.index.get_level_values("date")
    km = mask.loc[dates]
    names = {}
    for k_, w in feats.items():
        df[k_] = w.loc[dates].where(km).unstack().swaplevel().reindex(df.index).astype("float32")
        df[f"xr_{k_}"] = df.groupby(d)[k_].rank(pct=True).astype("float32")
        names[k_] = f"xr_{k_}"
    frog_f = [names["frog_id"], names["frog_mom"]]
    net_f = [names[n] for n in ["net_mom_5d", "net_mom_20d", "net_mom_60d", "net_gap_20d"]]
    sets["ranked_frog"] = sets["ranked"] + frog_f
    sets["ranked_net"] = sets["ranked"] + net_f
    sets["ranked_both"] = sets["ranked"] + frog_f + net_f
    ts.log("v4 features: " + ", ".join(f"{k_} {df[k_].notna().mean():.0%}" for k_ in feats))
    return df, dates, sets


rc.load_all = load_v4
rc.run({"ranked_lgbm": ("lgbm", "ranked"), "frog_lgbm": ("lgbm", "ranked_frog"),
        "net_lgbm": ("lgbm", "ranked_net"), "both_lgbm": ("lgbm", "ranked_both")}, "v4feats", save_shared=False)
