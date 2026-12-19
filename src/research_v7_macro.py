"""Research round 6: "economic exposure" features (commodities, the pound, gilts).

Papers: Driesprong, Jacobsen & Maat (2008), "Striking oil: Another puzzle?", Journal of Financial Economics -
oil price changes reach share prices with a lag; Hong, Torous & Valkanov (2007), "Do industries lead stock
markets?", JFE - slow diffusion of economic news across stocks.

Factors (free, Yahoo): Brent oil BZ=F, copper HG=F, gold GC=F, the pound GBPUSD=X, UK gilts IGLT.L (gilt ETF; price
moves inversely to gilt yields). All shifted by one trading day (US futures settle after London closes).

Per stock and day (past data only):
  xb_<f>   sensitivity: 252-day beta of the stock's market-adjusted daily return to factor f, ranked across stocks
  xs_<f>   expected catch-up: beta x factor's last-21-day move, ranked across stocks
  fr_<f>   the factor's last-21-day move itself (same for all stocks, like mkt_ret_20d)

Compared like the live model now runs: 10-seed average, with vs without the pack; dev 2012-2023 only, 5 start
offsets, live rules + stamp duty. The 2024+ vault is not touched."""
import json

import numpy as np
import pandas as pd
import yfinance as yf

import research_v3_common as rc
import research_v5_shorts as v5          # data capture + scoring
import research_v6_ensemble  # noqa: F401  (adds the "lgbm_seed:k" model kind)
import trading_system as ts

FACTORS = {"oil": "BZ=F", "copper": "HG=F", "gold": "GC=F", "gbp": "GBPUSD=X", "gilts": "IGLT.L"}
SEEDS = list(range(10))
MKT = {}
_prev_build = ts.build_dataset


def _capture_mkt(close, volume, mkt, *a, **k):
    MKT["mkt"] = mkt
    return _prev_build(close, volume, mkt, *a, **k)


ts.build_dataset = _capture_mkt


def factor_prices(index):
    out = {}
    for name, tk in FACTORS.items():
        s = yf.download(tk, start=ts.START, auto_adjust=True, progress=False)["Close"]
        s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
        s.index = pd.to_datetime(s.index).tz_localize(None)
        out[name] = s.reindex(index, method="ffill", limit=5).shift(1)       # yesterday's close: no look-ahead
        ts.log(f"factor {name} ({tk}): {s.index.min().date()} to {s.index.max().date()}, {out[name].notna().mean():.0%} of days")
    return pd.DataFrame(out)


def macro_features(close, mkt, fac):
    r1, m1 = close.pct_change(fill_method=None), mkt.pct_change()
    beta_m = r1.rolling(252, min_periods=150).cov(m1).div(m1.rolling(252, min_periods=150).var(), axis=0)
    resid = r1 - beta_m.mul(m1, axis=0)                                       # market-adjusted daily return
    feats, market = {}, {}
    for f in fac.columns:
        fr = fac[f].pct_change(fill_method=None)
        beta = resid.rolling(252, min_periods=150).cov(fr).div(fr.rolling(252, min_periods=150).var(), axis=0)
        move = fac[f] / fac[f].shift(21) - 1
        feats[f"b_{f}"] = beta
        feats[f"s_{f}"] = beta.mul(move, axis=0)
        market[f"fr_{f}"] = move
    return feats, market


def load_v7(save_shared=False):
    df, dates, sets = _orig_load(save_shared)
    close, mask = v5.CAP["close"], v5.CAP["mask"]
    fac = factor_prices(close.index)
    feats, market = macro_features(close, MKT["mkt"], fac)
    d = df.index.get_level_values("date")
    km = mask.loc[dates]
    names = []
    for k_, w in feats.items():
        raw = w.replace([np.inf, -np.inf], np.nan).loc[dates].where(km).unstack().swaplevel().reindex(df.index)
        df[f"x{k_}"] = raw.groupby(d).rank(pct=True).astype("float32")
        names.append(f"x{k_}")
    for k_, s in market.items():
        df[k_] = s.reindex(d).values.astype("float32")
        names.append(k_)
    sets["ranked_macro"] = sets["ranked"] + names
    ts.log("macro features: " + ", ".join(f"{n} {df[n].notna().mean():.0%}" for n in names))
    return df, dates, sets


_orig_load = rc.load_all

if __name__ == "__main__":
    rc.load_all = load_v7
    tag = "v7macro"
    specs = {}
    for s in SEEDS:
        specs[f"base_{s}"] = (f"lgbm_seed:{s}", "ranked")
        specs[f"macro_{s}"] = (f"lgbm_seed:{s}", "ranked_macro")
    rc.run(specs, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    for g in ["base", "macro"]:
        p[f"{g}_ens10"] = np.mean([p[f"{g}_{s}"].groupby(d).rank(pct=True) for s in SEEDS], axis=0).astype("float32")
    p.to_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    res = v5.score(tag, ["base_ens10", "macro_ens10"])
    # seed-by-seed: does the pack help the same seed? (IC only; cheap)
    days = d.unique().sort_values()
    days = days[days <= v5.DEV_END][::ts.H]
    close = v5.CAP["close"]
    fwd = (close.shift(-ts.H) / close - 1)
    ic = {}
    for g in ["base", "macro"]:
        vals = []
        for s in SEEDS:
            w = p[f"{g}_{s}"].unstack("ticker")
            vals.append(float(np.nanmean([w.loc[x].corr(fwd.loc[x].reindex(w.columns), method="spearman") for x in days])))
        ic[g] = [round(v, 4) for v in vals]
    res["ic_by_seed"] = ic
    res["ic_seed_wins_macro"] = int(sum(m > b for m, b in zip(ic["macro"], ic["base"])))
    out = v5.OUT.parent / "v7"
    out.mkdir(exist_ok=True)
    (out / "macro_results.json").write_text(json.dumps(res, indent=2, default=str))
    print("RESULTS_JSON " + json.dumps(res, default=str), flush=True)
