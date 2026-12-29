"""Research round 13: how much do the companies missing from the data flatter the backtest?

Same live set-up everywhere (15 stocks, clear-out rule, 10-seed averages); only the universe changes:
  live         the universe file as it is, with earnings features (what the dashboard backtest uses)
  live_noearn  the same without earnings features: they only exist for companies still on Yahoo, so once dead companies are
               added "has earnings data" would tell the model who survives
  fixed        live_noearn, minus stocks counted as members years before they really joined (TRUE_START)
  full         fixed, plus former members with archive prices (src/former_members.py). This is the fair test
  full_earn    full with earnings features, to show the size of that leak
Usage: research_v13_<variant>.py stubs set TS_VARIANT. Dev 2012-2023 only; the 2024+ vault is not used."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

VARIANT = os.environ.get("TS_VARIANT", "full")
if VARIANT.startswith("full"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pyreadr"], check=True)

import former_members as fm  # noqa: E402
import research_v3_common as rc  # noqa: E402
import trading_system as ts  # noqa: E402

ENSEMBLES = {"seeds_0_9": range(10), "seeds_10_19": range(10, 20)}
PHASES = [0, 4, 8, 12, 16]
DEV_END = pd.Timestamp("2023-12-31")
FULL, EARN = VARIANT.startswith("full"), VARIANT in ("live", "full_earn")
CAP = {}
_membership, _download, _fetch_earn, _build = ts.load_membership, ts.download_all, rc.fetch_earnings, ts.build_dataset
if FULL:
    C, V, SPANS, CHECKS = fm.panel(fm.fetch("/tmp/former"), ts.clean_prices)
    ts.log(f"former members with archive prices: {C.shape[1]} of {SPANS['code'].nunique()}")


def load_membership(dates):
    mask, tickers, sector_of = _membership(dates)
    if VARIANT.startswith("live"):
        return mask, tickers, sector_of
    for t, d in fm.TRUE_START.items():
        mask.loc[mask.index < d, t] = False
    mask.loc[(mask.index >= "2021-06-21") & (mask.index < "2022-05-24"), "FGEN.L"] = False
    if FULL:
        new = {}
        for q in SPANS.itertuples():
            col = fm.ON_YAHOO.get(q.code, q.code + ".X")
            if col.endswith(".X") and col not in C:
                continue
            m = new.setdefault(col, pd.Series(False, index=mask.index))
            m[(mask.index >= q.joined) & (mask.index < q.left)] = True
            sector_of[col] = q.sector
        mask = pd.concat([mask.drop(columns=[c for c in new if c in mask]), pd.DataFrame(new)], axis=1)
        tickers = sorted(mask.columns)
        mask = mask[tickers]
    return mask, tickers, sector_of


def download_all(tickers, chunk=100):
    c, v = _download([t for t in tickers if not t.endswith(".X")], chunk)
    if FULL:
        cols = [t for t in tickers if t.endswith(".X")]
        c = pd.concat([c, C[cols].reindex(c.index)], axis=1)
        v = pd.concat([v, V[cols].reindex(v.index)], axis=1)
    return c, v


def build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, mask=mask, sector_of=sector_of, mkt=mkt)
    return _build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k)


def fit_predict(spec, train, test, feats):
    if not EARN:
        feats = [f for f in feats if f not in rc.EARN_FEATURES]
    m = rc._lgbm_cls(random_state=int(spec.split(":")[1]))
    m.fit(train[feats], train["target"])
    return m.predict_proba(test[feats])[:, 1]


def yearly(r):
    return {str(y): round(float(x), 3) for y, x in ((1 + r).groupby(r.index.year).prod() - 1).items()}


def sharpe(r):
    return round(float(ts.stats(r)["Sharpe"]), 3)


class Recorder:
    """Stands in for the next-day return table and notes the holdings."""

    def __init__(self, table):
        self.table, self.held = table, {}

    @property
    def loc(self):
        return self

    def __getitem__(self, key):
        self.held[key[0]] = list(key[1])
        return self.table.loc[key]


def score(ens):
    close, mask, sector_of = CAP["close"], CAP["mask"], CAP["sector_of"]
    days = ens.index.get_level_values("date").unique().sort_values()
    days = days[days <= DEV_END]
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    wide = ens.unstack("ticker").reindex(days).reindex(columns=close.columns)
    smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
    fwd = (close.shift(-ts.H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    slopes = (ts.score_slopes(wide, fwd_ex, members), ts.score_slopes(smooth, fwd_ex, members))
    ic = wide.where(members).corrwith(fwd_ex, axis=1, method="spearman")
    runs, dead_held, held_names, day_ret, gain = [], [], {}, {'former': [], 'current': []}, {}
    for ph in PHASES:
        rec = Recorder(ret_next)
        r = ts.simulate(wide.iloc[ph:], smooth.iloc[ph:], rec, sector_of, members.iloc[ph:], daily=True, slopes=slopes)
        runs.append(r)
        dead_held.append(np.mean([np.mean([t.endswith(".X") for t in h]) for h in rec.held.values()]))
        for day, h in rec.held.items():                                      # equal-amount approximation of who earned the return
            x = ret_next.loc[day, h].fillna(0.0)
            f = x.index.str.endswith(".X")
            for k, v in (("former", x[f]), ("current", x[~f])):
                if len(v):
                    day_ret[k].append(float(v.mean()))
            for t, v in x.items():
                gain[t] = gain.get(t, 0.0) + v / ts.TOP_N / len(PHASES)
            for t in h:
                held_names[t] = held_names.get(t, 0) + 1
    st = pd.DataFrame([ts.stats(r) for r in runs])
    mean_daily = pd.concat(runs, axis=1).mean(axis=1)
    top = sorted(((t, n) for t, n in held_names.items() if t.endswith(".X")), key=lambda x: -x[1])[:15]
    cut = lambda a, b: round(float(np.mean([ts.stats(r[a:b])["Sharpe"] for r in runs])), 3)
    return {"sharpe": round(float(st["Sharpe"].mean()), 3), "by_start": st["Sharpe"].round(3).tolist(),
            "cagr": round(float(st["CAGR"].mean()), 4), "worst_dd": round(float(st["Max drawdown"].min()), 3),
            "sharpe_to_2019": cut(None, "2019-12-31"), "sharpe_2020_23": cut("2020-01-01", None),
            "ic": round(float(ic.mean()), 4), "ic_to_2019": round(float(ic[:"2019-12-31"].mean()), 4),
            "yearly_return_of_holdings": {k: round(float(np.mean(v)) * 252, 3) for k, v in day_ret.items() if v},
            "biggest_gains": [(t, round(v, 3)) for t, v in sorted(gain.items(), key=lambda q: -q[1])[:12]],
            "biggest_losses": [(t, round(v, 3)) for t, v in sorted(gain.items(), key=lambda q: q[1])[:12]],
            "ic_current": round(float(wide.loc[:, ~wide.columns.str.endswith(".X")].corrwith(fwd_ex, axis=1, method="spearman").mean()), 4),
            "share_former_held": round(float(np.mean(dead_held)), 3), "former_held_most": top, "yearly": yearly(mean_daily)}


if __name__ == "__main__":
    ts.load_membership, ts.download_all, ts.build_dataset, rc.fit_predict = load_membership, download_all, build, fit_predict
    rc.fetch_earnings = lambda have, *a, **k: _fetch_earn([t for t in have if not t.endswith(".X")], *a, **k)
    tag = f"v13_{VARIANT}"
    rc.run({f"seed_{s}": (f"lgbm_seed:{s}", "ranked") for e in ENSEMBLES.values() for s in e}, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    (rc.OUT / f"preds_{tag}.pkl.gz").unlink()                                # contains nothing worth committing
    d = p.index.get_level_values("date")
    close, mask = CAP["close"], CAP["mask"]
    ret = close.pct_change(fill_method=None)
    days = d.unique().sort_values(); days = days[days <= DEV_END]
    mem = mask.shift(1).reindex(days).fillna(False).astype(bool)
    ew = ret.reindex(days).where(mem).mean(axis=1)                           # every member, equal amounts, no costs
    _, bench = ts.market_data()
    out = {"variant": VARIANT, "members_per_year": {str(y): int(n) for y, n in mask.loc[days].sum(axis=1).groupby(days.year).mean().items()},
           "equal_weight": {"sharpe": sharpe(ew), "to_2019": sharpe(ew[:"2019-12-31"]), "cagr": round(float(ts.stats(ew)["CAGR"]), 4), "yearly": yearly(ew)},
           "trackers": {k: {"sharpe": sharpe(b), "to_2019": sharpe(b[:"2019-12-31"]), "cagr": round(float(ts.stats(b)["CAGR"]), 4)}
                        for k, b in ((t, bench[t].pct_change().reindex(days).fillna(0)) for t in ts.BENCHMARKS.values())}}
    for name, seeds in ENSEMBLES.items():
        ens = pd.Series(np.mean([p[f"seed_{s}"].groupby(d).rank(pct=True) for s in seeds], axis=0), index=p.index)
        out[name] = score(ens)
        ts.log(f"{name}: {out[name]['sharpe']}")
    print("RESULTS_JSON " + json.dumps(out), flush=True)
    folder = ts.ROOT / "research" / "v13"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"results_{VARIANT}.json").write_text(json.dumps(out, indent=2))
