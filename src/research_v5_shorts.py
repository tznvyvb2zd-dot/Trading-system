"""Research round 4 (papers): disclosed short positions as extra ranked features for LightGBM ranked.

Paper: Jank, Roling & Smajlbegovic (2021), "Flying under the radar: The effects of short-sale disclosure rules on
investor behavior and stock prices", Journal of Financial Economics 139(1). Stocks with large disclosed short
positions underperform afterwards.

Data: the FCA publishes every net short position of 0.5%+ of a UK share's issued capital (since Nov 2012), with
the history of positions that have since fallen below 0.5%. We key positions by ISIN (stable across renames) and
map ISINs to our tickers by company name.

No look-ahead: a position dated D is treated as public only from the close of the 3rd trading day after D (the
holder must notify by 15:30 on D+1 and the FCA then publishes it). A holder's position lasts until its next
disclosure for that share; a disclosure below 0.5% ends it.

Features (per stock, per day; 0 = nothing disclosed; NaN before the data starts):
  short_total   sum of all disclosed positions (% of shares)
  short_n       number of funds with a disclosed position
  short_chg_21d change in short_total over the last month
Then scored like the rest of the lab: same run as the current "ranked" model, dev 2012-2023 only (the 2024+ vault
is not touched), 5 start offsets, live rules (monthly re-pick + daily check + tax rule + sector caps, stamp duty)."""
import difflib
import io
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import requests

import research_v3_common as rc
import trading_system as ts

OUT = ts.ROOT / "research" / "v5"
OUT.mkdir(parents=True, exist_ok=True)
LAG = 3                          # trading days from position date to "public"
DEV_END = pd.Timestamp("2023-12-31")
PHASES = [0, 4, 8, 12, 16]       # start offsets (trading days) for the monthly re-pick cycle
FCA_PAGE = "https://www.fca.org.uk/markets/short-selling/notification-and-disclosure-net-short-positions"
FCA_GUESSES = ["https://www.fca.org.uk/publication/data/short-positions-daily-update.xlsx"]
UA = {"User-Agent": "Mozilla/5.0 (research script)"}


# ---------------------------------------------------------------- FCA data
def fca_download():
    urls = list(FCA_GUESSES)
    try:
        html = requests.get(FCA_PAGE, headers=UA, timeout=60).text
        links = [h if h.startswith("http") else "https://www.fca.org.uk" + h
                 for h in re.findall(r'href="([^"]+\.xlsx?)"', html)]
        ts.log(f"FCA page spreadsheet links: {links}")
        daily = [u for u in links if "daily" in u.lower() and "short" in u.lower()]   # the per-holder history file
        urls = list(dict.fromkeys(daily + urls))
    except Exception as e:  # noqa: BLE001
        ts.log(f"FCA page fetch failed: {e}")
    for u in urls:
        try:
            r = requests.get(u, headers=UA, timeout=120)
            if r.ok and len(r.content) > 10_000:
                ts.log(f"FCA file: {u} ({len(r.content) / 1e6:.1f} MB)")
                return r.content, u
        except Exception as e:  # noqa: BLE001
            ts.log(f"FCA download failed {u}: {e}")
    raise RuntimeError(f"could not download the FCA short-position file (tried {urls})")


def fca_parse(content):
    try:
        import openpyxl  # noqa: F401
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "openpyxl"], check=True)
    sheets = pd.read_excel(io.BytesIO(content), sheet_name=None, header=None)
    frames = []
    for name, raw in sheets.items():
        ts.log(f"FCA sheet '{name}' first rows: {raw.head(3).values.tolist()}")
        hdr = next((i for i in range(min(15, len(raw)))
                    if any("isin" in str(x).lower() for x in raw.iloc[i].values)), None)
        if hdr is None:
            continue
        df = raw.iloc[hdr + 1:].copy()
        df.columns = [str(c).strip().lower() for c in raw.iloc[hdr].values]
        col = lambda *keys: next(c for c in df.columns if all(k in c for k in keys))   # noqa: E731
        raw_pct = df[col("net short")]
        pct = pd.to_numeric(raw_pct, errors="coerce")
        pct = pct.where(pct.notna() | ~raw_pct.astype(str).str.contains("<"), 0.0)     # "<0.5" = position closed
        out = pd.DataFrame({"holder": df[col("holder")], "issuer": df[col("issuer")], "isin": df[col("isin")],
                            "pct": pct,
                            "date": pd.to_datetime(df[col("date")], errors="coerce", dayfirst=True)})
        out["sheet"] = name
        frames.append(out.dropna(subset=["isin", "pct", "date"]))
        ts.log(f"FCA sheet '{name}': {len(frames[-1])} rows, {frames[-1]['date'].min().date()} to {frames[-1]['date'].max().date()}")
    if not frames:
        raise RuntimeError("no FCA sheet with holder/issuer/ISIN/position/date columns")
    pos = pd.concat(frames, ignore_index=True)
    for c in ["holder", "issuer", "isin"]:
        pos[c] = pos[c].astype(str).str.strip()
    return pos.drop_duplicates(subset=["holder", "isin", "date", "pct"]).sort_values("date")


# ---------------------------------------------------------------- name matching
DROP = {"PLC", "LIMITED", "LTD", "ORD", "THE", "GROUP", "HOLDINGS", "HOLDING", "CO", "COMPANY", "SA", "NV", "AG",
        "INC", "CORPORATION", "CORP", "SE", "PUBLIC", "LIMITED.", "SHS", "NPV", "CDI", "REIT", "TRUST"}


def norm(s):
    s = str(s).upper().replace("&", " AND ").replace(".", "")          # "P.L.C." -> "PLC"
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"\b(ORD|ORDINARY)\b.*$", " ", s)                  # drop share-class tails ("ORD 10P")
    s = re.sub(r"[^A-Z0-9 ]", " ", s)
    return " ".join(w for w in s.split() if w not in DROP)


def ticker_names():
    names = {}
    a = pd.read_csv(ts.ROOT / "research" / "company_names.csv")
    for _, r in a.iterrows():
        names.setdefault(r["ticker"], set()).update({norm(r["long"]), norm(r["short"])})
    b = pd.read_csv(ts.ROOT / "research" / "ticker_lookup.csv")
    for _, r in b[b["symbol"].astype(str).str.endswith(".L")].iterrows():
        names.setdefault(r["symbol"], set()).update({norm(r["name"]), norm(r["shortname"]), norm(r["longname"])})
    return {t: {n for n in v if n} for t, v in names.items()}


def match_isins(pos, tickers):
    names = {t: v for t, v in ticker_names().items() if t in tickers}
    exact = {}
    for t, ns in names.items():
        for n in ns:
            exact.setdefault(n, set()).add(t)
    flat = [(n, t) for t, ns in names.items() for n in ns]
    rows = []
    for isin, g in pos.groupby("isin"):
        issuers = g["issuer"].value_counts().index.tolist()
        hit, how, score = None, "", 0.0
        for iss in issuers:
            n = norm(iss)
            if n in exact and len(exact[n]) == 1:
                hit, how, score = next(iter(exact[n])), "exact", 1.0
                break
        if hit is None:
            for iss in issuers:
                n = norm(iss)
                best = sorted(((difflib.SequenceMatcher(None, n, m).ratio(), t) for m, t in flat), reverse=True)[:2]
                if best and best[0][0] >= 0.9 and (len(best) < 2 or best[1][1] == best[0][1] or best[1][0] < best[0][0] - 0.05):
                    hit, how, score = best[0][1], "fuzzy", round(best[0][0], 3)
                    break
        rows.append({"isin": isin, "issuer": issuers[0], "ticker": hit, "how": how, "score": score, "rows": len(g)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- features
def short_features(pos, isin_map, dates, tickers):
    m = isin_map.dropna(subset=["ticker"]).set_index("isin")["ticker"]
    pos = pos[pos["isin"].isin(m.index)].copy()
    pos["ticker"] = pos["isin"].map(m)
    di = pd.DatetimeIndex(dates)
    loc = di.searchsorted(pos["date"].values, side="left") + LAG       # trading day it becomes public
    pos = pos[loc < len(di)].copy()
    pos["known"] = di[loc[loc < len(di)]]
    pos["pct"] = pos["pct"].where(pos["pct"] >= 0.5, 0.0)              # below 0.5% = position closed
    # each (holder, ticker) position as a step function over days; several ISINs of one ticker add up
    last = pos.sort_values(["known", "date"]).groupby(["holder", "ticker", "isin", "known"])["pct"].last()
    total = pd.DataFrame(0.0, index=di, columns=tickers)
    count = pd.DataFrame(0.0, index=di, columns=tickers)
    for (h, t, isin), s in last.groupby(level=[0, 1, 2]):
        s = s.droplevel([0, 1, 2]).reindex(di).ffill().fillna(0.0)
        total[t] += s.values
        count[t] += (s.values > 0).astype(float)
    start = di[di.searchsorted(pos["known"].min())] if len(pos) else di[-1]
    total.loc[total.index < start] = np.nan
    count.loc[count.index < start] = np.nan
    return {"short_total": total, "short_n": count, "short_chg_21d": total - total.shift(21)}, start


# ---------------------------------------------------------------- hook into the lab
CAP, INFO = {}, {}
_orig_build = ts.build_dataset


def _capture(close, volume, mkt, mask, sector_of, keep_dates, *a, **k):
    CAP.update(close=close, mask=mask, sector_of=sector_of)
    return _orig_build(close, volume, mkt, mask, sector_of, keep_dates, *a, **k)


ts.build_dataset = _capture
_orig_load = rc.load_all


def load_v5(save_shared=False):
    df, dates, sets = _orig_load(save_shared)
    close, mask = CAP["close"], CAP["mask"]
    content, url = fca_download()
    (OUT / "fca_short_positions.xlsx").write_bytes(content)
    pos = fca_parse(content)
    isin_map = match_isins(pos, set(close.columns))
    isin_map.sort_values("rows", ascending=False).to_csv(OUT / "fca_isin_to_ticker.csv", index=False)
    feats, start = short_features(pos, isin_map, close.index, list(close.columns))
    mem = mask.loc[close.index >= start]
    covered = (feats["short_total"].loc[mem.index] > 0).astype(float).where(mem)
    INFO.update({
        "fca_url": url, "fca_rows": int(len(pos)), "fca_first_date": str(pos["date"].min().date()),
        "fca_last_date": str(pos["date"].max().date()), "features_start": str(start.date()),
        "isins": int(len(isin_map)), "isins_matched": int(isin_map["ticker"].notna().sum()),
        "rows_matched_pct": round(float(isin_map.loc[isin_map["ticker"].notna(), "rows"].sum() / isin_map["rows"].sum()), 3),
        "tickers_ever_shorted": int(isin_map["ticker"].nunique()),
        "member_days_with_short_pct_by_year": {str(y): round(float(v), 3) for y, v in
                                               covered.stack().groupby(level=0).mean().groupby(lambda d: d.year).mean().items()},
        "top_unmatched": isin_map[isin_map["ticker"].isna()].nlargest(25, "rows")[["issuer", "rows"]].values.tolist(),
    })
    ts.log("FCA info: " + json.dumps({k: v for k, v in INFO.items() if k != "top_unmatched"}))
    d = df.index.get_level_values("date")
    km = mask.loc[dates]
    names = []
    for k_, w in feats.items():
        df[k_] = w.loc[dates].where(km).unstack().swaplevel().reindex(df.index).astype("float32")
        df[f"xr_{k_}"] = df.groupby(d)[k_].rank(pct=True).astype("float32")
        names.append(f"xr_{k_}")
    sets["ranked_shorts"] = sets["ranked"] + names
    sets["ranked_shorts_raw"] = sets["ranked"] + names + list(feats)      # also the raw % (0 means "none disclosed")
    return df, dates, sets


# ---------------------------------------------------------------- scoring (dev only)
def score(tag, models):
    preds = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    close, mask, sector_of = CAP["close"], CAP["mask"], CAP["sector_of"]
    days = preds.index.get_level_values("date").unique().sort_values()
    days = days[days <= DEV_END]                                      # the 2024+ vault stays closed
    ret_next = close.pct_change(fill_method=None).shift(-1)
    members = mask.loc[days]
    fwd = (close.shift(-ts.H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)
    res = {}
    for m in models:
        wide = preds[m].unstack("ticker").reindex(days).reindex(columns=close.columns)
        smooth = wide.ewm(span=ts.SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())
        slopes = (ts.score_slopes(wide, fwd_ex, members), ts.score_slopes(smooth, fwd_ex, members))
        sh, cagr, vol, dd = [], [], [], []
        for ph in PHASES:
            r = ts.simulate(wide.iloc[ph:], smooth.iloc[ph:], ret_next, sector_of, members.iloc[ph:], daily=True, slopes=slopes)
            st = ts.stats(r)
            sh.append(round(st["Sharpe"], 3)); cagr.append(st["CAGR"]); vol.append(st["Volatility"]); dd.append(st["Max drawdown"])
        ic_days = days[::ts.H]
        ic = [wide.loc[d].corr(fwd.loc[d], method="spearman") for d in ic_days]
        res[m] = {"Sharpe_avg": round(float(np.mean(sh)), 3), "by_start": sh, "IC": round(float(np.nanmean(ic)), 4),
                  "CAGR": round(float(np.mean(cagr)), 4), "volatility": round(float(np.mean(vol)), 4),
                  "worst_drawdown": round(float(min(dd)), 3)}
        ts.log(f"[score] {m}: {res[m]}")
    base = res[models[0]]
    for m in models[1:]:
        wins = sum(a > b for a, b in zip(res[m]["by_start"], base["by_start"]))
        gain = round(res[m]["Sharpe_avg"] - base["Sharpe_avg"], 3)
        res[m]["vs_current"] = {"sharpe_gain": gain, "wins_of_5": wins, "ic_change": round(res[m]["IC"] - base["IC"], 4),
                                "passes_bar": bool(gain >= 0.10 and wins >= 4 and res[m]["IC"] >= base["IC"])}
    return {"period": [str(days[0].date()), str(days[-1].date())], "phases": PHASES, "models": res}


if __name__ == "__main__":
    rc.load_all = load_v5
    specs = {"ranked_lgbm": ("lgbm", "ranked"), "shorts_lgbm": ("lgbm", "ranked_shorts"),
             "shorts_raw_lgbm": ("lgbm", "ranked_shorts_raw")}
    rc.run(specs, "v5shorts", save_shared=False)
    out = {"data": INFO, "results": score("v5shorts", list(specs))}
    (OUT / "shorts_results.json").write_text(json.dumps(out, indent=2, default=str))
    ts.log("saved research/v5/shorts_results.json")
    print("RESULTS_JSON " + json.dumps(out, default=str), flush=True)      # also in the log (branch runs can't push)
