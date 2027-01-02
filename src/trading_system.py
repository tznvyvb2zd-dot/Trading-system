"""
UK trading system: FTSE 350, paper trading, £100.

Every weekday (GitHub Actions):
  * downloads FTSE 350 prices (point-in-time membership, incl. companies that later left the index)
  * re-scores every member with the current model
  * DAILY CHECK: sells any holding that has fallen out of the top BUFFER_RANK and swaps in the best-ranked
    replacement (keeps trading - and 0.5% stamp duty - low)
  * every ~21 trading days (monthly): re-runs the honest walk-forward backtest, picks the best model,
    and fully re-picks the top 10 (max 2 per sector)
  * writes data/results.json (for Claude) and docs/index.html (live dashboard)

Learning / research tool. Not financial advice.
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from earnings import EARN_FEATURES, earnings_features, fetch_earnings

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------- settings
ROOT = Path(os.environ.get("TS_ROOT", Path(__file__).resolve().parents[1]))
DATA, DOCS = ROOT / "data", ROOT / "docs"
UKDIR = ROOT / "data" / "uk"                      # membership + sector files (committed)
MEMBERSHIP = UKDIR / "ftse350_membership.csv"
SECTORS = UKDIR / "ftse350_sectors.csv"
BAD_CLOSES = DATA / "uk_bad_closes.csv"           # days whose Yahoo close was wrong (see fix_bad_closes)
BAD_CLOSE_GAP = 0.03                              # daily close vs last hourly price: normally within 1%

MARKET = "ISF.L"                                  # iShares Core FTSE 100: market proxy for features
BENCHMARKS = {"FTSE 100 tracker": "ISF.L", "FTSE 250 tracker": "MIDD.L"}
INDEX_OF = {"ISF.L": "^FTSE", "MIDD.L": "^FTMC"}   # fills days when Yahoo has no price for a tracker fund
STALE_DAYS = 4            # weekdays without new prices before a warning push (a long bank-holiday weekend is 3)
START = "2010-01-01"
H = 21                    # monthly re-pick + prediction horizon (trading days)
TRAIN_STEP = 5            # train on every 5th day (overlapping monthly targets add little)
RETRAIN_EVERY = 126       # walk-forward: retrain every ~6 months
MIN_TRAIN = 504           # ~2 years before the first prediction

START_CAPITAL = 100.0     # £
BUY_COST_BPS = 60         # 0.5% stamp duty (SDRT) + ~0.1% spread on every UK share purchase
SELL_COST_BPS = 10        # ~0.1% spread on sales (no stamp duty)
TOP_N = 15                # 19 Dec 2026: 15 beat 10 by ~+0.10 Sharpe in 9 of 10 start dates (research_v9/v9b)
WEIGHT_TOP, WEIGHT_BOTTOM = 0.14, 0.06   # conviction sizing: best pick 14% ... 10th pick 6% (straight line by rank)
MAX_PER_SECTOR = 2
BUFFER_RANK = 75          # daily check: sell a holding only if its smoothed rank drops below this (5 x TOP_N)
SMOOTH_DAYS = 10          # daily check uses a 10-day smoothed score (ignores one-day noise)
MAX_SWAPS_PER_DAY = 2     # limits trading (each swap costs ~0.7% incl. stamp duty)
RANDOM_CURVE = "Random stocks (typical)"
N_RANDOM = 20             # honesty check: random portfolios run under exactly the same rules
RISK_FREE = 0.0375            # Bank of England Bank Rate (Black-Scholes default and Sharpe for Markowitz)
HURDLE = (BUY_COST_BPS + SELL_COST_BPS) / 1e4   # tax rule: a swap must be expected to earn more than its ~0.7% cost
CLEAR_OUT_PCT = 0.5       # ... except that a holding ranked in the bottom half of the index can always be swapped for a better one.
                          # 23 Dec 2026 (research_v12, dev 2012-2023): Sharpe 0.57 vs 0.50, ahead in 9 of 10 tests, ~61 vs 14 swaps a year
DROP_DAY = -0.08          # sudden-drop alert: down 8%+ in a day ...
DROP_TOTAL = -0.15        # ... or 15%+ since bought; SELL if the raw (unsmoothed) rank is also worse than BUFFER_RANK
ENSEMBLE_SEEDS = list(range(10))   # "LightGBM ranked" = average of 10 seeds (see SeedEnsemble)
SIGNAL_MODEL = os.environ.get("TS_SIGNAL_MODEL", "LightGBM ranked")   # fixed in advance (no picking the best afterwards)

AS_OF = os.environ.get("AS_OF")
FORCE_REBALANCE = os.environ.get("FORCE_REBALANCE", "").lower() in ("1", "true", "yes")
USE_EARNINGS = os.environ.get("TS_EARNINGS", "1") != "0"

# "LightGBM ranked" = the model-lab winner (Nov 2026): every stock-level feature ranked against the rest of the
# market each day. "LightGBM + earnings" is the previous live model, kept as a comparison.
ML_MODELS = ["LightGBM ranked", "LightGBM + earnings" if USE_EARNINGS else "LightGBM"]
SCORES = ML_MODELS + ["Momentum rule"]
ENSEMBLES = {}


def log(msg: str) -> None:
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def read_json(p, default):
    return json.loads(p.read_text()) if p.exists() else default


def write_json(p, obj):
    p.write_text(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------- data
def load_membership(dates):
    mem = pd.read_csv(MEMBERSHIP, parse_dates=["date"]).sort_values("date")
    sets = [set(s.split(",")) for s in mem["tickers"].fillna("")]
    tickers = sorted(set().union(*sets) - {""})
    rows = pd.DataFrame([[t in s for t in tickers] for s in sets], index=mem["date"].values, columns=tickers)
    mask = rows.reindex(dates, method="ffill").fillna(False).astype(bool)
    sec = pd.read_csv(SECTORS)
    return mask, tickers, dict(zip(sec["ticker"], sec["sector"]))


def _download(tickers, start=START):
    r = yf.download(list(tickers), start=start, auto_adjust=True, progress=False, threads=True)
    c, v = r["Close"], r["Volume"]
    if isinstance(c, pd.Series):
        c, v = c.to_frame(tickers[0]), v.to_frame(tickers[0])
    return c, v


def download_all(tickers, chunk=100):
    closes, vols = [], []
    for i in range(0, len(tickers), chunk):
        part = tickers[i:i + chunk]
        for attempt in range(3):
            try:
                c, v = _download(part); break
            except Exception as e:  # noqa: BLE001
                log(f"download retry {attempt + 1} ({e})")
        else:
            continue
        closes.append(c); vols.append(v)
        log(f"downloaded {min(i + chunk, len(tickers))}/{len(tickers)}")
    c, v = pd.concat(closes, axis=1), pd.concat(vols, axis=1)
    return c.loc[:, ~c.columns.duplicated()], v.loc[:, ~v.columns.duplicated()]


def clean_prices(close):
    """Fix Yahoo's pence/pound unit flips (x100 jumps) and one-day spikes on London prices."""
    c = close.copy()
    for t in c.columns:
        s = c[t].dropna()
        if len(s) < 3:
            continue
        v = s.values.astype(float)
        ratio = v[1:] / v[:-1]
        for i in np.where((ratio > 50) | (ratio < 0.02))[0]:          # persistent unit change: rescale history
            f = v[i + 1] / v[i]
            v[: i + 1] *= f
        r = v[1:] / v[:-1]
        spike = np.where(((r[:-1] > 3) & (r[1:] < 0.4)) | ((r[:-1] < 0.33) & (r[1:] > 2.5)))[0] + 1
        v[spike] = np.nan                                              # one-day spikes that reverse
        c.loc[s.index, t] = v
    return c


def fill_blank_closes(close, volume, members, window=30):
    """On 23 Dec 2026 Yahoo listed the day's volume for every stock but left the closes blank, even the next morning.
    Fill recent blanks on finished days that traded with the last hourly price of that day (normally within 1% of the close)."""
    c = close.copy()
    days = closed_days(c.index[c.index > c.index[-1] - pd.Timedelta(days=window)])
    live = [t for t in members if t in c.columns]
    blank = c.loc[days, live].isna() & (volume.loc[days, live] > 0)
    blank = blank.loc[blank.any(axis=1), blank.any(axis=0)]
    if blank.empty:
        return c
    try:
        hourly = yf.download(list(blank.columns), start=blank.index[0].strftime("%Y-%m-%d"), interval="60m",
                             auto_adjust=False, progress=False, threads=True)["Close"]
        hourly = hourly.groupby(hourly.index.tz_convert("Europe/London").date).last()
        hourly.index = pd.to_datetime(hourly.index)
        fill = hourly.reindex(index=blank.index, columns=blank.columns).where(blank)
    except Exception as e:  # noqa: BLE001
        log(f"hourly prices for blank closes failed ({e}); leaving them blank")
        return c
    c.loc[blank.index, blank.columns] = c.loc[blank.index, blank.columns].fillna(fill)
    log("filled blank closes from hourly prices: " + ", ".join(f"{d.date()} x{n}" for d, n in fill.notna().sum(axis=1).items()))
    return c


def fix_bad_closes(close, members, dates, window=30):
    """On 21 Dec 2026 Yahoo gave the net asset value instead of the share price as the close of ~80 investment trusts.
    Check recent closes against the last hourly price of the same day and use that where they clearly disagree.
    Corrected days are remembered in BAD_CLOSES, and blanked once they are too old to check."""
    c = close.copy()
    start = dates[-1] - pd.Timedelta(days=window)
    bad = pd.read_csv(BAD_CLOSES, parse_dates=["date"]) if BAD_CLOSES.exists() else pd.DataFrame(columns=["date", "ticker"])
    for d, t in zip(bad["date"], bad["ticker"]):
        if d < start and t in c.columns and d in c.index:
            c.loc[d, t] = np.nan
    try:
        kw = dict(start=start.strftime("%Y-%m-%d"), auto_adjust=False, progress=False, threads=True)
        live = [t for t in members if t in c.columns]
        daily = yf.download(live, **kw)["Close"]
        hourly = yf.download(live, interval="60m", **kw)["Close"]
        hourly = hourly.groupby(hourly.index.tz_convert("Europe/London").date).last()
        hourly.index = pd.to_datetime(hourly.index)
        ratio = (hourly.reindex(index=daily.index, columns=daily.columns) / daily).reindex(dates[dates >= start]).stack()
        ratio = ratio[((ratio - 1).abs() > BAD_CLOSE_GAP) & ratio.between(0.2, 5)]        # x100 = pence/pounds, see clean_prices
    except Exception as e:  # noqa: BLE001
        log(f"hourly price check failed ({e}); using the daily closes as they are")
        return c
    for (d, t), k in ratio.items():
        c.loc[d, t] *= k
    if len(ratio):
        log(f"corrected {len(ratio)} closes that disagree with the hourly prices: "
            + ", ".join(f"{d.date()} x{n}" for d, n in ratio.groupby(level=0).size().items()))
        new = pd.DataFrame(list(ratio.index), columns=["date", "ticker"])
        bad = new if bad.empty else pd.concat([bad, new])
        bad.drop_duplicates().sort_values(["date", "ticker"]).to_csv(BAD_CLOSES, index=False)
    return c


def market_data():
    want = list(dict.fromkeys([MARKET] + list(BENCHMARKS.values())))
    b, missing = pd.DataFrame(), want
    for attempt in range(4):                                # Yahoo sometimes drops a ticker: retry the missing ones
        try:
            got, _ = _download(missing)
            b = got.reindex(columns=missing).combine_first(b) if len(b) else got
        except Exception as e:  # noqa: BLE001
            log(f"benchmark download failed ({e}); retrying")
        missing = [t for t in want if t not in b or b[t].notna().sum() < 500]
        if not missing:
            break
        time.sleep(10 * (attempt + 1))
    if missing:
        raise RuntimeError(f"benchmark prices missing from Yahoo: {missing}")   # fail loudly rather than publish blanks
    # a trading day counts if ANY benchmark fund has a price (one fund's Yahoo feed is sometimes a day late);
    # main() still drops a day if fewer than half the stocks have prices for it
    dates = b[list(dict.fromkeys([MARKET] + list(BENCHMARKS.values())))].dropna(how="all").index
    dates = closed_days(dates)
    return dates, b.reindex(dates).ffill()


def closed_days(dates):
    """Drop days that have no closing price yet (or, with AS_OF, days after it)."""
    if AS_OF:
        return dates[dates <= pd.Timestamp(AS_OF)]
    from zoneinfo import ZoneInfo
    now = datetime.now(ZoneInfo("Europe/London"))
    if len(dates) and dates[-1].date() >= now.date() and (now.hour, now.minute) < (16, 45):
        dates = dates[dates.date < now.date()]              # London still open: today's bar isn't a close yet
    return dates


def add_missing_days(dates, bench, close, volume, members, window=20):
    """Yahoo sometimes has no tracker-fund prices for a day London was open (18 + 21 Dec 2026), which hid the day completely.
    Add recent days on which most index members traded, and on days the funds lack a close use their last hourly price, or else move them in line with their index."""
    recent = closed_days(close.index[close.index > dates[-1] - pd.Timedelta(days=window)])
    live = [t for t in members if t in close.columns]
    traded = (close.loc[recent, live].notna() & (volume.loc[recent, live] > 0)).mean(axis=1) >= 0.5
    extra = recent[traded.values].difference(dates)
    if len(extra):
        log(f"tracker funds have no price for {', '.join(str(d.date()) for d in extra)}: using the stocks' trading days")
    dates = dates.union(extra)
    bench = bench.reindex(dates)
    try:
        start = (dates[-1] - pd.Timedelta(days=2 * window)).strftime("%Y-%m-%d")
        got, _ = _download(list(INDEX_OF) + list(INDEX_OF.values()), start=start)
        got = got.reindex(dates[dates > dates[-1] - pd.Timedelta(days=window)])
        funds = list(INDEX_OF)
        if got[funds].isna().any(axis=None):                # first choice: the fund's own last hourly price that day
            hourly = yf.download(funds, start=start, interval="60m", auto_adjust=False, progress=False)["Close"]
            hourly = hourly.groupby(hourly.index.tz_convert("Europe/London").date).last()
            hourly.index = pd.to_datetime(hourly.index)
            fill = hourly.reindex(index=got.index, columns=funds).where(got[funds].isna()).stack().dropna()
            for (d, fund), px in fill.items():
                got.loc[d, fund] = bench.loc[d, fund] = px
                log(f"{fund} {d.date()}: no close, using the last hourly price {px:.2f}")
        for fund, idx in INDEX_OF.items():
            for d in got.index[got[fund].isna() & got[idx].notna()]:
                known = got.index[(got.index < d) & got[fund].notna() & got[idx].notna()]
                if len(known):
                    bench.loc[d, fund] = got.loc[known[-1], fund] * got.loc[d, idx] / got.loc[known[-1], idx]
                    log(f"{fund} {d.date()}: no price, estimated {bench.loc[d, fund]:.2f} from {idx}")
    except Exception as e:  # noqa: BLE001
        log(f"index download failed ({e}); carrying the last tracker prices forward")
    return dates, bench.ffill()


def my_portfolio(nav):
    """Your real amount (docs/my_portfolio.json) grown in line with the paper portfolio since your start date."""
    cfg = read_json(DOCS / "my_portfolio.json", {})
    amt, start = float(cfg.get("amount_gbp") or 0), str(cfg.get("start_date") or "")
    if not amt:
        return None
    since = nav[nav["date"] >= start]
    value = amt * float(since["portfolio_gbp"].iloc[-1] / since["portfolio_gbp"].iloc[0]) if len(since) else amt
    return {"amount_gbp": amt, "start_date": start, "value_gbp": round(value, 2),
            "return": round(value / amt - 1, 4), "tracking": len(since) > 0}


# ---------------------------------------------------------------- features
OLD_FEATURES = ["ret_5d", "ret_20d", "ret_60d", "rel_strength_20d", "vol_20d", "ma_gap_20_50",
                "dist_200ma", "rsi_14", "volume_z", "mkt_ret_20d", "mkt_vol_20d"]
RANKED = ["ret_5d", "ret_20d", "ret_60d", "vol_20d", "rsi_14", "dist_52w_high"]
NEW_FEATURES = ["ret_1d", "mom_12_1", "dist_52w_high", "max_ret_20d", "beta_60d", "sector_mom_60d",
                "vs_sector_60d", "days_into_quarter"] + [f"rank_{k}" for k in RANKED]
FEATURES = OLD_FEATURES + NEW_FEATURES
EXTRA_FEATURES = ["idio_vol_60d", "vol_252d", "downside_vol_60d", "skew_60d", "amihud_60d", "turnover_trend",
                  "resid_mom_12_1", "vol_adj_mom", "seasonality", "dist_52w_low", "mkt_corr_60d", "vs_sector_20d", "ret_120d"]
MARKET_LEVEL = ["days_into_quarter", "mkt_ret_20d", "mkt_vol_20d"]
STOCK_LEVEL = [c for c in FEATURES + EXTRA_FEATURES if c not in MARKET_LEVEL and not c.startswith("rank_")]
RANKED_SET = [f"xr_{c}" for c in STOCK_LEVEL] + MARKET_LEVEL


def extra_features(close, volume, mkt, mask, sector_of):
    """Model-lab features (may be missing early in a stock's history; never used to drop rows)."""
    r1, m1 = close.pct_change(fill_method=None), mkt.pct_change()
    sectors = np.array([sector_of.get(t, "Unknown") for t in close.columns])
    var_m60, var_m252 = m1.rolling(60).var(), m1.rolling(252).var()
    beta60 = r1.rolling(60).cov(m1).div(var_m60, axis=0)
    beta252 = r1.rolling(252).cov(m1).div(var_m252, axis=0)
    vol252 = r1.rolling(252).std()
    mom = close.shift(21) / close.shift(252) - 1
    mkt_mom = mkt.shift(21) / mkt.shift(252) - 1
    seas = pd.concat([close.shift(252 * k - 21) / close.shift(252 * k) - 1 for k in range(1, 6)],
                     keys=range(5)).groupby(level=1).mean().reindex(close.index)     # same month in past years
    seas_n = sum(close.shift(252 * k).notna().astype(int) for k in range(1, 6))
    ret20 = close.pct_change(20, fill_method=None)
    f = {
        "idio_vol_60d": (r1.rolling(60).var() - beta60.pow(2).mul(var_m60, axis=0)).clip(lower=0) ** 0.5,
        "vol_252d": vol252,
        "downside_vol_60d": r1.clip(upper=0).pow(2).rolling(60).mean() ** 0.5,
        "skew_60d": r1.rolling(60).skew(),
        "amihud_60d": np.log1p((r1.abs() / (close * volume).replace(0, np.nan)).rolling(60, min_periods=20).mean() * 1e6),
        "turnover_trend": volume.rolling(20).mean() / volume.rolling(252).mean().replace(0, np.nan),
        "resid_mom_12_1": mom - beta252.mul(mkt_mom, axis=0),
        "vol_adj_mom": mom / (vol252 * np.sqrt(252)),
        "seasonality": seas.where(seas_n >= 2),
        "dist_52w_low": close / close.rolling(252).min() - 1,
        "mkt_corr_60d": r1.rolling(60).corr(m1),
        "vs_sector_20d": ret20 - ret20.where(mask).T.groupby(sectors).transform("mean").T,
        "ret_120d": close.pct_change(120, fill_method=None),
    }
    return {k: v.replace([np.inf, -np.inf], np.nan) for k, v in f.items()}


def rsi(prices, n=14):
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def build_dataset(close, volume, mkt, mask, sector_of, keep_dates, earn_f=None, extra=None):
    cols = close.columns
    r1, mkt_r1 = close.pct_change(fill_method=None), mkt.pct_change()
    mkt_ret20, mkt_vol20 = mkt.pct_change(20), mkt_r1.rolling(20).std()
    sectors = np.array([sector_of.get(t, "Unknown") for t in cols])
    bc = lambda s: pd.DataFrame(np.repeat(s.values[:, None], len(cols), axis=1), index=close.index, columns=cols)
    f = {
        "ret_5d": close.pct_change(5, fill_method=None), "ret_20d": close.pct_change(20, fill_method=None),
        "ret_60d": close.pct_change(60, fill_method=None), "vol_20d": r1.rolling(20).std(),
        "ma_gap_20_50": close.rolling(20).mean() / close.rolling(50).mean() - 1,
        "dist_200ma": close / close.rolling(200).mean() - 1, "rsi_14": rsi(close),
        "volume_z": (volume - volume.rolling(20).mean()) / volume.rolling(20).std(),
        "ret_1d": r1, "mom_12_1": close.shift(21) / close.shift(252) - 1,
        "dist_52w_high": close / close.rolling(252).max() - 1, "max_ret_20d": r1.rolling(20).max(),
        "beta_60d": r1.rolling(60).cov(mkt_r1).div(mkt_r1.rolling(60).var(), axis=0),
    }
    f["rel_strength_20d"] = f["ret_20d"].sub(mkt_ret20, axis=0)
    f["mkt_ret_20d"], f["mkt_vol_20d"] = bc(mkt_ret20), bc(mkt_vol20)
    f["sector_mom_60d"] = f["ret_60d"].where(mask).T.groupby(sectors).transform("mean").T
    f["vs_sector_60d"] = f["ret_60d"] - f["sector_mom_60d"]
    f["days_into_quarter"] = bc(pd.Series((close.index - close.index.to_period("Q").start_time).days, index=close.index))
    for k in RANKED:
        f[f"rank_{k}"] = f[k].where(mask).rank(axis=1, pct=True)
    f.update(extra or {})                                   # optional extra features (wide frames), e.g. dividends

    fwd = close.shift(-H) / close - 1                     # FUTURE return: training label only
    fwd_m = fwd.where(mask)
    target = fwd_m.gt(fwd_m.median(axis=1), axis=0).astype(float).where(fwd_m.notna())

    km = mask.loc[keep_dates]
    to_long = lambda w: w.loc[keep_dates].where(km).unstack().swaplevel()
    df = pd.concat({k: to_long(f[k]).astype("float32") for k in FEATURES}, axis=1)
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    if earn_f is not None:
        for k in EARN_FEATURES:
            df[k] = to_long(earn_f[k]).reindex(df.index).fillna(0).astype("float32")
    for k, w in extra_features(close, volume, mkt, mask, sector_of).items():
        df[k] = to_long(w).reindex(df.index).astype("float32")
    dd = df.index.get_level_values(0)
    for c in STOCK_LEVEL:                                   # rank each feature against the market that day
        df[f"xr_{c}"] = df.groupby(dd)[c].rank(pct=True).astype("float32")
    df["fwd_ret"] = to_long(fwd).reindex(df.index)
    df["target"] = to_long(target).reindex(df.index)
    df.index.names = ["date", "ticker"]
    return df.sort_index()


def feats_for(name):
    if "ranked" in name:
        return RANKED_SET + (EARN_FEATURES if USE_EARNINGS else [])
    return FEATURES + EARN_FEATURES if "earnings" in name else FEATURES


def make_models():
    import lightgbm as lgb
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000))
    gbm = lambda seed=42: lgb.LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
                                             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                                             random_state=seed, verbose=-1)
    pick = lambda name: (lr() if name.startswith(("Logistic", "LR"))
                         else SeedEnsemble(gbm, ENSEMBLE_SEEDS) if name == "LightGBM ranked" else gbm())
    return {name: pick(name) for name in ML_MODELS}


class SeedEnsemble:
    """Same model trained with several random seeds; each copy's scores are ranked across stocks within each day,
    then averaged (Gu, Kelly & Xiu 2020). Chosen 19 Dec 2026: single seeds scored Sharpe 0.34-0.56 on dev
    2012-2023, the 10-seed average 0.49 with a higher IC, so the picks no longer depend on one seed's luck."""

    def __init__(self, make, seeds):
        self.models = [make(s) for s in seeds]

    def fit(self, X, y):
        for m in self.models:
            m.fit(X, y)
        return self

    def predict_proba(self, X):
        by = X.index.get_level_values("date") if "date" in (X.index.names or []) else np.zeros(len(X))
        ranks = [pd.Series(m.predict_proba(X)[:, 1], index=X.index).groupby(by).rank(pct=True).values
                 for m in self.models]
        p = np.mean(ranks, axis=0)
        return np.column_stack([1 - p, p])


def add_derived(p):
    for ens, parts in ENSEMBLES.items():
        if all(c in p for c in parts):
            p[ens] = p[parts].mean(axis=1)
    p["Momentum rule"] = p["ret_60d"]
    return p


def walk_forward(df, dates, train_set):
    """Train on the past only (gap = H days), predict EVERY day of the next ~6 months."""
    lab = df.dropna(subset=["target"])
    lab = lab[lab.index.get_level_values("date").isin(train_set)]
    lab_d, all_d = lab.index.get_level_values("date"), df.index.get_level_values("date")
    outs = []
    for start in range(MIN_TRAIN, len(dates), RETRAIN_EVERY):
        window = dates[start:start + RETRAIN_EVERY]
        test = df[(all_d >= window[0]) & (all_d <= window[-1])]
        if test.empty:
            continue
        train = lab[lab_d <= dates[start - H - 1]]
        out = test[["ret_60d"]].copy()
        for name, m in make_models().items():
            m.fit(train[feats_for(name)], train["target"])
            out[name] = m.predict_proba(test[feats_for(name)])[:, 1].astype("float32")
        outs.append(out)
        log(f"walk-forward: trained to {dates[start - H - 1].date()}")
    preds = add_derived(pd.concat(outs))
    return preds, df.loc[preds.index, ["target"]]


# ---------------------------------------------------------------- portfolio rules
def pick_with_caps(ranked, n, cap, sector_of, held=()):
    picks, count = [], {}
    for t in held:
        s = sector_of.get(t, "Unknown"); count[s] = count.get(s, 0) + 1
    for t in ranked:
        if t in held or t in picks:
            continue
        s = sector_of.get(t, "Unknown")
        if cap and s != "Unknown" and count.get(s, 0) >= cap:
            continue
        picks.append(t); count[s] = count.get(s, 0) + 1
        if len(picks) == n:
            break
    return picks


def fill_up(names, ranked, sector_of):
    """If fewer than TOP_N are held (e.g. after TOP_N went up), add the best-ranked stocks not yet held."""
    names = list(names)
    if len(names) >= TOP_N:
        return names
    return names + pick_with_caps(ranked, TOP_N - len(names), MAX_PER_SECTOR, sector_of, held=names)


def conviction_weights(names, scores):
    """Monthly target weights: straight line by the model's rank within the picks, WEIGHT_TOP (best) down to
    WEIGHT_BOTTOM. Chosen 19 Dec 2026 (research_v8_weights, dev 2012-2023, 10-seed model): Sharpe 0.457 vs 0.439 for
    equal amounts, ahead in 4 of 5 start dates; a small gain, so treat it as 'doesn't hurt' rather than proven."""
    names = list(names)
    sc = pd.Series(scores).reindex(names).astype(float).fillna(-np.inf)
    order = sc.rank(ascending=False, method="first") - 1                 # 0 = best
    w = WEIGHT_TOP - (WEIGHT_TOP - WEIGHT_BOTTOM) * order / max(len(names) - 1, 1)
    return w / w.sum()


def drop_sells(weights, day_ret, since_entry, raw_scores):
    """Sudden drop + model agrees: down DROP_DAY today (or DROP_TOTAL since bought) AND raw rank worse than BUFFER_RANK."""
    raw_rank = raw_scores.rank(ascending=False)
    hit = [t for t in weights.index
           if (day_ret.get(t, 0) <= DROP_DAY or since_entry.get(t, 0) <= DROP_TOTAL)]
    return [t for t in hit if raw_rank.get(t, 1e9) > BUFFER_RANK], hit


def daily_swaps(weights, scores_today, sector_of, forced=()):
    """Daily check: holdings ranked worse than BUFFER_RANK (or no longer in the index) are swapped out.
    `forced` (sudden-drop sells) always go, on top of the normal max-swaps limit."""
    ranks = scores_today.rank(ascending=False)
    normal = sorted([t for t in weights.index if t not in forced and (t not in ranks.index or ranks[t] > BUFFER_RANK)],
                    key=lambda t: -ranks.get(t, 1e9))[:MAX_SWAPS_PER_DAY]                  # worst first
    out = list(forced) + normal
    swaps = []
    candidates = [c for c in scores_today.sort_values(ascending=False).index if c not in out]   # never re-buy a stock being sold
    for t in out:
        keep = [h for h in weights.index if h != t and h not in [s[0] for s in swaps]]
        repl = pick_with_caps(candidates, 1, MAX_PER_SECTOR, sector_of, held=keep + [s[1] for s in swaps])
        if repl:
            swaps.append((t, repl[0]))
    return swaps, ranks


def score_slopes(score_w, fwd_ex, members):
    """How much extra next-month return a better rank has delivered so far (pooled OLS slope of the next-21-day
    excess return on score percentile). Uses only rows whose outcome was already known on each day (lag H+1)."""
    pct = score_w.where(members).rank(axis=1, pct=True)
    y = fwd_ex.where(pct.notna()); x = pct.where(y.notna())
    agg = pd.DataFrame({"n": x.notna().sum(1), "sx": x.sum(1), "sy": y.sum(1), "sxy": (x * y).sum(1), "sxx": (x * x).sum(1)})
    c = agg.cumsum().shift(H + 1)
    known_days = agg["n"].gt(0).cumsum().shift(H + 1)
    slope = (c.n * c.sxy - c.sx * c.sy) / (c.n * c.sxx - c.sx ** 2)
    return slope.where(known_days >= 126), pct


def tax_check(old, new, pct, slope, forced=()):
    """(go_ahead, expected_gain). Swap only if slope x rank improvement beats the ~0.7% round-trip cost.
    A holding ranked in the bottom half of the index (CLEAR_OUT_PCT) goes for any expected gain above zero.
    Forced sells (sudden drop, left the index) and days without a calibration always go ahead."""
    if old in forced or slope is None or not np.isfinite(slope) or pd.isna(pct.get(old)) or pd.isna(pct.get(new)):
        return True, None
    gain = float(slope * (pct[new] - pct[old]))
    return gain > (0.0 if pct[old] < CLEAR_OUT_PCT else HURDLE), gain


def swap_reason(new, gain):
    if gain is None:
        return ""
    why = f"beats the {HURDLE:.1%} tax" if gain > HURDLE else "old stock was in the bottom half of the rankings"
    return f"{new.replace('.L', '')} expected {gain:+.1%} better, {why}"


def monthly_swaps(held, ranked, pct, slope, live, sector_of):
    """Tax-aware monthly re-pick: for each holding that dropped out of the top picks (worst first), find the best
    replacement and swap only if the expected gain beats the tax. Holdings that left the index are always swapped."""
    picks = pick_with_caps(ranked, TOP_N, MAX_PER_SECTOR, sector_of)
    outs = sorted([t for t in held if t not in picks], key=lambda t: pct.get(t, -1) if pd.notna(pct.get(t)) else -1)
    cands = [t for t in ranked if t not in held]
    cur, swaps, kept = list(held), [], []
    for old in outs:
        keep = [h for h in cur if h != old]
        repl = pick_with_caps(cands, 1, MAX_PER_SECTOR, sector_of, held=keep)
        if not repl:
            continue
        forced = [old] if old not in live else []
        ok, gain = tax_check(old, repl[0], pct, slope, forced)
        if ok:
            swaps.append((old, repl[0], gain)); cur = keep + [repl[0]]; cands.remove(repl[0])
        else:
            kept.append((old, repl[0], gain))
    return swaps, kept


def simulate(score_w, smooth_w, ret_next, sector_of, members, daily=True, tax=True, slopes=None):
    """Day-by-day backtest with stamp duty. Monthly re-pick on raw scores; if `daily`, a daily check on SMOOTHED
    scores (+ sudden-drop rule) in between. If `tax`, swaps must beat the ~0.7% cost (see tax_check)."""
    days = score_w.index
    (slope_r, pct_r), (slope_s, pct_s) = slopes if tax else ((None, None), (None, None))
    w = pd.Series(dtype=float)
    out, growth, last_r = {}, {}, pd.Series(dtype=float)
    for i, d in enumerate(days[:-1]):
        live = members.columns[members.loc[d].values]
        cost = 0.0
        if i % H == 0:
            s = score_w.loc[d].dropna(); s = s[s.index.isin(live)]
            if s.empty:
                continue
            ranked = s.sort_values(ascending=False).index
            b = slope_r.get(d, np.nan) if tax else np.nan
            if w.empty or not np.isfinite(b):
                names = pick_with_caps(ranked, TOP_N, MAX_PER_SECTOR, sector_of)
            else:
                swaps, _ = monthly_swaps(list(w.index), ranked, pct_r.loc[d], b, set(live), sector_of)
                gone = {o for o, _, _ in swaps}
                names = [t for t in w.index if t not in gone] + [n for _, n, _ in swaps]
                names = fill_up(names, ranked, sector_of)
            new = conviction_weights(names, s)
            diff = new.sub(w, fill_value=0)
            cost = diff.clip(lower=0).sum() * BUY_COST_BPS / 1e4 + (-diff.clip(upper=0)).sum() * SELL_COST_BPS / 1e4
            w = new
            growth = {t: growth.get(t, 1.0) for t in w.index}
        elif daily and len(w):
            sm = smooth_w.loc[d].dropna(); sm = sm[sm.index.isin(live)]
            if not sm.empty:
                raw = score_w.loc[d].dropna(); raw = raw[raw.index.isin(live)]
                forced, _ = drop_sells(w, last_r, {t: g - 1 for t, g in growth.items()}, raw)
                for old, new_t in daily_swaps(w, sm, sector_of, forced)[0]:
                    if tax and not tax_check(old, new_t, pct_s.loc[d], slope_s.get(d, np.nan), forced)[0]:
                        continue
                    val = w.pop(old); w[new_t] = val; growth.pop(old, None); growth[new_t] = 1.0
                    cost += val * (BUY_COST_BPS + SELL_COST_BPS) / 1e4
        if w.empty:
            continue
        r = ret_next.loc[d, w.index].fillna(0.0)
        gross = float((w * r).sum())
        out[d] = gross - cost
        w = w * (1 + r) / (1 + gross)                               # weights drift with prices
        last_r = r                                                  # tomorrow's "today's move"
        for t in w.index:
            growth[t] = growth.get(t, 1.0) * (1 + r[t])
    return pd.Series(out)


def stats(r, ppy=252):
    eq = (1 + r).cumprod()
    return {"CAGR": float(eq.iloc[-1] ** (ppy / len(r)) - 1), "Volatility": float(r.std() * np.sqrt(ppy)),
            "Sharpe": float(r.mean() / r.std() * np.sqrt(ppy)), "Max drawdown": float((eq / eq.cummax() - 1).min()),
            "£100 grew to": float(eq.iloc[-1] * 100)}


def run_backtest(preds, targets, close, bench, mask, sector_of):
    from sklearn.metrics import roc_auc_score
    ret_next = close.pct_change(fill_method=None).shift(-1)
    days = preds.index.get_level_values("date").unique().sort_values()
    members = mask.loc[days]
    fwd = (close.shift(-H) / close - 1).reindex(days).where(members)
    fwd_ex = fwd.sub(fwd.mean(axis=1), axis=0)                      # next-month return vs the average member
    curves, notax, calibration = {}, {}, {}
    for s in SCORES:
        wide = preds[s].unstack("ticker").reindex(days)
        smooth = wide.ewm(span=SMOOTH_DAYS, min_periods=1).mean().where(wide.notna())      # past days only
        slopes = (score_slopes(wide, fwd_ex, members), score_slopes(smooth, fwd_ex, members))
        last = lambda x: float(x.dropna().iloc[-1]) if x.notna().any() else None
        calibration[s] = {"raw": last(slopes[0][0]), "smooth": last(slopes[1][0])}
        curves[f"{s} · monthly"] = simulate(wide, smooth, ret_next, sector_of, members, daily=False, slopes=slopes)
        curves[f"{s} · daily check"] = simulate(wide, smooth, ret_next, sector_of, members, daily=True, slopes=slopes)
        notax[s] = stats(simulate(wide, smooth, ret_next, sector_of, members, daily=True, tax=False))
        log(f"simulated {s}")
    # Honesty check: random scores, same rules (monthly re-pick + daily check + tax rule + sector caps)
    rng, template, rand = np.random.default_rng(7), preds[SCORES[0]].unstack("ticker").reindex(days), []
    for _ in range(N_RANDOM):
        rw = pd.DataFrame(rng.random(template.shape), index=days, columns=template.columns).where(template.notna())
        sm = rw.ewm(span=SMOOTH_DAYS, min_periods=1).mean().where(rw.notna())
        r = simulate(rw, sm, ret_next, sector_of, members, daily=True,
                     slopes=(score_slopes(rw, fwd_ex, members), score_slopes(sm, fwd_ex, members)))
        rand.append((stats(r)["Sharpe"], r))
    rand.sort(key=lambda x: x[0])
    curves[RANDOM_CURVE] = rand[len(rand) // 2][1]                  # the typical (median) random portfolio
    log(f"random portfolios: Sharpe {rand[0][0]:.2f} to {rand[-1][0]:.2f}")
    curves["Equal-weight (all)"] = _equal_weight(members, ret_next)
    idx = curves["Equal-weight (all)"].index
    for name, tk in BENCHMARKS.items():
        curves[name] = bench[tk].pct_change().shift(-1).reindex(idx).fillna(0)
    table = {k: {m: round(v, 4) for m, v in stats(r).items()} for k, r in curves.items()}
    sc = preds.join(targets).dropna(subset=["target"])
    auc = {m: round(float(roc_auc_score(sc["target"], sc[m])), 4) for m in SCORES}
    yearly = {k: {str(y): round(float(v), 4) for y, v in ((1 + r).groupby(r.index.year).prod() - 1).items()}
              for k, r in curves.items()}
    growth = {k: {d.strftime("%Y-%m-%d"): round(float(v), 2) for d, v in ((1 + r).cumprod() * 100).iloc[::5].items()}
              for k, r in curves.items()}
    daily_vs_monthly = [{"model": s, "sharpe_monthly": table[f"{s} · monthly"]["Sharpe"],
                         "sharpe_daily": table[f"{s} · daily check"]["Sharpe"],
                         "sharpe_daily_no_tax_rule": round(notax[s]["Sharpe"], 4),
                         "cagr_monthly": table[f"{s} · monthly"]["CAGR"],
                         "cagr_daily": table[f"{s} · daily check"]["CAGR"]} for s in SCORES]
    return {"table": table, "auc": auc, "calibration": calibration, "random_sharpes": [round(x[0], 4) for x in rand], "yearly": yearly, "growth": growth, "daily_vs_monthly": daily_vs_monthly,
            "period": [idx[0].strftime("%Y-%m-%d"), idx[-1].strftime("%Y-%m-%d")]}


def _equal_weight(members, ret_next):
    """Own every FTSE 350 member equally, rebalanced monthly (with stamp duty on the top-ups)."""
    out, w = {}, pd.Series(dtype=float)
    for i, d in enumerate(members.index[:-1]):
        cost = 0.0
        if i % H == 0:
            names = members.columns[members.loc[d].values]
            names = [t for t in names if pd.notna(ret_next.loc[d, t])]
            new = pd.Series(1 / len(names), index=names)
            diff = new.sub(w, fill_value=0)
            cost = diff.clip(lower=0).sum() * BUY_COST_BPS / 1e4 + (-diff.clip(upper=0)).sum() * SELL_COST_BPS / 1e4
            w = new
        r = ret_next.loc[d, w.index].fillna(0.0)
        g = float((w * r).sum()); out[d] = g - cost
        w = w * (1 + r) / (1 + g)
    return pd.Series(out)


# ---------------------------------------------------------------- live paper portfolio
def gbp_price(t, px):
    """Price per share in £ (London quotes are usually in pence)."""
    try:
        cur = yf.Ticker(t).fast_info.get("currency") or "GBp"
    except Exception:  # noqa: BLE001
        cur = "GBp"
    return (px / 100 if cur in ("GBp", "GBX") else px), cur


def trade(state, today, sells, buys, prices, why=""):
    """Paper trades: sell `sells` fully, then buy `buys` {ticker: £amount}. Costs come out of cash."""
    pos, log_rows = state["positions"], []
    for t in sells:
        p = pos.pop(t)
        proceeds = p["value_gbp"]
        cost = proceeds * SELL_COST_BPS / 1e4
        state["cash_gbp"] += proceeds - cost
        log_rows.append({"date": today, "ticker": t, "action": "SELL", "change_gbp": -round(proceeds, 2),
                         "cost_gbp": round(cost, 3), "why": why})
    for t, amount in buys.items():
        cost = amount * BUY_COST_BPS / 1e4
        state["cash_gbp"] -= amount + cost
        px = float(prices[t])
        old = pos.get(t)
        if old:
            old["value_gbp"] += amount
        else:
            gbp, cur = gbp_price(t, px)
            pos[t] = {"value_gbp": amount, "last_px": px, "entry_px": px, "entry_date": today,
                      "currency": cur, "px_gbp": gbp}
        log_rows.append({"date": today, "ticker": t, "action": "BUY" if not old else "TOP UP",
                         "change_gbp": round(amount, 2), "cost_gbp": round(cost, 3),
                         "why": "replacement" if why else "monthly re-pick"})
    return log_rows


def main():
    DATA.mkdir(exist_ok=True); DOCS.mkdir(exist_ok=True)
    state_path = DATA / "uk_state.json"
    state = read_json(state_path, {})
    dates, bench = market_data()
    today = dates[-1].strftime("%Y-%m-%d")
    log(f"latest London market date: {today}")

    mask_all, all_tickers, sector_of = load_membership(dates)
    raw_c, raw_v = download_all(all_tickers)
    raw_c = fill_blank_closes(raw_c, raw_v, mask_all.columns[mask_all.iloc[-1].values])
    dates, bench = add_missing_days(dates, bench, raw_c, raw_v, mask_all.columns[mask_all.iloc[-1].values])
    mask_all, all_tickers, sector_of = load_membership(dates)
    # only use a day once most index members have a price for it (Yahoo sometimes lags for London stocks)
    while len(dates) > 300:
        live = mask_all.columns[mask_all.loc[dates[-1]].values]
        live = [t for t in live if t in raw_c.columns]
        if raw_c.reindex([dates[-1]])[live].notna().mean(axis=1).iloc[0] >= 0.5:
            break
        log(f"{dates[-1].date()}: most prices missing, using the previous day")
        dates = dates[:-1]
    bench, mask_all = bench.reindex(dates), mask_all.reindex(dates)
    today = dates[-1].strftime("%Y-%m-%d")
    if state.get("last_date") and today <= state["last_date"] and not FORCE_REBALANCE:
        log(f"no new market day since {state['last_date']} (latest {today}): nothing to do")
        behind = int(np.busday_count(dates[-1].date(), datetime.now(timezone.utc).date()))
        if behind >= STALE_DAYS and not AS_OF:
            from notify import send
            send("⚠️ No new prices", f"The evening update has had no new London prices since {today}, so the rankings are out of date. "
                 "Don't trade on them until this is fixed.", priority=4, tags=["warning"])
        return
    raw_c = fix_bad_closes(raw_c.reindex(dates), mask_all.columns[mask_all.iloc[-1].values], dates)
    raw_c = clean_prices(raw_c)
    raw_v = raw_v.reindex(dates)
    have = [t for t in all_tickers if t in raw_c.columns and raw_c[t].notna().sum() > 300]
    close, volume = raw_c[have].ffill(), raw_v[have].fillna(0)
    fresh = raw_c[have].notna().astype(int).rolling(5, min_periods=1).max().astype(bool)
    mask = mask_all.reindex(columns=have).fillna(False).astype(bool) & fresh
    # share of the ~350 real FTSE 350 members we have prices for (names we couldn't map / delisted firms count as missing)
    coverage = ((mask.sum(axis=1) / 350).clip(upper=1).groupby(dates.year).mean()).round(3)
    mkt = bench[MARKET]

    days_since = len(dates[dates > pd.Timestamp(state["last_rebalance"])]) if state.get("last_rebalance") else None
    monthly = FORCE_REBALANCE or not state.get("positions") or (days_since is not None and days_since >= H)

    earn_f, earn_cov = None, None
    if USE_EARNINGS:
        earn = fetch_earnings(have, DATA / "uk_earnings.csv.gz", log=log)
        earn_f, _, earn_cov = earnings_features(earn, dates, close, mkt, mask)
        log(f"earnings data covers {earn_cov:.0%} of member-days")

    backtest = read_json(DATA / "uk_backtest.json", None)
    if monthly or backtest is None:
        log("MONTHLY: walk-forward backtest")
        keep = dates
        df = build_dataset(close, volume, mkt, mask, sector_of, keep, earn_f)
        log(f"dataset: {len(df):,} rows")
        train_set = set(dates[::TRAIN_STEP])
        preds, targets = walk_forward(df, dates, train_set)
        backtest = run_backtest(preds, targets, close, bench, mask, sector_of)
        backtest["coverage"] = {str(k): float(v) for k, v in coverage.items()}
        backtest["earnings_coverage"] = earn_cov
        backtest["generated"] = today
        daily_sharpes = {m: backtest["table"][f"{m} · daily check"]["Sharpe"] for m in ML_MODELS}
        backtest["model"] = max(daily_sharpes, key=daily_sharpes.get) if SIGNAL_MODEL == "auto" else SIGNAL_MODEL
        write_json(DATA / "uk_backtest.json", backtest)
    else:
        keep = dates[sorted(set(range(0, len(dates), TRAIN_STEP)) | set(range(len(dates) - 2 * SMOOTH_DAYS, len(dates))))]
        df = build_dataset(close, volume, mkt, mask, sector_of, keep, earn_f)
    model = backtest["model"]

    # --- score today with the chosen model (trained on all labelled history)
    lab = df.dropna(subset=["target"])
    lab = lab[lab.index.get_level_values("date").isin(set(dates[::TRAIN_STEP]))]
    recent_days = dates[-2 * SMOOTH_DAYS:]
    rdf = df[df.index.get_level_values("date").isin(recent_days)].copy()
    for name, m in make_models().items():
        if name in ENSEMBLES.get(model, [model]):
            m.fit(lab[feats_for(name)], lab["target"]); rdf[name] = m.predict_proba(rdf[feats_for(name)])[:, 1]
    rdf = add_derived(rdf)
    live_now = mask.columns[mask.iloc[-1].values]
    wide = rdf[model].unstack("ticker")
    raw_today = wide.iloc[-1].dropna()
    scores = raw_today[raw_today.index.isin(live_now)].sort_values(ascending=False)          # monthly re-pick
    smooth = wide.ewm(span=SMOOTH_DAYS, min_periods=1).mean().iloc[-1].dropna()
    smooth = smooth[smooth.index.isin(scores.index)].sort_values(ascending=False)          # daily check
    prices_today = close.iloc[-1]

    # --- moves since last close / since bought (before marking to market)
    day_ret, since_entry = {}, {}
    for t, p in state.get("positions", {}).items():
        px = float(prices_today.get(t, np.nan))
        if np.isfinite(px) and p.get("last_px"):
            day_ret[t] = px / p["last_px"] - 1
            since_entry[t] = px / p["entry_px"] - 1

    # --- days missed since the last run: record their closing values (no trades are made for them)
    skipped = []
    if state.get("positions") and state.get("last_date"):
        for d in dates[(dates > pd.Timestamp(state["last_date"])) & (dates < dates[-1])]:
            moved = {t: float(close[t].get(d, np.nan)) / p["last_px"] if t in close and p.get("last_px") else 1.0
                     for t, p in state["positions"].items()}
            v = state["cash_gbp"] + sum(p["value_gbp"] * (moved[t] if np.isfinite(moved[t]) else 1.0)
                                        for t, p in state["positions"].items())
            skipped.append({"date": d.strftime("%Y-%m-%d"), "portfolio_gbp": round(v, 4),
                            **{k: round(state["bench_units"][k] * float(bench.loc[d, tk]), 4) for k, tk in BENCHMARKS.items()}})

    # --- mark to market
    if state.get("positions"):
        for t, p in state["positions"].items():
            px = float(prices_today.get(t, np.nan))
            if np.isfinite(px) and p["last_px"]:
                p["value_gbp"] *= px / p["last_px"]; p["last_px"] = px
    state.setdefault("cash_gbp", START_CAPITAL); state.setdefault("positions", {})
    if "bench_units" not in state:
        state["bench_units"] = {k: START_CAPITAL / float(bench[v].iloc[-1]) for k, v in BENCHMARKS.items()}
        state["start_date"] = today

    trades, alerts, held_back = [], [], []
    cal = (backtest.get("calibration") or {}).get(model) or {}
    slope_raw, slope_smooth = cal.get("raw"), cal.get("smooth")
    if monthly:
        value = state["cash_gbp"] + sum(p["value_gbp"] for p in state["positions"].values())
        why_of = {}
        if state["positions"] and slope_raw is not None:
            m_swaps, held_back = monthly_swaps(list(state["positions"]), scores.index, scores.rank(pct=True),
                                               slope_raw, set(live_now), sector_of)
            gone = {o for o, _, _ in m_swaps}
            picks = [t for t in state["positions"] if t not in gone] + [n for _, n, _ in m_swaps]
            for n in fill_up(picks, scores.index, sector_of)[len(picks):]:
                why_of[n] = f"monthly re-pick: new slot (now holding {TOP_N})"
            picks = fill_up(picks, scores.index, sector_of)
            for o, n, g in m_swaps:
                why_of[o] = f"monthly re-pick: {swap_reason(n, g)}" if g is not None else "left the index"
                why_of[n] = f"monthly re-pick: replaces {o.replace('.L', '')}"
        else:
            picks = pick_with_caps(scores.index, TOP_N, MAX_PER_SECTOR, sector_of)
        target_w = conviction_weights(picks, scores)
        target_of = {t: value * target_w[t] / (1 + BUY_COST_BPS / 1e4) for t in picks}
        sells = [t for t in state["positions"] if t not in picks]
        trades += trade(state, today, sells, {}, prices_today)
        buys = {}
        for t in picks:
            have_v = state["positions"].get(t, {}).get("value_gbp", 0.0)
            gap = target_of[t] - have_v
            if gap > max(2.0, 0.02 * value):
                buys[t] = gap
            elif gap < -max(2.0, 0.02 * value):                      # trim
                state["positions"][t]["value_gbp"] += gap
                state["cash_gbp"] += -gap * (1 - SELL_COST_BPS / 1e4)
                trades.append({"date": today, "ticker": t, "action": "TRIM", "change_gbp": round(gap, 2),
                               "cost_gbp": round(-gap * SELL_COST_BPS / 1e4, 3)})
        trades += trade(state, today, [], buys, prices_today)
        for t in trades:
            t["why"] = t.get("why") or why_of.get(t["ticker"], "monthly re-pick")
        state["last_rebalance"] = today
        state["model"] = model
        log(f"monthly re-pick: {', '.join(picks)}")
    else:
        w = pd.Series({t: p["value_gbp"] for t, p in state["positions"].items()})
        raw_rank = scores.rank(ascending=False)
        forced, drop_hits = drop_sells(w, day_ret, since_entry, scores)
        for t in drop_hits:
            alerts.append({"ticker": t, "day": round(day_ret.get(t, 0), 4), "since_entry": round(since_entry.get(t, 0), 4),
                           "raw_rank": int(raw_rank.get(t, 999)), "sell": t in forced})
        swaps, _ = daily_swaps(w, smooth, sector_of, forced)
        pct_s = smooth.rank(pct=True)
        for old, new in swaps:
            ok, gain = tax_check(old, new, pct_s, slope_smooth, forced)
            if not ok:
                held_back.append((old, new, gain))
                continue
            amount = state["positions"][old]["value_gbp"] * (1 - SELL_COST_BPS / 1e4) / (1 + BUY_COST_BPS / 1e4)
            if old in forced:
                why = (f"sudden drop ({day_ret.get(old, 0):+.1%} today, {since_entry.get(old, 0):+.1%} since bought) "
                       f"and model rank fell to {int(raw_rank.get(old, 999))}")
            else:
                why = f"10-day smoothed rank fell below {BUFFER_RANK}" + (
                    f"; {swap_reason(new, gain)}" if gain is not None else "")
            trades += trade(state, today, [old], {new: amount}, prices_today, why=why)
        log(f"daily check: {len(swaps) - len(held_back)} swap(s); held back by tax rule {held_back}; drop alerts {drop_hits}")

    ranks = smooth.rank(ascending=False)
    for t, p in state["positions"].items():
        p["rank_today"] = int(ranks.get(t, 999))
        p["sector"] = sector_of.get(t, "Unknown")
    if trades:
        tp = DATA / "uk_trades.csv"
        old = pd.read_csv(tp) if tp.exists() else pd.DataFrame()
        pd.concat([old, pd.DataFrame(trades)], ignore_index=True).to_csv(tp, index=False)
        state["last_trades"] = trades
        state["last_trade_date"] = today

    value = state["cash_gbp"] + sum(p["value_gbp"] for p in state["positions"].values())
    bvals = {k: state["bench_units"][k] * float(bench[v].iloc[-1]) for k, v in BENCHMARKS.items()}
    nav_path = DATA / "uk_nav.csv"
    nav = pd.read_csv(nav_path) if nav_path.exists() else pd.DataFrame()
    row = {"date": today, "portfolio_gbp": round(value, 4), **{k: round(v, 4) for k, v in bvals.items()}}
    new_rows = pd.DataFrame(skipped + [row])
    nav = pd.concat([nav[~nav["date"].isin(new_rows["date"])] if len(nav) else nav, new_rows], ignore_index=True).sort_values("date")
    nav.to_csv(nav_path, index=False)
    state["last_date"] = today
    write_json(state_path, state)

    prev = nav.iloc[-2] if len(nav) > 1 else None
    table = backtest["table"]
    key = f"{model} · daily check"
    results = {
        "market": "UK (FTSE 350)", "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "market_date": today, "model": model, "buffer_rank": BUFFER_RANK,
        "paper": {"start_date": state["start_date"], "start_value_gbp": START_CAPITAL, "value_gbp": round(value, 2),
                  "cash_gbp": round(state["cash_gbp"], 2), "return_since_start": round(value / START_CAPITAL - 1, 4),
                  "benchmarks": {k: {"value_gbp": round(v, 2), "return_since_start": round(v / START_CAPITAL - 1, 4)}
                                 for k, v in bvals.items()},
                  "day_change": round(value / prev["portfolio_gbp"] - 1, 4) if prev is not None else None},
        "holdings": sorted([{"ticker": t, "sector": p["sector"], "value_gbp": round(p["value_gbp"], 2),
                             "rank_today": p["rank_today"], "return_since_entry": round(p["last_px"] / p["entry_px"] - 1, 4),
                             "entry_date": p["entry_date"], "price_gbp": round(p.get("px_gbp", 0) * p["last_px"] / p["entry_px"], 4),
                             "shares": round(p["value_gbp"] / (p.get("px_gbp") * p["last_px"] / p["entry_px"]), 4) if p.get("px_gbp") else None}
                            for t, p in state["positions"].items()], key=lambda h: h["rank_today"]),
        "watchlist": [{"ticker": t, "rank": int(ranks[t]), "sector": sector_of.get(t, "Unknown"), "score": round(float(smooth[t]), 4)}
                      for t in smooth.index[:15]],
        "smooth_days": SMOOTH_DAYS, "max_swaps_per_day": MAX_SWAPS_PER_DAY,
        "today": {"type": "monthly re-pick" if monthly else "daily check", "trades": trades, "drop_alerts": alerts,
                  "held_back": [{"keep": o, "instead_of": n, "expected_gain": None if g is None else round(g, 4)}
                                for o, n, g in held_back]},
        "tax_rule": {"hurdle": HURDLE, "clear_out_pct": CLEAR_OUT_PCT, "slope_raw": slope_raw, "slope_smooth": slope_smooth},
        "last_trades": {"date": state.get("last_trade_date"), "trades": state.get("last_trades", [])},
        "last_rebalance": state["last_rebalance"],
        "next_rebalance_in_trading_days": max(H - len(dates[dates > pd.Timestamp(state["last_rebalance"])]), 0),
        "backtest": {k: backtest.get(k) for k in ("generated", "period", "auc", "table", "coverage", "earnings_coverage",
                                                    "daily_vs_monthly", "random_sharpes")},
        "verdict": {"model_sharpe": table[key]["Sharpe"],
                    "ftse100_sharpe": table["FTSE 100 tracker"]["Sharpe"], "ftse250_sharpe": table["FTSE 250 tracker"]["Sharpe"],
                    "equal_weight_sharpe": table["Equal-weight (all)"]["Sharpe"],
                    "beats_ftse100": table[key]["Sharpe"] > table["FTSE 100 tracker"]["Sharpe"],
                    "beats_ftse250": table[key]["Sharpe"] > table["FTSE 250 tracker"]["Sharpe"],
                    "random_median_sharpe": float(np.median(backtest.get("random_sharpes") or [np.nan])),
                    "beats_random_share": (float(np.mean([x < table[key]["Sharpe"] for x in backtest["random_sharpes"]]))
                                           if backtest.get("random_sharpes") else None),
                    "models_compared": 1 if SIGNAL_MODEL != "auto" else len(ML_MODELS)},
        "costs": {"buy_bps": BUY_COST_BPS, "sell_bps": SELL_COST_BPS, "note": "0.5% stamp duty + spread on UK buys"},
        "disclaimer": "Paper trading / research only. Not financial advice.",
        "my_portfolio": my_portfolio(nav),
        "risk_free": RISK_FREE,
    }
    try:                                                    # Markowitz view of today's holdings (information only)
        from markowitz import summary as mk_summary
        hold = [t for t in state["positions"] if t in close.columns]
        R = close[hold].pct_change(fill_method=None).iloc[-252:]
        results["markowitz"] = mk_summary(R, rf=RISK_FREE) if len(hold) >= 3 else None
    except Exception as e:  # noqa: BLE001
        log(f"markowitz skipped: {e}")
    try:                                                    # risk section of the dashboard (information only)
        from risk import summary as risk_summary
        hold = [t for t in state["positions"] if t in close.columns]
        results["risk"] = risk_summary(close[hold].pct_change(fill_method=None),
                                       {t: state["positions"][t]["value_gbp"] for t in hold},
                                       bench[BENCHMARKS["FTSE 250 tracker"]].pct_change(fill_method=None))
    except Exception as e:  # noqa: BLE001
        log(f"risk view skipped: {e}")
    write_json(DATA / "results.json", results)
    write_json(DOCS / "results.json", results)
    from dashboard import build_dashboard
    (DOCS / "index.html").write_text(build_dashboard(results, backtest, nav), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("")
    (DOCS / "live.json").unlink(missing_ok=True)          # today's close replaces the intraday (src/intraday.py) view
    notify_evening(results, monthly, trades, alerts)
    log(f"done: paper £{value:.2f} | " + ", ".join(f"{k} £{v:.2f}" for k, v in bvals.items()))


def notify_evening(results, monthly, trades, alerts):
    """Push to phone only when there is something to do (or a big drop to know about)."""
    from notify import send
    nm = lambda t: t.replace(".L", "")
    sells = [t for t in trades if t["action"] == "SELL"]
    buys = [t for t in trades if t["action"] in ("BUY", "TOP UP")]
    lines = []
    if monthly and not sells and not buys:
        title, prio, tags = "📅 Monthly re-pick: no changes", 3, ["calendar"]
        lines.append("Keeping all holdings: no swap was expected to beat the ~0.7% stamp duty + spread.")
    elif monthly:
        title, prio, tags = "📅 Monthly re-pick", 4, ["calendar"]
        if sells:
            lines.append("Sell: " + ", ".join(f"{nm(t['ticker'])} ({t.get('why', '')})" for t in sells))
        lines.append("Buy: " + ", ".join(nm(t["ticker"]) for t in buys))
    elif trades:
        drop = any("sudden drop" in t.get("why", "") for t in sells)
        title = "🔴 SELL signal: sudden drop" if drop else f"🔁 Daily check: {len(sells)} swap(s)"
        prio, tags = (5 if drop else 4), (["rotating_light"] if drop else ["arrows_counterclockwise"])
        for s_, b_ in zip(sells, buys):
            lines.append(f"SELL {nm(s_['ticker'])} → BUY {nm(b_['ticker'])} ({s_['why']})")
    else:
        title, prio, tags = None, 3, []
    holds = [a for a in alerts if not a["sell"]]
    for a in holds:
        lines.append(f"⚠️ {nm(a['ticker'])} {a['day']:+.1%} today ({a['since_entry']:+.1%} since bought) but model still ranks it "
                     f"#{a['raw_rank']}: HOLD")
    if holds and not title:
        title, prio, tags = "⚠️ Big drop: hold for now", 4, ["warning"]
    mine = results.get("my_portfolio")
    if not title:
        return
    if mine:
        k = mine["value_gbp"] / results["paper"]["value_gbp"]
        sized = [f"{t['action']} £{abs(t['change_gbp']) * k:.2f} of {nm(t['ticker'])}" for t in sells + buys]
        if sized:
            lines.append("At your size: " + "; ".join(sized))
        lines.append(f"Your portfolio: £{mine['value_gbp']:.2f} ({mine['return']:+.1%} since {mine['start_date']}).")
    else:
        lines.append(f"Paper portfolio £{results['paper']['value_gbp']:.2f}. Open the dashboard for details.")
    send(title, "\n".join(lines), priority=prio, tags=tags)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    main()
