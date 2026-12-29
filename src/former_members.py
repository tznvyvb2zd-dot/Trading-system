"""Research only: prices of former FTSE 350 members (taken over, failed or moved away) that Yahoo no longer has.

Nothing here is used by the live model. Prices are put together at run time from public GitHub archives (old Yahoo and
Stooq downloads and a university teaching set); they are third-party data, so they are never committed to this repo.
Who was a member and when: research/v13/former_members.csv, rebuilt from FTSE Russell's official additions/deletions.
"""
import importlib
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ROOT / "research" / "v13" / "former_members.csv"
REPOS = {   # repo: folders needed
    "antoinecarme/TimeSeriesData": ["/YahooFinance/ftseall/", "/YahooFinance_2022-05-10/ftseall/"],
    "sidohin-felix/MOEXRM": ["/data/daily/uk/lse stocks/"],
    "barryquinn1/tsfe": ["/data/ftse350.rda"],
    "Naharul98/Stock-Market-Crash-Recovery-Analysis": ["/Dataset/"],
    "Jack-Wells/Stock-market-prediction-NLP-BERT": ["/all_data/"],
    "anon4review/IntelliPortfolio": ["/data/origin/"],
    "OliverHeilmann/Financial_Data_MachineLearning": ["/Proj2_DataAnalysis_ML/stock_dfs/"],
}
# earlier or later tickers of the same company in the archives
ALIAS = {"DRTY": ["KESA"], "EIG": ["ETI"], "RWI": ["SKS"], "FLG": ["RSL"], "LCL": ["LAD"], "NXG": ["IAP"], "JUST": ["JRG"],
         "MDC": ["ANH"], "VMUK": ["CYBG"], "ACA": ["ABG"], "PINE": ["PDG"], "AMFW": ["AMEC"], "FLTR": ["PPB"], "SIG": ["BBA"],
         "ITE": ["HYVE"], "SDRY": ["SGP"], "EOT": ["JEO"], "FERG": ["WOS"], "P2P": ["PSSL"], "ZPG": ["ZPLA"], "SUPP": ["WPCT"],
         "BHP": ["BLT"], "BPTY": ["PRTY"], "GYS": ["JPJ"], "HET": ["HNE"], "AML0": ["AML"], "NWG0": ["NWG"], "ALD0": ["ALD"]}
REUSED = {"XTA": "2013-05-02", "ALPH": "2009-01-01", "AML0": "2016-03-01", "NWG0": "2011-11-01", "ALD0": "2012-10-01"}      # ticker belongs to another company (or has bad data) from this day on
NOT_BEFORE = {"ALD": "2015-03-01"}
# archive prices that are wrong: month-end spikes or frozen prices (trusts), and false drops where two archives join
BAD = {"ELTA", "JAI", "SVI"}
BAD_DAYS = {"BHP": ["2015-04-03"], "AVV": ["2018-03-01"]}
# still on Yahoo, often under a new ticker, but missing from the live universe file
ON_YAHOO = {"888": "EVOK.L", "AML": "AML.L", "AMGO": "AMGO.L", "HLCL": "HLCL.L", "SIA": "PHAR.L", "APF": "ECOR.L", "CPI": "CPI.L",
            "MCB": "MCB.L", "PCFT": "PCFT.L", "ORIT": "ORIT.L"}
# stocks the live universe file counts as members long before (or without) their official joining date: first valid day.
# No official record of joining for SFOR, YNGA, COST, AMRQ, EWG: kept out of the test years.
TRUE_START = {"ATYM.L": "2025-05-07", "AEP.L": "2025-09-17", "DEC.L": "2020-09-21", "GEN.L": "2016-01-26", "OSB.L": "2015-06-22",
              "ENOG.L": "2018-06-18", "PPET.L": "2022-03-21", "JCH.L": "2026-04-21", "HFEL.L": "2026-04-01", "BME.L": "2015-06-22",
              "CCR.L": "2019-12-23", "CCEP.L": "2025-03-24", "CHRY.L": "2021-03-22", "DOCS.L": "2021-03-22", "BYIT.L": "2021-03-22",
              "GROW.L": "2021-09-20", "SHAW.L": "2025-12-22", "DCC.L": "2013-06-24", "BGEO.L": "2012-06-18", "FGEN.L": "2020-06-22",
              "SFOR.L": "2026-01-01", "YNGA.L": "2026-01-01", "COST.L": "2026-01-01", "AMRQ.L": "2026-01-01", "EWG.L": "2026-01-01"}


def fetch(folder):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    for repo, paths in REPOS.items():
        d = folder / repo.replace("/", "_")
        if d.exists():
            continue
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--no-checkout", f"https://github.com/{repo}", str(d)], check=True)
        subprocess.run(["git", "-C", str(d), "sparse-checkout", "set", "--no-cone", *paths], check=True)
        subprocess.run(["git", "-C", str(d), "checkout", "-q"], check=True)
    return folder


class _Frozen(np.ndarray):
    pass


class _SafeUnpickler(pickle.Unpickler):
    """Reads a stranger's pickled price table: only plain pandas/numpy containers are allowed, never arbitrary code."""
    ALLOWED = {"BlockManager", "MultiIndex", "dtype", "_new_DatetimeIndex", "DataFrame", "DatetimeArray", "_reconstruct",
               "ndarray", "DatetimeIndex", "Index", "_new_Index"}

    def find_class(self, module, name):
        if name == "FrozenNDArray":
            return _Frozen
        if (module, name) == ("builtins", "slice"):
            return slice
        if module.split(".")[0] not in ("pandas", "numpy") or name not in self.ALLOWED:
            raise pickle.UnpicklingError(f"not allowed: {module}.{name}")
        if int(np.__version__.split(".")[0]) >= 2:
            module = module.replace("numpy.core", "numpy._core")
        return getattr(importlib.import_module(module), name)


def _spans():
    return pd.read_csv(MEMBERS, parse_dates=["joined", "left"], dtype={"code": str}, keep_default_na=False)


def _read(folder):
    """{code: [(source, frame with price p, volume v)]}, best source first."""
    codes = _spans()["code"].unique()
    want = {}
    for c in codes:
        for x in [c.replace(".", "")] + ALIAS.get(c, []):
            want.setdefault(x, []).append(c)
    out = {c: {} for c in codes}

    def put(src, sym, df):
        sym = sym.replace(".", "").replace("_", "").upper()
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df[(df.index >= "2009-01-01") & (df["p"] > 0)]
        for c in want.get(sym, []):
            d = df[df.index < REUSED[c]] if c in REUSED else df
            d = d[d.index >= NOT_BEFORE[c]] if NOT_BEFORE.get(c) else d
            if len(d) > 5:
                out[c][src + ":" + sym] = d

    base = Path(folder)
    for k in ("100", "250"):
        with open(base / "Naharul98_Stock-Market-Crash-Recovery-Analysis" / "Dataset" / f"FTSE {k} Prices.pkl", "rb") as fh:
            w = _SafeUnpickler(fh).load()
        idx = pd.DatetimeIndex(np.array(w.index.values)); vals = np.array(w.values, dtype=float)
        cols = {}
        for j, (t, field) in enumerate(w.columns):
            cols.setdefault(str(t), {})[str(field)] = j
        for t, f in cols.items():
            j = f.get("Adj Close", f["Close"])
            p = vals[:, j] if np.isfinite(vals[:, j]).any() else vals[:, f["Close"]]
            put("A-nah", t.split(".L")[0], pd.DataFrame({"p": p, "v": vals[:, f["Volume"]]}, index=idx).loc[:"2020-03-17"])          # its last day is incomplete
    for p in (base / "antoinecarme_TimeSeriesData").glob("YahooFinance_2022-05-10/ftseall/*.csv"):
        d = pd.read_csv(p)
        if "Date" in d:
            put("B-y22", p.name.split(".L")[0], pd.DataFrame({"p": d["Close"].values, "v": d["Volume"].values}, index=pd.to_datetime(d["Date"])))
    for p in (base / "antoinecarme_TimeSeriesData").glob("YahooFinance/ftseall/*.csv"):
        d = pd.read_csv(p, index_col=0)
        if "Date" in d:
            put("C-y16", p.name[6:].split(".L")[0], pd.DataFrame({"p": d["Adj_Close"].values, "v": d["Volume"].values}, index=pd.to_datetime(d["Date"])))
    for src, pat in (("D-jw", "Jack-Wells_*/all_data/*.csv"), ("E-an", "anon4review_*/data/origin/FTSE100 comp*/*.csv"),
                     ("F-oh", "OliverHeilmann_*/Proj2_DataAnalysis_ML/stock_dfs/*.csv")):
        for p in base.glob(pat):
            d = pd.read_csv(p).rename(columns=str.strip)
            adj = next((c for c in d if c.lower().startswith("adj")), "Close")
            put(src, p.name.replace("stock_", "").split(".L")[0], pd.DataFrame({"p": d[adj].values, "v": d["Volume"].values}, index=pd.to_datetime(d.iloc[:, 0])))
    for p in base.glob("sidohin-felix_MOEXRM/data/daily/uk/lse stocks/*/*.txt"):
        x = p.name.split(".")[0].upper().replace("_", "").replace(".", "")
        if x in want and p.stat().st_size > 300:
            d = pd.read_csv(p)
            put("G-st", x, pd.DataFrame({"p": d["Close"].values, "v": d["Volume"].values}, index=pd.to_datetime(d["Date"])))
    import pyreadr
    d = pyreadr.read_r(str(base / "barryquinn1_tsfe" / "data" / "ftse350.rda"))["ftse350"]
    d = d[(d["variable"] == "Price") & ~d["Name"].str.contains("MARKET VALUE")]
    for t, g in d.groupby("ticker"):
        s = pd.Series(g["value"].values, index=pd.to_datetime(g["date"].values)).sort_index()
        last = s[s.ne(s.iloc[-1])].index.max()                         # the set repeats a dead share's last price for ever
        s = s[s.index <= last + pd.Timedelta(days=7)] if (s.index[-1] - last).days > 14 else s
        put("H-ds", t, pd.DataFrame({"p": s, "v": np.nan}))
    return out


def _stitch(srcs, clean):
    """One price and volume series: each day's return comes from the best source that has that day and the day before it."""
    keys = sorted(srcs)
    P = pd.concat({k: srcs[k]["p"] for k in keys}, axis=1).sort_index()
    V = pd.concat({k: srcs[k]["v"] for k in keys}, axis=1).sort_index().replace(0, np.nan)
    P = P[P.index.dayofweek < 5]; V = V.reindex(P.index)
    P = clean(P)
    ok = P.notna().any(axis=1); P, V = P[ok], V[ok]
    R = np.log(P).diff()                                                      # needs both days in the same source
    r = R.bfill(axis=1).iloc[:, 0]
    # joins between sources: use any source's change across the gap if it has both sides, else no change
    lvl = np.log(P).ffill(limit=10).diff().bfill(axis=1).iloc[:, 0]
    r = r.fillna(lvl).fillna(0.0)
    r[r > np.log(2)] = 0.0                                                    # share consolidations and bad prints, not gains
    p = np.exp(r.cumsum())
    last = P.iloc[-1].dropna().iloc[0]
    p = p * last / p.iloc[-1]
    v = V.bfill(axis=1).iloc[:, 0]
    # days with prices but no volumes: repeat the volume of a year earlier (or later), so volume features stay neutral
    for k in (252, -252, 504, -504):
        v = v.fillna(v.shift(k))
    return p, v.fillna(v.median()), R


def panel(folder, clean):
    """(close, volume, spans) for every former member that has archive prices. Columns end in .X."""
    sp = _spans(); srcs = _read(folder)
    C, V, checks = {}, {}, []
    for c, s in srcs.items():
        if not s or c in ON_YAHOO or c in BAD:
            continue
        p, v, R = _stitch(s, clean)
        for day in BAD_DAYS.get(c, []):
            i = p.index.get_loc(day); p.iloc[:i] *= p.iloc[i] / p.iloc[i - 1]
        for a in R.columns[1:]:                                              # do the sources agree?
            z = R[[R.columns[0], a]].dropna()
            if len(z) > 60:
                checks.append((c, R.columns[0], a, len(z), z.corr().iloc[0, 1]))
        fate = sp.loc[sp["code"] == c, "worthless_while_member"].iloc[0]
        left = sp.loc[sp["code"] == c, "left"].max()
        if fate and p.index[-1] > left - pd.Timedelta(days=90):              # shares became worthless while held
            nxt = p.index[-1] + pd.offsets.BDay(1)
            p.loc[nxt] = p.iloc[-1] * 0.03; v.loc[nxt] = v.iloc[-1]
        C[c + ".X"], V[c + ".X"] = p, v
    return pd.DataFrame(C), pd.DataFrame(V), sp, checks
