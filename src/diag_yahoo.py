"""Temporary diagnostic: which recent days does Yahoo return, and by which route?"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import pandas as pd, yfinance as yf
from curl_cffi import requests as cr
from trading_system import MARKET, BENCHMARKS, START, DATA, load_membership
print("yfinance", yf.__version__, pd.Timestamp.utcnow())
want = list(dict.fromkeys([MARKET] + list(BENCHMARKS.values())))
held = list(json.loads((DATA / "uk_state.json").read_text())["positions"])
pd.set_option("display.width", 250, "display.max_columns", 30)
for name, kw in {"start=START": dict(start=START), "start=2026-12-01": dict(start="2026-12-01"), "period=1mo": dict(period="1mo"),
                 "start, no adjust": dict(start="2026-12-01", auto_adjust=False)}.items():
    r = yf.download(want + ["^FTSE", "^FTMC"] + held[:5], progress=False, **{"auto_adjust": True, **kw})
    print("\n==", name); print(r["Close"].tail(6).to_string())
for t in want + ["^FTSE", "VTY.L"]:
    j = cr.get(f"https://query1.finance.yahoo.com/v8/finance/chart/{t}?range=10d&interval=1d", impersonate="chrome").json()
    x = j["chart"]["result"][0]; q = x["indicators"]["quote"][0]
    print("\nraw", t, "last trade", pd.Timestamp(x["meta"]["regularMarketTime"], unit="s"), x["meta"]["regularMarketPrice"])
    for ts, c, v in zip(x["timestamp"], q["close"], q["volume"]): print("  ", pd.Timestamp(ts, unit="s"), c, v)
    h = yf.download([t], period="10d", interval="1h", progress=False, auto_adjust=True)["Close"]
    print("  hourly last per day:", h.groupby(h.index.date).last().iloc[:, 0].to_dict())
idx = pd.bdate_range("2026-01-01", "2026-12-23")
mask, tick, _ = load_membership(idx)
live = [t for t in mask.columns[mask.iloc[-1].values]]
for kw in (dict(start=START), dict(start="2026-12-01")):
    c = yf.download(live, progress=False, auto_adjust=True, **kw)["Close"]
    print("\nshare of", len(live), "members priced", kw); print(c.notna().mean(axis=1).tail(7).to_string())
