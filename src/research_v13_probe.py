"""Research round 13 (probe): which former FTSE 350 members does Yahoo still have prices for? Prints a summary only."""
import json
from pathlib import Path

import pandas as pd
import yfinance as yf

want = json.loads((Path(__file__).resolve().parents[1] / "research" / "v13" / "probe_tickers.json").read_text())
out = {}
for i in range(0, len(want), 60):
    c = yf.download(want[i:i + 60], start="2010-01-01", auto_adjust=True, progress=False, threads=True)["Close"]
    for t in c.columns:
        s = c[t].dropna()
        if len(s):
            out[t] = [str(s.index[0].date()), str(s.index[-1].date()), len(s), round(float(s.iloc[-1]), 3)]
print("PROBE " + json.dumps(out), flush=True)
print("NAMES " + json.dumps({}), flush=True)
