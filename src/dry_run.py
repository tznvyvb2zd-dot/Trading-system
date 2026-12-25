"""Temporary: full daily run into a scratch copy, no phone push."""
import os, shutil, sys, tempfile
from pathlib import Path
here = Path(__file__).resolve().parents[1]; tmp = Path(tempfile.mkdtemp())
for d in ("data", "docs"): shutil.copytree(here / d, tmp / d)
os.environ["TS_ROOT"] = str(tmp); os.environ["NTFY_TOPIC"] = ""
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, json, pandas as pd, trading_system as ts
ts.main()
print("RESULTS"); r = json.load(open(tmp / "data/results.json"))
print(r["market_date"], r["today"], r["paper"], r["next_rebalance_in_trading_days"], r["my_portfolio"])
for h in r["holdings"]: print(h["ticker"], h["rank_today"], h["value_gbp"], h["return_since_entry"])
print([(w["rank"], w["ticker"]) for w in r["watchlist"]])
print((tmp / "data/uk_nav.csv").read_text()[-350:])
