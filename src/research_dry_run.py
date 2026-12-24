"""Dry run of the evening update in a scratch copy: saves nothing, sends no phone push."""
import json, os, shutil, sys, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
for d in ("data", "docs", "research"):
    shutil.copytree(root / d, tmp / d)
os.environ.update(TS_ROOT=str(tmp), NTFY_TOPIC="")
import trading_system as ts  # noqa: E402

ts.main()
r = json.loads((tmp / "data/results.json").read_text())
print("DRYRUN", json.dumps({k: r.get(k) for k in ("market_date", "today", "tax_rule", "my_portfolio", "paper")}, default=str))
print("DRYRUN", json.dumps([[h["ticker"], h["rank_today"], h["sector"], h["price_gbp"]] for h in r["holdings"]]))
