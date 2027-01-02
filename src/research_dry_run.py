"""Dry run of the evening update in a scratch copy, pretending 31 Dec has not been processed: saves nothing, no push."""
import json, os, shutil, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
for d in ("data", "docs", "research"):
    shutil.copytree(root / d, tmp / d)
os.environ.update(TS_ROOT=str(tmp), NTFY_TOPIC="")
s = json.loads((tmp / "data/uk_state.json").read_text()); s["last_date"] = "2026-12-30"
(tmp / "data/uk_state.json").write_text(json.dumps(s))
import trading_system as ts  # noqa: E402

ts.main()
new, old = (json.loads((p / "data/results.json").read_text()) for p in (tmp, root))
print("DRY", new["market_date"], "same holdings", {h["ticker"] for h in new["holdings"]} == {h["ticker"] for h in old["holdings"]},
      "ranks", [(h["ticker"], h["rank_today"]) for h in new["holdings"]] == [(h["ticker"], h["rank_today"]) for h in old["holdings"]], new["today"]["trades"])
print("DRY RISK", json.dumps(new.get("risk")))
h = (tmp / "docs/index.html").read_text()
print("DRY PAGE", 'id="hm"' in h, h.count("data-loss="))
