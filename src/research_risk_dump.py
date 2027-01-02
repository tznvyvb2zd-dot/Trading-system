"""One-off: work out the dashboard's risk view for the current holdings with real prices (scratch copy, no phone push)."""
import json, os, shutil, tempfile
from pathlib import Path

root = Path(__file__).resolve().parents[1]
tmp = Path(tempfile.mkdtemp())
shutil.copytree(root / "data", tmp / "data")
os.environ.update(TS_ROOT=str(tmp), NTFY_TOPIC="")
import pandas as pd  # noqa: E402
import trading_system as ts  # noqa: E402
import risk  # noqa: E402

state = json.loads((root / "data/uk_state.json").read_text())
hold = list(state["positions"])
dates, bench = ts.market_data()
raw, vol = ts.download_all(hold)
raw = ts.fill_blank_closes(raw, vol, hold)
dates, bench = ts.add_missing_days(dates, bench, raw, vol, hold)
dates = dates[dates <= state["last_date"]]
raw = ts.clean_prices(ts.fix_bad_closes(raw.reindex(dates), hold, dates))
close = raw.ffill()
R = close[hold].pct_change(fill_method=None)
out = risk.summary(R, {t: p["value_gbp"] for t, p in state["positions"].items()},
                   bench[ts.BENCHMARKS["FTSE 250 tracker"]].reindex(dates).pct_change(fill_method=None))
last = R.iloc[-risk.VAR_DAYS:]
out["check"] = {t: {"first": str(raw[t].first_valid_index())[:10], "blank_252": int(raw[t].iloc[-252:].isna().sum()),
                    "zero_252": int((R[t].iloc[-252:] == 0).sum()), "min": [str(last[t].idxmin())[:10], round(float(last[t].min()), 3)],
                    "max": [str(last[t].idxmax())[:10], round(float(last[t].max()), 3)],
                    "state_px": state["positions"][t]["last_px"], "px": float(close[t].iloc[-1])} for t in hold}
p = root / "research" / "risk"
p.mkdir(parents=True, exist_ok=True)
(p / "risk.json").write_text(json.dumps(out, indent=1))
R.iloc[-risk.VAR_DAYS:].round(5).to_csv(p / "returns.csv")
print("RISK", json.dumps(out))
