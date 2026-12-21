"""
Intraday dashboard refresh (London market hours, about every 30 minutes; runs in the alerts workflow).

Re-prices the current paper holdings and the two FTSE trackers with live (~15 min delayed) Yahoo prices and rebuilds
docs/index.html with a "today so far" view. It does NOT retrain, re-score or trade: the picks, data/uk_state.json,
data/uk_nav.csv and data/results.json stay exactly as the evening run left them, so the report card's skill-or-luck
verdict keeps using daily closes only. The live numbers go to docs/live.json and onto the page.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from trading_system import BENCHMARKS, DATA, DOCS  # noqa: E402

UK = ZoneInfo("Europe/London")
GLITCH = 0.6          # a move this big inside one day is almost certainly a pence/pound data glitch: keep the last close


def last_price(t):
    import yfinance as yf
    try:
        px = float(yf.Ticker(t).fast_info["last_price"])
        return px if px > 0 else None
    except Exception as e:  # noqa: BLE001
        print(f"{t}: no price ({e})")
        return None


def live_snapshot(state, nav, price=last_price, now=None):
    """Value the paper portfolio and the trackers at live prices, relative to the last evening run's close."""
    now = now or datetime.now(timezone.utc)
    base = nav.iloc[-1]
    hold, value, priced = {}, float(state["cash_gbp"]), 0
    for t, p in state["positions"].items():
        px = price(t)
        move = (px / p["last_px"] - 1) if px else None
        if move is None or abs(move) > GLITCH:
            move = None
        else:
            priced += 1
        v = p["value_gbp"] * (1 + (move or 0.0))
        value += v
        hold[t] = {"day": None if move is None else round(move, 4),
                   "since_entry": round(p["last_px"] * (1 + (move or 0.0)) / p["entry_px"] - 1, 4),
                   "value_gbp": round(v, 4)}
    bench, bench_day = {}, {}
    for k, tk in BENCHMARKS.items():
        units = state["bench_units"][k]
        close_px = float(base[k]) / units
        px = price(tk)
        move = (px / close_px - 1) if px else None
        if move is None or abs(move) > GLITCH:
            move = None
        bench[k] = round(float(base[k]) * (1 + (move or 0.0)), 4)
        bench_day[k] = None if move is None else round(move, 4)
    uk = now.astimezone(UK)
    return {"as_of_utc": now.strftime("%Y-%m-%d %H:%M"), "as_of_uk": uk.strftime("%Y-%m-%d %H:%M"),
            "date": uk.date().isoformat(), "base_date": str(base["date"]),
            "portfolio_gbp": round(value, 4), "day_change": round(value / float(base["portfolio_gbp"]) - 1, 4),
            "benchmarks": bench, "bench_day": bench_day, "holdings": hold,
            "priced": priced, "n_holdings": len(state["positions"]), "delay_min": 15}


def main():
    now = datetime.now(UK)
    if now.weekday() >= 5 or not ((8, 0) <= (now.hour, now.minute) <= (16, 45)):
        print(f"London market closed ({now:%a %H:%M}); skipping the intraday refresh"); return
    state = json.loads((DATA / "uk_state.json").read_text())
    nav = pd.read_csv(DATA / "uk_nav.csv")
    results = json.loads((DATA / "results.json").read_text())
    bt_path = DATA / "uk_backtest.json"
    bt = json.loads(bt_path.read_text()) if bt_path.exists() else {}
    if not state.get("positions") or not len(nav):
        print("no portfolio yet"); return
    if str(nav["date"].iloc[-1]) >= now.date().isoformat():
        print("today's close is already in; nothing to refresh"); return
    live = live_snapshot(state, nav)
    if not live["priced"]:
        print("no live prices at all; leaving the dashboard as it is"); return
    print(f"live {live['as_of_uk']} UK: paper £{live['portfolio_gbp']:.2f} ({live['day_change']:+.2%} today), "
          + ", ".join(f"{k} {v:+.2%}" for k, v in live["bench_day"].items() if v is not None)
          + f" · {live['priced']}/{live['n_holdings']} holdings priced")
    from dashboard import build_dashboard
    (DOCS / "live.json").write_text(json.dumps(live, indent=1))
    (DOCS / "index.html").write_text(build_dashboard(results, bt, nav, live=live), encoding="utf-8")


if __name__ == "__main__":
    main()
