"""Builds docs/index.html: a single guided, scrolling dashboard for the UK (FTSE 350) system.

The page reads top to bottom like a story: how am I doing → how is the model doing → what to do today →
what I own → track record → learning tools. Every piece of jargon is a tappable word that opens a plain-English
explanation. Plotly via CDN.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TOP_N = 15   # holdings count: keep in step with trading_system.TOP_N
BENCH, BENCH_NAME = "FTSE 250 tracker", "FTSE 250"   # main yardstick (James, 20 Dec 2026: the model mostly picks mid-caps)

REPO = "https://github.com/tznvyvb2zd-dot/Trading-system"
EDIT_URL = f"{REPO}/edit/main/docs/my_portfolio.json"
NAMES_CSV = Path(__file__).resolve().parents[1] / "research" / "company_names.csv"
CHECKPOINT = "2027-02-26"          # first proper look at the live record (agreed: ~end of Feb 2027)

# dark-mode chart colours (validated categorical steps for dark surfaces)
BASE = {"Logistic regression": "#3987e5", "LightGBM": "#d95926", "Ensemble": "#199e70",
        "LR + earnings": "#9085e9", "LightGBM + earnings": "#e66767", "Ensemble + earnings": "#0ca30c",
        "Momentum rule": "#c98500", "LightGBM ranked": "#3987e5"}
FIXED = {"Equal-weight (all)": ("#d55181", "solid"), "FTSE 100 tracker": ("#6b7280", "dash"),
         "FTSE 250 tracker": ("#9aa3b2", "dashdot"), "Random stocks (typical)": ("#a0855b", "dot")}
BG, CARD, LINE, TEXT, MUTED = "#F4F6FA", "#FFFFFF", "#E3E7EE", "#111827", "#5B6475"
CONFIG = {"displayModeBar": False, "responsive": True}
SHORT = {"Logistic regression": "LR", "LightGBM": "LGBM", "Ensemble": "Ens", "LR + earnings": "LR+E",
         "LightGBM + earnings": "LGBM+E", "Ensemble + earnings": "Ens+E", "Momentum rule": "Momentum",
         "LightGBM ranked": "LGBM ranked"}


def line_style(name):
    if name in FIXED:
        return FIXED[name]
    base, _, kind = name.partition(" · ")
    return BASE.get(base, "#888"), ("dot" if kind == "monthly" else "solid")


def legend_name(s):
    if " · " in s:
        base, _, kind = s.partition(" · ")
        return f"{SHORT.get(base, base)} {'daily' if 'daily' in kind else 'monthly'}"
    return {"Equal-weight (all)": "Equal-weight", "Random stocks (typical)": "Random (typical)"}.get(s, s)


def _style(fig, title, h=320, legend_cols=False, top=44):
    fig.update_layout(title=dict(text=title, x=0, font=dict(size=14, color=TEXT)), height=h, template="plotly_white",
                      font=dict(family="Inter,system-ui,-apple-system,Segoe UI,sans-serif", color=MUTED, size=11.5),
                      margin=dict(l=46, r=10, t=top, b=28), hovermode="x unified", paper_bgcolor=CARD, plot_bgcolor=CARD,
                      hoverlabel=dict(bgcolor="#FFFFFF", bordercolor=LINE, font=dict(color=TEXT)),
                      legend=dict(orientation="h", y=-0.16, font=dict(size=10.5, color=MUTED)))
    fig.update_xaxes(gridcolor=LINE, linecolor=LINE, zeroline=False)
    fig.update_yaxes(gridcolor=LINE, linecolor=LINE, zeroline=False)
    if legend_cols:
        fig.update_layout(legend=dict(orientation="h", y=-0.1, yanchor="top", entrywidth=0.5, entrywidthmode="fraction"))
    fig.update_layout(autosize=True)
    return fig.to_html(full_html=False, include_plotlyjs=False, config=CONFIG,
                       default_width="100%", default_height=f"{h}px")


def _pct(x, sign=True, dp=2):
    return "–" if x is None else (f"{x:+.{dp}%}" if sign else f"{x:.{dp}%}")


def _cls(x):
    return "" if x is None else ("pos" if x >= 0 else "neg")


def _table(rows, cols):
    head = "".join(f"<th>{c}</th>" for c, _ in cols)
    body = "".join("<tr>" + "".join(f"<td>{fn(r)}</td>" for _, fn in cols) + "</tr>" for r in rows)
    return f"<div class='tw'><table class='tbl'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _badge(r, buffer):
    cls = "b-top" if r <= TOP_N else ("b-mid" if r <= buffer else "b-out")
    return f"<span class='badge {cls}'>#{r}</span>"


def T(key, label):
    """A tappable jargon word: opens the plain-English explanation for `key` (see GLOSS in the JS)."""
    return f"<button type='button' class='term' data-g='{key}'>{label}</button>"


def _names():
    try:
        d = pd.read_csv(NAMES_CSV)
        clean = lambda s: str(s).replace(" Ord", "").replace(" ORD", "").strip()
        return {t: clean(n) for t, n in zip(d["ticker"], d["long"]) if isinstance(n, str)}
    except Exception:  # noqa: BLE001
        return {}


def _uk_time(utc_str):
    """'2026-12-21 22:48' (UTC) -> 'Mon 21 Dec, 22:48 UK time'."""
    from zoneinfo import ZoneInfo
    try:
        t = datetime.strptime(str(utc_str), "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc).astimezone(ZoneInfo("Europe/London"))
    except ValueError:
        return f"{utc_str} UTC"
    return t.strftime("%a %-d %b, %H:%M") + " UK time"


def _since_label(live):
    """'Today so far' when the last close was the previous weekday, otherwise name the close we're measuring from."""
    prev = str(np.busday_offset(np.datetime64(live["date"]), -1, roll="backward"))
    if live["base_date"] >= prev:
        return "Today so far"
    return "Since the last close (" + pd.Timestamp(live["base_date"]).strftime("%-d %b") + ")"


def _light(level):
    return {"good": ("🟢", "good"), "ok": ("🟡", "ok"), "bad": ("🔴", "bad")}[level]


def _model_health(results, bt, nav):
    """Everything the 'How is the model doing?' section needs, in plain numbers."""
    v, paper = results["verdict"], results["paper"]
    model = results["model"]
    out = {}
    # how much a 15-stock portfolio normally wanders away from the main benchmark by luck alone (yearly tracking error),
    # measured on the backtest; fall back to a typical 12%
    te = 0.12
    try:
        m = pd.Series(bt["growth"][f"{model} · daily check"]); f = pd.Series(bt["growth"][BENCH])
        idx = pd.to_datetime(m.index)
        per_year = len(idx) / max((idx[-1] - idx[0]).days / 365.25, 1e-9)
        act = (m.pct_change() - f.pct_change()).dropna()
        if len(act) > 20:
            te = float(act.std() * np.sqrt(per_year))
    except Exception:  # noqa: BLE001
        pass
    out["te"] = te

    # live record: gap vs the main benchmark since the paper portfolio began
    gap_series, days = [], 0
    if len(nav):
        b = nav.iloc[0]
        rows = nav.to_dict("records")
        for i, r in enumerate(rows):
            g = r["portfolio_gbp"] / b["portfolio_gbp"] - r[BENCH] / b[BENCH]
            gap_series.append([r["date"], round(g, 5), i])
        days = len(rows) - 1
    gap = gap_series[-1][1] if gap_series else 0.0
    band = te * np.sqrt(max(days, 1) / 252)
    out.update(gap_series=gap_series, days=days, gap=gap, band=band, band2=2 * band)

    start = pd.Timestamp(paper["start_date"])
    last = pd.Timestamp(results["market_date"])
    cp = pd.Timestamp(CHECKPOINT)
    total = int(np.busday_count(start.date(), cp.date()))
    left = max(int(np.busday_count(last.date(), cp.date())), 0)
    out.update(checkpoint=cp.strftime("%-d %b %Y"), cp_total=max(total, 1), cp_left=left,
               cp_band2=2 * te * np.sqrt(max(total, 1) / 252))

    # picks: how many current holdings have beaten the main benchmark since they were bought
    beat, n = 0, 0
    per = {}
    if len(nav):
        f100 = nav.set_index("date")[BENCH]          # (main benchmark)
        for h in results["holdings"]:
            since = f100[f100.index >= h["entry_date"]]
            fr = float(since.iloc[-1] / since.iloc[0] - 1) if len(since) else 0.0
            per[h["ticker"]] = fr
            n += 1
            beat += h["return_since_entry"] > fr
    out.update(pick_beat=beat, pick_n=n, per_f100=per)

    # backtest year-by-year vs the main benchmark
    yrs, mine, f100y = [], [], []
    try:
        ym, yf_ = bt["yearly"][f"{model} · daily check"], bt["yearly"][BENCH]
        first = str((bt.get("period") or ["0000"])[0])[:4]
        cur = str(results["market_date"])[:4]
        for y in sorted(ym):
            if y in yf_ and y not in (first, cur) and ym[y] is not None and yf_[y] is not None:
                yrs.append(y); mine.append(ym[y]); f100y.append(yf_[y])
    except Exception:  # noqa: BLE001
        pass
    out.update(years=yrs, yr_model=mine, yr_f100=f100y, yr_won=sum(a > b for a, b in zip(mine, f100y)))

    auc = (bt.get("auc") or results.get("backtest", {}).get("auc") or {}).get(model)
    out["auc"] = auc
    try:
        out["maxdd"] = bt["table"][f"{model} · daily check"]["Max drawdown"]
        out["maxdd_f100"] = bt["table"][BENCH]["Max drawdown"]
    except Exception:  # noqa: BLE001
        out["maxdd"], out["maxdd_f100"] = None, None
    out["sharpe"], out["sharpe_f100"], out["sharpe_f250"] = v["model_sharpe"], v["ftse100_sharpe"], v["ftse250_sharpe"]
    out["beats_random"] = v.get("beats_random_share")
    out["random_median"] = v.get("random_median_sharpe")
    return out


def _health_html(mh, buffer):
    """The 'How is the model doing?' section: headline, scorecard tiles and the luck-or-skill chart."""
    gap, b1, b2, days = mh["gap"], mh["band"], mh["band2"], mh["days"]
    if days < 5:
        head, sub, lvl = "Just started", "The model has only been live for a few days. Check back in a couple of weeks.", "ok"
    elif gap > b2:
        head, lvl = "Ahead of the market, more than luck would usually explain", "good"
        sub = (f"After {days} trading days the model is <b class='pos'>{gap:+.1%}</b> ahead of the {BENCH_NAME}. That's outside the "
               f"normal luck range (±{b2:.1%}), which is an encouraging sign, though one good run isn't proof.")
    elif gap < -b2:
        head, lvl = "Behind the market, by more than bad luck usually explains", "bad"
        sub = (f"After {days} trading days the model is <b class='neg'>{gap:+.1%}</b> behind the {BENCH_NAME}. That's outside the "
               f"normal luck range (±{b2:.1%}). Worth watching closely, and a reason to question the model at the checkpoint.")
    else:
        lead = "ahead of" if gap >= 0 else "behind"
        head, lvl = "Too early to tell: it's within normal luck", "ok"
        sub = (f"After {days} trading days the model is <b class='{_cls(gap)}'>{abs(gap):.1%} {lead}</b> the {BENCH_NAME}. "
               f"Any 15-stock portfolio usually wanders up to ±{b2:.1%} away from the market over this time by luck alone, "
               "so this says nothing yet about whether the model is any good.")
    em, _ = _light(lvl)
    done = mh["cp_total"] - mh["cp_left"]
    pct = min(max(done / mh["cp_total"], 0), 1)

    def tile(level, title, value, line, more):
        e, c = _light(level)
        return (f"<details class='tile {c}'><summary><div class='tile-t'>{e} {title}</div><div class='tile-v'>{value}</div>"
                f"<div class='tile-l'>{line}</div><div class='tile-more'>Tap to learn more ▾</div></summary>"
                f"<div class='tile-x'>{more}</div></details>")

    tiles = []
    lv = "good" if gap > b2 else ("bad" if gap < -b2 else "ok")
    tiles.append(tile(lv, "Live vs the market", f"<span class='{_cls(gap)}'>{gap:+.1%}</span>",
                      f"vs the {T('ftse250', BENCH_NAME)} over {days} trading days",
                      f"The paper portfolio's return minus what the same money in a {BENCH_NAME} tracker would have made. "
                      f"Luck alone usually moves this by up to ±{b2:.1%} over {days} trading days (see the {T('luck', 'luck range')} chart below), "
                      "so only a gap bigger than that hints at real skill."))
    pb, pn = mh["pick_beat"], mh["pick_n"]
    lv = "good" if pn and pb / pn >= 0.6 else ("ok" if pn and pb / pn >= 0.4 else "bad")
    tiles.append(tile(lv, "Picks beating the market", f"{pb} of {pn}",
                      f"current holdings ahead of the {BENCH_NAME} since bought",
                      f"For each stock it holds, did it rise more (or fall less) than the {BENCH_NAME} since the day it was bought? "
                      "A coin-flipping model would score about half. Over a few weeks this jumps around a lot."))
    auc = mh["auc"]
    if auc is not None:
        lv = "good" if auc >= 0.515 else ("ok" if auc > 0.503 else "bad")
        tiles.append(tile(lv, "Prediction skill", f"{auc * 100:.1f} in 100",
                          f"right calls ({T('auc', 'AUC')}); a coin flip gets 50",
                          f"In the backtest, when the model said one stock would beat another over the next month it was right "
                          f"{auc * 100:.1f}% of the time. That sounds tiny, but in stock-picking a couple of points above 50 is a real edge "
                          "if it holds up, because it's applied to hundreds of choices."))
    s, s1, s2 = mh["sharpe"], mh["sharpe_f100"], mh["sharpe_f250"]
    lv = "good" if s > max(s1, s2) else ("ok" if s > min(s1, s2) else "bad")
    won, ny = mh["yr_won"], len(mh["years"])
    tiles.append(tile(lv, "Track record (backtest)", f"{s:.2f} vs {s2:.2f}",
                      f"{T('sharpe', 'Sharpe')} vs {BENCH_NAME} · won {won} of {ny} years",
                      f"Replaying the rules over {ny}+ years of real FTSE 350 prices, after stamp duty and costs, the model earned "
                      f"more return per unit of risk than the FTSE 100 ({s1:.2f}) and FTSE 250 ({s2:.2f}). It beat the {BENCH_NAME} in "
                      f"{won} of {ny} full years. {T('backtest', 'Backtests')} usually look better than real life."))
    br = mh["beats_random"]
    if br is not None:
        lv = "good" if br >= 0.9 else ("ok" if br >= 0.7 else "bad")
        tiles.append(tile(lv, "Honesty check", f"beats {br:.0%}",
                          f"of random 15-stock portfolios ({T('honesty', 'why?')})",
                          f"The same rules were run with randomly chosen stocks. The model beat {br:.0%} of them "
                          f"(a typical random one scored Sharpe {mh['random_median']:.2f}). If the model were no better than "
                          "luck, it would beat only about half."))
    dd, dd1 = mh["maxdd"], mh["maxdd_f100"]
    if dd is not None:
        tiles.append(tile("ok", "Worst fall to expect", f"<span class='neg'>{dd:.0%}</span>",
                          f"biggest {T('drawdown', 'drop')} in the backtest ({BENCH_NAME}: {dd1:.0%})",
                          "The deepest peak-to-bottom fall in the backtest. A strategy can be good and still lose this much at some "
                          "point, so only invest money you could leave alone through a fall like that."))

    return f"""
  <div class="card glow verdict-card {lvl}">
    <div class="kicker">The verdict so far</div>
    <div class="verdict-h">{em} {head}</div>
    <p class="verdict-p">{sub}</p>
    <div class="cp"><div class="cp-l"><span>First proper checkpoint: <b>{mh['checkpoint']}</b></span>
      <span class="muted">{mh['cp_left']} trading days to go</span></div>
      <div class="bar"><div style="width:{pct * 100:.0f}%"></div></div>
      <p class="muted small">By then, a gap of more than about ±{mh['cp_band2']:.0%} from the {BENCH_NAME} would start to mean something.
      Even then, judging a stock-picker properly takes years, which is why the {T('backtest', 'backtest')} matters too.</p></div>
  </div>
  <div class="tiles">{''.join(tiles)}</div>
  <div class="card plot"><div id="gapChart"></div>
    <p class="muted small pad">The blue line is how far the model is ahead (above 0) or behind (below 0) the {BENCH_NAME}. The shaded
    funnel is the {T('luck', 'luck range')}: where a portfolio with no skill at all would usually land. It widens over time because luck adds
    up. Only a line that escapes the funnel tells you something.</p></div>
  <div class="card plot"><div id="yearChart"></div>
    <p class="muted small pad">Each bar is one full year of the {T('backtest', 'backtest')}: how much more (green) or less (red) the model made
    than the {BENCH_NAME}. Even a good model has plenty of red years.</p></div>"""


def _holdings_html(results, mh, names, buffer, live=None):
    rows = []
    lh = (live or {}).get("holdings") or {}
    lbl = _since_label(live) if live else ""
    short = "today" if lbl == "Today so far" else lbl.replace("Since the last close (", "since ").rstrip(")")
    for h in results["holdings"]:
        t, r = h["ticker"], h["rank_today"]
        nm, f = escape(names.get(t, t.replace(".L", ""))), mh["per_f100"].get(t)
        lv = lh.get(t) or {}
        ret = lv.get("since_entry", h["return_since_entry"])
        day = lv.get("day")
        day_chip = "" if day is None else f"<span class='today-mv {_cls(day)}' title='{lbl}'>{_pct(day, dp=1)} {short}</span>"
        day_txt = "" if day is None else f" {lbl} it is <b class='{_cls(day)}'>{_pct(day, dp=1)}</b> (live, ~15 min delayed)."
        safe = "safe" if r <= buffer else "in the sell zone"
        zone = (f"in the model's top {TOP_N}: a favourite" if r <= TOP_N else
                f"inside the top {buffer}, so it's kept" if r <= buffer else
                f"below the #{buffer} sell line today. It's sold only if its 10-day average rank stays below the line "
                "and the swap is worth the tax")
        vs = "" if f is None else (f" The {BENCH_NAME} did {_pct(f, dp=1)} over the same time, so this pick is "
                                   f"<b class='{_cls(ret - f)}'>{'ahead' if ret >= f else 'behind'}</b> by {abs(ret - f):.1%}.")
        meter = max(0.0, min(1.0, 1 - (r - 1) / 350))
        mcls = "b-top" if r <= TOP_N else ("b-mid" if r <= buffer else "b-out")
        rows.append(f"""<details class="hold"><summary>
      <div class="h-l"><b>{escape(t.replace('.L', ''))}</b><span class="muted">{nm}</span></div>
      <div class="h-r">{day_chip}{_badge(r, buffer)}<span class="{_cls(ret)}">{_pct(ret, dp=1)}</span></div></summary>
      <div class="h-x"><p>{nm} ({escape(h['sector'])}) was bought on {escape(h['entry_date'])} and is
      <b class="{_cls(ret)}">{_pct(ret, dp=1)}</b> since.{vs}{day_txt}</p>
      <p>Today the model ranks it <b>#{r}</b> of about 350, {zone}.</p>
      <div class="meter"><div class="{mcls}" style="width:{meter * 100:.0f}%"></div><i style="left:{(1 - (buffer - 1) / 350) * 100:.0f}%"></i></div>
      <div class="meter-l muted small"><span>#350</span><span>sell line #{buffer}</span><span>#1</span></div>
      <p class="muted small">Paper value £{lv.get('value_gbp', h['value_gbp']):.2f} · status: {safe}</p></div></details>""")
    return "".join(rows)


def _mix(c):
    """Heatmap colour for a correlation: pale = no link, blue = move together, orange = move in opposite directions."""
    k = min(abs(c) / 0.8, 1)
    end = (31, 95, 196) if c >= 0 else (232, 105, 40)
    rgb = [round(a + (b - a) * k) for a, b in zip((243, 245, 249), end)]
    return "#%02x%02x%02x" % tuple(rgb), ("#FFFFFF" if c >= 0.5 else TEXT)


def _risk_html(risk, names):
    """Section 5: which holdings move together, and how much could be lost on a bad day or month (see src/risk.py)."""
    if not risk:
        return "<p class='card muted'>Appears after the next evening update.</p>"
    tk = risk["tickers"]
    sh = [t.replace(".L", "") for t in tk]
    nm = [escape(names.get(t, s)) for t, s in zip(tk, sh)]
    pairs = sorted(((c, i, j) for i, row in enumerate(risk["corr"]) for j, c in enumerate(row) if j > i and c is not None),
                   reverse=True)
    avg = sum(p[0] for p in pairs) / max(len(pairs), 1)
    if avg < 0.25:
        head, sub = "Your stocks mostly do their own thing", "A bad day for one usually doesn't mean a bad day for all of them."
    elif avg < 0.5:
        head, sub = "Your stocks overlap a bit, but it's not all one bet", "They share some good and bad days, as most UK shares do."
    else:
        head, sub = "Your stocks tend to move as a pack", "On a bad day, expect most of them to fall together."
    score = lambda c: f"{c * 100:.0f}"
    top = "".join(f"<li><b>{escape(sh[i])}</b> and <b>{escape(sh[j])}</b> <span class='muted'>({nm[i]}, {nm[j]})</span>: "
                  f"<b>{score(c)}</b></li>" for c, i, j in pairs[:3])
    mean = lambda i: np.mean([c for j, c in enumerate(risk["corr"][i]) if j != i and c is not None] or [1.0])
    loner = min(range(len(tk)), key=mean)
    grid = "<tr><td></td>" + "".join(f"<th scope='col'><span>{escape(s)}</span></th>" for s in sh) + "</tr>"
    for i, row in enumerate(risk["corr"]):
        grid += f"<tr><th scope='row'>{escape(sh[i])}</th>"
        for j, c in enumerate(row):
            if i == j:
                grid += "<td class='self'></td>"
            elif c is None:
                grid += f"<td data-i='{i}' data-j='{j}'>–</td>"
            else:
                bg, fg = _mix(c)
                minus = " class='minus'" if c <= -0.095 else ""          # three characters need a smaller font on a phone
                grid += f"<td{minus} data-i='{i}' data-j='{j}' style='background:{bg};color:{fg}'>{score(c)}</td>"
        grid += "</tr>"

    v, b = risk["var"], risk.get("bench_var")
    since = pd.Timestamp(risk["var_from"]).strftime("%b %Y")

    def loss(k, title, freq, span):
        x = v[k]
        vs = ("" if not b else f"<div class='tile-l'>Same £ in a {BENCH_NAME} fund: <b data-loss='{b[k]['var']}'>"
                               f"{b[k]['var']:.1%}</b></div>")
        return (f"<div class='tile'><div class='tile-t'>{title}</div>"
                f"<div class='tile-v neg' data-loss='{x['var']}'>{x['var']:.1%}</div>"
                f"<div class='tile-l'>or more lost ({x['var']:.1%}), about {freq}</div>{vs}"
                f"<div class='tile-l'>Worst {span} since {since}: <b data-loss='{-x['worst']}'>{-x['worst']:.1%}</b></div></div>")

    return f"""
  <div class="card"><div class="card-h">📉 How much could I lose?</div>
    <div class="tiles risk-tiles">{loss('day', 'On a bad day', '1 trading day in 20', 'day')}{loss('month', 'In a bad month', '1 month in 20', 'month')}</div>
    <p class="muted small">This is called {T('var', 'Value at Risk')}. It takes the stocks you own now, in today's amounts, and replays them through
    real prices since {since}. It isn't a limit: on those 1-in-20 days the average loss was <b data-loss="{v['day']['beyond']}">{v['day']['beyond']:.1%}</b>,
    and a crash could be much worse.</p></div>
  <div class="card"><div class="card-h">🧲 Which of my stocks move together?</div>
    <p class="risk-h"><b>{head}.</b> {sub} The average {T('corr', 'match score')} is <b>{score(avg)} out of 100</b>.</p>
    <div class="tw"><table class="hm" id="hm" aria-label="Match score for each pair of holdings">{grid}</table></div>
    <div class="hm-key"><span>Opposite</span><i></i><span>No link</span><i class="up"></i><span>Together</span></div>
    <p class="hm-read" id="hmRead" aria-live="polite">👆 Tap any square to see what it means.</p>
    <p class="small"><b>Most alike</b></p><ul class="steps">{top}</ul>
    <p class="muted small">If two stocks score high, owning both is closer to one bigger bet than two separate ones. The one that goes its own way
    most is <b>{escape(sh[loner])}</b> ({nm[loner]}). Scores use daily moves over the last year, and they often rise in a crash, when most shares fall together.</p></div>
  <p class="muted small pad">This section is information only. The model doesn't use it to pick, size or sell anything.</p>"""


def build_dashboard(results: dict, bt: dict, nav: pd.DataFrame, live: dict | None = None) -> str:
    """`nav` is the daily record (closes only). `live` (from intraday.py) adds today-so-far prices on top of it for
    section 1 and the holdings; the report card (section 2) always uses the daily closes."""
    v, model, buffer = results["verdict"], results["model"], results["buffer_rank"]
    td = results["today"]
    e = lambda x: escape(str(x))
    nm = lambda t: e(t.replace(".L", ""))
    names = _names()
    bt = bt or {}
    mh = _model_health(results, bt, nav)

    # ---------------- data for the in-browser parts
    tot = sum(h["value_gbp"] for h in results["holdings"]) or 1
    cols = ["date", "portfolio_gbp", "FTSE 100 tracker", "FTSE 250 tracker"]
    nav_rows = nav[cols].round(4).values.tolist() if len(nav) else []
    if live and nav_rows:
        nav_rows = [r for r in nav_rows if r[0] < live["date"]] + [
            [live["date"], live["portfolio_gbp"], live["benchmarks"]["FTSE 100 tracker"], live["benchmarks"]["FTSE 250 tracker"]]]
    data = {
        "nav": nav_rows,
        "live": None if not live else {"t": live["as_of_uk"][-5:], "bd": live["bench_day"], "base": live["base_date"],
                                        "lbl": _since_label(live)},
        "paper": live["portfolio_gbp"] if live else results["paper"]["value_gbp"],
        "holdings": [{"t": h["ticker"].replace(".L", ""), "n": names.get(h["ticker"], ""), "s": h["sector"],
                      "w": h["value_gbp"] / tot, "px": h.get("price_gbp"), "r": h["rank_today"]} for h in results["holdings"]],
        "trades": [{"t": t["ticker"].replace(".L", ""), "n": names.get(t["ticker"], ""), "a": t["action"], "c": t["change_gbp"],
                    "why": t.get("why", "")} for t in td["trades"]],
        "default": results.get("my_portfolio") or {"amount_gbp": 100, "start_date": results["paper"]["start_date"]},
        "mk": results.get("markowitz"),
        "bs": {"r": results.get("risk_free", 0.0375),
               "stocks": [{"t": h["ticker"].replace(".L", ""), "px": h.get("price_gbp"),
                           "vol": next((x["vol"] for x in ((results.get("markowitz") or {}).get("stocks") or [])
                                        if x["t"] == h["ticker"]), 0.30)} for h in results["holdings"]]},
        "mh": {"gap": mh["gap_series"], "te": mh["te"], "years": mh["years"], "ym": mh["yr_model"], "yf": mh["yr_f100"]},
        "buffer": buffer,
        "risk": None if not results.get("risk") else {
            "t": [t.replace(".L", "") for t in results["risk"]["tickers"]],
            "n": [names.get(t, "") for t in results["risk"]["tickers"]], "c": results["risk"]["corr"]},
    }
    data_json = json.dumps(data).replace("</", "<\\/")

    # ---------------- 3 · today
    n_tr = len(td["trades"])
    if n_tr:
        today_h = f"🔔 {n_tr} trade{'s' if n_tr > 1 else ''} to make"
        today_p = "The model wants to swap something. The table shows each trade sized for <b>your</b> amount."
    else:
        today_h = "✅ Nothing to do today"
        today_p = (f"Every stock you hold is still in the model's top {buffer}, so you just hold. "
                   f"The next full {T('rebalance', 're-pick')} is in {results['next_rebalance_in_trading_days']} trading days.")
    extra = ""
    da = td.get("drop_alerts") or []
    if da:
        extra += ("<div class='card'><div class='card-h'>⚠️ Sudden drops today</div><p class='muted small'>These fell 8%+ today or 15%+ "
                  f"since bought. They're only sold if the model also ranks them below #{buffer}; otherwise the model still "
                  "likes them and holds on.</p>" + _table(da, [
                      ("Stock", lambda a: f"<b>{nm(a['ticker'])}</b>"),
                      ("Today", lambda a: f"<span class='{_cls(a['day'])}'>{_pct(a['day'])}</span>"),
                      ("Since bought", lambda a: f"<span class='{_cls(a['since_entry'])}'>{_pct(a['since_entry'])}</span>"),
                      ("Rank", lambda a: f"#{a['raw_rank']}"),
                      ("Decision", lambda a: "<span class='pill neg'>SELL</span>" if a["sell"] else "<span class='pill warn'>HOLD</span>")])
                  + "</div>")
    hb = td.get("held_back") or []
    tr = results.get("tax_rule") or {}
    if hb:
        extra += (f"<details class='card fold'><summary><span class='card-h'>🧾 Swaps skipped to save tax ({len(hb)})</span>"
                  "<span class='chev'>▾</span></summary><p class='muted small'>The model slightly preferred another stock, but the "
                  f"expected gain was smaller than the {tr.get('hurdle', 0.007):.1%} it costs to swap ({T('stamp', 'stamp duty')} + "
                  f"spread), so the {T('taxrule', 'tax rule')} keeps what you have."
                  + (" This only applies to stocks still ranked in the top half." if tr.get("clear_out_pct") else "") + "</p>" + _table(hb, [
                      ("Keep", lambda a: f"<b>{nm(a['keep'])}</b>"), ("Instead of", lambda a: nm(a["instead_of"])),
                      ("Expected gain", lambda a: "–" if a["expected_gain"] is None else _pct(a["expected_gain"]))]) + "</details>")
    lt = (results.get("last_trades") or {})
    if lt.get("trades") and not n_tr:
        extra += (f"<details class='card fold'><summary><span class='card-h'>🕘 Last trades ({e(lt.get('date'))})</span>"
                  "<span class='chev'>▾</span></summary>" + _table(lt["trades"], [
                      ("Stock", lambda a: f"<b>{nm(a['ticker'])}</b>"),
                      ("Action", lambda a: f"<span class='pill {'neg' if a['action'] == 'SELL' else 'pos'}'>{e(a['action'])}</span>"),
                      ("Why", lambda a: f"<span class='muted wrap'>{e(a.get('why', ''))}</span>")]) + "</details>")

    # ---------------- 4 · holdings
    holdings = _holdings_html(results, mh, names, buffer, live)
    held = {h["ticker"] for h in results["holdings"]}
    watch = _table(results["watchlist"], [
        ("#", lambda w: w["rank"]),
        ("Stock", lambda w: f"<b>{nm(w['ticker'])}</b> <span class='muted'>{e(names.get(w['ticker'], ''))[:26]}</span>"),
        ("", lambda w: "<span class='pill acc'>you own</span>" if w["ticker"] in held else ""),
        ("Score", lambda w: f"{w['score']:.3f}")])

    # ---------------- 5 · track record (backtest)
    bt_html = ""
    if bt.get("growth"):
        key = [f"{model} · daily check", f"{model} · monthly", "Random stocks (typical)", "Equal-weight (all)",
               "FTSE 100 tracker", "FTSE 250 tracker"]
        key = [k for k in key if k in bt["growth"]]
        g = go.Figure()
        for s, series in bt["growth"].items():
            c, d = line_style(s)
            g.add_trace(go.Scatter(x=list(series), y=list(series.values()), name=legend_name(s),
                                   visible=True if s in key else "legendonly",
                                   line=dict(color=c, width=2.6 if s == key[0] else 1.5, dash=d), hovertemplate="£%{y:,.0f}"))
        g.update_yaxes(type="log", tickprefix="£", dtick=0.30103, minor=dict(showgrid=False))      # gridlines at each doubling
        bt_html += (f"<div class='card plot'>{_style(g, 'If you had put £100 in at the start of 2012', 470, legend_cols=True)}"
                    "<p class='muted small pad'>Each gridline is a doubling. The thick blue line is today's model with the daily "
                    "check. Tap names in the key to show or hide other strategies.</p></div>")
        lab = lambda s: ("Model " + ("d" if "daily" in s else "m")) if " · " in s else \
            {"Equal-weight (all)": "EqW", "FTSE 100 tracker": "F100", "FTSE 250 tracker": "F250", "Random stocks (typical)": "Rand"}.get(s, s)
        years = sorted({y for s in key for y in bt["yearly"].get(s, {})})
        z = [[bt["yearly"][s].get(y) for s in key] for y in years]
        hm = go.Figure(go.Heatmap(z=z, y=years, x=[lab(s) for s in key], zmid=0, zmin=-0.4, zmax=0.4,
                                  colorscale=[[0, "#e66767"], [0.5, "#F3F5F9"], [1, "#3987e5"]],
                                  text=[[("" if c is None else f"{c:+.0%}") for c in r] for r in z], texttemplate="%{text}",
                                  textfont=dict(color=TEXT), hovertemplate="%{x}, %{y}: %{text}<extra></extra>", showscale=False))
        hm.update_layout(hovermode="closest"); hm.update_yaxes(autorange="reversed", type="category"); hm.update_xaxes(side="top", tickangle=0, tickfont=dict(size=10))
        bt_html += (f"<div class='card plot'>{_style(hm, 'Return each year (blue = gain · red = loss)', 130 + 26 * len(years), top=64)}"
                    "<p class='muted small pad'>Columns: Model d = the model with daily check (what you follow), Model m = monthly only, "
                    "Rand = a typical random portfolio, EqW = every FTSE 350 stock equally, F100/F250 = FTSE trackers.</p></div>")
        rows = sorted(bt["table"].items(), key=lambda kv: -kv[1]["Sharpe"])[:12]
        bt_html += (f"<div class='card'><div class='card-h'>🏁 All strategies tested, best first</div>" + _table(rows, [
            ("Strategy", lambda r: f"<b>{e(legend_name(r[0]))}</b>"), (T("sharpe", "Sharpe"), lambda r: f"{r[1]['Sharpe']:.2f}"),
            (T("cagr", "Per year"), lambda r: f"<span class='{_cls(r[1]['CAGR'])}'>{r[1]['CAGR']:.1%}</span>"),
            (T("drawdown", "Worst fall"), lambda r: f"<span class='neg'>{r[1]['Max drawdown']:.0%}</span>"),
            ("£100 →", lambda r: f"£{r[1]['£100 grew to']:,.0f}")]) + "</div>")
        dvm = bt.get("daily_vs_monthly") or []
        if dvm:
            bt_html += ("<div class='card'><div class='card-h'>🔁 Does checking every day help?</div>" + _table(dvm, [
                ("Model", lambda r: f"<b>{e(SHORT.get(r['model'], r['model']))}</b>"),
                ("Monthly", lambda r: f"{r['sharpe_monthly']:.2f}"), ("Daily check", lambda r: f"{r['sharpe_daily']:.2f}"),
                ("No tax rule", lambda r: f"{r['sharpe_daily_no_tax_rule']:.2f}" if "sharpe_daily_no_tax_rule" in r else "–")]) +
                f"<p class='muted small'>{T('sharpe', 'Sharpe')} for each way of running the model, after costs. “No tax rule” is the "
                f"daily check without the {T('taxrule', 'tax rule')}: far more trading, so its score depends most on costs staying low.</p></div>")
        auc = ", ".join(f"{SHORT.get(k, k)} {val:.3f}" for k, val in (bt.get("auc") or {}).items())
        cov = bt.get("coverage") or {}
        cov_txt = f"{min(cov.values()):.0%}–{max(cov.values()):.0%}" if cov else "–"
        bt_html += (f"<p class='muted small'>Backtest {e(' → '.join(bt.get('period') or []))}, refreshed {e(bt.get('generated'))}. "
                    f"{T('auc', 'Prediction accuracy')} (0.50 = coin flip): {e(auc)}. Price data covers {cov_txt} of FTSE 350 members. "
                    "The model was fixed in advance using 2012–2023, with 2024–26 kept locked away as a fair final test.</p>")

    my = results.get("my_portfolio") or {}
    if live:
        stamp = (f"<span class='live-dot'></span>Live · updated {e(_uk_time(live['as_of_utc']))} · "
                 f"prices ~{live.get('delay_min', 15)} min delayed")
        live_note = ("<p class='muted small live-note'>🕒 Prices refresh about every 30 minutes while the London market is open "
                     "(they're ~15 minutes behind). The picks, trades and report card are still worked out once a day, "
                     "after the close.</p>")
        today_live = ("<p class='muted small'>Trades are only decided after the market closes, so this is still last "
                      "night's decision. Tonight's run updates it.</p>")
    else:
        stamp = f"Updated {e(_uk_time(results['generated_at_utc']))} · closing prices for {e(results['market_date'])}"
        live_note, today_live = "", ""
    return f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><meta name="robots" content="noindex">
<meta name="theme-color" content="{BG}"><meta name="apple-mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<title>Trading System · {e(results['market_date'])}</title>
<script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script><style>{CSS}</style></head><body>
<header class="top"><div class="top-row"><div><div class="brand">🇬🇧 Trading System</div>
<div class="sub">FTSE 350 stock picker</div><div class="stamp">{stamp}</div></div>
<button type="button" class="help" data-g="howitworks" aria-label="How this works">?</button></div>
<nav class="jump" id="jump">
  <a href="#you">💷 Me</a><a href="#model">🩺 Model</a><a href="#today">📅 Today</a><a href="#own">📊 Holdings</a><a href="#risk">🎢 Risk</a>
  <a href="#record">🧪 Track record</a><a href="#tools">🧮 Tools</a></nav></header>
<main>
<div class="card welcome" id="welcome"><button type="button" class="x" id="welcomeX" aria-label="Dismiss">✕</button>
  <b>👋 How to read this page</b><p>It goes top to bottom: how your money is doing, whether the model is any good, what to do
  today, then the details. Words with a <span class="term demo">dotted underline</span> explain themselves when you tap them, and the
  <b>?</b> at the top explains the whole system.</p></div>

<section id="you" class="sec">
  <div class="sec-h"><span class="num">1</span><div><h2>How is my money doing?</h2>
    <p>Your real Trading 212 amount, grown in line with the model's picks, next to what the same money would have done in a simple index fund.</p></div></div>
  <div class="hero card glow">
    <div class="hero-l">My portfolio today</div>
    <div id="myValue" class="hero-v">£–</div>
    <div id="myChange" class="hero-c"></div>
    <div id="myToday" class="hero-t"></div>
    <div id="mySince" class="muted small"></div>
    <div id="mySentence" class="sentence"></div>
    <div class="chips"><div class="chip"><span>Same £ in a {T('ftse100', 'FTSE 100')} fund</span><b id="vs100">–</b></div>
      <div class="chip"><span>Same £ in a {T('ftse250', 'FTSE 250')} fund</span><b id="vs250">–</b></div>
      <div class="chip"><span>Me vs FTSE 250</span><b id="ahead">–</b></div></div>
  </div>
  <div class="card plot"><div class="seg" id="range"><button data-r="all" class="on">All</button><button data-r="20">Last month</button><button data-r="5">Last week</button></div>
    <div id="myChart"></div><p id="myChartNote" class="muted small pad"></p></div>
  {live_note}
  <details class="card fold"><summary><span class="card-h">💼 How much of each stock I should own</span><span class="chev">▾</span></summary>
    <div id="mySplit"></div>
    <p class="muted small">Your current value split across the model's 10 stocks (more money in its higher-ranked picks: about 14% in #1 down to 6% in #10). Buying from
    scratch? Use <b>value orders</b> on Trading 212 (e.g. "buy £8.50 of ROR"); about 0.6% goes on {T('stamp', 'stamp duty')} + spread.</p></details>
  <a class="btn ghost" href="{EDIT_URL}" target="_blank" rel="noopener">✏️ Change my amount (£{my.get('amount_gbp', '–')}) or start date</a>
</section>

<section id="model" class="sec">
  <div class="sec-h"><span class="num">2</span><div><h2>How is the model doing?</h2>
    <p>A report card. Green = good sign, amber = no verdict yet or worth knowing, red = a warning. Tap any tile for the explanation.</p></div></div>
  {_health_html(mh, buffer)}
</section>

<section id="today" class="sec">
  <div class="sec-h"><span class="num">3</span><div><h2>What do I need to do today?</h2>
    <p>Each weekday evening the model checks your stocks. If anything needs buying or selling, it shows here and pings your phone.</p></div></div>
  <div class="card today-card"><div class="today-h">{today_h}</div><p>{today_p}</p>{today_live}<div id="todayTrades"></div>
    <div class="kv-row"><div><span class="muted">Today's run</span><b>{e(td['type'])}</b></div>
    <div><span class="muted">Next {T('rebalance', 're-pick')}</span><b>{results['next_rebalance_in_trading_days']} trading days</b></div>
    <div><span class="muted">Last re-pick</span><b>{e(results['last_rebalance'])}</b></div></div></div>
  {extra}
  <details class="card fold"><summary><span class="card-h">⚙️ How the model decides what to trade</span><span class="chev">▾</span></summary>
    <ol class="steps">
      <li><b>Score every stock.</b> Each evening the model gives all ~350 FTSE 350 stocks a {T('score', 'score')} for how likely they
      are to beat the others over the next month, then puts them in order ({T('rank', 'rank')} #1 = favourite).</li>
      <li><b>Once a month, re-pick.</b> It aims to hold the top 15, with more money in its favourites (about 14% down to 6%), but only swaps a stock if the expected gain beats
      the ~0.7% cost of swapping, or if the stock has sunk into the bottom half of the rankings (the {T('taxrule', 'tax rule')}).</li>
      <li><b>Every day, check.</b> A stock is sold if its {T('smoothed', '10-day average rank')} falls below #{buffer}
      (the {T('buffer', 'sell line')}), at most {results.get('max_swaps_per_day', 2)} swaps a day.</li>
      <li><b>Safety net.</b> If a stock drops 8%+ in a day or 15%+ since bought <i>and</i> the model ranks it below #{buffer}, it's sold.</li>
      <li><b>You get told.</b> A phone alert arrives only when there's something to do.</li></ol></details>
</section>

<section id="own" class="sec">
  <div class="sec-h"><span class="num">4</span><div><h2>What do I own, and why?</h2>
    <p>The 15 stocks the model holds. The badge is today's {T('rank', 'rank')}: <span class="badge b-top">green</span> top 15,
    <span class="badge b-mid">amber</span> top {buffer} (kept), <span class="badge b-out">red</span> could be sold. Tap a stock for the story.</p></div></div>
  <div class="card list">{holdings}</div>
  <details class="card fold"><summary><span class="card-h">👀 Next in line: the model's current top 15</span><span class="chev">▾</span></summary>
    <p class="muted small">If a stock is sold, the replacement comes from the top of this list. The {T('score', 'score')} is the
    model's {T('smoothed', '10-day average')} estimate that the stock beats the typical FTSE 350 stock next month.</p>{watch}</details>
</section>

<section id="risk" class="sec">
  <div class="sec-h"><span class="num">5</span><div><h2>How risky is it?</h2>
    <p>What a bad day or month could cost you, and whether your stocks are really separate bets.</p></div></div>
  {_risk_html(results.get("risk"), names)}
</section>

<details id="record" class="sec fold-sec"><summary class="sec-h"><span class="num">6</span><div><h2>Track record <span class="chev">▾</span></h2>
    <p>How the same rules would have done since 2012 on real prices, after costs. Tap to open.</p></div></summary>
  {bt_html or "<p class='muted'>Appears after the next full backtest.</p>"}
</details>

<details id="tools" class="sec fold-sec"><summary class="sec-h"><span class="num">7</span><div><h2>Learning tools <span class="chev">▾</span></h2>
    <p>Two calculators for learning finance ideas. They don't change the model's picks. Tap to open.</p></div></summary>
  <div class="card"><div class="card-h">📐 {T('frontier', 'Efficient frontier')} · your 15 holdings</div>
    <p class="muted small">Could mixing your 15 stocks in different amounts give the same return with less risk? Each dot is one stock;
    the line is the best possible mixes based on the last year.</p>
    <div id="mkChart"></div>
    <div id="mkTable"></div>
    <p class="muted small">Tested 2012–2023 (Sharpe): equal 0.557 · {T('minvol', 'min-volatility')} 0.560 (smoother: worst fall −41%→−36%)
    · max-Sharpe 0.540. None beat equal amounts by enough to switch. Since 19 Dec 2026 the system tilts towards its top-ranked picks instead (14% down to 6%).</p></div>
  <div class="card"><div class="card-h">🧮 {T('bs', 'Black-Scholes')} option pricer</div>
    <p class="muted small">What is the right price for an option (the right, not the duty, to buy or sell a share at a set price
    later)? Pick a stock and play with the numbers.</p>
    <div class="form">
      <label>Stock<select id="bsStock"></select></label>
      <label>Share price £<input id="bsS" type="number" step="0.01"></label>
      <label>Strike £ (the set price)<input id="bsK" type="number" step="0.01"></label>
      <label>Days until it expires<input id="bsD" type="number" value="30"></label>
      <label>Volatility % (how jumpy)<input id="bsV" type="number" step="0.1"></label>
      <label>Interest rate %<input id="bsR" type="number" step="0.05"></label>
      <label>Dividend yield %<input id="bsQ" type="number" step="0.1" value="0"></label>
    </div>
    <div id="bsOut"></div>
    <p class="muted small">{T('greeks', 'What do delta, gamma, vega, theta and rho mean?')}</p></div>
</details>

<p class="muted small center foot">⚠️ Paper trading and research only, not financial advice. Picks updated {e(_uk_time(results['generated_at_utc']))} ·
<a href="results.json">raw data</a> · <a href="{REPO}">GitHub</a></p>
</main>
<div class="sheet-bg" id="sheetBg"></div>
<div class="sheet" id="sheet" role="dialog" aria-modal="true" aria-labelledby="sheetT"><div class="grab"></div>
  <button type="button" class="x" id="sheetX" aria-label="Close">✕</button><h3 id="sheetT"></h3><div id="sheetB"></div></div>
<script type="application/json" id="D">{data_json}</script>
<script>{JS}</script><script>{TOOLS_JS}</script></body></html>"""


CSS = """
:root{--bg:#F4F6FA;--card:#FFFFFF;--card2:#F5F7FB;--line:#E3E7EE;--text:#111827;--muted:#5B6475;--acc:#2563EB;
--pos:#0E8F4F;--neg:#D23645;--warn:#B26A00;color-scheme:light}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:118px}html,body{margin:0;background:var(--bg);color:var(--text);
font-family:Inter,system-ui,-apple-system,'Segoe UI',sans-serif;-webkit-font-smoothing:antialiased}
a{color:var(--acc)}b{font-weight:650}
.top{position:sticky;top:0;z-index:5;background:rgba(244,246,250,.92);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px);
border-bottom:1px solid var(--line);padding-top:env(safe-area-inset-top)}
.top-row{display:flex;justify-content:space-between;align-items:center;gap:10px;padding:12px 16px 8px;max-width:980px;margin:0 auto}
.brand{font-weight:700;font-size:17px;letter-spacing:.2px}.sub{color:var(--muted);font-size:11.5px;margin-top:2px}
.help{width:34px;height:34px;border-radius:50%;border:1px solid rgba(79,140,255,.45);background:rgba(79,140,255,.14);color:var(--acc);
font:700 16px Inter,system-ui,sans-serif;cursor:pointer;flex:none}
.jump{display:flex;gap:6px;overflow-x:auto;padding:0 12px 10px;max-width:980px;margin:0 auto;scrollbar-width:none}
.jump::-webkit-scrollbar{display:none}
.jump a{flex:none;text-decoration:none;color:var(--muted);font-size:12.5px;font-weight:600;padding:6px 11px;border-radius:999px;
border:1px solid var(--line);background:var(--card)}
.jump a.on{color:var(--text);border-color:rgba(79,140,255,.5);background:rgba(79,140,255,.16)}
main{max-width:980px;margin:0 auto;padding:14px 14px 40px}
.sec{margin:6px 0 26px}
.sec-h{display:flex;gap:12px;align-items:flex-start;margin:18px 2px 12px;list-style:none;cursor:default}
.sec-h::-webkit-details-marker{display:none}
.fold-sec>.sec-h{cursor:pointer}
.num{flex:none;width:28px;height:28px;border-radius:50%;display:grid;place-items:center;font-weight:750;font-size:14px;
background:var(--acc);color:#fff;margin-top:2px}
.sec-h h2{margin:0;font-size:20px;letter-spacing:-.3px}.sec-h p{margin:4px 0 0;color:var(--muted);font-size:13px;line-height:1.5}
.fold-sec:not([open])>.sec-h{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px}
.chev{color:var(--muted);font-size:13px;transition:transform .15s;display:inline-block}
details[open]>summary .chev{transform:rotate(180deg)}
.card{background:var(--card);border:1px solid var(--line);border-radius:18px;padding:14px;margin-bottom:12px;min-width:0}
.card.plot{padding:6px 6px 4px;overflow:hidden}.card-h{font-weight:650;font-size:14.5px;margin:2px 0 10px;display:block}
.fold>summary{list-style:none;display:flex;justify-content:space-between;align-items:center;cursor:pointer}
.fold>summary::-webkit-details-marker{display:none}.fold>summary .card-h{margin:0}.fold[open]>summary{margin-bottom:10px}
.glow{background:radial-gradient(120% 140% at 0% 0%,rgba(79,140,255,.22),transparent 55%),var(--card);
box-shadow:0 6px 20px rgba(17,24,39,.06),inset 0 0 0 1px rgba(37,99,235,.10)}
.welcome{position:relative;border-color:rgba(79,140,255,.35);background:rgba(79,140,255,.07);font-size:13.5px;line-height:1.55;padding-right:40px}
.welcome p{margin:6px 0 0;color:var(--muted)}
.x{position:absolute;top:8px;right:8px;width:30px;height:30px;border-radius:50%;border:0;background:var(--card2);color:var(--muted);
font-size:13px;cursor:pointer}
.hero{padding:18px 16px}.hero-l{color:var(--muted);font-size:13px}
.hero-v{font-size:42px;font-weight:750;letter-spacing:-1px;margin:2px 0;font-variant-numeric:tabular-nums}
.hero-c{font-size:15px;font-weight:650;margin-bottom:4px}
.hero-t{font-size:13.5px;font-weight:600;margin-bottom:4px}.hero-t:empty{display:none}
.stamp{font-size:11.5px;font-weight:600;color:var(--text);margin-top:3px;display:flex;align-items:center;gap:6px;flex-wrap:wrap}
.live-dot{width:8px;height:8px;border-radius:50%;background:#16a34a;box-shadow:0 0 0 3px rgba(22,163,74,.18);flex:none}
.today-mv{font-size:11.5px;font-weight:600}.live-note{margin:-4px 4px 12px}
.sentence{margin-top:10px;font-size:14px;line-height:1.5}
.chips{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:14px}
.chip{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:9px 10px;min-width:0}
.chip span{display:block;color:var(--muted);font-size:10.5px;line-height:1.3}.chip b{font-size:14px;white-space:nowrap}
.pos{color:var(--pos)}.neg{color:var(--neg)}.muted{color:var(--muted)}.small{font-size:12px;line-height:1.5}
.center{text-align:center}.pad{padding:0 8px}.wrap{white-space:normal}.foot{margin-top:24px}
.term{background:none;border:0;padding:0;font:inherit;color:inherit;cursor:help;text-decoration:underline dotted rgba(79,140,255,.85);
text-underline-offset:3px;text-decoration-thickness:1.5px}
.term:hover,.term:focus-visible{color:var(--acc);outline:none}
.term.demo{cursor:default}
.pill{display:inline-block;font-size:11.5px;font-weight:650;padding:4px 10px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}
.pill.acc{color:var(--acc);background:rgba(79,140,255,.12);border-color:rgba(79,140,255,.35)}
.pill.warn{color:var(--warn);background:rgba(245,185,65,.12);border-color:rgba(245,185,65,.35)}
.pill.neg{color:var(--neg);background:rgba(255,92,108,.12);border-color:rgba(255,92,108,.35)}
.pill.pos{color:var(--pos);background:rgba(47,210,122,.12);border-color:rgba(47,210,122,.35)}
.badge{display:inline-block;min-width:40px;text-align:center;font-size:12px;font-weight:700;padding:3px 8px;border-radius:8px}
.b-top{color:var(--pos);background:rgba(47,210,122,.14)}.b-mid{color:var(--warn);background:rgba(245,185,65,.14)}
.b-out{color:var(--neg);background:rgba(255,92,108,.14)}
.tw{overflow-x:auto}.tbl{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.tbl th,.tbl td{padding:9px 8px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
.tbl tr:last-child td{border-bottom:0}
.tbl th{color:var(--muted);font-weight:600;font-size:11px;text-transform:uppercase;letter-spacing:.4px}
.tbl th:first-child,.tbl td:first-child{text-align:left}
/* verdict + tiles */
.kicker{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.6px;font-weight:650}
.verdict-h{font-size:21px;font-weight:750;letter-spacing:-.3px;margin:6px 0 6px;line-height:1.3}
.verdict-p{margin:0 0 12px;font-size:14px;line-height:1.55}
.verdict-card.good{box-shadow:inset 0 0 0 1px rgba(47,210,122,.35)}.verdict-card.bad{box-shadow:inset 0 0 0 1px rgba(255,92,108,.35)}
.verdict-card.ok{box-shadow:inset 0 0 0 1px rgba(245,185,65,.3)}
.cp{background:var(--card2);border:1px solid var(--line);border-radius:14px;padding:10px 12px}
.cp-l{display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;font-size:13px}
.bar{height:8px;border-radius:99px;background:var(--line);margin:8px 0 4px;overflow:hidden}
.bar div{height:100%;border-radius:99px;background:linear-gradient(90deg,var(--acc),#7aa5ff)}
.cp p{margin:6px 0 0}
.tiles{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin-bottom:12px}
@media(min-width:760px){.tiles{grid-template-columns:repeat(3,minmax(0,1fr))}}
.tile{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:12px;min-width:0;border-top-width:3px}
.tile.good{border-top-color:var(--pos)}.tile.ok{border-top-color:var(--warn)}.tile.bad{border-top-color:var(--neg)}
.tile summary{list-style:none;cursor:pointer}.tile summary::-webkit-details-marker{display:none}
.tile-t{font-size:12px;color:var(--muted);font-weight:600}.tile-v{font-size:22px;font-weight:750;margin:4px 0 2px;font-variant-numeric:tabular-nums}
.tile-l{font-size:12px;color:var(--muted);line-height:1.4}
.tile-more{font-size:11px;color:var(--acc);margin-top:6px}.tile[open] .tile-more{display:none}
.tile-x{font-size:12.5px;line-height:1.55;margin-top:8px;border-top:1px solid var(--line);padding-top:8px}
.tile[open]{grid-column:1/-1}
/* today */
.today-h{font-size:19px;font-weight:750;margin-bottom:4px}.today-card p{margin:4px 0 8px;font-size:14px;line-height:1.5}
.steps{margin:0;padding-left:20px;font-size:13.5px;line-height:1.6}.steps li{margin-bottom:8px}
/* holdings list */
.list{padding:4px 14px}
.hold{border-bottom:1px solid var(--line)}.hold:last-child{border-bottom:0}
.hold summary{list-style:none;display:flex;justify-content:space-between;align-items:center;gap:10px;padding:11px 0;cursor:pointer}
.hold summary::-webkit-details-marker{display:none}
.h-l{min-width:0}.h-l b{display:block;font-size:14.5px}.h-l span{display:block;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.h-r{display:flex;align-items:center;gap:10px;font-weight:650;font-variant-numeric:tabular-nums;flex:none}
.h-r>span:last-child{min-width:54px;text-align:right}
.h-x{padding:0 0 12px;font-size:13.5px;line-height:1.55}.h-x p{margin:4px 0 8px}
.meter{position:relative;height:10px;border-radius:99px;background:var(--line);margin:10px 0 4px}
.meter div{height:100%;border-radius:99px}.meter i{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--text);opacity:.7}
.meter div.b-top{background:var(--pos)}.meter div.b-mid{background:var(--warn)}.meter div.b-out{background:var(--neg)}
.meter-l{display:flex;justify-content:space-between}
/* risk */
.risk-tiles{grid-template-columns:repeat(2,minmax(0,1fr))!important}.risk-tiles .tile-l{margin-top:4px}.risk-tiles .tile-l b{color:var(--text)}
.risk-h{font-size:14px;line-height:1.55;margin:0 0 10px}
.hm{border-collapse:separate;border-spacing:1px;width:100%;max-width:640px;table-layout:fixed;font-variant-numeric:tabular-nums}
.hm th{font-size:10px;font-weight:600;color:var(--muted);padding:0}
.hm th[scope=row],.hm tr:first-child td{width:38px}.hm th[scope=row]{text-align:left}
.hm th[scope=col]{height:38px;vertical-align:bottom}.hm th[scope=col] span{writing-mode:vertical-rl;transform:rotate(180deg);white-space:nowrap}
.hm td{height:25px;padding:0;text-align:center;font-size:10px;border-radius:3px}.hm td[data-i]{cursor:pointer}
.hm td.self{background:var(--line)}.hm td.on{outline:2px solid var(--text);outline-offset:-1px}
.hm td.minus{font-size:8px;letter-spacing:-.3px}
.hm th.on{color:var(--text);font-weight:800}
@media(min-width:760px){.hm th,.hm td,.hm td.minus{font-size:12px;letter-spacing:0}.hm td{height:30px}.hm th[scope=row],.hm tr:first-child td{width:52px}}
.hm-key{display:flex;align-items:center;gap:6px;font-size:11px;color:var(--muted);margin-top:8px}
.hm-key i{flex:1;max-width:110px;height:8px;border-radius:9px;background:linear-gradient(90deg,#e86928,#F3F5F9)}
.hm-key i.up{background:linear-gradient(90deg,#F3F5F9,#1f5fc4)}
.hm-read{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:10px 12px;font-size:13.5px;line-height:1.5;min-height:62px;margin:10px 0}
.seg{display:inline-flex;gap:4px;background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:3px;margin:6px 6px 0}
.seg button{background:none;border:0;color:var(--muted);font:600 12px Inter,system-ui,sans-serif;padding:6px 10px;border-radius:9px;cursor:pointer}
.seg button.on{background:rgba(79,140,255,.18);color:var(--text)}
.form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px;margin:6px 0 10px}
.form label{display:flex;flex-direction:column;gap:4px;font-size:11px;color:var(--muted)}
.form input,.form select{background:var(--card2);border:1px solid var(--line);color:var(--text);border-radius:10px;
padding:9px 10px;font-size:15px;width:100%}
.bsgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:8px}
.bsgrid div{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:10px}
.bsgrid b{display:block;font-size:20px;margin:2px 0 6px}.bsgrid span{font-size:12px;color:var(--muted);display:block}
.kv-row{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin-top:12px}
.kv-row div{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:9px 10px;min-width:0}
.kv-row span{display:block;font-size:11px}.kv-row b{font-size:13px;overflow-wrap:anywhere}
.btn{display:block;text-align:center;text-decoration:none;color:#fff;font-weight:650;background:var(--acc);
border-radius:14px;padding:13px;margin:6px 0 8px}
.btn.ghost{background:transparent;color:var(--acc);border:1px solid rgba(79,140,255,.45)}
/* explanation sheet */
.sheet-bg{position:fixed;inset:0;background:rgba(17,24,39,.35);opacity:0;pointer-events:none;transition:opacity .2s;z-index:20}
.sheet{position:fixed;left:0;right:0;bottom:0;z-index:21;background:#FFFFFF;border-top:1px solid var(--line);border-radius:22px 22px 0 0;
padding:10px 18px calc(22px + env(safe-area-inset-bottom));max-height:78vh;overflow-y:auto;transform:translateY(105%);
transition:transform .22s ease;box-shadow:0 -10px 40px rgba(17,24,39,.18)}
@media(min-width:760px){.sheet{left:50%;right:auto;width:560px;margin-left:-280px;bottom:24px;border-radius:22px;border:1px solid var(--line)}}
.sheet.open{transform:none}.sheet-bg.open{opacity:1;pointer-events:auto}
.grab{width:40px;height:4px;border-radius:9px;background:var(--line);margin:0 auto 10px}
.sheet h3{margin:4px 40px 8px 0;font-size:18px}.sheet p,.sheet li{font-size:14.5px;line-height:1.6;color:#374151}
.sheet .eg{background:var(--card2);border:1px solid var(--line);border-radius:12px;padding:10px 12px;font-size:13.5px}
"""

JS = r"""
(function(){
const D = JSON.parse(document.getElementById('D').textContent);
const C = {acc:'#2563EB', pos:'#16A34A', neg:'#DC3545', warn:'#D97706', f100:'#6b7280', f250:'#9aa3b2', card:'#FFFFFF',
           line:'#E3E7EE', text:'#111827', muted:'#5B6475'};
const gbp = x => (x<0?'-':'') + '£' + Math.abs(x).toLocaleString('en-GB',{minimumFractionDigits:2,maximumFractionDigits:2});
const pct = x => (x>=0?'+':'') + (x*100).toFixed(2) + '%';
const esc = s => String(s).replace(/[&<>"]/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
const cls = x => x>=0 ? 'pos' : 'neg';
const fmtDate = s => { const d = new Date(s + 'T00:00:00'); return isNaN(d) ? s : d.toLocaleDateString('en-GB',{day:'numeric',month:'short',year:'numeric'}); };
const BUF = D.buffer;

// ---------------- plain-English explanations for every tappable word
const GLOSS = {
 howitworks:['How this system works', `<ol>
  <li><b>A computer model scores ~350 UK companies</b> (the FTSE 350) every weekday evening, using patterns in recent prices, like how
  fast a share has been rising and how jumpy it is. It learned those patterns from 2012–2023.</li>
  <li><b>It holds its 15 favourites</b>, putting more money in the ones it likes most (about 14% down to 6%). The "paper" portfolio does this with a pretend £100; your real money follows the same picks.</li>
  <li><b>Once a month it re-picks</b>, and <b>every day it checks</b> that nothing has fallen out of favour. It avoids swapping just for
  tiny gains, because every UK share purchase costs 0.5% stamp duty.</li>
  <li><b>You get a phone alert</b> only when there's something to buy or sell.</li>
  <li><b>The big question</b> is whether it actually beats just buying an index fund. Its main yardstick is the FTSE 250, because most of the stocks it picks from are mid-sized companies like those. Section 2 answers that as honestly as the data allows.</li></ol>
  <p class="eg">This is a learning experiment, not financial advice. Real results are usually worse than backtests.</p>`],
 ftse100:['FTSE 100', `<p>The 100 biggest companies on the London Stock Exchange (Shell, HSBC, AstraZeneca…). A <b>FTSE 100 tracker</b> is a cheap fund
  that simply owns all of them, so it moves with the market.</p><p>It's shown for comparison. The main yardstick is the FTSE 250, because the model mostly picks mid-sized companies.</p>`],
 ftse250:['FTSE 250', `<p>The next 250 biggest UK companies after the FTSE 100: medium-sized, more UK-focused businesses. Together, the two make the
  <b>FTSE 350</b>, which is the pool the model picks from.</p><p>It's the main yardstick here: about 250 of the 350 stocks the model can pick are FTSE 250 companies, so a FTSE 250 tracker is the fair no-effort alternative. If the model can't beat it, it isn't worth the bother.</p>`],
 sharpe:['Sharpe ratio', `<p>Return <b>per unit of risk</b>. It asks: how much did you earn above a savings account, compared with how much your
  money bounced around along the way?</p><p class="eg">Higher is better. Around 0.3–0.4 is typical for the UK stock market. 0.5+ over many years is good. Above 1 for long is rare.</p>
  <p>It's the main score for this model because a strategy that makes the same money with smaller swings is better: you're less likely to panic and sell at the bottom.</p>`],
 auc:['Prediction accuracy (AUC)', `<p>If you take two random stocks, one that went on to beat the market and one that didn't, how often does the
  model rank the winner higher?</p><p class="eg">0.50 = a coin flip. 0.52 means right 52 times in 100.</p><p>That sounds small, but share prices are mostly
  random. A small, reliable edge, applied over hundreds of decisions, is what professional quant funds live on.</p>`],
 rank:['Rank', `<p>Every evening the model puts all ~350 stocks in order of how likely it thinks they are to beat the others over the next month.
  <b>#1</b> is its favourite, <b>#350</b> its least favourite.</p><p>It owns roughly the top 15, keeps any holding that stays in the top ${BUF}, and sells ones that slip below.</p>`],
 buffer:['The sell line', `<p>A holding is only sold once its average rank drops below <b>#${BUF}</b>, not as soon as it leaves the top 15.</p>
  <p>Why? Every swap costs about 0.7%. Rankings wobble day to day, so selling at #11 would mean constant, expensive trading for no real reason.</p>`],
 stamp:['Stamp duty', `<p>A UK tax of <b>0.5%</b> on every UK share you buy (£5 on £1,000). Selling is tax-free. Add the "spread" (the small gap
  between the buy and sell price) and each swap costs around 0.6–0.7%.</p><p>That's why the model avoids swapping for small gains.</p>`],
 taxrule:['The tax rule', `<p>The model only swaps a stock if it expects the new one to gain <b>more than the ~0.7% cost</b> of swapping.</p>
  <p class="eg">Example: the model prefers stock B over A, but only by an expected 0.3%. Swapping would cost 0.7%, so you'd be 0.4% worse off. It keeps A.</p>
  <p><b>The exception:</b> a stock that sinks into the bottom half of the rankings can always be swapped for a better one, so you don't get stuck with it.
  In 2012–2023 tests this meant about 61 swaps a year instead of 14, and slightly better results after costs.</p>`],
 rebalance:['Re-pick (rebalance)', `<p>Once a month the model looks afresh at its top 15 and swaps out anything it no longer rates, as long as the swap is worth the tax.
  Between re-picks, the daily check only sells stocks that have clearly fallen out of favour.</p>`],
 drawdown:['Worst fall (drawdown)', `<p>The biggest drop from a high point to the low point that followed, before it recovered.</p>
  <p class="eg">−45% means £100 that had grown to £200 fell to £110 at the worst moment.</p><p>Every stock strategy has these. The question is whether you could sit through it without selling.</p>`],
 cagr:['Return per year (CAGR)', `<p>The steady yearly growth rate that would get you from the starting amount to the final amount.
  Real years are bumpy: some +20%, some −15%. This is the smooth average.</p>`],
 vol:['Volatility', `<p>How much the value jumps around, as a yearly percentage. 18% means a typical year might be roughly 18% better or worse than average.</p>`],
 backtest:['Backtest', `<p>Replaying the exact rules on <b>past</b> prices to see what would have happened, including stamp duty and costs.</p>
  <p>It's the best evidence available, but it flatters: real life has surprises the past didn't. This model was designed using 2012–2023 only, then
  tested once on 2024–26 data it had never seen, which makes the result more trustworthy.</p>`],
 honesty:['The honesty check', `<p>Could a monkey with a dartboard have done as well? The same rules (15 stocks, same costs, same trading) were run
  on 20 portfolios of <b>random</b> stocks.</p><p>If the model is skilful it should beat almost all of them. If it beats about half, its results are just luck.</p>`],
 luck:['The luck range', `<p>Even with zero skill, a 15-stock portfolio drifts away from the FTSE 250 purely by chance. The funnel shows how far that drift
  usually goes after a given number of days, measured on 15 years of data.</p>
  <p class="eg">Darker band: where a no-skill portfolio lands about 2 times in 3. Lighter band: about 19 times in 20.</p>
  <p>So a model 3% behind after a month is completely normal. Only being outside the light band for a while really tells you something.</p>`],
 score:['Score', `<p>The model's estimated chance (0 to 1) that a stock beats the typical FTSE 350 stock over the next month. 0.55 means 55%.</p>
  <p>Numbers barely above 0.5 are normal: no one can predict shares with confidence. What matters is that the top-scored stocks do better on average.</p>`],
 smoothed:['10-day average', `<p>Scores and ranks are averaged over the last 10 trading days so one odd day doesn't trigger a sale. It stops the model
  over-reacting and running up stamp duty.</p>`],
 var:['Value at Risk', `<p>A simple answer to "how bad is a bad day?". It's the loss you'd expect to reach or pass about <b>1 day in 20</b>, so
  roughly once a month. On the other 19 days you lose less than that, or gain.</p>
  <p class="eg">Example: a bad-day figure of £1 means that on about 1 trading day in 20 you'd lose £1 or more.</p>
  <p>It's worked out by replaying the stocks you own now through real past prices. The past isn't a promise, and it says nothing about how bad the
  <b>worst</b> days get, so treat it as a feel for normal bumps, not a safety limit.</p>
  <p>The stocks were picked partly because they'd been doing well, so their past can look a little kinder than their future.</p>`],
 corr:['Match score (correlation)', `<p>How closely two stocks have moved together, day by day, over the last year.</p>
  <ul><li><b>100</b>: always up and down together.</li><li><b>0</b>: no link at all.</li><li><b>Below 0</b>: one tends to rise when the other falls.</li></ul>
  <p class="eg">Two miners often score high, because the same metal prices move both.</p>
  <p>Finance calls this <b>correlation</b> and writes it from −1 to 1, so 60 here is 0.60. Lower scores mean your eggs are in more separate baskets.</p>`],
 frontier:['Efficient frontier', `<p>From investing theory (Harry Markowitz, 1952): for any level of risk there's a best mix of your stocks that gives the
  most return. Plot those best mixes and you get a curve: the frontier.</p><p>Mixes below the curve are wasting risk. It relies on past returns, which are a poor guide to the future.</p>`],
 minvol:['Minimum volatility', `<p>The mix of your stocks with the smallest swings, ignoring return. It leans towards calmer, less correlated stocks.</p>`],
 bs:['Black-Scholes', `<p>The famous 1973 formula for the fair price of an <b>option</b>: a contract giving the right (but not the duty) to buy (a <b>call</b>)
  or sell (a <b>put</b>) a share at a set price (the <b>strike</b>) before a date.</p><p>Options cost more when the share is jumpier or there's longer to go,
  because there's more chance of a big move in your favour.</p>`],
 greeks:['The Greeks', `<ul><li><b>Delta</b>: how much the option price moves when the share moves £1.</li><li><b>Gamma</b>: how fast delta itself changes.</li>
  <li><b>Vega</b>: price change if volatility rises 1 point.</li><li><b>Theta</b>: how much value it loses each day as time runs out.</li>
  <li><b>Rho</b>: price change if interest rates rise 1%.</li></ul>`],
};
const sheet = document.getElementById('sheet'), bg = document.getElementById('sheetBg');
let lastFocus = null;
function openSheet(k){
  const g = GLOSS[k]; if (!g) return;
  document.getElementById('sheetT').textContent = g[0];
  document.getElementById('sheetB').innerHTML = g[1];
  lastFocus = document.activeElement;
  sheet.classList.add('open'); bg.classList.add('open'); sheet.scrollTop = 0;
  document.getElementById('sheetX').focus();
}
function closeSheet(){ sheet.classList.remove('open'); bg.classList.remove('open'); if (lastFocus) lastFocus.focus(); }
document.addEventListener('click', ev => {
  const t = ev.target.closest('[data-g]');
  if (t) { ev.preventDefault(); ev.stopPropagation(); openSheet(t.dataset.g); }
}, true);
bg.addEventListener('click', closeSheet);
document.getElementById('sheetX').addEventListener('click', closeSheet);
document.addEventListener('keydown', ev => { if (ev.key === 'Escape') closeSheet(); });

// ---------------- welcome card (remembered once dismissed)
const W = document.getElementById('welcome');
try { if (localStorage.getItem('ts-welcome') === 'off') W.remove(); } catch(e) {}
document.getElementById('welcomeX')?.addEventListener('click', () => { W.remove(); try { localStorage.setItem('ts-welcome','off'); } catch(e) {} });

// ---------------- jump bar: opens folded sections, highlights where you are
const links = [...document.querySelectorAll('#jump a')];
links.forEach(a => a.addEventListener('click', () => {
  const el = document.querySelector(a.getAttribute('href'));
  if (el && el.tagName === 'DETAILS') el.open = true;
}));
const secs = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
function onScroll(){
  let cur = secs[0];
  secs.forEach(s => { if (s.getBoundingClientRect().top < 140) cur = s; });
  links.forEach(a => {
    const on = a.getAttribute('href') === '#' + cur.id;
    if (on && !a.classList.contains('on')) a.scrollIntoView({inline:'center', block:'nearest'});
    a.classList.toggle('on', on);
  });
}
document.addEventListener('scroll', onScroll, {passive:true}); onScroll();
// charts inside folded sections need a resize when opened
document.querySelectorAll('details').forEach(d => d.addEventListener('toggle', () => {
  if (d.open && window.Plotly) d.querySelectorAll('.js-plotly-plot').forEach(p => Plotly.Plots.resize(p));
}));

const LAYOUT = (title, extra) => Object.assign({paper_bgcolor:C.card, plot_bgcolor:C.card, margin:{l:48,r:10,t:36,b:28},
  title:{text:title, x:0, font:{size:14, color:C.text}}, font:{family:'Inter,system-ui,sans-serif', color:C.muted, size:11.5},
  legend:{orientation:'h', y:-0.2}, hoverlabel:{bgcolor:'#FFFFFF', bordercolor:C.line, font:{color:C.text}}}, extra);

// ---------------- 1 · my money
let CFG = D.default, RANGE = 'all';
function render(cfg){
  CFG = cfg;
  const amt = +cfg.amount_gbp || 0, start = String(cfg.start_date || '');
  const rows = D.nav.filter(r => r[0] >= start);
  let series = [];
  if (rows.length) {
    const b = rows[0];
    series = rows.map(r => ({d:r[0], me:amt*r[1]/b[1], f100:amt*r[2]/b[2], f250:amt*r[3]/b[3]}));
  }
  const last = series.length ? series[series.length-1] : {me:amt, f100:amt, f250:amt};
  const ch = last.me - amt, r = amt ? ch/amt : 0;
  document.getElementById('myValue').textContent = gbp(last.me);
  document.getElementById('myChange').innerHTML = `<span class="${cls(ch)}">${ch>=0?'▲':'▼'} ${gbp(Math.abs(ch))} · ${pct(r)}</span> <span class="muted small">since you started</span>`;
  const tEl = document.getElementById('myToday');
  if (D.live && series.length >= 2) {
    const p = series[series.length-2], dm = last.me - p.me, dr = p.me ? dm/p.me : 0, bd = D.live.bd || {};
    const b = (k, n) => bd[k] == null ? '' : ` · ${n} <span class="${cls(bd[k])}">${pct(bd[k])}</span>`;
    tEl.innerHTML = `${esc(D.live.lbl)}: <span class="${cls(dm)}">${dm>=0?'▲':'▼'} ${gbp(Math.abs(dm))} · ${pct(dr)}</span>` +
      `<span class="muted small">${b('FTSE 250 tracker','FTSE 250')}${b('FTSE 100 tracker','FTSE 100')} · as of ${esc(D.live.t)}</span>`;
  } else tEl.innerHTML = '';
  document.getElementById('mySince').textContent = `Started with ${gbp(amt)} on ${fmtDate(start)}` +
    (series.length ? '' : ' · tracking begins at the first market close on/after this date');
  document.getElementById('vs100').textContent = gbp(last.f100);
  document.getElementById('vs250').textContent = gbp(last.f250);
  const ah = last.me - last.f250, a = document.getElementById('ahead');
  a.textContent = (ah>=0?'+':'-') + gbp(Math.abs(ah)); a.className = cls(ah);
  document.getElementById('mySentence').innerHTML = !series.length ? '' :
    `In plain English: you have <b class="${cls(ch)}">${ch>=0?'made':'lost'} ${gbp(Math.abs(ch))}</b>. A FTSE 250 fund would have ` +
    `${last.f250>=amt?'made':'lost'} ${gbp(Math.abs(last.f250-amt))}, so following the model has left you ` +
    `<b class="${cls(ah)}">${gbp(Math.abs(ah))} ${ah>=0?'better':'worse'} off</b>. Over a few weeks that's mostly luck; see section 2.`;

  const el = document.getElementById('myChart'), note = document.getElementById('myChartNote');
  const view = RANGE === 'all' ? series : series.slice(-(+RANGE + 1));
  if (window.Plotly && view.length >= 2) {
    const x = view.map(s => s.d);
    el.style.height = '300px';
    Plotly.react(el, [
      {x, y:view.map(s=>s.me), name:'My portfolio', mode:'lines+markers', line:{color:C.acc, width:3, shape:'spline'},
       marker:{size:6}, hovertemplate:'£%{y:,.2f}'},
      {x, y:view.map(s=>s.f100), name:'FTSE 100 fund', mode:'lines', line:{color:C.f100, width:1.6, dash:'dash'}, hovertemplate:'£%{y:,.2f}'},
      {x, y:view.map(s=>s.f250), name:'FTSE 250 fund', mode:'lines', line:{color:C.f250, width:1.6, dash:'dashdot'}, hovertemplate:'£%{y:,.2f}'},
      {x, y:x.map(() => amt), name:'What you put in', mode:'lines', line:{color:'#b8c0cc', width:1.2, dash:'dot'}, hoverinfo:'skip'}
    ], LAYOUT('My money vs the same £ in index funds', {height:300, hovermode:'x unified',
        xaxis:{type:'date', tickformat:'%d %b', gridcolor:C.line, linecolor:C.line, zeroline:false},
        yaxis:{tickprefix:'£', gridcolor:C.line, linecolor:C.line, zeroline:false}}),
      {displayModeBar:false, responsive:true});
    note.textContent = 'Above the grey line = you have more than you put in. Blue above dashed = beating the market.' +
      (D.live ? ` The last point is today so far (live, ${D.live.t} UK time); the rest are closing prices.` : '');
  } else {
    el.style.height = '0px';
    note.innerHTML = '📈 <b>Your chart starts soon.</b> It appears after two market closes from your start date (the system updates every weekday evening).';
  }

  const value = last.me;
  document.getElementById('mySplit').innerHTML = D.holdings.length ? `<div class='tw'><table class='tbl'><thead><tr><th>Stock</th><th>Your £</th><th>≈ Shares</th><th>Rank</th></tr></thead><tbody>` +
    D.holdings.map(h => { const v = value*h.w; return `<tr><td><b>${esc(h.t)}</b> <span class="muted small">${esc((h.n||'').slice(0,22))}</span></td><td>${gbp(v)}</td><td>${h.px ? (v/h.px).toFixed(4) : '–'}</td><td>#${h.r}</td></tr>`; }).join('') +
    `</tbody></table></div>` : `<p class="muted">No holdings yet: the first picks arrive at tonight's run.</p>`;

  document.querySelectorAll('[data-loss]').forEach(el => { el.textContent = gbp(value * +el.dataset.loss); });
  const k = D.paper ? value / D.paper : 0;
  document.getElementById('todayTrades').innerHTML = D.trades.length
    ? `<div class='tw'><table class='tbl'><thead><tr><th>Stock</th><th>Do this</th><th>Your £</th><th>Why</th></tr></thead><tbody>` +
      D.trades.map(t => `<tr><td><b>${esc(t.t)}</b><br><span class="muted small">${esc((t.n||'').slice(0,22))}</span></td><td><span class="pill ${t.a==='SELL'?'neg':'pos'}">${esc(t.a)}</span></td><td>${gbp(Math.abs(t.c)*k)}</td><td class="muted wrap">${esc(t.why)}</td></tr>`).join('') +
      `</tbody></table></div>` : '';
}
document.querySelectorAll('#range button').forEach(b => b.addEventListener('click', () => {
  RANGE = b.dataset.r;
  document.querySelectorAll('#range button').forEach(x => x.classList.toggle('on', x === b));
  render(CFG);
}));
render(D.default);
fetch('my_portfolio.json?ts=' + Date.now(), {cache:'no-store'}).then(r => r.ok ? r.json() : null)
  .then(j => { if (j && j.amount_gbp) render(j); }).catch(() => {});

// ---------------- 2 · model health charts
const M = D.mh;
if (window.Plotly && M && M.gap.length >= 2) {
  const x = M.gap.map(g => g[0]), y = M.gap.map(g => g[1]*100);
  const b1 = M.gap.map(g => M.te*Math.sqrt(Math.max(g[2],0)/252)*100), b2 = b1.map(v => 2*v);
  const band = (hi, name, fill) => [
    {x, y:hi, mode:'lines', line:{width:0}, hoverinfo:'skip', showlegend:false},
    {x, y:hi.map(v => -v), mode:'lines', line:{width:0}, fill:'tonexty', fillcolor:fill, name, hoverinfo:'skip'}];
  Plotly.newPlot('gapChart', [
    ...band(b2, 'Luck range (19 in 20)', 'rgba(245,185,65,.10)'),
    ...band(b1, 'Luck range (2 in 3)', 'rgba(245,185,65,.18)'),
    {x, y, name:'Model minus FTSE 250', mode:'lines+markers', line:{color:C.acc, width:3}, marker:{size:5},
     hovertemplate:'%{y:+.2f}%<extra></extra>'}
  ], LAYOUT('Ahead or behind the FTSE 250? (luck or skill)', {height:320, hovermode:'x unified',
      xaxis:{type:'date', tickformat:'%d %b', gridcolor:C.line, linecolor:C.line, zeroline:false},
      yaxis:{ticksuffix:'%', gridcolor:C.line, linecolor:C.line, zeroline:true, zerolinecolor:'#9aa3b2'}}),
    {displayModeBar:false, responsive:true});
} else { const g = document.getElementById('gapChart'); if (g) g.innerHTML = '<p class="muted small pad">Appears after a few days of live trading.</p>'; }
if (window.Plotly && M && M.years.length) {
  const d = M.ym.map((v, i) => (v - M.yf[i])*100);
  Plotly.newPlot('yearChart', [{x:M.years, y:d, type:'bar', marker:{color:d.map(v => v >= 0 ? C.pos : C.neg)},
    customdata:M.ym.map((v, i) => [v*100, M.yf[i]*100]),
    hovertemplate:'%{x}: model %{customdata[0]:+.1f}% vs FTSE 250 %{customdata[1]:+.1f}%<br>difference %{y:+.1f} points<extra></extra>'}],
    LAYOUT('Backtest: each year, model minus FTSE 250', {height:280, hovermode:'closest', showlegend:false,
      xaxis:{type:'category', gridcolor:C.line, linecolor:C.line}, yaxis:{ticksuffix:'%', gridcolor:C.line, zerolinecolor:'#9aa3b2'}}),
    {displayModeBar:false, responsive:true});
}
// ---------------- 5 · risk: tap (or hover) a heatmap square for a plain-English sentence
const hm = document.getElementById('hm');
if (hm && D.risk) {
  const R = D.risk, full = i => `<b>${esc(R.t[i])}</b>` + (R.n[i] ? ` (${esc(R.n[i])})` : '');
  const say = c => c == null ? 'There isn\'t enough shared history to compare them yet.' :
    c >= 0.6 ? 'They usually move together, so owning both is a lot like one bigger bet.' :
    c >= 0.3 ? 'They often share good and bad days, but not always.' :
    c >= 0.1 ? 'There\'s only a loose link, so they\'re mostly separate bets.' :
    c > -0.1 ? 'There\'s almost no link, so they\'re separate bets.' :
    'They tend to go opposite ways, so one can cushion the other.';
  const show = ev => {
    const td = ev.target.closest('td[data-i]'); if (!td) return;
    const i = +td.dataset.i, j = +td.dataset.j, c = R.c[i][j] == null ? null : Math.round(R.c[i][j] * 100) / 100;
    hm.querySelectorAll('.on').forEach(x => x.classList.remove('on'));
    td.classList.add('on');
    hm.rows[i + 1].cells[0].classList.add('on'); hm.rows[0].cells[j + 1].classList.add('on');
    document.getElementById('hmRead').innerHTML = `${full(i)} and ${full(j)}` +
      (c == null ? '. ' : `: <b>${Math.round(c * 100)} out of 100</b>. `) + say(c);
  };
  hm.addEventListener('click', show);
  hm.addEventListener('pointerover', ev => { if (ev.pointerType === 'mouse') show(ev); });
}
// make sure every chart fits its card once fonts and layout have settled
const fit = () => window.Plotly && document.querySelectorAll('.js-plotly-plot').forEach(p => p.offsetParent && Plotly.Plots.resize(p));
window.addEventListener('load', fit); requestAnimationFrame(fit);
})();
"""

TOOLS_JS = r"""
(function(){
const D = JSON.parse(document.getElementById('D').textContent);
const C = {acc:'#2563EB', pos:'#16A34A', warn:'#D97706', line:'#E3E7EE', text:'#111827', muted:'#5B6475'};
const p1 = x => (x*100).toFixed(1) + '%';
// ---------- efficient frontier
const mk = D.mk;
if (mk && window.Plotly) {
  const fx = mk.frontier.map(p => p[0]*100), fy = mk.frontier.map(p => p[1]*100);
  const pt = (o, name, color, sym) => ({x:[o.vol*100], y:[o.ret*100], mode:'markers', name, type:'scatter',
     marker:{size:14, color, symbol:sym, line:{color:'#FFFFFF', width:2}},
     hovertemplate: name + '<br>volatility %{x:.1f}%<br>return %{y:.1f}%<br>Sharpe ' + o.sharpe.toFixed(2) + '<extra></extra>'});
  Plotly.newPlot('mkChart', [
    {x:fx, y:fy, mode:'lines', name:'Efficient frontier', line:{color:C.acc, width:2}, hovertemplate:'%{x:.1f}% vol · %{y:.1f}% return<extra></extra>'},
    {x:mk.stocks.map(s => s.vol*100), y:mk.stocks.map(s => s.ret*100), mode:'markers+text', name:'Single stocks',
     text:mk.stocks.map(s => s.t.replace('.L','')), textposition:'top center', textfont:{size:9, color:C.muted},
     marker:{size:7, color:C.muted}, hovertemplate:'%{text}: %{x:.1f}% vol · %{y:.1f}% return<extra></extra>'},
    pt(mk.equal, 'Equal weights', C.text, 'circle'),
    pt(mk.min_vol, 'Minimum volatility', C.pos, 'diamond'),
    pt(mk.max_sharpe, 'Max Sharpe', C.warn, 'star')],
    {paper_bgcolor:'rgba(0,0,0,0)', plot_bgcolor:'rgba(0,0,0,0)', font:{color:C.text, size:11}, height:360,
     margin:{l:52, r:10, t:10, b:48}, showlegend:true, legend:{orientation:'h', y:-0.2, font:{size:10}},
     xaxis:{title:{text:'Volatility (yearly %)'}, gridcolor:C.line, zeroline:false},
     yaxis:{title:{text:'Past return (yearly %)'}, gridcolor:C.line, zeroline:false}},
    {displayModeBar:false, responsive:true});
  const names = Object.keys(mk.equal.weights);
  const row = n => '<tr><td><b>' + n.replace('.L','') + '</b></td><td>' + p1(mk.equal.weights[n]) + '</td><td>' +
     p1(mk.min_vol.weights[n]) + '</td><td>' + p1(mk.max_sharpe.weights[n]) + '</td></tr>';
  const sum = (o, l) => '<tr class="muted"><td>' + l + '</td><td>' + p1(mk.equal[o]) + '</td><td>' + p1(mk.min_vol[o]) +
     '</td><td>' + p1(mk.max_sharpe[o]) + '</td></tr>';
  document.getElementById('mkTable').innerHTML = '<div class="tw"><table class="tbl"><thead><tr><th>Stock</th><th>Equal</th><th>Min vol</th>' +
     '<th>Max Sharpe</th></tr></thead><tbody>' + names.map(row).join('') + sum('vol', 'Volatility') + sum('ret', 'Past return') +
     '<tr class="muted"><td>Sharpe</td><td>' + mk.equal.sharpe.toFixed(2) + '</td><td>' + mk.min_vol.sharpe.toFixed(2) +
     '</td><td>' + mk.max_sharpe.sharpe.toFixed(2) + '</td></tr></tbody></table></div>';
} else { document.getElementById('mkChart').innerHTML = '<p class="muted small">Appears after the next daily run.</p>'; }

// ---------- Black-Scholes
const N = x => { const t = 1/(1+0.3275911*Math.abs(x)/Math.SQRT2), y = 1 - (((((1.061405429*t - 1.453152027)*t) + 1.421413741)*t
   - 0.284496736)*t + 0.254829592)*t*Math.exp(-x*x/2); return 0.5*(1 + (x >= 0 ? y : -y)); };
const n = x => Math.exp(-x*x/2)/Math.sqrt(2*Math.PI);
function bs(S, K, T, r, v, q){
  if (!(S > 0 && K > 0 && T > 0 && v > 0)) return null;
  const d1 = (Math.log(S/K) + (r - q + v*v/2)*T)/(v*Math.sqrt(T)), d2 = d1 - v*Math.sqrt(T), eq = Math.exp(-q*T), er = Math.exp(-r*T);
  const g = eq*n(d1)/(S*v*Math.sqrt(T)), vega = S*eq*n(d1)*Math.sqrt(T)/100;
  return {call:{p:S*eq*N(d1) - K*er*N(d2), d:eq*N(d1), g, vega,
                th:(-S*eq*n(d1)*v/(2*Math.sqrt(T)) - r*K*er*N(d2) + q*S*eq*N(d1))/365, rho:K*T*er*N(d2)/100},
          put:{p:K*er*N(-d2) - S*eq*N(-d1), d:-eq*N(-d1), g, vega,
                th:(-S*eq*n(d1)*v/(2*Math.sqrt(T)) + r*K*er*N(-d2) - q*S*eq*N(-d1))/365, rho:-K*T*er*N(-d2)/100}};
}
const $ = id => document.getElementById(id);
const sel = $('bsStock');
(D.bs.stocks || []).forEach((s, i) => { const o = document.createElement('option'); o.value = i; o.textContent = s.t; sel.appendChild(o); });
function pick(){ const s = D.bs.stocks[+sel.value]; if (!s) return;
  $('bsS').value = (s.px || 0).toFixed(2); $('bsK').value = (s.px || 0).toFixed(2); $('bsV').value = (s.vol*100).toFixed(1); calc(); }
function calc(){
  const res = bs(+$('bsS').value, +$('bsK').value, +$('bsD').value/365, +$('bsR').value/100, +$('bsV').value/100, +$('bsQ').value/100);
  if (!res) { $('bsOut').innerHTML = '<p class="muted small">Enter positive numbers.</p>'; return; }
  const f = (x, dp) => x.toFixed(dp);
  const m = (x, dp) => (x < 0 ? '−£' : '£') + Math.abs(x).toFixed(dp);
  const box = (lbl, o) => '<div><span>' + lbl + '</span><b>£' + f(o.p, 4) + '</b><span>delta ' + f(o.d, 3) + ' · gamma ' + f(o.g, 4) +
     '</span><span>vega ' + m(o.vega, 4) + ' · theta ' + m(o.th, 4) + '/day</span><span>rho ' + m(o.rho, 4) + '</span></div>';
  $('bsOut').innerHTML = '<div class="bsgrid">' + box('Call price', res.call) + box('Put price', res.put) + '</div>';
}
$('bsR').value = ((D.bs.r || 0.0375)*100).toFixed(2);
sel.addEventListener('change', pick);
['bsS','bsK','bsD','bsV','bsR','bsQ'].forEach(id => $(id).addEventListener('input', calc));
pick();
})();
"""
