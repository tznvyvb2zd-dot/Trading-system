"""Chart-reading CNN, adapted from Jiang, Kelly & Xiu (2023, Journal of Finance) "(Re-)Imag(in)ing Price Trends".

Each stock's last 20 trading days are drawn as a 64x60 black-and-white image (OHLC bars, 20-day moving average,
volume bars). A small CNN learns P(next-21-day return beats the median stock) from charts ending 2010-2015 only,
then it is frozen and scores every 5th trading day from 2016 on (no look-ahead: training labels end before 2016).
Output: research/v3/preds_cnn.pkl.gz (column 'cnn') and research/v3/cnn_log.json."""
import json
import subprocess
import sys
import time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch", "--index-url",
                "https://download.pytorch.org/whl/cpu"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yfinance as yf  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trading_system as ts  # noqa: E402

T0 = time.time()
OUT = ts.ROOT / "research" / "v3"
OUT.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(max(1, torch.get_num_threads()))
TRAIN_END = pd.Timestamp("2016-01-01")
W, ROWS, PRICE_ROWS, VOL_ROWS = 20, 64, 51, 12


# ---------------------------------------------------------------- data
dates, bench = ts.market_data()
mask_all, tickers, sector_of = ts.load_membership(dates)
fields = {f: [] for f in ["Open", "High", "Low", "Close", "Volume"]}
for i in range(0, len(tickers), 100):
    part = tickers[i:i + 100]
    for attempt in range(3):
        try:
            r = yf.download(part, start=ts.START, auto_adjust=True, progress=False, threads=True)
            break
        except Exception as e:  # noqa: BLE001
            ts.log(f"retry {e}"); time.sleep(5)
    for f in fields:
        x = r[f]
        fields[f].append(x.to_frame(part[0]) if isinstance(x, pd.Series) else x)
    ts.log(f"downloaded {min(i + 100, len(tickers))}/{len(tickers)}")
P = {f: pd.concat(v, axis=1).loc[:, lambda d: ~d.columns.duplicated()].reindex(dates) for f, v in fields.items()}
raw_c = P["Close"]
close = ts.clean_prices(raw_c)
fix = (close / raw_c).replace([np.inf, -np.inf], np.nan)             # undo Yahoo pence/pound flips on O/H/L too
O, H, L = (P[f] * fix for f in ["Open", "High", "Low"])
O = O.where(O > 0).fillna(close.shift(1)).fillna(close)
H = pd.concat([H.where(H > 0), O, close]).groupby(level=0).max().reindex(dates)
L = pd.concat([L.where(L > 0), O, close]).groupby(level=0).min().reindex(dates)
V = P["Volume"].fillna(0)
MA = close.rolling(W, min_periods=W).mean()
cols = close.columns
mask = mask_all.reindex(dates).reindex(columns=cols).fillna(False).astype(bool)
fwd = close.shift(-ts.H) / close - 1
fwdm = fwd.where(mask)
label = fwdm.gt(fwdm.median(axis=1), axis=0).astype(float).where(fwdm.notna())

A = {k: v.values.astype("float32") for k, v in dict(O=O, H=H, L=L, C=close, V=V, MA=MA).items()}


def windows(end_idx):
    """All (end_day, stock) pairs with a complete 20-day window and index membership."""
    out = []
    for e in end_idx:
        if e < W + W:
            continue
        sl = slice(e - W + 1, e + 1)
        ok = mask.values[e] & ~np.isnan(A["C"][sl]).any(0) & ~np.isnan(A["MA"][sl]).any(0) & ~np.isnan(A["H"][sl]).any(0)
        for j in np.where(ok)[0]:
            out.append((e, j))
    return np.array(out, dtype=np.int64)


def draw(pairs):
    """Vectorised chart drawing -> uint8 array (N, 64, 60)."""
    n = len(pairs)
    e, j = pairs[:, 0], pairs[:, 1]
    rows = (e[:, None] - W + 1 + np.arange(W)[None, :])
    g = {k: A[k][rows, j[:, None]] for k in A}                      # (N, 20) each
    lo = np.minimum(g["L"].min(1), g["MA"].min(1))[:, None]
    hi = np.maximum(g["H"].max(1), g["MA"].max(1))[:, None]
    rng = np.maximum(hi - lo, 1e-9)
    to_row = lambda x: (PRICE_ROWS - 1 - np.round((x - lo) / rng * (PRICE_ROWS - 1))).astype(np.int64)
    ro, rh, rl, rc, rma = (to_row(g[k]) for k in ["O", "H", "L", "C", "MA"])
    img = np.zeros((n, ROWS, 3 * W), dtype=np.uint8)
    nn_ = np.repeat(np.arange(n)[:, None], W, 1)
    day = np.arange(W)[None, :].repeat(n, 0)
    r = np.arange(ROWS)[None, None, :]
    hl = (r >= rh[:, :, None]) & (r <= rl[:, :, None])               # (N, 20, 64)
    img[:, :, 1::3] = np.where(hl.transpose(0, 2, 1), 255, 0)
    img[nn_, ro, 3 * day] = 255
    img[nn_, rc, 3 * day + 2] = 255
    img[nn_, rma, 3 * day + 1] = 255
    vmax = np.maximum(g["V"].max(1, keepdims=True), 1e-9)
    vh = np.round(g["V"] / vmax * VOL_ROWS).astype(np.int64)
    vb = r >= (ROWS - vh[:, :, None])                               # volume bars at the bottom
    img[:, :, 1::3] = np.maximum(img[:, :, 1::3], np.where(vb.transpose(0, 2, 1), 255, 0).astype(np.uint8))
    return img


# ---------------------------------------------------------------- training set (2010-2015 only)
d_idx = np.arange(len(dates))
cut = int(np.searchsorted(dates, TRAIN_END))
train_ends = d_idx[(d_idx < cut - ts.H - 1)][::3]                    # label horizon ends before 2016
pairs = windows(train_ends)
y = label.values[pairs[:, 0], pairs[:, 1]]
keep = ~np.isnan(y)
pairs, y = pairs[keep], y[keep].astype(np.int64)
X = draw(pairs)
ts.log(f"training images: {len(X)} (up share {y.mean():.3f}), drawn in {time.time() - T0:.0f}s")
split = int(len(X) * 0.85)                                         # last 15% (by date) = validation
Xtr, ytr, Xva, yva = X[:split], y[:split], X[split:], y[split:]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        blk = lambda i, o: nn.Sequential(nn.Conv2d(i, o, (5, 3), padding=(2, 1)), nn.BatchNorm2d(o),
                                         nn.LeakyReLU(0.01), nn.MaxPool2d((2, 1)))
        self.f = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.5), nn.Linear(64 * 8 * 60, 2))

    def forward(self, x):
        return self.h(self.f(x))


def batches(Xa, ya, bs, shuffle, rng=None):
    order = rng.permutation(len(Xa)) if shuffle else np.arange(len(Xa))
    for i in range(0, len(Xa), bs):
        b = order[i:i + bs]
        xb = torch.from_numpy(Xa[b].astype(np.float32) / 255.0).unsqueeze(1)
        yield xb, (torch.from_numpy(ya[b]) if ya is not None else None)


def auc(p, yy):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
    n1 = yy.sum(); n0 = len(yy) - n1
    return float((r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def predict(model, Xa):
    model.eval(); out = []
    with torch.no_grad():
        for xb, _ in batches(Xa, None, 2048, False):
            out.append(torch.softmax(model(xb), 1)[:, 1].numpy())
    return np.concatenate(out)


models, logs = [], []
for seed in [0, 1]:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    m = Net(); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    lossf = nn.CrossEntropyLoss()
    best, best_state, bad = np.inf, None, 0
    for ep in range(8):
        m.train(); t = time.time()
        for xb, yb in batches(Xtr, ytr, 256, True, rng):
            opt.zero_grad(); loss = lossf(m(xb), yb); loss.backward(); opt.step()
        pv = predict(m, Xva)
        vl = float(-np.mean(yva * np.log(pv + 1e-9) + (1 - yva) * np.log(1 - pv + 1e-9)))
        logs.append({"seed": seed, "epoch": ep, "val_loss": round(vl, 5), "val_auc": round(auc(pv, yva), 4),
                     "secs": round(time.time() - t)})
        ts.log(f"seed {seed} epoch {ep}: val loss {vl:.5f} auc {logs[-1]['val_auc']} ({logs[-1]['secs']}s)")
        if vl < best - 1e-5:
            best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
        if bad >= 2 or time.time() - T0 > 55 * 60:
            break
    m.load_state_dict(best_state); models.append(m)
    if time.time() - T0 > 50 * 60:
        break

# ---------------------------------------------------------------- frozen scoring, 2016 onward (every 5th day)
score_ends = d_idx[d_idx >= cut][::5]
out = []
for i in range(0, len(score_ends), 40):
    pr = windows(score_ends[i:i + 40])
    if not len(pr):
        continue
    p = np.mean([predict(mm, draw(pr)) for mm in models], axis=0)
    out.append(pd.DataFrame({"date": dates[pr[:, 0]], "ticker": cols[pr[:, 1]], "cnn": p.astype("float32")}))
preds = pd.concat(out).set_index(["date", "ticker"]).sort_index()
yt = label.values[[dates.get_loc(d) for d in preds.index.get_level_values(0)],
                  [cols.get_loc(t) for t in preds.index.get_level_values(1)]]
ok = ~np.isnan(yt)
logs.append({"test_auc_2016_on": round(auc(preds["cnn"].values[ok], yt[ok].astype(int)), 4), "n_test": int(ok.sum()),
             "n_models": len(models), "minutes": round((time.time() - T0) / 60, 1)})
preds.to_pickle(OUT / "preds_cnn.pkl.gz")
json.dump(logs, open(OUT / "cnn_log.json", "w"), indent=1)
ts.log(f"done: {logs[-1]}")
