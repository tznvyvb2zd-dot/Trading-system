import yfinance as yf
t = yf.Ticker("VTY.L")
print("SPLITS", t.splits.tail(5).to_dict(), "DIVS", t.dividends.tail(3).to_dict())
for adj in (True, False):
    h = yf.download("VTY.L", start="2026-11-16", end="2026-12-24", auto_adjust=adj, progress=False, multi_level_index=False)
    print("VTY adj", adj); print(h.to_string())
h = yf.download("VTY.L", start="2026-11-24", end="2026-12-04", interval="60m", auto_adjust=False, progress=False, multi_level_index=False)
print(h[["Close", "Volume"]].to_string())
for n in t.news[:8]:
    c = n.get("content", n); print("NEWS", c.get("pubDate"), c.get("title"))
