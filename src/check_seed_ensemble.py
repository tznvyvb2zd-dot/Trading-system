"""One-off check (writes nothing): train the live 'LightGBM ranked' seed ensemble on all labelled history,
score the last 20 days and print today's top 10 next to the old single model (seed 42)."""
import time

import research_v3_common as rc
import trading_system as ts

df, dates, sets = rc.load_all(save_shared=False)
lab = df.dropna(subset=["target"])
lab = lab[lab.index.get_level_values("date").isin(set(dates[::ts.TRAIN_STEP]))]
rdf = df[df.index.get_level_values("date").isin(dates[-2 * ts.SMOOTH_DAYS:])].copy()
f = ts.feats_for("LightGBM ranked")
t0 = time.time()
ens = ts.make_models()["LightGBM ranked"].fit(lab[f], lab["target"])
rdf["ensemble"] = ens.predict_proba(rdf[f])[:, 1]
ts.log(f"ensemble fit+predict {time.time() - t0:.0f}s, {len(ens.models)} models")
rdf["seed42"] = ens.models[0].__class__(**{**ens.models[0].get_params(), "random_state": 42}).fit(lab[f], lab["target"]).predict_proba(rdf[f])[:, 1]
last = rdf.xs(rdf.index.get_level_values("date").max(), level="date")
ts.log("top 10 ensemble: " + ", ".join(last["ensemble"].nlargest(10).index))
ts.log("top 10 seed 42:  " + ", ".join(last["seed42"].nlargest(10).index))
ts.log(f"rank correlation ensemble vs seed 42: {last['ensemble'].corr(last['seed42'], method='spearman'):.2f}")
