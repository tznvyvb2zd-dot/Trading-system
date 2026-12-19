"""Research round 5: seed ensemble of the live "LightGBM ranked" model.

Idea (Gu, Kelly & Xiu 2020, Review of Financial Studies): average several copies of the same model trained with
different random seeds; single tree models are noisy because of their random row/column sampling.

Same run, same features, same target as the live model. We train it with seeds 0-9 plus the live seed (42), then
score (dev 2012-2023 only, 5 start offsets, live rules + stamp duty):
  * the live single model (seed 42)
  * each single seed (shows how much luck a single model carries)
  * the average of 5 seeds and of all 10 seeds (each seed's scores ranked across stocks first, then averaged)"""
import json

import numpy as np
import pandas as pd

import research_v3_common as rc
import research_v5_shorts as v5          # reuses its data capture and scoring (its FCA code is not run)
import trading_system as ts

SEEDS = list(range(10))
_orig_fp = rc.fit_predict


def fit_predict(spec, train, test, feats):
    if spec.startswith("lgbm_seed:"):
        m = rc._lgbm_cls(random_state=int(spec.split(":")[1]))
        m.fit(train[feats], train["target"])
        return m.predict_proba(test[feats])[:, 1]
    return _orig_fp(spec, train, test, feats)


rc.fit_predict = fit_predict

if __name__ == "__main__":
    tag = "v6ens"
    specs = {"ranked_lgbm": ("lgbm", "ranked")}
    specs.update({f"seed_{s}": (f"lgbm_seed:{s}", "ranked") for s in SEEDS})
    rc.run(specs, tag, save_shared=False)
    p = pd.read_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    d = p.index.get_level_values("date")
    ranks = {s: p[f"seed_{s}"].groupby(d).rank(pct=True) for s in SEEDS}
    p["ens_5"] = np.mean([ranks[s] for s in SEEDS[:5]], axis=0).astype("float32")
    p["ens_10"] = np.mean([ranks[s] for s in SEEDS], axis=0).astype("float32")
    p.to_pickle(rc.OUT / f"preds_{tag}.pkl.gz")
    models = ["ranked_lgbm", "ens_5", "ens_10"] + [f"seed_{s}" for s in SEEDS]
    res = v5.score(tag, models)
    singles = [res["models"][f"seed_{s}"]["Sharpe_avg"] for s in SEEDS]
    res["single_seed_spread"] = {"min": min(singles), "max": max(singles), "mean": round(float(np.mean(singles)), 3),
                                 "sd": round(float(np.std(singles)), 3)}
    for m in ["ens_5", "ens_10"]:                               # also compare with the average single seed
        res["models"][m]["vs_average_single_seed"] = round(res["models"][m]["Sharpe_avg"] - float(np.mean(singles)), 3)
    out = v5.OUT.parent / "v6"
    out.mkdir(exist_ok=True)
    (out / "ensemble_results.json").write_text(json.dumps(res, indent=2, default=str))
    print("RESULTS_JSON " + json.dumps(res, default=str), flush=True)
