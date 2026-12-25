"""Evaluate CLARA, its ablations and the baselines on the cached agent predictions.

usage: python 03_evaluate_clara.py [conf|dev]
writes 3_results/03_clara_{conf,dev}_raw.csv  (accuracy / calibration / selective prediction per fold and scenario)
       3_results/03_triage_{conf,dev}.csv     (uncertainty-score comparison and the fixed-threshold deferral rule)
       3_results/03_predictions_conf.pkl      (pooled held-out predictions used by the figures)
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import coordination as coord, data, mediator as clara, metrics, paths
from claralib.evaluate import fold_files

CACHE = paths.AGENT_CACHE
ALL = lambda n: True
G = lambda n: n.startswith("G-")
noS = lambda n: not n.startswith("S")
noL = lambda n: not n.startswith("L")

METHODS = {
    "LightGBM": coord.single("G-LGBM"),
    "XGBoost": coord.single("G-XGB"),
    "Logistic regression": coord.single("G-LR"),
    "Soft vote": coord.softvote_raw(G),
    "Calibrated soft vote": coord.softvote_cal(G, aware=False),
    "Stacking": coord.stacking(G, C=1.0, aware=False),
    "Best single agent": coord.best_single_raw(G),
    "Pool, no awareness": coord.pool(G, aware=False),
    "CLARA": clara.clara(ALL, aware=True, shrink=True),
    "w/o shrinkage": clara.clara(ALL, aware=True, shrink=False),
    "w/o awareness": clara.clara(ALL, aware=False, shrink=True),
    "w/o specialists": clara.clara(noS, aware=True, shrink=True),
    "w/o robust colleagues": clara.clara(noL, aware=True, shrink=True),
    "generalists only": clara.clara(G, aware=True, shrink=True),
    "w/o learned weights": coord.softvote_cal(ALL, aware=True),
    "pool only": coord.pool(ALL, aware=True),
    "stack only": coord.stacking(ALL, C=0.1, aware=True),
}


def triage_row(F, o):
    """Uncertainty scores and the fixed-threshold deferral rule for one fold."""
    y, p = F.y_te, o["p"]
    err = ((p >= 0.5).astype(int) != y).astype(float)
    row = {}
    for name, u in (("total", o["u"]), ("aleatoric", o["u_alea"]), ("epistemic", o["u_epi"]),
                    ("total+epistemic", o["u"] + o["u_epi"])):
        row["aurc_" + name] = metrics.selective(y, p, u)["aurc"]
    ans = o["u"] <= o["thr"]
    row["coverage"] = float(ans.mean())
    row["err_all"] = float(err.mean())
    row["err_answered"] = float(err[ans].mean()) if ans.any() else np.nan
    row["err_deferred"] = float(err[~ans].mean()) if (~ans).any() else np.nan
    row["tau"] = o["tau"]
    return row


def main(which):
    ds_list = data.CONF if which == "conf" else data.DEV
    rows, trows, preds = [], [], []
    keep = {"CLARA": "CLARA", "w/o awareness": "Naive team", "LightGBM": "LightGBM", "Stacking": "Stacking",
            "Logistic regression": "LR"}
    for ds in ds_list:
        files, key = fold_files(ds, CACHE)
        for fp in files:
            r, f = key(fp)
            S = np.load(fp)["P_oof"].shape[0]
            for s in range(S):
                F = coord.Fold(fp, scenario=s)
                for name, fn in METHODS.items():
                    o = fn(F)
                    m = metrics.evaluate(F.y_te, o["p"], o.get("u"))
                    m.update(dataset=ds, repeat=r, fold=f, scenario=s, method=name)
                    rows.append(m)
                    if name == "CLARA":
                        t = triage_row(F, o)
                        t.update(dataset=ds, repeat=r, fold=f, scenario=s)
                        trows.append(t)
                    if which == "conf" and name in keep:
                        preds.append(pd.DataFrame(dict(
                            ds=ds, sc="complete" if s == 0 else "outage", method=keep[name], y=F.y_te, p=o["p"], u=o["u"],
                            u_epi=o.get("u_epi", np.nan))))
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(paths.F[f"clara_{which}"], index=False)
    pd.DataFrame(trows).to_csv(paths.F[f"triage_{which}"], index=False)
    if which == "conf":
        pd.concat(preds, ignore_index=True).to_pickle(paths.F["predictions_conf"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "conf")
