"""Collect every number quoted in the first six result sections into 3_results/07_tables.json."""
import json
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import coordination as coord, data, mediator as clara, paths
from claralib.evaluate import fold_files

CONF, DEV = data.CONF, data.DEV
out = {}

# --- dataset descriptors
rows = []
for ds in DEV + CONF:
    X, y = data.load(ds)
    rows.append(dict(ds=ds, n=int(len(y)), p=int(X.shape[1]), prev=float(np.mean(y)),
                     miss=float(100 * np.isnan(np.asarray(X, float)).mean()), role="development" if ds in DEV else "confirmatory"))
out["datasets"] = rows

# --- view structure and outage availability
vrows = []
for ds in DEV + CONF:
    files, _ = fold_files(ds, paths.AGENT_CACHE)
    ns, vs = [], []
    for f in files:
        z = np.load(f)
        ns.append(z["P_oof"].shape[0] - 1)
        vs.append(int(z["n_views"]) if "n_views" in z.files else len(z["view_sizes"]))
    vrows.append(dict(ds=ds, folds=len(files), folds_with_outage=int(sum(n > 0 for n in ns)),
                      scenarios=int(sum(ns)), mean_views=float(np.mean(vs))))
out["availability"] = vrows

# --- family share of the pooling weight (confirmatory data, outage-capable folds)
sh = []
for ds in CONF:
    files, _ = fold_files(ds, paths.AGENT_CACHE)
    for fp in files:
        S = np.load(fp)["P_oof"].shape[0]
        if S < 2:
            continue
        for s in range(S):
            F = coord.Fold(fp, scenario=s)
            o = clara.clara()(F)
            fam = {"G": 0.0, "S": 0.0, "L": 0.0}
            for n, w in zip(o["names"], o["w"]):
                fam[n[0]] += float(w)
            sh.append(dict(ds=ds, sc="complete" if s == 0 else "outage", **fam))
sh = pd.DataFrame(sh)
out["weights"] = sh.groupby("sc")[["G", "S", "L"]].mean().round(4).to_dict("index")

# --- performance tables
for tag, ds_list in (("conf", CONF), ("dev", DEV)):
    raw = pd.read_csv(paths.F[f"clara_{tag}"])
    raw["sc"] = np.where(raw.scenario == 0, "complete", "outage")
    f = raw.groupby(["sc", "dataset", "repeat", "fold", "method"]).mean(numeric_only=True).reset_index()
    d = f.groupby(["sc", "dataset", "method"]).mean(numeric_only=True).reset_index()
    macro = d.groupby(["sc", "method"])[["auroc", "auprc", "logloss", "brier", "ece", "acc", "f1", "aurc", "err@80"]].mean()
    out[f"{tag}_macro"] = {f"{k[0]}|{k[1]}": v for k, v in macro.round(4).to_dict("index").items()}
    out[f"{tag}_per_dataset"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in
                                 d.set_index(["sc", "dataset", "method"]).round(4).to_dict("index").items()}
# --- triage summaries
for tag in ("conf", "dev"):
    tr = pd.read_csv(paths.F[f"triage_{tag}"])
    tr["sc"] = np.where(tr.scenario == 0, "complete", "outage")
    d = tr.groupby(["sc", "dataset"]).mean(numeric_only=True).reset_index()
    out[f"{tag}_triage_macro"] = d.groupby("sc").mean(numeric_only=True).drop(columns=["repeat", "fold", "scenario"]).round(4).to_dict("index")
    out[f"{tag}_triage_per_dataset"] = {f"{k[0]}|{k[1]}": v for k, v in d.set_index(["sc", "dataset"]).drop(
        columns=["repeat", "fold", "scenario"]).round(4).to_dict("index").items()}
json.dump(out, open(paths.F["tables"], "w"), indent=1)
print("ok")
