"""Three-patient case study on the PBC data (repeat 0, fold 0): consensus, uncertainty, views, agents and features.
writes 3_results/05_case_study.json"""
import json
import numpy as np

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import agents, coordination as coord, data, mediator as clara, paths
from claralib.evaluate import fold_files
from claralib.explain import split_views

X, y = data.load("pbc")[:2]
files, key = fold_files("pbc", paths.AGENT_CACHE)
fp = [f for f in files if key(f) == (0, 0)][0]
z = np.load(fp)
views = split_views(z)
cols = list(X.columns)
fn = clara.clara()
res = [fn(coord.Fold(fp, scenario=s)) for s in range(z["P_oof"].shape[0])]
o = res[0]
te = z["te"]; yt = z["y_te"]
p, ua, ue, u, thr = o["p"], o["u_alea"], o["u_epi"], o["u"], o["thr"]
err = ((p >= .5).astype(int) != yt)
cand = {
    "A": int(np.argmin(np.where((yt == 1) & ~err, u, 9))),          # confident, correct, high risk
    "B": int(np.argmax(np.where(u > thr, ue, -1))),                 # deferred, highest agent disagreement
    "C": int(np.argmin(np.where((u > thr) & (yt == 1), np.abs(p - .5), 9))),  # deferred, near the boundary
}
seed = 0
pipe = agents.make_estimator("LGBM", seed).fit(X.iloc[z["tr"]].values, y[z["tr"]])
imp, lgb = pipe.steps[0][1], pipe.steps[1][1]
Xt = imp.transform(X.iloc[te].values)
phi = lgb.booster_.predict(Xt, pred_contrib=True)[:, :-1]
out = {"views": [[cols[j] for j in sorted(v)] for v in views], "threshold": float(thr), "patients": {}}
for tag, i in cand.items():
    d = [float(o["z"][i] - res[v + 1]["z"][i]) for v in range(len(views))]
    top = np.argsort(-np.abs(o["contrib"][i]))[:3]
    dom = int(np.argmax(np.abs(d)))
    fs = sorted(views[dom], key=lambda j: -abs(phi[i, j]))[:2]
    out["patients"][tag] = dict(
        index=int(te[i]), y=int(yt[i]), p=float(p[i]), alea=float(ua[i]), epi=float(ue[i]), total=float(u[i]),
        deferred=bool(u[i] > thr), delta=d, dominant_view=dom,
        agents=[(o["names"][k], float(o["contrib"][i, k])) for k in top],
        features=[(cols[j], float(phi[i, j]), float(Xt[i, j])) for j in fs])
json.dump(out, open(paths.F["case_study"], "w"), indent=1)
print(json.dumps(out, indent=1))
