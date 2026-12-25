"""Explanation analyses of CLARA on the confirmatory datasets.

1. exactness of the additive agent decomposition,
2. share of the explanation carried by each agent family,
3. patient-level view attributions by occlusion (consensus logit with all views minus consensus logit with view v missing),
4. stability of the most influential view across the five CV repeats,
5. agreement of the view attributions with TreeSHAP of the LightGBM agent (convergent validity).

usage: python 04_explain.py     writes 3_results/04_xai_*.csv / 04_xai_shap.pkl / 04_xai_summary.json
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import agents, coordination as coord, data, mediator as clara, paths
from claralib.evaluate import fold_files
from claralib.explain import align, split_views

CACHE = paths.AGENT_CACHE


def main():
    fn = clara.clara()
    add_err, fam_rows, occ_rows, shap_rows = 0.0, [], [], []
    for ds in data.CONF:
        X, y = data.load(ds)
        files, key = fold_files(ds, CACHE)
        ref = None
        for fp in files:
            z = np.load(fp)
            views = split_views(z)
            if len(views) < 2:
                continue
            if ref is None:
                ref = views
            mp = align(views, ref)
            r, f = key(fp)
            te = z["te"]
            S = z["P_oof"].shape[0]
            res = []
            for s in range(S):
                F = coord.Fold(fp, scenario=s)
                o = fn(F)
                add_err = max(add_err, float(np.abs(o["b"] + o["contrib"].sum(1) - o["z"]).max()))
                res.append(o)
                fam = {k: 0.0 for k in "GSL"}
                tot = np.abs(o["contrib"]).sum()
                for j, n in enumerate(o["names"]):
                    fam[n[0]] += np.abs(o["contrib"][:, j]).sum() / tot
                fam_rows.append(dict(dataset=ds, repeat=r, fold=f, sc="complete" if s == 0 else "outage", **fam))
            z0 = res[0]["z"]
            delta = {v: z0 - res[v + 1]["z"] for v in range(len(views))}
            for v in range(len(views)):
                if mp is None:
                    continue
                for i, pid in enumerate(te):
                    occ_rows.append((ds, r, f, int(pid), int(mp[v]), float(delta[v][i])))
            if r == 0 and mp is not None:  # TreeSHAP of the LightGBM agent, one repeat per dataset
                seed = 1000 * r + f
                pipe = agents.make_estimator("LGBM", seed).fit(X.iloc[z["tr"]].values, y[z["tr"]])
                imp, lgb = pipe.steps[0][1], pipe.steps[1][1]
                Xt = imp.transform(X.iloc[te].values)
                phi = lgb.booster_.predict(Xt, pred_contrib=True)[:, :-1]
                for v, cols in enumerate(views):
                    pv = phi[:, sorted(cols)].sum(1)
                    rho = spearmanr(delta[v], pv).correlation
                    shap_rows.append(dict(dataset=ds, fold=f, view=int(mp[v]), rho=float(rho),
                                          delta=delta[v].tolist(), shap=pv.tolist()))
    occ = pd.DataFrame(occ_rows, columns=["dataset", "repeat", "fold", "pid", "view", "delta"])
    occ.to_csv(paths.F["xai_occlusion"], index=False)
    pd.DataFrame(fam_rows).to_csv(paths.F["xai_family"], index=False)
    pd.to_pickle(shap_rows, paths.F["xai_shap"])
    # stability of the top view across repeats
    stab = []
    for ds, g in occ.groupby("dataset"):
        W = g.pivot_table(index=["pid", "repeat"], columns="view", values="delta")
        top = W.abs().idxmax(axis=1).unstack("repeat")
        agree = []
        for a in range(top.shape[1]):
            for b in range(a + 1, top.shape[1]):
                m = top.iloc[:, [a, b]].dropna()
                agree.append((m.iloc[:, 0] == m.iloc[:, 1]).mean())
        q = top.stack().value_counts(normalize=True)
        stab.append(dict(dataset=ds, agreement=float(np.mean(agree)), chance=float((q ** 2).sum()),
                         n_views=int(W.shape[1]), n_patients=int(top.shape[0])))
    pd.DataFrame(stab).to_csv(paths.F["xai_stability"], index=False)
    sh = pd.DataFrame([{k: v for k, v in r.items() if k not in ("delta", "shap")} for r in shap_rows])
    summ = dict(additivity_max_abs_error=add_err, shap_rho_mean=float(sh.rho.mean()), shap_rho_median=float(sh.rho.median()),
                shap_rho_by_dataset=sh.groupby("dataset").rho.mean().round(4).to_dict(), n_view_fold_pairs=int(len(sh)))
    json.dump(summ, open(paths.F["xai_summary"], "w"), indent=1)
    print(json.dumps(summ, indent=1))
    print(pd.DataFrame(stab))


if __name__ == "__main__":
    main()
