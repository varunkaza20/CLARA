"""Additional baselines and per-patient experiments on every cached outer fold.

For each outer fold and availability scenario this script
  * fits fair single-model baselines that are *aware of missingness*:
      VD-LGBM       LightGBM trained on complete rows plus copies in which each view is blanked
                    (view-dropout augmentation); NaN is handled natively
      VD-LGBM+ind   the same with one missing-view indicator per view
      MICE-LGBM     iterative (chained-equation) imputation of the missing view, then LightGBM
      MICE-LR       the same followed by logistic regression
      VD-LGBM (cal), MICE-LGBM (cal)  scenario-specific Platt recalibration on inner out-of-fold
                    predictions, i.e. the same information CLARA's mediator uses,
  * re-runs CLARA and the earlier comparison methods and keeps per-patient predictions (with the
    held-out row index), uncertainty scores and the cross-fitted calibration scores that the
    triage, acquisition and conformal experiments need,
  * runs the split-site experiment: a specialists-only team (each site shares one scalar per patient)
    with Gaussian noise of standard deviation sigma added to the posted logits.

Called by 1_code/08_extended_baselines.py. Writes 3_results/08_extended_runs/<nn>_<dataset>_runs.pkl and _metrics.csv.
"""
import pickle
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.special import expit
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import coordination as coord, mediator as clara, data, metrics, paths  # noqa: E402
from .evaluate import fold_files  # noqa: E402

warnings.filterwarnings("ignore")
CACHE = paths.AGENT_CACHE
SIGMAS = [0.0, 0.1, 0.25, 0.5, 1.0]
EPS = 1e-4


def lgb(seed):
    return LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                          subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
                          n_jobs=1, random_state=seed, verbosity=-1)


def mask(X, cols):
    X = X.copy()
    X[:, cols] = np.nan
    return X


def augment(X, y, views, indicator):
    """Complete rows plus one copy per view in which that view is blanked."""
    Xs, ys = [X], [y]
    Is = [np.zeros((len(X), len(views)))]
    for v, cols in enumerate(views):
        Xs.append(mask(X, cols))
        ys.append(y)
        ind = np.zeros((len(X), len(views)))
        ind[:, v] = 1
        Is.append(ind)
    Xa = np.vstack(Xs)
    if indicator:
        Xa = np.hstack([Xa, np.vstack(Is)])
    return Xa, np.concatenate(ys)


def vd_fit_predict(Xtr, ytr, Xev_by_scen, views, seed, indicator):
    Xa, ya = augment(Xtr, ytr, views, indicator)
    m = lgb(seed).fit(Xa, ya)
    out = {}
    for s, Xe in Xev_by_scen.items():
        if indicator:
            ind = np.zeros((len(Xe), len(views)))
            if s > 0:
                ind[:, s - 1] = 1
            Xe = np.hstack([Xe, ind])
        out[s] = np.clip(m.predict_proba(Xe)[:, 1], EPS, 1 - EPS)
    return out


def mice_fit_predict(Xtr, ytr, Xev_by_scen, seed, kind):
    imp = IterativeImputer(max_iter=10, random_state=seed, skip_complete=True).fit(Xtr)
    Xt = imp.transform(Xtr)
    if kind == "lgbm":
        m = lgb(seed).fit(Xt, ytr)
    else:
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xt, ytr)
    return {s: np.clip(m.predict_proba(imp.transform(Xe))[:, 1], EPS, 1 - EPS) for s, Xe in Xev_by_scen.items()}


def platt(p_oof, y, p_te):
    x = coord.logit(p_oof)[:, None]
    lr = LogisticRegression(C=1e3, max_iter=500).fit(x, y)
    return np.clip(expit(lr.coef_[0, 0] * coord.logit(p_te) + lr.intercept_[0]), EPS, 1 - EPS)


def aware_calibrated(Xtr, ytr, Xte_by_scen, views, seed, method):
    """Scenario-specific Platt scaling fitted on inner out-of-fold predictions generated under the same scenario."""
    S = len(Xte_by_scen)
    oof = {s: np.zeros(len(ytr)) for s in range(S)}
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for itr, iva in skf.split(Xtr, ytr):
        Xv = {s: (Xtr[iva] if s == 0 else mask(Xtr[iva], views[s - 1])) for s in range(S)}
        if method == "vd":
            pr = vd_fit_predict(Xtr[itr], ytr[itr], Xv, views, seed, False)
        else:
            pr = mice_fit_predict(Xtr[itr], ytr[itr], Xv, seed, "lgbm")
        for s in range(S):
            oof[s][iva] = pr[s]
    if method == "vd":
        pt = vd_fit_predict(Xtr, ytr, Xte_by_scen, views, seed, False)
    else:
        pt = mice_fit_predict(Xtr, ytr, Xte_by_scen, seed, "lgbm")
    return {s: platt(oof[s], ytr, pt[s]) for s in range(S)}, pt


def team_with_noise(sigma, seed):
    """Specialists-only CLARA; Gaussian noise (sd sigma, logit scale) on every posted held-out opinion."""
    inner = clara.clara(lambda n: n.startswith("S"), aware=True, shrink=False)

    def f(F):
        if sigma > 0:
            rng = np.random.default_rng(seed)
            F.P_te = np.clip(expit(coord.logit(F.P_te) + sigma * rng.standard_normal(F.P_te.shape)), EPS, 1 - EPS)
            F._cal = {}
        return inner(F)
    return f


def process(ds, fp, r, f):
    X, y = data.load(ds)
    d = np.load(fp, allow_pickle=True)
    tr, te = d["tr"], d["te"]
    sizes = d["view_sizes"]
    flat = d["views_flat"]
    views, a = [], 0
    for k in sizes:
        views.append(flat[a:a + k])
        a += k
    S = d["P_oof"].shape[0]
    Xa = X.values
    Xtr, ytr, Xte, yte = Xa[tr], y[tr], Xa[te], y[te]
    seed = 1000 * r + f
    Xte_by = {s: (Xte if s == 0 else mask(Xte, views[s - 1])) for s in range(S)}
    base = {}
    base["VD-LGBM"] = vd_fit_predict(Xtr, ytr, Xte_by, views, seed, False)
    base["VD-LGBM+ind"] = vd_fit_predict(Xtr, ytr, Xte_by, views, seed, True)
    base["MICE-LGBM"] = mice_fit_predict(Xtr, ytr, Xte_by, seed, "lgbm")
    base["MICE-LR"] = mice_fit_predict(Xtr, ytr, Xte_by, seed, "lr")
    base["VD-LGBM (cal)"], _ = aware_calibrated(Xtr, ytr, Xte_by, views, seed, "vd")
    base["MICE-LGBM (cal)"], _ = aware_calibrated(Xtr, ytr, Xte_by, views, seed, "mice")
    cl = clara.clara(lambda n: True, aware=True, shrink=True)
    naive = clara.clara(lambda n: True, aware=False, shrink=True)
    others = {"LightGBM": coord.single("G-LGBM"), "XGBoost": coord.single("G-XGB"),
              "Logistic regression": coord.single("G-LR"),
              "Stacking": coord.stacking(lambda n: n.startswith("G-"), C=1.0, aware=False)}
    rows, rec = [], dict(ds=ds, r=r, f=f, te=te, y=yte, ytr=ytr, S=S, sc={})
    for s in range(S):
        F = coord.Fold(fp, scenario=s)
        o = cl(F)
        rec["sc"][s] = dict(p={}, u=o["u"], u_epi=o["u_epi"], thr=o["thr"], tau=o["tau"], p_cf=o["p_cf"],
                            u_alea=o["u_alea"], D=o["D"])
        P = {"CLARA": o["p"], "Naive team": naive(coord.Fold(fp, scenario=s))["p"]}
        for k, fn in others.items():
            P[k] = fn(F)["p"]
        for k, v in base.items():
            P[k] = v[s]
        for k, p in P.items():
            rec["sc"][s]["p"][k] = np.asarray(p)
            m = metrics.evaluate(yte, p, o["u"] if k == "CLARA" else None)
            m.update(dataset=ds, repeat=r, fold=f, scenario=s, method=k)
            rows.append(m)
        # split-site experiment
        for sg in SIGMAS:
            Fn = coord.Fold(fp, scenario=s)
            if not any(n.startswith('S') for n in Fn.names):
                continue  # no site holds a single view in this fold or scenario
            on = team_with_noise(sg, seed + 17)(Fn)
            m = metrics.evaluate(yte, on["p"])
            m.update(dataset=ds, repeat=r, fold=f, scenario=s, method=f"Split-site sigma={sg}")
            rows.append(m)
            if sg in (0.0, 0.5):
                rec["sc"][s]["p"][f"Split-site sigma={sg}"] = np.asarray(on["p"])
    return rec, rows


def main(datasets, jobs):
    paths.EXTRA.mkdir(parents=True, exist_ok=True)
    for ds in datasets:
        ix = data.ALL.index(ds)
        files, key = fold_files(ds, CACHE)
        res = Parallel(n_jobs=jobs, verbose=2)(delayed(process)(ds, fp, *key(fp)) for fp in files)
        with open(paths.extra_file(ix, ds, "runs.pkl"), "wb") as fh:
            pickle.dump([r[0] for r in res], fh)
        pd.DataFrame([m for r in res for m in r[1]]).to_csv(paths.extra_file(ix, ds, "metrics.csv"), index=False)
        print("done", ds, flush=True)

