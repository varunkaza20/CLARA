"""Availability-aware team coordination (final method) and reference coordinators.

A `Fold` holds, for one outer fold and one scenario, the inner out-of-fold (OOF)
probabilities of every agent, their held-out probabilities and the labels.
Scenario 0 is complete data; scenario v >= 1 means that view v is missing for
every held-out patient.  With aware=True the coordinator is fitted on OOF
predictions generated under the same scenario; with aware=False it uses the
complete-data OOF predictions (the usual practice).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit as _logit
from sklearn.linear_model import LogisticRegression

EPS = 1e-4


def logit(p):
    return _logit(np.clip(p, EPS, 1 - EPS))


def entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


class Fold:
    def __init__(self, path, scenario=0):
        d = np.load(path, allow_pickle=True)
        self.n_scen = d["P_oof"].shape[0]
        self.scenario = scenario
        Po, Pt = d["P_oof"][scenario], d["P_te"][scenario]
        # agents whose view is missing return NaN and are unavailable
        keep = np.where(~np.isnan(Po).any(0) & ~np.isnan(Pt).any(0))[0]
        self.P_oof, self.P_te = Po[:, keep], Pt[:, keep]
        self.P_oof0 = d["P_oof"][0][:, keep]
        self.y_tr, self.y_te = d["y_tr"], d["y_te"]
        self.names = [str(n) for n in d["names"][keep]]
        self.K = len(keep)
        self._cal = {}

    def oof(self, aware):
        return self.P_oof if aware else self.P_oof0

    def calibrated(self, aware=True):
        """Per-agent Platt scaling on inner OOF logits: l = a*logit(p) + b."""
        if aware not in self._cal:
            O = self.oof(aware)
            Lo, Lt = np.zeros_like(O), np.zeros_like(self.P_te)
            for k in range(self.K):
                x = logit(O[:, k])[:, None]
                lr = LogisticRegression(C=1e3, max_iter=500).fit(x, self.y_tr)
                a, b = lr.coef_[0, 0], lr.intercept_[0]
                Lo[:, k] = a * x[:, 0] + b
                Lt[:, k] = a * logit(self.P_te[:, k]) + b
            self._cal[aware] = (Lo, Lt)
        return self._cal[aware]

    def idx(self, pred):
        return [i for i, n in enumerate(self.names) if pred(n)]


def _wmean(L, w):
    return L @ w


# ---------------------------------------------------------------- baselines
def single(name):
    def f(F):
        k = F.names.index(name)
        return dict(p=F.P_te[:, k], u=entropy(F.P_te[:, k]))
    return f


def gbm_mean(F):
    """Simple hybrid of two boosted-tree agents: mean of the LightGBM and XGBoost probabilities."""
    ks = [F.names.index("G-LGBM"), F.names.index("G-XGB")]
    p = F.P_te[:, ks].mean(1)
    return dict(p=p, u=entropy(p))


def best_single_raw(sel):
    """Agent with the smallest complete-data inner-OOF log loss."""
    def f(F):
        ks = F.idx(sel)
        O = F.P_oof0[:, ks]
        ll = [-np.mean(F.y_tr * np.log(O[:, j]) + (1 - F.y_tr) * np.log(1 - O[:, j])) for j in range(len(ks))]
        k = ks[int(np.argmin(ll))]
        return dict(p=F.P_te[:, k], u=entropy(F.P_te[:, k]))
    return f


def softvote_raw(sel):
    def f(F):
        p = F.P_te[:, F.idx(sel)].mean(1)
        return dict(p=p, u=entropy(p))
    return f


def softvote_cal(sel, aware=False):
    def f(F):
        _, Lt = F.calibrated(aware)
        p = expit(Lt[:, F.idx(sel)].mean(1))
        return dict(p=p, u=entropy(p))
    return f


def stacking(sel, C=1.0, aware=False):
    """L2 logistic regression on standardised raw agent logits (Wolpert, 1992)."""
    def f(F):
        ks = F.idx(sel)
        A, B = logit(F.oof(aware)[:, ks]), logit(F.P_te[:, ks])
        mu, sd = A.mean(0), A.std(0) + 1e-6
        lr = LogisticRegression(C=C, max_iter=2000).fit((A - mu) / sd, F.y_tr)
        p = lr.predict_proba((B - mu) / sd)[:, 1]
        return dict(p=p, u=entropy(p))
    return f


# ------------------------------------------------- reliability-weighted pool
def _fit_pool(L, y, lam):
    """w = softmax(theta); z = exp(a) * (L @ w) + b; L-BFGS-B on log loss + lam*||theta||^2."""
    K = L.shape[1]

    def forward(v, Lm):
        w = np.exp(v[:K] - v[:K].max())
        w /= w.sum()
        return np.exp(v[K]) * (Lm @ w) + v[K + 1], w

    def obj(v):
        z, _ = forward(v, L)
        return np.mean(np.logaddexp(0, z) - y * z) + lam * np.sum(v[:K] ** 2)

    res = minimize(obj, np.zeros(K + 2), method="L-BFGS-B", options=dict(maxiter=200))
    return res.x, forward


def pool(sel=lambda n: True, aware=True, lam=0.01):
    def f(F):
        ks = F.idx(sel)
        Lo, Lt = F.calibrated(aware)
        v, forward = _fit_pool(Lo[:, ks], F.y_tr, lam)
        z, w = forward(v, Lt[:, ks])
        p = expit(z)
        return dict(p=p, u=entropy(p), w=w, names=[F.names[k] for k in ks])
    return f


def blend(f1, f2):
    """Logit-scale average of two coordinators."""
    def f(F):
        a, b = f1(F), f2(F)
        p = expit(0.5 * (logit(a["p"]) + logit(b["p"])))
        return dict(p=p, u=entropy(p), w=a.get("w"), names=a.get("names"))
    return f


def team(sel=lambda n: True, aware=True, lam=0.01):
    """Final method: pool + aware stack (C = 0.1) averaged on the logit scale."""
    return blend(pool(sel, aware=aware, lam=lam), stacking(sel, C=0.1, aware=aware))
