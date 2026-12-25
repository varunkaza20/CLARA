"""CLARA: Collaborative, availability-aware Reasoning Agents.

Mediator, triage and explainer agents operating on the opinions that the
clinical agents (agents.py) have posted.  Everything here consumes the cached
inner out-of-fold (OOF) and held-out probabilities of one outer fold and one
availability scenario (see coord.Fold).

Mediator
    1. every available agent posts a Platt-calibrated logit l_k,
    2. reliability-weighted logarithmic pool  z_pool  = a * sum_k w_k l_k + b,
    3. L2 stack on the raw agent logits       z_stack,
    4. consensus logit                       z = (z_pool + z_stack) / 2,
    5. disagreement-aware shrinkage          z' = z / (1 + tau * D),
       D = sum_k w_k (l_k - lbar)^2 is the weighted variance of the posted logits
       and tau >= 0 is fitted on cross-fitted OOF consensus logits.
Triage
    total uncertainty  H(p)            (entropy of the final probability)
    aleatoric          sum_k w_k H(p_k)
    epistemic          H(sum_k w_k p_k) - sum_k w_k H(p_k)   (agent disagreement)
    A patient is deferred when the total uncertainty exceeds a threshold that
    is the 80th percentile of the cross-fitted OOF uncertainty.
Explainer
    exact additive agent contributions  c_k = (a w_k l_k + g_k s_k) / 2,
    s_k = standardised raw logit of agent k, so that z = b + sum_k c_k.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .coordination import logit, entropy, _fit_pool

LAM = 0.01        # pool weight penalty (fixed on development data)
C_STACK = 0.1     # stack regularisation (fixed on development data)
COVERAGE = 0.8    # target answered share for the deferral rule


def _fit_stack(A, y):
    mu, sd = A.mean(0), A.std(0) + 1e-6
    lr = LogisticRegression(C=C_STACK, max_iter=2000).fit((A - mu) / sd, y)
    return mu, sd, lr


def _consensus(Lo, Ro, y, Lt, Rt):
    """Fit pool and stack on (Lo, Ro, y); return the consensus logit and its decomposition on (Lt, Rt)."""
    v, fwd = _fit_pool(Lo, y, LAM)
    zp, w = fwd(v, Lt)
    K = Lo.shape[1]
    alpha, beta = np.exp(v[K]), v[K + 1]
    mu, sd, lr = _fit_stack(Ro, y)
    S = (Rt - mu) / sd
    g = lr.coef_[0]
    zs = S @ g + lr.intercept_[0]
    z = 0.5 * (zp + zs)
    contrib = 0.5 * (alpha * w[None, :] * Lt + S * g[None, :])
    b = 0.5 * (beta + lr.intercept_[0])
    lbar = Lt @ w
    D = (w[None, :] * (Lt - lbar[:, None]) ** 2).sum(1)
    return z, w, contrib, b, D


def _logloss(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def fit_tau(z_cf, D_cf, y):
    r = minimize_scalar(lambda t: _logloss(y, z_cf / (1 + t * D_cf)), bounds=(0.0, 50.0), method="bounded")
    base = _logloss(y, z_cf)
    return float(r.x) if r.fun < base else 0.0


def clara(sel=lambda n: True, aware=True, shrink=True, seed=0):
    def f(F):
        ks = F.idx(sel)
        Lo, Lt = F.calibrated(aware)
        Lo, Lt = Lo[:, ks], Lt[:, ks]
        Ro, Rt = logit(F.oof(aware)[:, ks]), logit(F.P_te[:, ks])
        y = F.y_tr
        z, w, contrib, b, D = _consensus(Lo, Ro, y, Lt, Rt)
        tau, thr = 0.0, None
        # cross-fitted consensus on the OOF rows (used for tau and for the deferral threshold)
        z_cf, D_cf = np.zeros(len(y)), np.zeros(len(y))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(Lo, y):
            zz, _, _, _, DD = _consensus(Lo[tr], Ro[tr], y[tr], Lo[va], Ro[va])
            z_cf[va], D_cf[va] = zz, DD
        if shrink:
            tau = fit_tau(z_cf, D_cf, y)
        zf = z / (1 + tau * D)
        p = expit(zf)
        p_cf = expit(z_cf / (1 + tau * D_cf))
        u_cf = entropy(p_cf)
        thr = float(np.quantile(u_cf, COVERAGE))
        pk = expit(Lt)
        alea = (w[None, :] * entropy(pk)).sum(1)
        epi = np.maximum(0.0, entropy(pk @ w) - alea)
        return dict(p=p, u=entropy(p), z=zf, z_raw=z, tau=tau, D=D, w=w, names=[F.names[k] for k in ks],
                    contrib=contrib / (1 + tau * D)[:, None], b=b / (1 + tau * D), u_alea=alea, u_epi=epi, thr=thr, p_cf=p_cf)
    return f
