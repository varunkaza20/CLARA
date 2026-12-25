"""Evaluation metrics (discrimination, probabilistic quality, selective prediction)."""
import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             log_loss, roc_auc_score)

EPS = 1e-6


def ece(y, p, bins=10):
    """Expected calibration error with equal-mass bins."""
    order = np.argsort(p)
    chunks = np.array_split(order, bins)
    n = len(y)
    return float(sum(len(c) / n * abs(y[c].mean() - p[c].mean()) for c in chunks if len(c)))


def selective(y, p, u, coverages=(0.8,)):
    """Risk-coverage analysis.  u is an uncertainty score (larger = less certain).
    Returns AURC (area under the risk-coverage curve of the 0/1 error of the
    0.5-threshold prediction) and the error rate at the requested coverages."""
    err = ((p >= 0.5).astype(int) != y).astype(float)
    order = np.argsort(u, kind="stable")  # most certain first
    cum = np.cumsum(err[order]) / np.arange(1, len(y) + 1)
    out = {"aurc": float(cum.mean())}
    for c in coverages:
        k = max(1, int(round(c * len(y))))
        out[f"err@{int(c * 100)}"] = float(cum[k - 1])
    return out


def evaluate(y, p, u=None):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    pred = (p >= 0.5).astype(int)
    m = dict(
        auroc=roc_auc_score(y, p),
        auprc=average_precision_score(y, p),
        logloss=log_loss(y, p, labels=[0, 1]),
        brier=brier_score_loss(y, p),
        ece=ece(y, p),
        acc=float((pred == y).mean()),
        f1=f1_score(y, pred, zero_division=0),
    )
    if u is None:
        u = -np.abs(p - 0.5)  # default: distance from the decision boundary
    m.update(selective(y, p, u, coverages=(0.8,)))
    return m
