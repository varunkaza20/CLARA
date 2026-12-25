"""Level-0 clinical agents.

An *agent* is a probabilistic classifier with its own inductive bias and,
optionally, its own *view* (a clinically coherent subset of the measurements,
discovered from the training fold by clustering correlated variables).

For every outer fold this module produces
  * P_oof : inner 5-fold out-of-fold probabilities of every agent on the
            training patients (used by the coordinator to learn how far each
            agent can be trusted), and
  * P_te  : probabilities of the agents refit on the whole training fold for
            the held-out patients.
Nothing from the held-out patients is used anywhere before P_te is computed.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from scipy.special import expit
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
EPS = 1e-4


def make_estimator(kind, seed):
    if kind == "LR":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(C=1.0, max_iter=2000))
    if kind == "RF":
        return make_pipeline(SimpleImputer(strategy="median"),
                             RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                    n_jobs=1, random_state=seed))
    if kind == "ET":
        return make_pipeline(SimpleImputer(strategy="median"),
                             ExtraTreesClassifier(n_estimators=200, min_samples_leaf=2,
                                                  n_jobs=1, random_state=seed))
    if kind == "LGBM":
        return make_pipeline(SimpleImputer(strategy="median"),
                             LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                                            min_child_samples=10, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1,
                                            random_state=seed, verbosity=-1))
    if kind == "XGB":
        return make_pipeline(SimpleImputer(strategy="median"),
                             XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=3,
                                           subsample=0.8, colsample_bytree=0.8, n_jobs=1,
                                           tree_method="hist", random_state=seed,
                                           eval_metric="logloss", verbosity=0))
    if kind == "MLP":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-1, max_iter=300,
                                           early_stopping=False, random_state=seed))
    if kind == "KNN":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             KNeighborsClassifier(n_neighbors=15, weights="distance"))
    if kind == "NB":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), GaussianNB())
    if kind == "LGBM2":  # shallow, strongly regularised boosting
        return make_pipeline(SimpleImputer(strategy="median"),
                             LGBMClassifier(n_estimators=300, learning_rate=0.03, num_leaves=4,
                                            min_child_samples=15, subsample=0.8, subsample_freq=1,
                                            colsample_bytree=0.7, reg_lambda=5.0, n_jobs=1,
                                            random_state=seed, verbosity=-1))
    if kind == "POLY":  # quadratic logistic regression (additive curvature + pairwise interactions)
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             PolynomialFeatures(degree=2, include_bias=False), StandardScaler(),
                             LogisticRegression(C=0.02, max_iter=3000))
    if kind == "SVM":
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             SVC(C=1.0, kernel="rbf", gamma="scale"))
    raise KeyError(kind)


GENERALISTS = ["LR", "POLY", "RF", "ET", "LGBM", "LGBM2", "XGB", "SVM", "MLP", "KNN", "NB"]
SPECIALIST_KINDS = ["LR", "ET"]
LOVO_KINDS = ["LR", "ET"]


def feature_views(Xtr, n_views):
    """Cluster correlated variables (average linkage on 1-|Spearman rho|)."""
    p = Xtr.shape[1]
    if n_views <= 1 or p < 4:
        return [np.arange(p)]
    Xi = SimpleImputer(strategy="median").fit_transform(Xtr)
    rho = pd.DataFrame(Xi).corr(method="spearman").abs().fillna(0.0).values
    D = 1.0 - rho
    np.fill_diagonal(D, 0.0)
    D = (D + D.T) / 2
    Z = linkage(squareform(D, checks=False), method="average")
    lab = fcluster(Z, t=n_views, criterion="maxclust")
    views = [np.where(lab == c)[0] for c in np.unique(lab)]
    # views with a single variable are merged into the most correlated view
    while len(views) > 1 and min(len(v) for v in views) < 2:
        small = int(np.argmin([len(v) for v in views]))
        f = views[small][0]
        others = [i for i in range(len(views)) if i != small]
        best = max(others, key=lambda i: rho[f, views[i]].mean())
        views[best] = np.sort(np.concatenate([views[best], views[small]]))
        views.pop(small)
    return views


def agent_specs(p):
    """Return list of (name, kind, view_index or None) given the view count."""
    n_views = 3 if p >= 9 else (2 if p >= 5 else 1)
    return n_views


def build_pool(Xtr, seed):
    n_views = agent_specs(Xtr.shape[1])
    views = feature_views(Xtr, n_views)
    p = Xtr.shape[1]
    pool = [(f"G-{k}", k, None) for k in GENERALISTS]
    if len(views) > 1:
        for vi, cols in enumerate(views):
            for k in SPECIALIST_KINDS:
                pool.append((f"S{vi + 1}-{k}", k, cols))
        for vi, cols in enumerate(views):  # leave-one-view-out agents
            rest = np.setdiff1d(np.arange(p), cols)
            for k in LOVO_KINDS:
                pool.append((f"L{vi + 1}-{k}", k, rest))
    return pool, views


def _prob(est, X):
    if hasattr(est, "predict_proba"):
        pr = est.predict_proba(X)[:, 1]
    else:  # SVM: squash the margin, the coordinator recalibrates it
        pr = expit(2.0 * est.decision_function(X))
    return np.clip(pr, EPS, 1 - EPS)


def _mask_view(M, cols_of_view):
    M = M.copy()
    M[:, cols_of_view] = np.nan
    return M


def run_fold(X, y, tr, te, seed, inner_k=5):
    """Scenario 0 = complete data; scenario v (1..V) = measurement group v is
    missing for every patient of the validation / held-out set (the agents
    were trained on complete data).  Specialist agents that read only group v
    are unavailable in scenario v (NaN)."""
    Xtr, ytr, Xte = X.iloc[tr].values, y[tr], X.iloc[te].values
    pool, views = build_pool(X.iloc[tr], seed)
    K, V = len(pool), len(views)
    S = V + 1 if V > 1 else 1
    P_oof = np.full((S, len(tr), K), np.nan)
    P_te = np.full((S, len(te), K), np.nan)
    skf = StratifiedKFold(n_splits=inner_k, shuffle=True, random_state=seed)
    inner = list(skf.split(Xtr, ytr))
    for j, (name, kind, cols) in enumerate(pool):
        cj = np.arange(Xtr.shape[1]) if cols is None else cols
        for itr, iva in inner:
            m = make_estimator(kind, seed)
            m.fit(Xtr[itr][:, cj], ytr[itr])
            P_oof[0, iva, j] = _prob(m, Xtr[iva][:, cj])
            for s_ in range(1, S):
                if cols is not None and set(cj) <= set(views[s_ - 1]):
                    continue  # specialist of the missing group: unavailable
                Xm = _mask_view(Xtr[iva], views[s_ - 1])
                P_oof[s_, iva, j] = _prob(m, Xm[:, cj])
        m = make_estimator(kind, seed)
        m.fit(Xtr[:, cj], ytr)
        P_te[0, :, j] = _prob(m, Xte[:, cj])
        for s_ in range(1, S):
            if cols is not None and set(cj) <= set(views[s_ - 1]):
                continue
            Xm = _mask_view(Xte, views[s_ - 1])
            P_te[s_, :, j] = _prob(m, Xm[:, cj])
    imp = SimpleImputer(strategy="median").fit(Xtr)
    sc = StandardScaler().fit(imp.transform(Xtr))
    Ztr = sc.transform(imp.transform(Xtr)).astype(np.float32)
    Zte = sc.transform(imp.transform(Xte)).astype(np.float32)
    view_sizes = np.array([len(v) for v in views])
    return dict(P_oof=P_oof, P_te=P_te, y_tr=ytr, y_te=y[te], tr=tr, te=te,
                Z_tr=Ztr, Z_te=Zte, names=np.array([p[0] for p in pool]), view_sizes=view_sizes,
                views_flat=np.concatenate(views), n_views=V)
