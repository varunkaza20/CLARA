"""Figures 2-5 of the chapter (Fig. 1 is the architecture diagram, supplied as fig01_architecture.png; Figs. 6-8 are drawn by 09_extended_analysis.py).

Plain matplotlib on the seaborn whitegrid style at the final single-column print width (89 mm), Okabe-Ito colours with a
distinct line style or marker per series, 600 dpi PNG.
needs 3_results/03_predictions_conf.pkl and 3_results/04_xai_shap.pkl (written by scripts 03 and 04)
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, paths
from claralib.plotting import OI, NAMES, mm, plt, save


def fig_datasets():
    d = data.summary().sort_values("prevalence")
    colmap = {"development": OI["blue"], "confirmatory": OI["orange"], "wave 2": OI["green"]}
    fig, ax = plt.subplots(figsize=(mm(89), mm(105)))
    ax.barh([NAMES[x] for x in d.dataset], 100 * d.prevalence, color=[colmap[r] for r in d.role], edgecolor="black", linewidth=0.5, height=0.65)
    ax.set_xlabel("Positive outcome (%)")
    ax.grid(axis="y", visible=False)
    ax.margins(x=0.04)
    h = [plt.Rectangle((0, 0), 1, 1, fc=colmap[k], ec="black", lw=0.5) for k in colmap]
    ax.legend(h, ["Development", "First confirmatory wave", "Second wave"], loc="upper center", bbox_to_anchor=(0.4, -0.12), ncol=2)
    save(fig, "fig02_datasets")


def fig_reliability(nb=10):
    P = pd.read_pickle(paths.F["predictions_conf"])
    P = P[P.sc == "outage"]
    fig, ax = plt.subplots(figsize=(mm(89), mm(89)))
    ax.plot([0, 1], [0, 1], color="#555555", ls=":", lw=1, label="Perfect")
    for m, c, ls, mk in [("CLARA", OI["blue"], "-", "o"), ("LightGBM", OI["verm"], "--", "s"), ("Stacking", OI["green"], "-.", "^")]:
        g = P[P.method == m]
        q = pd.qcut(g.p.rank(method="first"), nb, labels=False)
        ax.plot(g.groupby(q).p.mean(), g.groupby(q).y.mean(), color=c, ls=ls, marker=mk, label=m)
    ax.set_xlabel("Predicted probability")
    ax.set_ylabel("Observed frequency")
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(-0.03, 1.0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=4, columnspacing=1.0, handlelength=2.2)
    save(fig, "fig03_reliability")


def fig_risk_coverage():
    P = pd.read_pickle(paths.F["predictions_conf"])
    P = P[P.sc == "outage"]
    cov = np.linspace(0.3, 1.0, 36)
    fig, ax = plt.subplots(figsize=(mm(89), mm(75)))
    spec = [("CLARA", "u", "CLARA, total", OI["blue"], "-", "o"), ("CLARA", "u_epi", "CLARA, epistemic", OI["purple"], ":", "D"),
            ("LightGBM", "u", "LightGBM", OI["verm"], "--", "s"), ("Stacking", "u", "Stacking", OI["green"], "-.", "^")]
    for m, col, lab, c, ls, mk in spec:
        curves = []
        for ds, g in P[P.method == m].groupby("ds"):
            g = g.sort_values(col, kind="stable")
            err = ((g.p.values >= 0.5).astype(int) != g.y.values).astype(float)
            cs = np.cumsum(err) / np.arange(1, len(err) + 1)
            n = len(err)
            curves.append([cs[max(int(np.ceil(x * n)) - 1, 0)] for x in cov])
        ax.plot(cov, np.mean(curves, 0), color=c, ls=ls, marker=mk, markevery=5, label=lab)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Error rate on answered patients")
    ax.margins(x=0.04)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, columnspacing=1.2, handlelength=2.2)
    save(fig, "fig04_risk_coverage")


def fig_xai():
    rows = pd.read_pickle(paths.F["xai_shap"])
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for r in rows:
        d, s = np.array(r["delta"]), np.array(r["shap"])
        k = rng.choice(len(d), min(len(d), 60), replace=False)
        xs += list(s[k]); ys += list(d[k])
    fig, ax = plt.subplots(figsize=(mm(89), mm(80)))
    ax.scatter(xs, ys, s=5, alpha=0.35, color=OI["blue"], linewidths=0, rasterized=True)
    lim = max(np.abs(xs).max(), np.abs(ys).max()) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="#555555", ls="--", lw=0.8)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("TreeSHAP sum over the view (log-odds)")
    ax.set_ylabel("Occlusion effect of the view (log-odds)")
    save(fig, "fig05_explanations")


if __name__ == "__main__":
    for f in (fig_datasets, fig_reliability, fig_risk_coverage, fig_xai):
        f()
