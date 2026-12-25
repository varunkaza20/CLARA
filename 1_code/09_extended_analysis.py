"""Analysis of the additional experiments; every experiment is plotted as soon as it is computed.

reads  3_results/08_extended_runs/*  (08_extended_baselines.py)
writes 3_results/09_extra_tables.json, 3_results/09_extra_*.csv
       4_figures/fig06-fig08 and figS1 (600 dpi PNG)
Gain = loss(comparator) - loss(CLARA): positive favours CLARA.
"""
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, paths  # noqa: E402
from claralib.plotting import OI, NAMES, mm, plt, save  # noqa: E402  (shared figure style)

NAMES.update({"cardiac": "Heart failure", "birthwt": "Birth weight", "nodules": "Lung nodules", "prostate": "Prostatectomy",
              "stranded": "Stranded stay", "melanoma": "Melanoma", "lungca": "Lung cancer", "ncbirths": "NC births"})
W1, W2 = data.CONF, data.WAVE2
PRIMARY = ["LightGBM", "VD-LGBM", "MICE-LGBM", "Stacking"]
ALLB = ["LightGBM", "XGBoost", "Logistic regression", "Stacking", "Naive team", "VD-LGBM", "VD-LGBM+ind", "VD-LGBM (cal)",
        "MICE-LGBM", "MICE-LGBM (cal)", "MICE-LR"]
NB = 0.25  # test/train ratio of 5-fold cross-validation


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj, run = np.empty_like(p), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def load_all(names):
    M, R = [], {}
    for ds in names:
        f = paths.extra_file(data.ALL.index(ds), ds, "metrics.csv")
        if os.path.exists(f):
            M.append(pd.read_csv(f))
            R[ds] = pickle.load(open(paths.extra_file(data.ALL.index(ds), ds, "runs.pkl"), "rb"))
    return pd.concat(M, ignore_index=True), R


def fold_table(M, sc, metric):
    d = M[(M.scenario == 0) if sc == "complete" else (M.scenario > 0)]
    return d.groupby(["dataset", "repeat", "fold", "method"])[metric].mean().unstack("method")


def re_meta(d, v):
    """DerSimonian-Laird random-effects pooling of per-dataset effects d with variances v."""
    d, v = np.asarray(d), np.asarray(v)
    w = 1 / v
    fe = (w * d).sum() / w.sum()
    Q = (w * (d - fe) ** 2).sum()
    k = len(d)
    tau2 = max(0.0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0.0
    ws = 1 / (v + tau2)
    mu = (ws * d).sum() / ws.sum()
    se = np.sqrt(1 / ws.sum())
    return dict(mu=float(mu), se=float(se), lo=float(mu - 1.96 * se), hi=float(mu + 1.96 * se), tau2=float(tau2),
                p=float(2 * stats.norm.sf(abs(mu / se))), I2=float(max(0.0, (Q - (k - 1)) / Q)) if Q > 0 else 0.0, k=k)


def baseline_experiment(M):
    out = {}
    for sc in ["complete", "outage"]:
        ft = fold_table(M, sc, "logloss")
        dm = ft.groupby("dataset").mean()
        out[sc] = dict(per_dataset=dm.round(4).to_dict("index"))
        for grp, names in [("wave1", W1), ("wave2", W2), ("both", W1 + W2)]:
            names = [n for n in names if n in dm.index]
            out[sc][grp] = {"n": len(names)}
            for met in ["logloss", "ece", "auroc", "brier"]:
                t = fold_table(M, sc, met).groupby("dataset").mean().loc[names].mean()
                out[sc][grp][met] = t.round(4).to_dict()
    # primary confirmatory comparison on wave 2 (outage and complete data)
    prim = {}
    for sc in ["outage", "complete"]:
        ft = fold_table(M, sc, "logloss")
        rows = []
        for m in ALLB:
            gains, vs = [], []
            for ds in W2:
                if ds not in ft.index.get_level_values(0):
                    continue
                f = ft.loc[ds]
                d = (f[m] - f["CLARA"]).values
                gains.append(d.mean())
                vs.append((1 / len(d) + NB) * d.var(ddof=1) + 1e-12)
            g = np.array(gains)
            try:
                wp = stats.wilcoxon(g, alternative="two-sided").pvalue if np.any(g != 0) else 1.0
            except ValueError:
                wp = 1.0
            rows.append(dict(vs=m, mean_gain=float(g.mean()), n_pos=int((g > 0).sum()), n=len(g), wilcoxon_p=float(wp),
                             per_dataset={ds: float(x) for ds, x in zip(W2, g)}, re=re_meta(g, vs)))
        hp = holm([r["wilcoxon_p"] for r in rows if r["vs"] in PRIMARY])
        for r, h in zip([r for r in rows if r["vs"] in PRIMARY], hp):
            r["holm_p_primary"] = float(h)
        hall = holm([r["wilcoxon_p"] for r in rows])
        for r, h in zip(rows, hall):
            r["holm_p_all"] = float(h)
        prim[sc] = rows
    out["primary_wave2"] = prim
    # pooled random-effects over all 14 datasets
    pool = {}
    for sc in ["outage", "complete"]:
        ft = fold_table(M, sc, "logloss")
        rows = {}
        for m in ALLB:
            g, v = [], []
            for ds in W1 + W2:
                if ds not in ft.index.get_level_values(0):
                    continue
                d = (ft.loc[ds][m] - ft.loc[ds]["CLARA"]).values
                g.append(d.mean())
                v.append((1 / len(d) + NB) * d.var(ddof=1) + 1e-12)
            rows[m] = re_meta(g, v)
        pool[sc] = rows
    out["pooled_14"] = pool
    return out


def fig_forest(out, M):
    ft = fold_table(M, "outage", "logloss")
    dm = ft.groupby("dataset").mean().loc[W2]
    base = dm[[m for m in ALLB if m != "Naive team"]].mean().idxmin()  # strongest baseline on wave 2, descriptive display
    rows = [r for r in out["primary_wave2"]["outage"] if r["vs"] == base][0]
    gains, lo, hi = [], [], []
    for ds in W2:
        d = (ft.loc[ds][base] - ft.loc[ds]["CLARA"]).values
        se = np.sqrt((1 / len(d) + NB) * d.var(ddof=1))
        gains.append(d.mean())
        lo.append(d.mean() - 2.06 * se)
        hi.append(d.mean() + 2.06 * se)
    order = np.argsort(gains)
    fig, ax = plt.subplots(figsize=(mm(89), mm(78)))
    y = np.arange(len(W2) + 1)
    for k, i in enumerate(order):
        ax.plot([lo[i], hi[i]], [k, k], color=OI["blue"], lw=1.0)
        ax.plot(gains[i], k, "o", color=OI["blue"], ms=3.6)
    re = rows["re"]
    ax.plot([re["lo"], re["hi"]], [len(W2), len(W2)], color=OI["verm"], lw=1.2)
    ax.plot(re["mu"], len(W2), "D", color=OI["verm"], ms=4.5)
    ax.axvline(0, color="#555555", ls=":", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[W2[i]] for i in order] + ["Pooled"])
    ax.set_xlabel(f"Log-loss gain over {base} under outage")
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.06)
    save(fig, "fig06_forest_wave2")
    return base


def natural_outage(R, names):
    """Held-out patients whose own record lacks at least half of a view (real outage)."""
    per = {}
    for ds in names:
        if ds not in R:
            continue
        X, _ = data.load(ds)
        Xna = X.isna().values
        loss = {m: [] for m in ["CLARA routed", "CLARA unrouted", "LightGBM", "VD-LGBM", "MICE-LGBM"]}
        ids = []
        for rec in R[ds]:
            d = np.load(paths.AGENT_CACHE / f"{ds}_r{rec['r']}_f{rec['f']}.npz", allow_pickle=True)
            sizes, flat = d["view_sizes"], d["views_flat"]
            views, a = [], 0
            for k in sizes:
                views.append(flat[a:a + k])
                a += k
            if len(views) < 2:
                continue
            frac = np.stack([Xna[np.ix_(rec["te"], v)].mean(1) for v in views], 1)
            vmax, fmax = frac.argmax(1), frac.max(1)
            nat = fmax >= 0.5
            if not nat.any():
                continue
            y = rec["y"]
            for j in np.where(nat)[0]:
                s = int(vmax[j]) + 1
                def ll(p):
                    p = min(max(p, 1e-6), 1 - 1e-6)
                    return -(y[j] * np.log(p) + (1 - y[j]) * np.log(1 - p))
                loss["CLARA routed"].append(ll(rec["sc"][s]["p"]["CLARA"][j]))
                loss["CLARA unrouted"].append(ll(rec["sc"][0]["p"]["CLARA"][j]))
                loss["LightGBM"].append(ll(rec["sc"][0]["p"]["LightGBM"][j]))
                loss["VD-LGBM"].append(ll(rec["sc"][0]["p"]["VD-LGBM"][j]))
                loss["MICE-LGBM"].append(ll(rec["sc"][0]["p"]["MICE-LGBM"][j]))
                ids.append((rec["r"], int(rec["te"][j])))
        if not ids:
            continue
        df = pd.DataFrame(loss)
        df["uid"] = [i for _, i in ids]
        g = df.groupby("uid").mean()  # average over repeats per patient
        n = len(g)
        if n < 20:
            continue
        res = dict(n_patients=n, loss={m: float(g[m].mean()) for m in loss})
        rng = np.random.default_rng(1)
        for m in ["CLARA unrouted", "LightGBM", "VD-LGBM", "MICE-LGBM"]:
            d = (g[m] - g["CLARA routed"]).values
            bs = [d[rng.integers(0, n, n)].mean() for _ in range(4000)]
            res[f"gain_vs_{m}"] = dict(mean=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
        per[ds] = res
    return per


def acquisition(R, names):
    qs = np.linspace(0, 1, 11)
    curves = {k: [] for k in ["CLARA uncertainty", "LightGBM entropy", "Random", "Oracle"]}
    err = {k: [] for k in curves}
    used = []
    for ds in names:
        if ds not in R:
            continue
        acc = {k: np.zeros(len(qs)) for k in curves}
        acce = {k: np.zeros(len(qs)) for k in curves}
        cnt = 0
        for rec in R[ds]:
            if rec["S"] < 2:
                continue
            y = rec["y"]
            def lo(p):
                p = np.clip(p, 1e-6, 1 - 1e-6)
                return -(y * np.log(p) + (1 - y) * np.log(1 - p))
            p0 = rec["sc"][0]["p"]["CLARA"]
            l0, e0 = lo(p0), ((p0 >= 0.5) != y).astype(float)
            for s in range(1, rec["S"]):
                ps = rec["sc"][s]["p"]["CLARA"]
                ls, es = lo(ps), ((ps >= 0.5) != y).astype(float)
                pl = rec["sc"][s]["p"]["LightGBM"]
                ent = -(pl * np.log(pl) + (1 - pl) * np.log(1 - pl))
                ranks = {"CLARA uncertainty": np.argsort(-rec["sc"][s]["u"], kind="stable"),
                         "LightGBM entropy": np.argsort(-ent, kind="stable"),
                         "Oracle": np.argsort(-(ls - l0), kind="stable")}
                n = len(y)
                for ik, q in enumerate(qs):
                    k = int(round(q * n))
                    for name, o in ranks.items():
                        sel = np.zeros(n, bool)
                        sel[o[:k]] = True
                        acc[name][ik] += np.where(sel, l0, ls).mean()
                        acce[name][ik] += np.where(sel, e0, es).mean()
                    acc["Random"][ik] += ls.mean() + q * (l0.mean() - ls.mean())
                    acce["Random"][ik] += es.mean() + q * (e0.mean() - es.mean())
                cnt += 1
        if cnt == 0:
            continue
        used.append(ds)
        for k in curves:
            curves[k].append(acc[k] / cnt)
            err[k].append(acce[k] / cnt)
    C = {k: np.array(v) for k, v in curves.items()}
    E = {k: np.array(v) for k, v in err.items()}
    return qs, C, E, used


def fig_acquisition(qs, C):
    fig, ax = plt.subplots(figsize=(mm(89), mm(70)))
    sty = {"Oracle": ("#555555", ":", None), "CLARA uncertainty": (OI["blue"], "-", "o"), "LightGBM entropy": (OI["orange"], "--", "s"),
           "Random": (OI["green"], "-.", "^")}
    for k, (c, ls, mk) in sty.items():
        ax.plot(100 * qs, C[k].mean(0), color=c, ls=ls, marker=mk, ms=3, label=k)
    ax.set_xlabel("Patients whose missing view is acquired (%)")
    ax.set_ylabel("Log loss")
    ax.margins(x=0.03)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
    save(fig, "figS1_acquisition")


def conformal(R, names, alpha=0.1):
    rows = []
    for ds in names:
        if ds not in R:
            continue
        agg = {}
        for rec in R[ds]:
            if rec["S"] < 2:
                continue
            y, ytr = rec["y"], rec["ytr"]
            def qhat(pcf):
                s = 1 - np.where(ytr == 1, pcf, 1 - pcf)
                n = len(s)
                return np.quantile(s, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            def qhat_c(pcf, c):
                m = ytr == c
                sc_ = 1 - (pcf[m] if c == 1 else 1 - pcf[m])
                n = len(sc_)
                if n == 0:
                    return 1.0
                return np.quantile(sc_, min(1.0, np.ceil((n + 1) * (1 - alpha)) / n), method="higher")
            for s in range(1, rec["S"]):
                p = rec["sc"][s]["p"]["CLARA"]
                for name, pcf in [("scenario-specific", rec["sc"][s]["p_cf"]), ("complete-data", rec["sc"][0]["p_cf"]),
                                  ("scenario and class", rec["sc"][s]["p_cf"])]:
                    if name == "scenario and class":  # Mondrian: one threshold per class
                        q1, q0 = qhat_c(pcf, 1), qhat_c(pcf, 0)
                    else:
                        q1 = q0 = qhat(pcf)
                    in1, in0 = (1 - p) <= q1, p <= q0  # class 1 / class 0 in the set
                    size = in1.astype(int) + in0.astype(int)
                    cov = np.where(y == 1, in1, in0)
                    a = agg.setdefault(name, dict(cov=[], size=[], amb=[], emp=[], cov1=[], acc1=[], err_all=[]))
                    a["cov"].append(cov.mean())
                    a["size"].append(size.mean())
                    a["amb"].append((size == 2).mean())
                    a["emp"].append((size == 0).mean())
                    if (y == 1).any():
                        a["cov1"].append(cov[y == 1].mean())
                    one = size == 1
                    if one.any():
                        a["acc1"].append(((in1[one]) == (y[one] == 1)).mean())
        for name, a in agg.items():
            rows.append(dict(dataset=ds, calibration=name, **{k: float(np.mean(v)) for k, v in a.items() if v}))
    return pd.DataFrame(rows)


def fig_conformal(df, alpha=0.1):
    df = df[df.calibration != 'scenario and class']
    d = df.pivot(index="dataset", columns="calibration", values="cov").sort_values("scenario-specific")
    fig, ax = plt.subplots(figsize=(mm(89), mm(95)))
    y = np.arange(len(d))
    for i, (ds, r) in enumerate(d.iterrows()):
        ax.plot([r["complete-data"], r["scenario-specific"]], [i, i], color="#999999", lw=0.8)
    ax.plot(d["complete-data"], y, "s", color=OI["orange"], ms=3.6, label="Calibrated on complete data")
    ax.plot(d["scenario-specific"], y, "o", color=OI["blue"], ms=3.6, label="Calibrated per scenario")
    ax.axvline(1 - alpha, color="#555555", ls=":", lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([NAMES[i] for i in d.index])
    ax.set_xlabel("Coverage of the prediction set under outage")
    ax.grid(axis="y", visible=False)
    ax.margins(y=0.03)
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.16), ncol=1)
    save(fig, "fig07_conformal")


def split_site(M, names):
    sub = M[M.method.str.startswith("Split-site") | (M.method == "CLARA")]
    have = sub[sub.method.str.startswith("Split-site")].dataset.unique()  # datasets where a site can hold a single view
    names = [n for n in names if n in have]
    sub = sub[sub.dataset.isin(names)]
    out = {"datasets": names}
    for sc in ["complete", "outage"]:
        d = sub[(sub.scenario == 0) if sc == "complete" else (sub.scenario > 0)]
        g = d.groupby(["dataset", "method"])[["logloss", "auroc"]].mean().groupby("method").mean()
        out[sc] = g.round(4).to_dict("index")
    return out


def fig_split(sp):
    sig = [0.0, 0.1, 0.25, 0.5, 1.0]
    fig, ax = plt.subplots(figsize=(mm(89), mm(70)))
    for sc, c, mk, ls in [("complete", OI["blue"], "o", "-"), ("outage", OI["verm"], "s", "--")]:
        ax.plot(sig, [sp[sc][f"Split-site sigma={s}"]["logloss"] for s in sig], color=c, marker=mk, ls=ls, ms=3.4,
                label=f"Sites share one logit each, {sc} data")
        ax.axhline(sp[sc]["CLARA"]["logloss"], color=c, ls=":", lw=0.9)
    ax.set_xlabel("Standard deviation of noise on each shared logit")
    ax.set_ylabel("Log loss")
    ax.margins(x=0.04)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    save(fig, "fig08_split_site")


def main():
    names = data.DEV + W1 + W2
    M, R = load_all(names)
    tabs = {"datasets_done": sorted(R)}
    tabs["baselines"] = baseline_experiment(M)
    M.to_csv(paths.F["extra_metrics_all"], index=False)
    base = fig_forest(tabs["baselines"], M)
    tabs["forest_comparator"] = base
    print("baselines done; forest vs", base, flush=True)
    tabs["natural_outage"] = natural_outage(R, names)
    print("natural outage:", {k: v["n_patients"] for k, v in tabs["natural_outage"].items()}, flush=True)
    qs, C, E, used = acquisition(R, W1 + W2 + ["wdbc", "heart"])
    tabs["acquisition"] = dict(q=qs.tolist(), datasets=used, logloss={k: v.mean(0).tolist() for k, v in C.items()},
                               error={k: v.mean(0).tolist() for k, v in E.items()},
                               per_dataset={ds: {k: C[k][i].tolist() for k in C} for i, ds in enumerate(used)})
    fig_acquisition(qs, C)
    cf = conformal(R, W1 + W2 + ["wdbc", "heart"])
    cf.to_csv(paths.F["extra_conformal"], index=False)
    tabs["conformal"] = {c: g.drop(columns="calibration").set_index("dataset").mean().round(4).to_dict() for c, g in cf.groupby("calibration")}
    fig_conformal(cf)
    sp = split_site(M, W1 + W2 + ["wdbc", "heart"])
    tabs["split_site"] = sp
    fig_split(sp)
    json.dump(tabs, open(paths.F["extra_tables"], "w"), indent=1, default=float)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
