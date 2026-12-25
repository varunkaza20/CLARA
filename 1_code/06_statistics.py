"""Statistical comparison of the final team against every baseline and ablation.

Reads 3_results/03_clara_conf_raw.csv and writes
  3_results/06_stats_vs_team.csv   per comparison: mean gain, Wilcoxon, Holm, Nadeau-Bengio
  3_results/06_summary_stats.json  Friedman tests, mean ranks, bootstrap CIs
Gain = metric(baseline) - metric(team) for loss-type metrics (positive favours the team);
for AUROC, gain = metric(team) - metric(baseline).
"""
import json
import numpy as np
import pandas as pd
from scipy import stats

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, paths

DS = data.CONF
TEAM = "CLARA"
MAIN = ["CLARA", "LightGBM", "XGBoost", "Logistic regression", "Soft vote", "Calibrated soft vote", "Stacking", "Best single agent", "Pool, no awareness"]
METRICS = ["logloss", "brier", "ece", "auroc"]
N_TEST_OVER_TRAIN = 0.25  # 5-fold CV
RNG = np.random.default_rng(20240611)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def nb_p(d):
    """Nadeau-Bengio corrected resampled t-test on paired fold differences."""
    d = np.asarray(d, float)
    n = len(d)
    s2 = d.var(ddof=1)
    if s2 == 0:
        return 1.0
    t = d.mean() / np.sqrt((1.0 / n + N_TEST_OVER_TRAIN) * s2)
    return float(2 * stats.t.sf(abs(t), n - 1))


def fold_table(raw, sc, metric):
    """Mean over the scenarios of a fold, one value per (dataset, repeat, fold, method)."""
    d = raw[(raw.scenario == 0) if sc == "complete" else (raw.scenario > 0)]
    return d.groupby(["dataset", "repeat", "fold", "method"])[metric].mean().unstack("method")


def main():
    raw = pd.read_csv(paths.F["clara_conf"])
    methods = [m for m in raw.method.unique() if m != TEAM]
    rows, summary = [], {}
    for sc in ["complete", "outage"]:
        for metric in METRICS:
            ft = fold_table(raw, sc, metric)
            sign = -1.0 if metric == "auroc" else 1.0
            dm = ft.groupby("dataset").mean().loc[DS]
            block = []
            for m in methods:
                gain_ds = sign * (dm[m] - dm[TEAM])
                try:
                    w = stats.wilcoxon(gain_ds.values, alternative="two-sided").pvalue if np.any(gain_ds.values != 0) else 1.0
                except ValueError:
                    w = 1.0
                nbs = []
                for ds in DS:
                    f = ft.loc[ds]
                    nbs.append(nb_p(sign * (f[m] - f[TEAM]).values))
                block.append(dict(sc=sc, metric=metric, vs=m, mean_gain=float(gain_ds.mean()),
                                  n_pos=int((gain_ds > 0).sum()), wilcoxon_p=float(w),
                                  nb_sig=int(sum(p < 0.05 for p in nbs)),
                                  nb_p=";".join(f"{p:.3f}" for p in nbs)))
            hp = holm([b["wilcoxon_p"] for b in block])
            for b, h in zip(block, hp):
                b["holm_p"] = float(h)
            rows += block
            # Friedman test and mean ranks on dataset means (rank 1 = best)
            allm = [TEAM] + [m for m in MAIN if m != TEAM]
            vals = dm[allm].values * (-1.0 if metric == "auroc" else 1.0)
            fr = stats.friedmanchisquare(*[vals[:, j] for j in range(vals.shape[1])])
            ranks = pd.DataFrame(vals, columns=allm).rank(axis=1).mean().to_dict()
            summary[f"{sc}/{metric}"] = dict(friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue),
                                              mean_rank=ranks, n_methods=len(allm))
    pd.DataFrame(rows).to_csv(paths.F["stats_vs_team"], index=False)
    # bootstrap CI over datasets of the log-loss gain against selected baselines
    ft_cache = {sc: fold_table(raw, sc, "logloss").groupby("dataset").mean().loc[DS] for sc in ["complete", "outage"]}
    boot = {}
    for sc in ["complete", "outage"]:
        for m in ["LightGBM", "XGBoost", "Logistic regression", "Soft vote", "Stacking", "w/o awareness"]:
            g = (ft_cache[sc][m] - ft_cache[sc][TEAM]).values
            bs = [g[RNG.integers(0, len(g), len(g))].mean() for _ in range(10000)]
            boot[f"{sc}/{m}"] = dict(mean=float(g.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                                     per_dataset={d: float(v) for d, v in zip(DS, g)})
    summary["bootstrap_logloss_gain"] = boot
    json.dump(summary, open(paths.F["summary_stats"], "w"), indent=1)


if __name__ == "__main__":
    main()
