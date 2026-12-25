"""Run coordinators over cached folds and collect per-fold, per-scenario metrics."""
import glob
import re
import numpy as np
import pandas as pd

from . import coordination as coord
from . import metrics
from .paths import AGENT_CACHE as CACHE


def fold_files(dataset, cache=None):
    fs = glob.glob(str((cache or CACHE) / f"{dataset}_r*_f*.npz"))

    def key(p):
        r, f = re.search(r"_r(\d+)_f(\d+)", p).groups()
        return int(r), int(f)
    return sorted(fs, key=key), key


def run(datasets, methods, max_repeats=None, scenarios="all", cache=None):
    """scenarios: 'complete' (scenario 0 only), 'outage' (scenarios >= 1), 'all'."""
    rows = []
    for ds in datasets:
        files, key = fold_files(ds, cache)
        for fp in files:
            r, f = key(fp)
            if max_repeats is not None and r >= max_repeats:
                continue
            S = np.load(fp)["P_oof"].shape[0]
            scen = {"complete": [0], "outage": list(range(1, S)), "all": list(range(S))}[scenarios]
            for s in scen:
                F = coord.Fold(fp, scenario=s)
                for name, fn in methods.items():
                    out = fn(F)
                    m = metrics.evaluate(F.y_te, out["p"], out.get("u"))
                    m.update(dataset=ds, repeat=r, fold=f, scenario=s, method=name)
                    rows.append(m)
    return pd.DataFrame(rows)


def summarize(df, metric="logloss", scenario=None):
    d = df if scenario is None else df[df.scenario == scenario]
    t = d.groupby(["dataset", "method"])[metric].mean().unstack("method")
    t.loc["MEAN"] = t.mean()
    return t
