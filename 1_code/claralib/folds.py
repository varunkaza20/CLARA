"""Outer cross-validation folds and the per-fold agent-training task."""
import time
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold

from . import agents, data, paths

N_SPLITS = 5
MASTER_SEED = 20240611  # fold seed of fold f in repeat r is 1000 * r + f


def folds(y, repeats):
    rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=repeats, random_state=MASTER_SEED)
    for i, (tr, te) in enumerate(rskf.split(np.zeros(len(y)), y)):
        yield i // N_SPLITS, i % N_SPLITS, tr, te


def task(name, r, f, tr, te):
    path = paths.AGENT_CACHE / f"{name}_r{r}_f{f}.npz"
    if path.exists():
        return path
    X, y = data.load(name)
    t0 = time.time()
    res = agents.run_fold(X, y, tr, te, seed=1000 * r + f)
    np.savez_compressed(path, **res)
    return f"{path} {time.time() - t0:.1f}s"
