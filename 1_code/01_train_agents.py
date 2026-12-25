"""Train the agent pool on every outer fold of repeated stratified 5-fold CV and cache inner out-of-fold and
held-out probabilities (one .npz per fold) in 3_results/01_agent_cache/ (or $CLARA_AGENT_CACHE).

usage: python 01_train_agents.py [DATASET ...] [--repeats 5] [--jobs 2]     (default: all 18 datasets)
"""
import argparse
import time

from joblib import Parallel, delayed

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, paths
from claralib.folds import folds, task

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=data.ALL)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    paths.AGENT_CACHE.mkdir(parents=True, exist_ok=True)
    jobs = []
    for n in a.datasets:
        _, y = data.load(n)
        for r, f, tr, te in folds(y, a.repeats):
            jobs.append((n, r, f, tr, te))
    t0 = time.time()
    out = Parallel(n_jobs=a.jobs, verbose=5)(delayed(task)(*j) for j in jobs)
    print(len(out), f"folds done in {time.time() - t0:.0f}s")
