"""Extended baselines and extensions on every cached outer fold (see claralib/extended.py).

usage: python 08_extended_baselines.py [DATASET ...] [--jobs 2]     (default: all 18 datasets)
writes 3_results/08_extended_runs/<nn>_<dataset>_runs.pkl and <nn>_<dataset>_metrics.csv
"""
import argparse

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import data, extended

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("datasets", nargs="*", default=data.ALL)
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    extended.main(a.datasets, a.jobs)
