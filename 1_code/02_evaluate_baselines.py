"""Evaluate the final team, the baselines and the ablations on cached agent predictions.

usage: python 02_evaluate_baselines.py [conf|dev]   (needs the agent cache built by 01_train_agents.py)
writes 3_results/02_baselines_{conf,dev}_raw.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from claralib import coordination as coord, data, paths
from claralib.evaluate import run

ALL = lambda n: True
G = lambda n: n.startswith("G-")
noS = lambda n: not n.startswith("S")
noL = lambda n: not n.startswith("L")

METHODS = {
    # baselines
    "LGBM": coord.single("G-LGBM"),
    "XGB": coord.single("G-XGB"),
    "LR": coord.single("G-LR"),
    "LGBM+XGB mean": coord.gbm_mean,
    "SoftVote-G": coord.softvote_raw(G),
    "SoftVote-G-cal": coord.softvote_cal(G, aware=False),
    "Stack-G": coord.stacking(G, C=1.0, aware=False),
    "Best-G": coord.best_single_raw(G),
    "Pool-G(naive)": coord.pool(G, aware=False),
    # final method and ablations
    "Team (full)": coord.team(ALL, aware=True),
    "w/o awareness": coord.team(ALL, aware=False),
    "w/o specialists": coord.team(noS, aware=True),
    "w/o leave-one-view-out": coord.team(noL, aware=True),
    "generalists only": coord.team(G, aware=True),
    "w/o learned weights": coord.softvote_cal(ALL, aware=True),
    "pool only": coord.pool(ALL, aware=True),
    "stack only": coord.stacking(ALL, C=0.1, aware=True),
    "Team uniform weights": coord.blend(coord.pool(ALL, aware=True, lam=1e6), coord.stacking(ALL, C=0.1, aware=True)),
}
# the Stack-G baseline uses the library default C=1; the team's stack uses C=0.1 (chosen on development data).

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "conf"
    ds = data.CONF if which == "conf" else data.DEV
    paths.RESULTS.mkdir(parents=True, exist_ok=True)
    df = run(ds, METHODS, scenarios="all")
    df.to_csv(paths.F[f"baselines_{which}"], index=False)
    print(df.groupby("method")[["logloss", "auroc"]].mean())
