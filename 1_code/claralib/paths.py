"""Single source of truth for every file location.

The repository root is found from this file, so the code runs from any working directory.
Set CLARA_AGENT_CACHE to keep the (large) agent-prediction cache outside the repository.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = ROOT / "2_data" / "raw"
RESULTS = ROOT / "3_results"
AGENT_CACHE = Path(os.environ.get("CLARA_AGENT_CACHE", RESULTS / "01_agent_cache"))
EXTRA = RESULTS / "08_extended_runs"
FIGURES = ROOT / "4_figures"

# Numbered result files, in the order of the pipeline scripts that write them.
F = {
    "baselines_conf": RESULTS / "02_baselines_conf_raw.csv",
    "baselines_dev": RESULTS / "02_baselines_dev_raw.csv",
    "clara_conf": RESULTS / "03_clara_conf_raw.csv",
    "clara_dev": RESULTS / "03_clara_dev_raw.csv",
    "triage_conf": RESULTS / "03_triage_conf.csv",
    "triage_dev": RESULTS / "03_triage_dev.csv",
    "predictions_conf": RESULTS / "03_predictions_conf.pkl",
    "xai_occlusion": RESULTS / "04_xai_occlusion.csv",
    "xai_family": RESULTS / "04_xai_family.csv",
    "xai_shap": RESULTS / "04_xai_shap.pkl",
    "xai_stability": RESULTS / "04_xai_stability.csv",
    "xai_summary": RESULTS / "04_xai_summary.json",
    "case_study": RESULTS / "05_case_study.json",
    "stats_vs_team": RESULTS / "06_stats_vs_team.csv",
    "summary_stats": RESULTS / "06_summary_stats.json",
    "tables": RESULTS / "07_tables.json",
    "wave2_protocol": RESULTS / "08_wave2_protocol.json",
    "wave2_info": RESULTS / "08_wave2_info.json",
    "extra_metrics_all": RESULTS / "09_extra_metrics_all.csv",
    "extra_conformal": RESULTS / "09_extra_conformal.csv",
    "extra_tables": RESULTS / "09_extra_tables.json",
}


def extra_file(index, dataset, kind):
    """Per-dataset output of script 08; index is the dataset's position in data.ALL."""
    return EXTRA / f"{index + 1:02d}_{dataset}_{kind}"


def figure(name):
    return FIGURES / f"{name}.png"
